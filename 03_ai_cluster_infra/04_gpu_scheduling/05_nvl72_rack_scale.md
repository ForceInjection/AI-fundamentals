# NVL72 时代：NVLink 域从 8 卡到 72 卡，调度假设要重写

> **元信息**：2026-12-02 成文。公开资料口径：NVIDIA Mission Control 软件的 GB200/GB300 NVL72 系统管理指南（High-Speed Fabric Management 章）、DGX GB200 NVL72 Release Notes 已知问题、Crusoe Cloud 的 fabric manager 故障案例、GPU Yard 的 Blackwell NVLink 指南。本仓没有 NVL72 实机，全文未实测；涉及带宽与容量处均标注厂商口径。8 卡侧的实测参照见 [NCCL 通信路径逐层压测](../03_nccl/06_nccl_path_benchmark.md)。

本目录此前所有关于拓扑的叙述都建立在一个假设上：**一个 NVSwitch 域 = 一台节点的 8 张卡**。[GPU 调度问题](01_gpu_scheduling_problem.md)的碎片化案例、[拓扑感知](03_topology_aware_scheduling.md)的三层模型、[NCCL 压测](../03_nccl/06_nccl_path_benchmark.md)的 316 GB/s 参照值，展开时画的全是 8 卡方格图。GB200/GB300 NVL72 把这个假设拆了：72 个 Blackwell GPU 与 18 颗 NVSwitch 组成**一个跨越 18 个 compute tray 的单一 NVLink 域**。本文整理机架级 NVLink 域带来的管理面变化、已公开的故障模式，以及对调度器的结构性影响。

## 一、域结构：72 卡是一个「节点」吗

NVIDIA 官方口径下的 GB200 NVL72 机架：

| 构成                      | 数量 | 说明                                                           |
| ------------------------- | ---- | -------------------------------------------------------------- |
| GPU（Blackwell，NVLink5） | 72   | 每 GPU 1.8 TB/s 双向 NVLink 带宽（厂商口径）                   |
| NVSwitch                  | 18   | 组成单一 NVLink 域，聚合交换容量 130 TB/s（厂商口径）          |
| compute tray              | 18   | 每 tray 4 GPU（2 个 GB200 超芯片，每芯片 2 GPU + 1 Grace CPU） |
| NVLink switch tray        | 9    | 每 tray 2 颗 NVSwitch，tray 间全铜缆互连                       |

对调度器来说，这 72 张卡共享同一个 NVLink 域，任意 pair 的 NVLink 通信不跨机架网络。「节点」这个调度单元在 NVL72 里对应的物理边界是 tray（4 GPU），而通信边界是整个机架。两者第一次不一致。

## 二、管理面变化：从 per-node 服务到机架级管理软件

### 2.1 fabric 管理软件的两代形态

- **HGX 8 卡时代**：每台节点跑一个 `nvidia-fabricmanager` systemd 服务，负责本节点 NVSwitch 的初始化与监控。运维纪律是**版本与 GPU 驱动严格对齐**（错一个 minor 版本都起不来）。健康判定的入口是 `nvidia-smi --query-gpu=fabric.state`（判读方法见 [nvidia-smi 指南](../01_gpu_ops/03_nvidia_smi_guide.md)第十节，实测 8 卡全 `Completed`）。
- **NVL72 机架**：DGX 集成形态下 fabric 管理由 Mission Control 的高速 fabric 管理组件托管：NVLink 系统管理器（NVLSM）与 NMX（NVIDIA NVLink Management Software）管理机架级 NVLink Switch、域与 partition。HGX 形态的 GB200 仍是 fabric manager daemon 路线，但管理的对象是机架级域。

### 2.2 已公开的故障模式

DGX GB200 NVL72 Release Notes 与公开案例里值得排进巡检清单的几类：

1. **fabric manager 失败 → NCCL 挂死**。Crusoe Cloud 的案例：`nvidia-fabricmanager` 失败后，多节点训练表现为 NCCL hang 与 stall 而不是报错，与本目录「IB 出问题往往不报错」的判断同款。NVSwitch 硬件故障时需要节点维护。
2. **NVLSM 内存泄漏**。DGX 2.0.0 Release Notes：NVLink fabric 长期停留在 incomplete 状态时，NVLSM 会出现内存泄漏，处理方式是重置/重启相关组件后让 fabric 完成初始化。
3. **Fabric Manager 与 switch manager 的恢复竞态**。GPU partition recovery 后的重置处理可能被过早触发（2.0.0 Release Notes 记录的间歇性问题）。
4. **CUDA error 802 类「fabric 字段正常但 P2P 实测失败」**。fabric 状态字段全部通过、canary P2P 却失败时，需要联合 `topo -m` 矩阵与 NVLink link 状态判读，仍无法收敛再升级 OEM。单一字段判健康在机架级域上不够用。
5. **XID 74（NVLink Error）**的定位对象从「本节点某条 link」扩展为「本节点到机架内任意 NVSwitch 的路径」。

## 三、调度假设的重构

### 3.1 「TP 组必须同节点」变成「必须同域」

[拓扑感知调度](03_topology_aware_scheduling.md)的强约束「TP 组内 GPU 必须同节点」在 NVL72 上要改写成「必须同 NVLink 域」：域跨 18 个 tray，域内任意 pair 都是 NVLink 直达，跨 tray 与同 tray 没有本质区别。粒度从节点级下沉到 tray 级（NUMA 亲和仍然按 tray 算），Filter/Score 的最优目标从「同节点 8 卡」变成「同域 72 卡内最少跨 tray 组合」。

### 3.2 EP 组可以整个落在域内

对 MoE 推理影响最大的结构性变化：EP 组大小可以吃满整个 NVLink 域，72 卡的 all-to-all 全部走 NVLink，不经过机架网络。[并行深度文](../../10_ai_related_course/vllm_course/06-parallelism-ep/README.md)里 Wide-EP 的 DP16+EP16 还要把 all2all 送进机间网络，NVL72 上同构部署的专家池直接扩到 72 卡域内。这是架构推论而非某厂实测口径，但方向判断可靠：**MoE 时代 NVLink 域的大小直接决定 EP 组的上限与网络流量配比**，域越大，留给机间网络的只剩 DP 的梯度/激活与 KV 传输。

### 3.3 调度器需要的新输入

| 输入     | 8 卡时代                       | NVL72 时代                                         |
| -------- | ------------------------------ | -------------------------------------------------- |
| 拓扑单元 | 节点（8 GPU NVSwitch 域）      | 机架（72 GPU 域）内的 tray（4 GPU）                |
| 强约束   | TP 组同节点                    | TP 组同域；域内尽量同 tray                         |
| 拓扑来源 | `nvidia-smi topo -m`（节点内） | NMX/Topograph 导出的机架级拓扑标签                 |
| 表达方式 | 节点亲和                       | Volcano HyperNode / KAI-Scheduler 的 topology 维度 |

[拓扑感知调度](03_topology_aware_scheduling.md)里提到的 KAI-Scheduler + Topograph 组合在 NVL72 上是必需品而不是可选优化：默认调度器连「这 72 张卡属于同一个域」都表达不了。

## 四、从 8 卡集群迁到 NVL72 的检查清单

1. fabric 管理组件确认形态：DGX 集成栈（Mission Control / NMX）还是 HGX daemon 栈（`nvidia-fabricmanager`，版本与驱动严格对齐）。
2. 健康判定基线重建：上一代 8 卡域的 316 GB/s bus_bw 参照值不适用，NVLS 开启的 Blackwell 域内带宽要重新标定一套期望值与告警阈值。
3. `nvidia-smi topo -m` 的输出形态变了（跨 tray 的 NVLink 关系），解析脚本要更新。
4. `fabric.state` 判定方法不变（[nvidia-smi 指南](../01_gpu_ops/03_nvidia_smi_guide.md)第十节），但失败排查的半径扩大到整个机架的 fabric 组件。
5. 调度器接入机架级拓扑（Topograph 标签 + HyperNode/topology 档次），gang scheduling 的资源边界从「节点集合」改为「域 + tray 约束」。

## 五、判断

判断一：调度器的抽象要跟着通信边界走。8 卡时代「节点 = 域」的巧合让调度器可以偷懒用节点当通信边界，NVL72 把这两者拆开了，继续用节点做放置单元会在域内做出次优组合。

判断二：运维技能栈是延续的。fabric.state 判定、NVLink 错误计数、XID 74 处置这套方法论在机架级域上仍然成立，变化的是管理软件形态（NMX/NVLSM）与故障半径：巡检清单要加一组机架级条目（§2.2 的五类）。

判断三：公开资料里的 NVL72 运维细节仍偏少（Release Notes 已知问题 + 少数厂商案例），本仓待有真实环境后回填实测参照值。

## 相关资源

- [High-Speed Fabric Management — Mission Control GB200/GB300 NVL72 系统管理指南](https://docs.nvidia.com/mission-control/docs/system-administration-guide/2.0.0/high-speed-fabric-management.html)
- [DGX GB200 NVL72 Release Notes: Known Issues](https://docs.nvidia.com/dgx/dgxgb200nvl72-release-notes/known-issues.html)
- [NCCL hangs caused by failed nvidia-fabricmanager（Crusoe Cloud 案例库）](https://support.crusoecloud.com/hc/en-us/articles/46061806112155-NCCL-Hangs-and-Multi-Node-Training-Stalls-Caused-by-Failed-nvidia-fabricmanager)
- [Guide to NVLink on Blackwell GPU Servers（GPU Yard）](https://www.gpuyard.com/tutorials/howto/setup-nvlink-blackwell-gpu-servers)
- 本目录：[拓扑感知调度](03_topology_aware_scheduling.md) · [Gang Scheduling](02_gang_scheduling_for_training.md)
- 姊妹目录：[GPUDirect Async 控制面深拆](../06_gpudirect_async/01_gpudirect-async-deep-dive.md)（NVLink 域内融合 kernel 的通信形态）

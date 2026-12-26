# AI 集群运维与通信 (AI Cluster Operations & Communication)

## 1. 概述

单卡能跑起来的模型和一个几百卡的集群能稳定跑起来的模型，完全是两件事。这一章的目标就是回答一个很实际的问题：**当 GPU 数量从 1 张变成几十上百张之后，我们要看什么、要调什么、要防什么？**

大致分成四条主线：

- **看得见**：GPU 本身的状态、温度、利用率得有工具能实时观察，出问题才不会两眼一抹黑。
- **连得通**：多机之间要靠 InfiniBand / RoCE 这种高性能网络撑起集合通信的带宽与延迟，否则再强的算力也会被网络吃掉。
- **通得快**：NCCL 把 AllReduce、AllGather 这些集合操作做成标准抽象，真正决定分布式训练扩展效率的往往是它的调优。
- **调得开**：当 GPU 数量从几十张扩展到几百张，调度器需要理解拓扑、Gang Scheduling 和 GPU 共享策略，才能让训练作业跑对地方。

把这四条线串起来，基本就是 AI 集群日常运维的主干。

---

## 2. [GPU 基础运维](01_gpu_ops/README.md)

集群里每一张卡的健康情况都得看得见。这一节按场景组织：查设备能力 → 判断利用率 → 日常监控 → 健康检查 → 进程管理 → 驱动故障。

一个常被忽视的点是：`nvidia-smi` 里的 GPU-Util 只说明某段时间有 Kernel 在执行，并不代表算力被用满了。nvidia-smi 本身没有 SM 利用率查询（`utilization.gpu` 与 GPU-Util 同源，都是 kernel 执行时间占比），真正的 SM Active 要用 DCGM 的 profiling 字段 1002 取。判断流程见 [GPU 忙不忙怎么判断](01_gpu_ops/09_gpu_busy_check.md)。

- **设备能力**：[GPU 设备属性查询](01_gpu_ops/01_device_query.md) | [GPU 忙不忙怎么判断](01_gpu_ops/09_gpu_busy_check.md)：前者查 Kernel 设计参数，后者用 util + 功耗温度排假忙、用 DCGM SMACT 看真实 SM 占用。
- **利用率**：[GPU 利用率是一个误导性指标](01_gpu_ops/02_gpu_utilization_myth.md)（原文翻译）：为什么 GPU-Util ≠ 算力利用率。
- **日常监控**：[nvidia-smi 场景速查](01_gpu_ops/03_nvidia_smi_guide.md) | [nvtop 监控工具](01_gpu_ops/04_nvtop_guide.md)：前者按场景组织命令，后者提供交互式 TUI。
- **长期趋势**：[DCGM 监控实操](01_gpu_ops/05_dcgm_monitoring.md)：NVIDIA 官方方案，含 SM Active、DRAM Active、Prometheus 集成。
- **故障排查**：[GPU 集群健康检查](01_gpu_ops/06_gpu_health_check.md) | [GPU 驱动故障速查](01_gpu_ops/08_gpu_driver_troubleshooting.md)：前者 L1/L2/L3 三层检查，后者 nvidia-smi 不可用时的排查路径。
- **资源管理**：[GPU 进程与资源管理](01_gpu_ops/07_gpu_process_management.md)：Compute Mode、MPS、CUDA_VISIBLE_DEVICES、NUMA 亲和性。

---

## 3. [InfiniBand 高性能网络](02_infiniband/README.md)

当训练规模迈入多机多卡，网络就从“能通”变成了“决定吞吐”。InfiniBand 之所以在 AI 集群里占据主流，根本原因是它把 **超低延迟（μs 级）、高带宽（400 Gbps 起步）和无损传输** 同时做到位。

运维视角看 IB，主要关心三件事：

- **理论基础**：[IB 网络架构与协议](02_infiniband/01_ib_network_theory.md)：理解 RDMA、Verbs、SubnetManager 等核心概念，才能看懂诊断信息。
- **以太网路线**：[以太网 AI 网络：UEC 1.1、Spectrum-X 与 Scale-up](02_infiniband/02_ethernet_ai_networks.md)：IB 之外的另两条路线（NVIDIA 闭源成套 / UEC+SUE 开放标准，UEC 1.1 于 2026-10 发布），附 RoCE 数据中心 PFC/ECN 运维要点。
- **健康检查**：链路状态、端口错误计数、子网管理器状态，这些是排查通信异常时的第一手线索。
- **性能监控**：实时带宽、丢包、拥塞指标能够反映集合通信是否被网络拖慢。

一句话：**IB 出问题的时候，训练任务的表现往往是“莫名变慢”而不是“直接报错”**，所以监控比修复更重要。

---

## 4. [NCCL 分布式通信测试](03_nccl/README.md)

NCCL 是几乎所有主流训练框架（PyTorch DDP、Megatron、DeepSpeed、vLLM）背后实际在跑的集合通信库。它把 AllReduce、AllGather、Broadcast 这些操作按照 GPU 之间的物理拓扑自动选择最优路径（NVLink / PCIe / IB），开发者基本感受不到它的存在，直到它变慢。

这一节围绕实战展开：

- **理论入门**：[NCCL 技术理论](03_nccl/01_nccl_theory.md) | [NCCL 单卡验证](03_nccl/02_nccl_helloworld.md)：先理解原理，再动手跑通。
- **使用教程**：[NCCL 测试验证工具说明](03_nccl/03_nccl_tutorial.md)：单节点 → 容器化 → 多节点完整流程。
- **基准测试**：[NCCL 基准测试方法论](03_nccl/04_nccl_benchmark.md)：`all_reduce_perf` 编译运行，Ampere 机型实测数据。
- **调试工具**：[NCCL Debug 输出解读](03_nccl/05_nccl_debug_output.md)：`NCCL_DEBUG=INFO` 完整输出的逐行拆解与异常速查。
- **通信路径压测**：[NCCL 通信路径逐层压测](03_nccl/06_nccl_path_benchmark.md)：Hopper 机型实测：NVLink (316 GB/s) → P2P Disable (24 GB/s)，跨 NUMA 无衰减验证。

当你看到训练吞吐「突然掉了一截」却找不到代码原因时，十有八九要去 NCCL 这一层找答案。

---

## 5. [GPU 调度：从「够不够」到「快不快」](04_gpu_scheduling/README.md)

当 GPU 数量从 8 张扩展到 800 张，K8s 默认调度器把 GPU 当成标量资源 (`nvidia.com/gpu: 1`) 的模型就不够用了。训练作业的 TP 组需要同 NVSwitch 域的 GPU、All-or-Nothing 的 Gang Scheduling、以及 MIG/MPS/Time-slicing 对推理负载的共享表达。

- **问题分析**：[GPU 调度为什么比 CPU 调度难](04_gpu_scheduling/01_gpu_scheduling_problem.md)：碎片化、拓扑、Gang Scheduling 三个盲区。
- **Gang Scheduling**：[All-or-Nothing 调度](04_gpu_scheduling/02_gang_scheduling_for_training.md)：Volcano Coscheduling vs K8s SchedulingGates。
- **拓扑感知**：[NVLink / NUMA / 跨节点](04_gpu_scheduling/03_topology_aware_scheduling.md)：三层拓扑感知，NVIDIA 方案已换代（KAI-Scheduler + Topograph）。
- **GPU 共享**：[MIG、MPS、Time-slicing](04_gpu_scheduling/04_gpu_sharing_scheduling.md)：三种共享方式在 K8s 中的资源表达。
- **机架级域**：[NVL72 时代](04_gpu_scheduling/05_nvl72_rack_scale.md)：NVLink 域从 8 卡到 72 卡，管理面与调度假设的重构（公开资料口径）。

GPU 池化与共享的引擎侧实现（MIG/MPS/HAMi 设备插件）见 [04_cloud_native_ai_platform](../04_cloud_native_ai_platform/README.md) 的 gpu_manager 专题。

---

## 6. [数据中心市场与容量](05_datacenter/README.md)

GPU 调度之上还有一层更物理的问题：**这些集群所在的数据中心本身**，中国市场有多大、建在哪、谁在租。SemiAnalysis 用逐栋模型回答了这件事，本节是该报告的精读存档。

- **市场全景**：[中国数据中心有多大、建在哪、谁在租：SemiAnalysis 模型精读](05_datacenter/china-dc-boom-semianalysis.md)：高空置与 AI 容量短缺并存的双速市场、四阶段史、「东数西算」的配额传导机制、12 个月交付 100MW 的速度账，以及需求侧五家（字节/阿里/腾讯/百度/华为）的多套打法；全部数字为 SemiAnalysis 模型口径。

---

## 7. [GPUDirect Async：把通信的控制权从 CPU 手里拿回来](06_gpudirect_async/01_gpudirect-async-deep-dive.md)

GPUDirect RDMA 修通了数据面之后，瓶颈挪到了控制面：每发一次 RDMA，都要 CPU 代理线程填描述符、踢门铃、盯完成。这一节拆这条十年的演进线，以及它在 MoE 融合 kernel 里的落点。

- **深拆正文**：[GPUDirect Async 深拆](06_gpudirect_async/01_gpudirect-async-deep-dive.md)：窄义（2016 门铃半卸载）与广义（GPU 发起通信家族）的正名、GDA → IBGDA → GDAKI 三代演进、NCCL 2.28 GIN 的双后端设计与论文数字（arXiv 2511.15076 口径），以及 mKernel 的持久内核三路重叠与「GPU 决策、CPU 代理执行」控制路径（`db74982` 源码逐行核对）；控制路径三条路线对比收束全文。
- **存储数据面**：[GPUDirect Storage 与 cuFile](06_gpudirect_async/02_gpudirect-storage-cufile.md)：NVMe 直达显存的三条路径与兼容模式陷阱，`gdscheck` 实测案例（装了 GDS 但跑在兼容模式），2026 年 cuFile 开源后的生态变化。
- **BaM 深拆**：[BaM 深拆：GPU 主动发起 NVMe 访问的完整链路](06_gpudirect_async/03_bam-deep-dive.md)：GPUDirect Async KI Storage 的源码级展开：队列对驻留显存、`st.mmio` 门铃、ticket 轮换缓存、二次读一致性屏障（HEAD `315fadf` + ASPLOS'23 论文逐行核对），与 MFlashKV I/O 引擎的同族对照。
- **CoPilotIO 深拆**：[BaM 的算力账，CoPilotIO 来还：GPU 主动 I/O 的下一步](06_gpudirect_async/05_copilotio-deep-dive.md)：机制线终点站——三类轮询停顿的量化拆解、SQ/CQ 分离与 barrier 挂起、自适应「切绑不迁移」，以及本仓对公开仓库 5ac629b 的五点一手复验：论文核心机制在公开基准中缺席（OSDI '26 论文口径，2026-12-22）。
- **研究地图**：[GPU 访问 SSD 研究地图：BaM 之后的机制线与应用线](06_gpudirect_async/04_gpu-ssd-research-map.md)：机制线（AGILE/CAM/CoPilotIO/GORIO/uGDS）与应用线（Janus/Tutti/检索加速一代）两条谱系、对照总表、三条演进趋势与三个研究空白，口径分级标注。

## 8. [存储专题：DeepSeek 3FS](07_storage_3fs/README.md)

DeepSeek 的高带宽分布式文件系统，为 AI 训练/推理 workload 设计：元数据存 FoundationDB，数据面全 Direct I/O + CoW，客户端走 data-decoupled FUSE 与 USRBIO 共享内存直通。2026-12-18 仓库重发时随 `docs/3fs_paper.pdf` 公开了专门的系统论文。

- **论文拆解**：[DeepSeek 3FS 论文拆解：1 EiB 生产存储的带宽、一致性与兼容性](07_storage_3fs/01_deepseek_3fs_paper.md)：论文全文行号级拆解——问题三角（带宽/一致性/兼容性）、data-decoupled FUSE 客户端（Iov/Ior 共享内存、io_uring 式、按 chunk server 聚合 RPC）、绕开 I/O 路事务的三条元数据机制、BIBD 链表放置（Fano 平面示例）、240 节点生产集群实测（~1 EiB、KV Cache 读峰值 10.8 TiB/s、写每 20 分钟突发 = checkpoint）、README 与论文口径差异标注，以及 DSec（ATC 2026 一审）里 sandbox 镜像存储的新角色（2026-12-19）。
- **USRBIO 源码深拆**：[USRBIO 源码深拆：3FS 怎么把 FUSE 的数据路径搬进共享内存](07_storage_3fs/02_usrbio_io_ring.md)：vnext 分支源码逐跳拆解——两条共享内存建立协议、ring 布局与 ioLen bit63 提交位、自创管道门铃、daemon 三 watcher 与凑批三模式、-EAGAIN 背压无 overflow、blob 目录第二协议面；与 io_uring 逐点对照，篇末附 FUSE 架构讲解（以 securefs 为例）（2026-12-20）。
- **chain 复制与故障恢复**：[chain 复制与故障恢复源码深拆：3FS 的读写提交语义](07_storage_3fs/03_chain_replication.md)：写路径四步（doUpdate → doPersist → forward → doCommit）、CoW 双版本承载「已传播未提交」、心跳判死与 FDB 租约主选举（无 ZooKeeper）、generateNewChain 重排与版本化拉取路由、CR→EC 双形态与 ec_worker 后台转换、三个 GC 层面辨析（2026-12-20）。

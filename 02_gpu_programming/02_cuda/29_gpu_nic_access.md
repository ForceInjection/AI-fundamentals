# GPU 访问网卡——GPUDirect RDMA、nvidia-peermem 与 ibverbs 注册链路

> **元信息**：核对日期 2026-12-21。nvidia-peermem 源码：驱动 580.178.04 实机文件（`/usr/src/nvidia-srv-580.178.04/nvidia-peermem/nvidia-peermem.c`，691 行，与 open-gpu-kernel-modules 610.57.04 的版本代码体一致、仅许可证头差异），接口头 `peer_mem.h` / `nv-p2p.h` 以 open-gpu-kernel-modules 为准；文档口径：GPUDirect RDMA 文档、rdma-core `ibv_reg_mr.3`、NCCL `reg.cc` 与 troubleshooting；实测环境：Ampere 架构 80GB GPU + ConnectX-6（MT28908）+ rdma-core 39.0（2026-12-21，实测内容见第六节：结果是部署门槛的活案例，数据面未跑通）。姊妹篇：[CPU 直接访问 GPU 显存](28_cpu_direct_gpu_memory_access.md)（同根机制的反方向）。

## 结论先行

GPU 显存交给 RDMA 网卡直接读写，链路分四层：应用层一句 `ibv_reg_mr(pd, dev_ptr, size, access)`，GPU device pointer 进内核 ib_core 的 ib_umem 层；普通 `get_user_pages()` 处理不了这段地址，ib_core 转而轮询注册过的 peer-memory client；NVIDIA 的 peermem 模块用 `acquire` 探测认领，经 `nvidia_p2p_get_pages` 把 GPU 页表翻译成物理页、`nvidia_p2p_dma_map_pages` 生成 NIC 侧 DMA 地址，MR 就此建在显存上，此后 NIC 的 RDMA 读写直达 HBM，不经 host 内存中转。NCCL 的集合通信、NIXL/Mooncake 的 KV 传输、3FS USRBIO 把 Iov 注册给网卡的姿势，底层全是这条链。

但部署的第一道门槛不在硬件，在 RDMA 栈版本：本机 Ampere GPU + ConnectX-6 实测，NVIDIA 定制内核的 `ib_core.ko` 不导出 peer-memory 符号（`nm -D` 计数为 0），`modprobe nvidia_peermem` 失败于「Unknown symbol ib_register_peer_memory_client」。这正是 MLNX_OFED/DOCA-OFED 存在的理由。官方性能口径（2014，K40 + ConnectX-IB）：GPUDirect RDMA 延迟稳定低于 2 μs，staging 路径的拷贝开销 8-9 μs，400-500 KB 以下 GDR 占优；Ampere GPU + CX-6 档位官方无数字。

![GPU 显存注册给 RDMA 网卡的链路：应用 ibv_reg_mr(GPU pointer) → 内核 ib_core ib_umem 层发现 get_user_pages 不可用 → 轮询 peer-memory client → nvidia-peermem acquire 认领（试探 nvidia_p2p_get_pages）→ get_pages 拿 GPU 页表（64 KiB 页）→ dma_map_pages 生成 NIC DMA 地址 → MR 建在显存上 → NIC RDMA 直读直写 HBM；GPU 侧 cudaFree 触发 invalidate 回调失效 MR；部署前提：ib_core 导出 peer-memory 符号（MLNX_OFED/DOCA-OFED 或内核补丁）](assets/peermem-registration-chain.png)

## 一、为什么这条链路重要

分布式推理与训练里所有「GPU 显存直接进网卡」的动作都踩在这条链上：NCCL 跨卡集合通信的 IB 传输、PD 分离架构里 KV Cache 从 prefill 节点 RDMA 到 decode 节点（vLLM 的 NIXL connector、Mooncake TransferEngine）、3FS USRBIO 里 daemon 把应用 Iov 注册给 RDMA NIC（[USRBIO 篇](../../03_ai_cluster_infra/07_storage_3fs/02_usrbio_io_ring.md)写的正是这个动作的文件系统侧）。没有这条链，跨节点 KV 传输要退回 staging：GPU→host 内存→NIC，多一跳 PCIe 与一次 CPU 拷贝。

与[CPU 直接访问 GPU 显存](28_cpu_direct_gpu_memory_access.md)的对称关系：两者同根，都建立在 GPUDirect RDMA 的 p2p 页表机制上（`nvidia_p2p_get_pages` 把 GPU 页表交给外部使用），方向相反。28 篇是 CPU 经 BAR1 直访显存，本篇是 NIC 经注册的 DMA 地址直访显存；28 篇的 GDRCopy 是独立开源项目，本篇的 peermem 是 NVIDIA 驱动自带模块。

## 二、注册链路：ibv_reg_mr 的 GPU pointer 如何被接管

用户态代码只需要一句（NCCL 的实际写法，src/transport/net_ib/reg.cc:28-31）：

```c
flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
        IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC;
if (relaxedOrdering) flags |= IBV_ACCESS_RELAXED_ORDERING;
mr = ibv_reg_mr(pd, cuda_buffer, size, flags);
```

用户态与 provider（mlx5）都感知不到 peermem 的存在：REG_MR verb 提交内核后，接管点在 ib_core 的 ib_umem 层。GPU device pointer 不是 `get_user_pages()` 能处理的内存（没有 struct page 的常规页表），ib_core 在这个分支上轮询注册过的 peer-memory client，让各自的 acquire 回调试探认领。`peer_mem.h:45-52` 的头注释把定位说得直白：允许驱动向 ib_umem 系统注册「理解 get_user_pages 不兼容的用户虚拟地址区间」的能力。

三个工程细节：

- **ON_DEMAND 不适用**：`IBV_ACCESS_ON_DEMAND` 走 ODP（on-demand paging），需要 CPU 页表参与缺页处理，cudaMalloc 的显存没有这条路。NCCL 从不设这个标志。
- **REMOTE_WRITE/REMOTE_ATOMIC 必须伴随 LOCAL_WRITE**（rdma-core `ibv_reg_mr.3` man 页），local read 恒有。
- **RELAXED_ORDERING 建议开**：NCCL 的 `NCCL_IB_PCI_RELAXED_ORDERING` 默认值为 2（可用即自动启用），官方文档对 IB 网络的性能收益有正面表述。但它对轮询语义有影响，见第五节。

## 三、peermem 内核模块：client 注册与回调集

peermem.c 的作者署名是 Yishai Hadas（Mellanox，版权 Cisco/Mellanox 2006-2008）。这个模块的血脉在 IB 侧，不在 NVIDIA 侧。它向 ib_core 注册 `peer_memory_client` 结构，核心是四个回调：

- **acquire**：探测一段 VA 是否「归我管」：内部真跑一轮 `nvidia_p2p_get_pages`/`put_pages`，成功即认领（peer_mem.h:193、peermem.c:211-217）；
- **get_pages**：真正的 pin，拿回 GPU 页表并记录上下文（peermem.c:447、:460）；
- **dma_map**：对 NIC 的 pci_dev 调 `nvidia_p2p_dma_map_pages` 生成 DMA 地址，逐项填进 sg_table（:295、:318、:343）；
- **put_pages / dma_unmap / release**：解 pin、解映射、释放。

页表翻译的粒度是 64 KiB：GPU 页固定 `GPU_PAGE_SHIFT=16`（peermem.c:83-86），dma_map 前还校验 NVIDIA_P2P DMA 版本兼容（:324）与 64 KiB 页假设（:307-311）。

**client 注册的数量与名字随模块参数变**（易错点）：默认 `persistent_api_support=1` 时只注册一个 client，名字必须叫 `nv_mem`（peermem.c:588-592 的注释原话：库名依赖这个名字找 persistent client），它走 `nvidia_p2p_get_pages_persistent` API（:512-515），注册时不向 ib_core 要失效回调；`persistent_api_support=0` 的 legacy 模式才注册两个（ex 版本 `nv_mem` + 纯版本 `nv_mem_nc`，:553-563、:596），`peerdirect_support` 参数也只在这种模式下有实际效果。

**invalidate 路径**：GPU 侧 `cudaFree`、销毁 context 或进程退出时，NVIDIA 驱动触发 free_callback（peermem.c:124-174），核心一行是 `(*mem_invalidate_callback)(reg_handle, core_context)`（:159），ib_core 失效所有关联 MR，peermem 自己随后释放页表与 DMA 映射。这套并发时序修过一次真 bug：GPUDirect RDMA 文档的 CUDA 12.2 changelog 记录了 R515-R535 上「GPU 侧失效回调与 `nvidia_p2p_put_pages` 并发」的空指针竞争，修复方案就是引入 persistent API 并同步更新 peermem。本文分析的这个文件里，`NVIDIA_P2P_CAP_GET_PAGES_PERSISTENT_API` 的分支结构正是那次修复的产物。

## 四、requirements 与陷阱

GPUDirect RDMA 文档把部署门槛列得很清楚，实测与文档对得上的有三层（第六节）：

- **拓扑**：「唯一的理论要求是共享同一个 root complex」。三情形递减：PCIe switch 下最优；跨 socket 能跑但 peer 读带宽严重受限；跨 QPI/HT「性能极差甚至不可靠」（文档 §3.4 原话口径）。
- **IOMMU**：必须关闭或配 pass-through：「任何非 1:1 翻译形式的 IOMMU 都不兼容」（§3.4 原话）。
- **ACS**：出处不在 GPUDirect 文档，在 NCCL troubleshooting：PCIe switch 上 ACS 开启会把点对点流量重定向到上游 root complex，显著降速甚至挂死，需要关闭；虚拟机场景相反（VM 依赖 ACS，此时改开网卡侧 ATS）。检测命令：`lspci -vvv | grep ACSCtl` 看 SrcValid 位。

另有两个代码级前置：GPUDirect 文档 §4.2 要求对 GPU buffer 调 `cuPointerSetAttribute(CU_POINTER_ATTRIBUTE_SYNC_MEMOPS)`（关闭合并拷贝的异步语义，保证 RDMA 写入的同步可见性）；nv-p2p.h 明言 persistent 映射在 **MIG 开启与 vGPU 设备上不支持**（nv-p2p.h:247-248），且 API 只接受 cudaMalloc 家族的 pinned GPU 内存。而最硬的一道门在第六节：ib_core 的符号前提。

## 五、completion 与轮询：官方口径的保守与工程现实的张力

工程上存在一个广泛使用的模式：NIC 的 RDMA 写直达显存后，GPU kernel spin-poll 一个 flag 字节判定完成，省掉一次 completion 事件到 GPU 的通知开销。但官方口径对它是保留的：GPUDirect RDMA 文档 §3.7 原话说 GPU kernel 与并发的 RDMA 写「wholly inconsistent」，直接访问被第三方设备覆写的内存属于 data race；`ibv_reg_mr.3` 的 ORDERING SEMANTICS 一节进一步写明：数据在内存中的写入顺序没有保证，开启 RELAXED_ORDERING 后「对最后一个字节的轮询不再保证其余数据已就位」，应用应当依赖 completion 事件而非检查目标内存来判定传输落地。

也就是说：**completion 才是官方判定方式，轮询 flag 依赖写序假设**。强序平台上它工作（很多生产代码这么跑），relaxed ordering 下它失去理论依据。与[CPU 直接访问 GPU 显存](28_cpu_direct_gpu_memory_access.md)实测的 2.4 μs CPU↔GPU 轮询往返对照：那条轮询路径有官方测试背书（pplat 就是官方代码），本篇的 NIC 写轮询没有。写文章与写代码时都值得把这层差异记住。

## 六、实测：部署门槛的活案例

实测环境：Ampere 架构 80GB GPU + ConnectX-6 VPI 双口（MT28908）+ 驱动 580.178.04 + Ubuntu 用户态 rdma-core 39.0。结果是一个三层证据链的**负结果**，它把第四节的「最硬的一道门」变成了实物：

1. **ib_core 符号层**：`nm -D /lib/modules/6.2.0-1015-nvidia/.../ib_core.ko | grep -c peer_memory` 结果为 **0**，inbox/定制内核的 ib_core 不导出 `ib_register_peer_memory_client` 等符号。
2. **模块加载层**：`modprobe nvidia_peermem` 失败，dmesg 两条：`Unknown symbol ib_register_peer_memory_client (err -2)`、`Unknown symbol ib_unregister_peer_memory_client (err -2)`，正是 peermem.c:565-596 调用的那两个符号。源码侧的对应物是 conftest 探测 `NV_MLNX_IB_PEER_MEM_SYMBOLS_PRESENT`（peermem.c:73）：符号不在，模块体整个不编译或加载即失败。
3. **用户态设备层**：`mlx5_ib` 模块在该内核中不存在（`modprobe mlx5_ib` FATAL: not found），`/sys/class/infiniband` 为空，自写验证程序（cudaMalloc 1 MiB → `ibv_reg_mr` 注册）在 `ibv_get_device_list` 就返回空表：「NO-RDMA-DEVICE」。

官方文档 §4.7 的要求原文对上了实测：内核必须「通过补丁或 MLNX_OFED」提供 RDMA peer memory 支持，且「目前没有自动加载 nvidia-peermem 的服务，用户需要手动加载模块」。这解释了 MLNX_OFED/DOCA-OFED 为什么存在：它们把带 peer-memory 符号的 ib_core 和 mlx5_ib 一起打包。**数据面带宽/延迟因此未在本机实测**，官方口径为 2014 年 K40 + ConnectX-IB 两节点实测（NVIDIA 技术博客）：GDR 延迟稳定低于 2 μs、staging 的 cudaMemcpy 开销 8-9 μs、消息 400-500 KB 以内 GDR 占优；Ampere GPU + CX-6 档位的数字依赖 OFED 环境，留待有 OFED 的环境补测。

## 七、怎么用与怎么选

**部署检查单**（按本文实测顺序）：`nm -D ib_core.ko | grep peer_memory`（符号层）→ `modprobe nvidia-peermem`（加载层）→ `ls /sys/class/infiniband`（设备层）→ `nvidia-smi topo -m` 与 `lspci -vvv | grep ACSCtl`（拓扑与 ACS）→ 最小注册程序（第六节的三层验证只差最后一步时才有意义）。三层任何一层缺，先上 OFED 再谈优化。

![GPUDirect RDMA 部署检查单：四层检查任一层缺失先补环境——① 符号层 nm -D ib_core.ko 查 peer_memory 导出（无 → 上 MLNX_OFED/DOCA-OFED）；② 加载层 modprobe nvidia-peermem（Unknown symbol → 同前）；③ 设备层 ls /sys/class/infiniband 有 mlx5_0；④ 拓扑同 root complex + IOMMU pass-through + ACS 关闭（VM 例外）；全部通过后 ibv_reg_mr 注册 GPU buffer 成功即 GDR 数据面可用。Ampere GPU + CX-6 + inbox 内核实测卡在第①层：ib_core 不导出 peer-memory 符号](assets/peermem-deploy-checklist.png)

**与 28 篇及 20 篇的关系**：同根（GPUDirect RDMA p2p 页表）三分支：GDRCopy（CPU↔GPU，BAR1 通道）、peermem/GDR（GPU↔NIC，DMA 通道）、[GPU 间访问](20_gpu_peer_memory_access.md)的 NVLink P2P（GPU↔GPU，NVLink 通道）。GPUDirect RDMA 文档全文未提及 NVLink：NIC 的 DMA 流量走 PCIe peer-to-peer，不经 NVLink；两 GPU 间的 NVLink 直连是另一条独立的路（CUDA Programming Guide 的 peer access）。推理系统的位置：NCCL 跨节点集合通信与本篇的注册链路相连，PD 分离 KV 传输（NIXL/Mooncake）与本篇相连，单机内的 KV 复用（FlashAttention 读别人的 KV）则留在 20 篇。

**谁需要折腾 OFED**：只有真正要跑 GPU↔NIC 数据面的场景（NCCL IB 传输、RDMA KV 传输、USRBIO）需要 OFED/DOCA-OFED 的 ib_core；只想用 NVLink P2P 或 cudaMemcpy 的场景与本文全部三层门槛无关。

## 参考与链接

- [GPUDirect RDMA 文档](https://docs.nvidia.com/cuda/gpudirect-rdma/)（§3.3 unpin、§3.4 拓扑/IOMMU、§3.7 data race、§4.2 SYNC_MEMOPS、§4.7 peermem、CUDA 12.2 changelog）
- [NCCL troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)（ACS 与 IOMMU 的官方出处）
- [NCCL 注册实码 reg.cc](https://github.com/NVIDIA/nccl/blob/master/src/transport/net_ib/reg.cc) 与 [NCCL_IB_PCI_RELAXED_ORDERING](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)
- [rdma-core ibv_reg_mr.3](https://github.com/linux-rdma/rdma-core)（ORDERING SEMANTICS 一节）
- [open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules)（peer_mem.h / nv-p2p.h 接口头）
- [Benchmarking GPUDirect RDMA on Modern Server Platforms](https://developer.nvidia.com/blog/benchmarking-gpudirect-rdma-on-modern-server-platforms)（2014，K40+FDR 口径）
- 本仓相关：[CPU 直接访问 GPU 显存](28_cpu_direct_gpu_memory_access.md) · [GPU 间访问](20_gpu_peer_memory_access.md) · [GPU 访问 SSD](22_gpu_storage_access.md)

## 源文件索引

| 文件                                     | 关键内容                                                                    | 引用点                                                                                                                                                  |
| ---------------------------------------- | --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `nvidia-peermem.c`（580.178.04，691 行） | 模块信息、双 client 注册、回调集、nvidia_p2p 调用链、invalidate、模块参数   | `:44-47`、`:54-64`、`:73`、`:83-86`、`:124-174`、`:159`、`:211-217`、`:295-343`、`:447-460`、`:486-494`、`:512-518`、`:553-563`、`:565-596`、`:638-688` |
| `peer_mem.h`（open-gpu-kernel-modules）  | peer_memory_client 定义、acquire/get_pages/dma_map 职责、invalidate typedef | `:45-52`、`:189-193`、`:241`                                                                                                                            |
| `nv-p2p.h`（open-gpu-kernel-modules）    | persistent API、FORCE_BAR1_MAPPING、MIG/vGPU 与 cudaMalloc 限制             | `:100`、`:195-196`、`:247-248`                                                                                                                          |
| NCCL `src/transport/net_ib/reg.cc`       | 注册 flags 实码                                                             | `:28-31`                                                                                                                                                |
| `ibv_reg_mr.3`（rdma-core）              | access 标志关系、ORDERING SEMANTICS                                         | man 节                                                                                                                                                  |
| GPUDirect RDMA 文档                      | 拓扑/IOMMU/data race/SYNC_MEMOPS/peermem 手动加载                           | §3.3、§3.4、§3.7、§4.2、§4.7                                                                                                                            |
| 本机实测                                 | ib_core 符号计数 0、modprobe 失败 dmesg、get_device_list 空                 | 2026-12-21                                                                                                                                              |

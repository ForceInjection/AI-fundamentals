# CUDA 编程 (CUDA Programming)

这个目录覆盖了从零开始系统学习 CUDA 编程的完整路径：执行模型 → 核心架构 → 异步流 → 编程范式 → 内存管理 → 性能调优 → 调试。30 篇文章外加 20 个可运行 benchmark 与示例程序，大部分配有 Ampere GPU 实测验证。

## 推荐阅读顺序

编号是撰写顺序，不完全等于学习顺序。按依赖关系推荐分四阶段阅读：

**阶段一 · 入门与第一个实战**（3 篇）：[导论](01_gpu_programming_introduction.md) → [CUDA 核心详解](02_cuda_cores.md) → [Reduction](10_reduction.md)（第一个完整的逐级优化案例，入门后最早的实战）

**阶段二 · 核心机制**（7 篇）：[GPU 内存管理](12_gpu_memory_management.md) → [Shared Memory 与 Bank Conflict](13_shared_memory_bank_conflict.md) → [Warp-level Programming](14_warp_level_programming.md) → [Tensor Core GEMM](11_tensor_core_gemm.md)（Tensor Core 初见）→ [异步拷贝与 Pipeline](16_async_copy_pipeline.md) → [流处理机制](03_cuda_streams.md) → [Streams 并发实战](07_cuda_streams_concurrency.md)（也可与阶段三并行）

**阶段三 · 方法论、调试与手搓实战**（7 篇）：[Roofline 调优方法论](17_roofline_optimization.md) → [CUDA 调试实战](18_cuda_debugging.md) → [Cooperative Reduction](24_cooperative_reduction.md)（10 篇续篇）→ [GEMM 优化阶梯](25_gemm_optimization_ladder.md)（核心大实战）→ [手搓 Attention](21_write_attention_from_scratch.md) → [FA Forward](23_flash_attention_forward_cuda.md) → [FA Backward](26_flash_attention_backward.md)（手搓三部曲）

**阶段四 · 提交、访问边界与生态**（其余 13 篇按需）：[Launch 开销](08_kernel_launch_latency.md) → [CUDA Graphs](09_cuda_graphs.md)（提交开销两篇连续）→ [Multi-GPU](15_multi_gpu_programming.md) → [Triton 入门](27_triton_intro_vs_cuda.md)（建议在 25 之后读）→ [SIMT vs Tile-Based](04_simt_vs_tile_based.md) → [NUMA API](05_cuda_numa_api.md) → [原子与 PCIe 查询](06_device_attributes.md) → [MPS 多进程共享](30_mps_multi_process_sharing.md)

**访问系列**（5 篇，GPU 作发起方的三部曲加两个反向视角）：[GPU 访问系统内存](19_gpu_system_memory_access.md) → [GPU 间访问](20_gpu_peer_memory_access.md) → [GPU 访问 SSD](22_gpu_storage_access.md) → [CPU 直接访问 GPU 显存](28_cpu_direct_gpu_memory_access.md)（方向反转：CPU 作发起方）→ [GPU 访问网卡](29_gpu_nic_access.md)（RDMA 网卡方向）

依赖要点：25 需要 13/14/16 打底；23/26 需要 21；27 的对照例子引用 25；09 与 08 成对。外部课程资源的五阶段路径见 [99_courses/cuda-learning-path.md](../99_courses/cuda-learning-path.md)，两者互为对照。

## 1. [GPU 编程导论](01_gpu_programming_introduction.md)

_GPU Architecture and Programming — An Introduction_：

- 介绍了 GPU 的分层执行模型：Grid, Block, Warp, Thread。
- 解释了 SIMT (Single-Instruction Multiple-Threads) 的基本原理。
- 包含架构图解与核心概念辨析。

## 2. [CUDA 核心详解](02_cuda_cores.md)

- 深入解析 Nvidia CUDA 核心（CUDA Cores）的硬件架构。
- 探讨计算单元的组成与工作方式。

## 3. [CUDA 流处理](03_cuda_streams.md)

- 详细介绍 CUDA Streams 的概念。
- 讲解如何利用流实现并发执行（计算与数据传输的重叠）。
- 异步编程模型的基础。

## 4. [SIMT 到 Tile-Based 编程范式](04_simt_vs_tile_based.md)

- **从 SIMT 到 Tile-Based：GPU 编程范式的演进与实战解析**
- 剖析 NVIDIA cuTile 编程模型。
- 对比传统 SIMT (Thread 视角) 与 Tile-Based (Block/Tile 视角) 的编程思维。
- 以矩阵乘法 (GEMM) 为例展示 Tensor Core 的抽象与使用。

## 5. [CUDA NUMA API 编程实践](05_cuda_numa_api.md)

- 单 GPU 环境下的 NUMA 亲和性管理。
- `cudaMallocHost` 与 NUMA 节点分配策略。
- `cudaMemAdvise` / `cudaMemPrefetchAsync` 在 Managed Memory 中的应用。
- CPU 亲和性绑定 (`taskset` / `numactl`) 的最佳实践。

## 6. [GPU 原子操作与 PCIe 能力查询](06_device_attributes.md)

- `cudaDeviceGetAttribute` 查询 100+ 种底层硬件能力。
- PCIe 原子操作支持确认（Inbound/Outbound Atomic）。
- Host Native Atomic 与数据中心 GPU 的能力差异。
- RTX 5090 关键属性实测。

## 7. [CUDA Streams 并发实战](07_cuda_streams_concurrency.md)

- 单 GPU 上 H2D + Kernel + D2H 重叠执行的完整 demo。
- 4 个 stream 的实测加速比 2.36x（RTX 5090，2 个 async copy engine）。
- Nsight Systems 可视化概念图与 stream 最佳实践。

## 8. [Kernel Launch 开销测量](08_kernel_launch_latency.md)

- 空 kernel launch 延迟实测：2.6 μs（RTX 5090）。
- 不同 block 数量对 launch 开销的影响。
- CPU vs GPU 决策边界与 CUDA Graph 替代方案。

## 9. [CUDA Graphs 编程](09_cuda_graphs.md)

- 将多次 kernel launch + memcpy 合并为一次 graph launch。
- 覆盖 Stream Capture 与 Manual API 两种创建方式。
- 生命周期：录制 → 实例化 → 启动 → 更新。
- Ampere GPU 实测：Instantiation ~33 μs, Repeat Launch ~2.3 μs。

## 10. [Reduction：从朴素实现到 Warp Shuffle](10_reduction.md)

- GPU 并行编程最经典的教学案例，展示从 0.048ms 到 0.022ms 的逐级优化（2.18× 加速）。
- 7 个 kernel 变体：interleaved → sequential → warp shuffle → template → Cooperative Groups。
- Ampere GPU 实测 `--shmoo` 完整性能表。
- Warp shuffle 原理与 shared memory / register 性能对比。

## 11. [Tensor Core GEMM 性能实测](11_tensor_core_gemm.md)

- 运行官方 `cudaTensorCoreGemm` / `bf16TensorCoreGemm`，Ampere GPU 实测 FP16 52.5 TFLOPS、BF16 90.9 TFLOPS。
- 理论峰值对标（156 TFLOPS dense）与矩阵大小对利用率的影响。
- WMMA API 编程模型 + "算力-带宽-算数密度"三角分析。

## 12. [GPU 内存管理——从推理工程师的日常问题出发](12_gpu_memory_management.md)

- 以 Linux 概念为类比，系统讲解 GPU 显存管理的核心机制：虚拟内存与碎片化、DMA 传输（pinned vs pageable）、NVLink/PCIe 拓扑、跨进程共享（CUDA IPC）、GPUDirect Storage、大页与 TLB、内存层级。
- 配套可交互概念图：[gpu-memory-visual.html](gpu-memory-visual.html)（6 个图层：物理拓扑 / 内存层级 / DMA 路径 / MMU 页表 / 碎片化 / 跨进程共享）。
- 包含 CPU ↔ GPU 命令对照附录和性能诊断决策树。
- 机制层的五种 Linux 映射见第 19 篇：[GPU 访问系统内存](19_gpu_system_memory_access.md)。

## 13. [Shared Memory 与 Bank Conflict](13_shared_memory_bank_conflict.md)

- 从 Bank 的硬件拓扑出发，系统讲解 Bank Conflict 的产生机制（stride 访问、列优先写入），以及三种消除方法：Padding（空间换时间）、Swizzle（地址 XOR 变换）、Reorder（算法层面重构）。
- 包含三个实战场景拆解：GEMM 的 tile 宽度为什么必须是 32 的倍数、FlashAttention 中的 XOR Swizzle 应用、Reduction 的 Sequential Addressing 为何天然无冲突。
- 跨架构迁移注意事项（V100 4B Bank → Ampere GPU/H100 的 FP16 双通道 Bank 判定差异）。
- 附带 Bank Conflict 诊断 SOP 和 Python 验证脚本。

## 14. [Warp-level Programming——从 Shuffle 到 Cooperative Groups](14_warp_level_programming.md)

- 系统讲解 Warp 原语体系：Shuffle（`__shfl_sync`/`__shfl_down_sync`/`__shfl_up_sync`/`__shfl_xor_sync`）、Vote（`__ballot_sync`/`__all_sync`/`__any_sync`）、Match（`__match_any_sync`/`__match_all_sync`）、`__activemask`。
- 涵盖 Cooperative Groups `tiled_partition` 现代抽象与 Ampere GPU 硬件 `__reduce_add_sync` 加速指令。
- Ampere GPU 实测验证：Warp Reduce、Prefix Sum Scan、Ballot Filter、Match Dedup。

## 15. [Multi-GPU CUDA 编程——从 P2P 到 NCCL 的多卡协作](15_multi_gpu_programming.md)

- 系统讲解多 GPU 编程体系：多 device 管理（`cudaSetDevice`）、Peer Access（`cudaDeviceEnablePeerAccess`）、P2P Memcpy（NVLink 249 GB/s vs CPU 中转 12 GB/s）、跨 GPU Stream/Event 同步。
- 涵盖 NCCL 集合通信基础（`ncclAllReduce` 等）、拓扑感知（NVSwitch domain、`nvidia-smi topo -m`）。
- Ampere GPU 实测验证：Peer Access、P2P 带宽 20.7× 加速比、跨 GPU 同步、NCCL AllReduce。

## 16. [异步拷贝与现代 Pipeline——从 cp.async 到 memcpy_async](16_async_copy_pipeline.md)

- 系统讲解异步数据搬运技术：传统同步 Load 的瓶颈、`cp.async` PTX 指令（SM80+）、Pipeline 原语（`cuda::pipeline`）、`cuda::memcpy_async` C++ API。
- 涵盖 double buffering / triple buffering 的 Shared Memory 布局与 buffer 管理。
- 实战：BF16 GEMM 的 `cp.async` loop、FlashAttention 的 tile pipeline、通用 tile-based kernel 的 pipeline 模板。
- Ampere GPU 验证：1-stage sync vs 2-stage double buffer 对比（同步 `ld` 实现，加速比有限——证明异步 DMA 是 pipeline 收益的核心）。

## 17. [CUDA 性能调优方法论——从 Roofline Model 到 ncu 诊断](17_roofline_optimization.md)

- 方法论文章，建立分级诊断框架：Roofline Model（天花板分析）→ ncu 三指标（瓶颈定位）→ 6 级逐级优化 Checklist。
- 案例：朴素 GEMM 从 Level 0 → Level 6 的完整调优过程（规划加速比 ~80×）。
- 包含优化边界分析（边际收益递减、"够好了"的判断标准）。

## 18. [CUDA 调试实战——从 cuda-gdb 到 compute-sanitizer](18_cuda_debugging.md)

- 系统讲解 CUDA 调试工具链：`cuda-gdb`（断点、寄存器/Shared Memory 检查、NaN 定位、batch 取证）、`compute-sanitizer` 四工具（越界/race/未初始化/同步错误检测、内存泄漏）、`cudaError_t` 错误处理模式（同步 vs 异步 error、生产环境宏）。
- 常见 Bug 排查 SOP：NaN、Hang、间歇性错误、内存泄漏；sanitizer 性能代价为 Ampere GPU 实测口径（racecheck 对 μs 短 kernel 膨胀可达万倍级）。
- 排查流程已整理为 Agent 技能 [/cuda-debugger](https://github.com/ForceInjection/cuda-code-skill)（按症状选工具 → 诊断 → 解读输出）。

## 19. [GPU 访问系统内存——MMU、IOMMU、MMIO、mmap、ioremap 五种机制对照](19_gpu_system_memory_access.md)

- 先把 Linux 的五个机制放回各自的层：MMU / IOMMU 是硬件地址翻译，MMIO 是 CPU 访问设备窗口，mmap / ioremap 是软件映射。
- 再映射到 GPU：GPU 页表 / GMMU、系统 IOMMU、BAR0 / BAR1、CUDA VMM、驱动 ioremap；区分数据面和控制面。
- 用五条端到端路径串起来：pageable copy、pinned copy、zero-copy、managed memory、peer / coherent。
- 附 Linux 源码、CUDA 文档和 NVIDIA 开源内核模块的源文件索引。

## 20. [GPU 如何访问另一块 GPU 的显存——同进程 P2P、跨进程 IPC 与 VMM Fabric](20_gpu_peer_memory_access.md)

- 区分拷贝、映射和 kernel 直接解引用：`cudaMemcpyPeerAsync` 不会让远端指针变成本地可解引用，`cudaIpcOpenMemHandle` 也不会自动搬数据。
- 同进程走 UVA 和 peer access；跨进程走 `cudaIpc` 或 VMM POSIX FD；跨节点同一 NVLink 域走 VMM FABRIC + IMEX。
- 说明 P2P 的顺序、IOMMU/ACS、带宽口径，以及 SGLang Engram `peer_read` 与 KV Cache 分片聚合的区别。
- 从 FlashAttention 的 tiling 和 paged KV 看 kernel 为什么默认 K/V 在本地 HBM，以及远端 K/V 会改变哪些假设。
- 附 CUDA Runtime / Driver API、PTX 内存模型和 SGLang 上游源码索引。

## 21. [手搓 Attention：从三行循环到看懂 FlashAttention](21_write_attention_from_scratch.md)

- 小白入门向：从三重循环、矩阵化、减 max 到分块与 online softmax，四个版本递进，每版都能跑。
- 数值溢出边界（fp16 分数 11.1 / fp32 分数 88.7）与四版一致性全部实测验证。
- 与第 20 篇和 [TileLang FlashAttention 拆解](../03_tilelang/02_tilelang_flash_attention.md)互为对照。

## 22. [GPU 访问 SSD 的四种方式——CPU staging、GPUDirect Storage、BaM 与 MFlashKV](22_gpu_storage_access.md)

- 用「谁发起读、数据经过谁、谁决定读什么」三个问题对照四条路径：CPU staging 两跳、GDS 一条 PCIe 穿越、BaM GPU 提交 NVMe 命令、MFlashKV 模型提前两层选块。
- 每种方案一图一码：`cudaMemcpy` staging、cuFile 五步生命周期（含 compat mode 静默回落陷阱）、`bafs_ptr` 解引用、IoRequest/IoStatus 批描述符。
- 实测：SSD→GPU 四条路径与 cuFile compat 回落（pinned 18.0 / O_DIRECT 两跳 4.80 / compat 回落 1.78–2.20 GB/s，单卡单盘 Hopper + NVMe，未装 `nvidia-fs.ko`）；GDS 直通、BaM、MFlashKV 未实测。
- 选型建议与适用边界：性能数字区分实测口径与厂商口径（MFlashKV 论文测试床未复现），BaM 为研究原型。
- 前置篇为第 19 篇，MFlashKV 细节互链 `09_inference_system/minimax_m4/` 系列。

## 23. [手搓 FlashAttention Forward：从 numpy 到 CUDA 的实测差距](23_flash_attention_forward_cuda.md)

- 手搓系列的 CUDA 收口：把 21 篇的 online softmax 翻译成四个 CUDA kernel 版本（S 落显存三 kernel / 两遍法 / online softmax / +cp.async 双缓冲），H100 实测 0.36→5.54 TFLOPS。
- v3 反而慢于 v2 的 occupancy 教训：128KB 双缓冲把每 SM 压到 1 block；与 fp16 flash 生产实现的 20 倍差距拆成访存布局、Tensor Core、精度三层。
- 逐 kernel sum 验证 + CPU double 参考，配套 [23_flash_attention_forward.cu](code/23_flash_attention_forward.cu) 可复现全部数字；算法前身见第 21 篇与[手搓系列导航](../../hand_roll_series.md)。

## 24. [单 Kernel 跨 Block 归约：cooperative launch、grid sync 与原子操作](24_cooperative_reduction.md)

- 10 篇的续篇：跨 block 归约的三条路线——两阶段基线、cooperative launch + grid sync、原子 single-pass，机制对照与选场景。
- cooperative launch 的 co-residency 约束：网格上限 864 block（每 SM 8 × 108 SM），越界需 grid-stride 补偿；dK 原子累加等场景的直接参考。
- Ampere GPU 实测：三条路线 sum 验证全通过，两阶段与原子单 pass 计时接近；配套 [24_cooperative_reduction.cu](code/24_cooperative_reduction.cu)。

## 25. [手搓 GEMM 优化阶梯：6 级从 naive 到 82.7% cuBLAS](25_gemm_optimization_ladder.md)

- 手搓系列的 GEMM 半场：naive → SMEM tiling → 1D/2D blocktiling → 向量化 → 双缓冲，6 级逐级归因；最大单级跳变在 1D→2D（+47.9 pt），与 siboehm 阶梯结论同向。
- Ampere GPU 实测三处反直觉：padding 消 bank conflict 反而变慢、128 大 tile + float4 输给 64 小 tile（寄存器压力压 occupancy）、naive 在 Ampere GPU 上 14% 而非 siboehm 的 1.3%（L2 层级差异）。
- 输出与 cuBLAS 逐位一致（无 split-k 时 k 升序 FMA 的确定性），配套 [25_gemm_ladder.cu](code/25_gemm_ladder.cu) 含 cuBLAS 基线与双重验证。

## 26. [手搓 FlashAttention Backward：dQ、dK、dV 与重算](26_flash_attention_backward.md)

- 23 篇的下半场：delta/dP/dS 推导、6 kernel 流水线（forward/delta/dP/P 物化/dV/dQ+dK 原子），S=256/512 全量对拍 CPU double（≤1.4e-6）。
- S=1024 计时：backward 2.36 ms 对 forward 1.78 ms（FLOPs 口径 2 倍）；P/dP 物化占 backward 63%——重算、消原子、融合三条生产路线各对应一个短板。
- 两个真实的对拍陷阱：double 缓冲按 sizeof(float) 分配、softmax 归一化下标错列——「对拍失败先查参考实现」。

## 27. [Triton 入门：从 CUDA 视角看 block-level 编程](27_triton_intro_vs_cuda.md)

- 4 个例子（vecadd/归约/fused softmax/matmul）从 CUDA 视角过 Triton，PyTorch 基线实测：fused softmax 快 20%（融合收益）、naive matmul 达 cuBLAS 98%。
- block-level vs thread-level 编程模型对照：coalescing/SMEM/同步交给编译器，与 04 篇 cuTile、03_tilelang 同族。
- 选型口径：融合算子与快速迭代选 Triton，极致调度控制（warptiling/TMA）留 CUDA。

## 28. [CPU 直接访问 GPU 显存——GDRCopy、BAR1 与写合并映射](28_cpu_direct_gpu_memory_access.md)

- 访问系列的第四篇，方向反转：CPU 作发起方直读直写 GPU 显存。GDRCopy 把 `cudaMalloc` 显存经 BAR1（Ampere GPU 128 GiB，整段显存可映射）映射进 CPU 用户态，Pin 一次反复用，绕开 cudaMemcpy 的微秒级软件开销。
- 机制三层拆到底：gdrdrv 内核 mmap 链路（9 个 ioctl、WC 判定按平台一致性、VM_DONTCOPY 与 6.15+ fork 行为）、拷贝路径 SIMD 派发（SSE4.1/AVX2/MOVDIR64B/AVX512-仅 Intel 的 NT store + sfence）、同步模型（CPU volatile+mfence ↔ GPU `cuda::atomic_ref` system scope）。
- 实测（Ampere GPU SXM4 + 驱动 580.178.04 + 内核 6.2，2026-12-21）：sanity 全过、写 14864 MB/s / 读 633 MB/s（不对称约 23.5 倍，与 README B200 口径 25 倍互证）、pplat 轮询往返 2.4 μs；cudaMemcpy 对照 128 KiB 写快 4 倍 / 读慢 4 倍，非对称边界两个口径都成立。
- 生态定位：UCX gdr_copy transport 与 NCCL v2.31.2+ 内部 GDRCopy 后端的底层；与 `nvidia-peermem`（GPU↔NIC 方向）同根、方向相反，peermem 侧见下一篇。

## 29. [GPU 访问网卡——GPUDirect RDMA、nvidia-peermem 与 ibverbs 注册链路](29_gpu_nic_access.md)

- 访问系列第五篇：GPU 显存注册给 RDMA 网卡的四层链路——`ibv_reg_mr` verb → ib_core ib_umem 层 → peermem 的 acquire/get_pages/dma_map → `nvidia_p2p` 页表翻译成 NIC DMA 地址；NCCL 的注册 flags 实码（reg.cc:28-31）与 RELAXED_ORDERING 语义逐条核对。
- peermem 源码层（580.178.04 实机文件逐行）：默认只注册一个 `nv_mem` persistent client（legacy 参数才有双 client）、invalidate 路径与 CUDA 12.2 修复的并发 race、MIG/vGPU 不支持 persistent 映射。
- 实测是部署门槛的活案例（Ampere GPU + CX-6 + inbox 内核）：`ib_core.ko` 不导出 peer-memory 符号（`nm -D` 计数 0）→ `modprobe nvidia_peermem` 失败于 Unknown symbol → `ibv_get_device_list` 为空，三层证据与官方「需 MLNX_OFED/DOCA-OFED」的要求对上；数据面数字采用官方 2014 K40+FDR 口径（GDR 延迟 <2 μs、交叉点 400-500 KB）。
- completion 与轮询的张力：官方 §3.7 判 GPU 并发读 RDMA 写入内存为 data race、RELAXED_ORDERING 下轮询最后一字节不保证——与 28 篇有官方背书的 2.4 μs 轮询形成对照。

## 30. [MPS 深拆：多进程共享 GPU 的官方答案——从时间片串行到并发共享](30_mps_multi_process_sharing.md)

- 实证主线：无 MPS 时 4 进程运行同一低占用负载，每进程 GPU 时间从 3.8 s 膨胀到 16.5 s；启用 MPS 回到 3.85 s。context 间时间片串行是多进程共享 GPU 的首要瓶颈，且在利用率表上具有欺骗性。
- 三件套架构与 Volta 三改进（直连提交、独立地址空间、退出关键路径）；active thread percentage 实测封顶语义（SM 属性 108→54、单客户端足迹 416→220 MiB、低占用负载零损失）；故障域按 GPU 子集 containment，退出陷阱与 `terminate_client` 安全通道。
- 实测负结果：静态 SM 分区在所测驱动上不可用，文档口径与实机能力以 `--help` 为界；共享机器上用自定义 pipe 目录启动独立 MPS 实例，不干扰他人任务。

## 参考资料

- [CUDA 编程简介 - 基础与实践.pdf](./references/CUDA%20%E7%BC%96%E7%A8%8B%E7%AE%80%E4%BB%8B%20-%20%E5%9F%BA%E7%A1%80%E4%B8%8E%E5%AE%9E%E8%B7%B5.pdf)
- [FreeCodeCamp CUDA 课 · 从 C/C++ 基础到亲手写神经网络](../99_courses/freecodecamp-cuda-course.md) - 外部课程档案：11 章视频配套讲义导读 + 每课一张手绘图，本系列的零基础入口。

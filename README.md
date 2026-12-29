# AI Fundamentals

<p align="center">
  <img src="img/AI原力注入-logo.png" alt="AI 原力注入：Force Injection · For AI Infra" width="240">
</p>

本仓库是一个全面的人工智能基础设施（AI Infrastructure）学习资源集合，涵盖从硬件基础到高级应用的完整技术栈。内容包括 GPU 架构与编程、CUDA 开发、大语言模型、AI 系统设计、性能优化、企业级部署等核心领域，旨在为 AI 工程师、研究人员和技术爱好者提供系统性的学习路径和实践指导。

> - **适用人群**：AI 工程师、系统架构师、GPU 编程开发者、大模型应用开发者、技术研究人员。
> - **技术栈**：CUDA、GPU 架构、LLM、AI 系统、分布式计算、容器化部署、性能优化。
> - **想直接跑代码？** 全仓库 11 处可运行 Demo 的总索引见 **[Demos 总索引](demos.md)**——含依赖要求、对应文章与验证状态。

---

**Star History**:

![Star History Chart](https://star-history.dera.page/svg?repos=ForceInjection/AI-fundamentals&type=date&legend=top-left)

---

## 2026 年度足迹

727 篇新增文章 · 796 次提交 · 六条主题线，逐月生长：

<p align="center">
  <img src="./99_misc/2026-footprint/img/footprint-2026.gif" width="880" alt="AI-fundamentals 2026 足迹：六条主题线逐月生长，5 月昇腾 CANN 量化 75 篇、10-11 月课程与精读季、12 月 OSDI '26 与深拆月">
</p>

交互版（播放/暂停、点月份看明细）见 [footprint-2026.html](99_misc/2026-footprint/footprint-2026.html)，数据口径与重新生成方法见 [项目 README](99_misc/2026-footprint/README.md)。

---

## 1. 硬件架构与互连技术

涵盖单机基础计算芯片（GPU、TPU）设计原理，PCIe、NVLink 高速互连总线协议，GPUDirect 跨节点直通技术，GPU/NIC/NVMe/DPU/CXL 的 DMA engine 路径，以及 NVIDIA GB300 NVL72 等异构融合超级芯片的系统级架构与延迟金字塔模型。详细内容请访问：**[硬件架构与互连技术](01_hardware_architecture/README.md)**。

- **基础计算芯片架构**
  - [深入理解 GPU 架构](./01_hardware_architecture/nvidia/understand_gpu_architecture/README.md)
  - [TPU 101：深度学习专用加速器架构解析](./01_hardware_architecture/tpu/tpu_101.md)
  - [GPGPU vs NPU：大模型推理训练对比](./01_hardware_architecture/nvidia/GPGPU_vs_NPU_大模型推理训练对比.md)
  - [Ascend950 稀疏注意力 Forward 算子与优化技术简析](./01_hardware_architecture/ascend/Ascend950_稀疏注意力Forward算子与优化技术简析.md) - 深度求索官方 950 微架构解析（1 Cube + 2 Vector、L1 双 bank、FixPipe），DSA 稀疏注意力 prefill/decode 优化转载存档
- **高速互连与数据传输技术**
  - [PCIe 总线技术大全](./01_hardware_architecture/pcie/01_pcie_comprehensive_guide.md)
  - [Linux PCIe P2PDMA 技术介绍](./01_hardware_architecture/pcie/02_p2pdma_technology.md)
  - [CXL 互联协议全景解读：从 PCIe 时代到可组合数据中心](./01_hardware_architecture/pcie/08_cxl_interconnect_overview.md)
  - [CXL 命令行工具链全景：cxl / daxctl / ndctl 从查看到配置](./01_hardware_architecture/pcie/09_cxl_cli_tools.md)
  - [NVLink 技术入门](./01_hardware_architecture/nvlink/nvlink_intro.md)
  - [NVIDIA GPUDirect P2P 技术详解：节点内 GPU 高速互联](./01_hardware_architecture/gpudirect/02_gpudirect_p2p.md)
  - [NVIDIA GPUDirect RDMA 与 Storage 技术详解](./01_hardware_architecture/gpudirect/01_gpudirect_technology.md)
  - [DMA engine：从描述符到完成，一次搬运发生了什么](./01_hardware_architecture/dma/01_dma_engine.md)
- **异构融合架构与系统性能评估**
  - [NVLink-C2C：芯片级高速互连技术详解](./01_hardware_architecture/superchips/nvlink_c2c.md)
  - [NVIDIA GB300 NVL72：机架级计算系统架构解析](./01_hardware_architecture/superchips/nvidia_gb300.md)
  - [AI 基础设施延迟金字塔](./01_hardware_architecture/performance/ai_latency_pyramid.md)
  - [AI 工厂的物理极限：CPO 光互连、CXL 解耦内存与冷存储](./01_hardware_architecture/ai_factory_limits/01_cpo_cxl_cold_storage.md) - SC26 复盘：四类物理约束、万卡 CPO 阈值、CXL 产品清单、HDD/磁带供给账

---

## 2. AI 集群基础设施

GPU 状态监控与运维体系，InfiniBand (IB) 网络架构与健康检查，NCCL 分布式通信库的基准测试与多节点部署，GPU 调度与数据中心专题，以及 GPUDirect Async、DeepSeek 3FS 等存储管道机制。详细内容请访问：**[AI 集群基础设施](03_ai_cluster_infra/README.md)**。

- **GPU 基础运维**
  - [设备查询：Device Query](./03_ai_cluster_infra/01_gpu_ops/01_device_query.md)
  - [误区解读：GPU 利用率指标分析](./03_ai_cluster_infra/01_gpu_ops/02_gpu_utilization_myth.md)
  - [状态监控：nvidia-smi 指南](./03_ai_cluster_infra/01_gpu_ops/03_nvidia_smi_guide.md)
  - [状态监控：nvtop 指南](./03_ai_cluster_infra/01_gpu_ops/04_nvtop_guide.md)
- **InfiniBand 高性能网络**
  - [理论基础：IB 网络架构与协议](./03_ai_cluster_infra/02_infiniband/01_ib_network_theory.md)
  - [网络运维：健康检查与性能监控实战](./03_ai_cluster_infra/02_infiniband/README.md)
- **数据中心市场与容量**
  - [中国数据中心有多大、建在哪、谁在租：SemiAnalysis 模型精读](./03_ai_cluster_infra/05_datacenter/china-dc-boom-semianalysis.md) - 逐栋模型精读：双速市场（高空置与 AI 容量短缺并存）、四阶段史、东数西算的配额传导机制与需求侧五家打法
- **NCCL 分布式通信测试**
  - [理论基础：NCCL 教程](./03_ai_cluster_infra/03_nccl/01_nccl_theory.md)
  - [实战指南：基准测试与多节点部署](./03_ai_cluster_infra/03_nccl/README.md)
- **GPUDirect Async**
  - [GPUDirect Async 深拆：把通信的控制权从 CPU 手里拿回来](./03_ai_cluster_infra/06_gpudirect_async/01_gpudirect-async-deep-dive.md) - 控制面十年演进：GDA → IBGDA → GDAKI 三代机制、NCCL 2.28 GIN 双后端、mKernel 持久内核三路重叠与控制路径三路线对比
  - [DeepSeek 3FS 论文拆解：1 EiB 生产存储的带宽、一致性与兼容性](./03_ai_cluster_infra/07_storage_3fs/01_deepseek_3fs_paper.md) - 论文行号级拆解：data-decoupled FUSE 客户端、FoundationDB 元数据三机制、BIBD 链表放置、240 节点生产集群实测与 DSec 新角色
  - [USRBIO 源码深拆：3FS 怎么把 FUSE 的数据路径搬进共享内存](./03_ai_cluster_infra/07_storage_3fs/02_usrbio_io_ring.md) - vnext 分支源码逐跳拆解：两条共享内存协议、ring 布局与提交位、自创管道门铃、凑批三模式、-EAGAIN 背压，与 io_uring 逐点对照，篇末附 FUSE 架构讲解（securefs 实例）
  - [chain 复制与故障恢复源码深拆：3FS 的读写提交语义](./03_ai_cluster_infra/07_storage_3fs/03_chain_replication.md) - 写路径四步、CoW 双版本提交语义、FDB 租约主选举、generateNewChain 重排与版本化拉取路由、CR→EC 双形态与三个 GC 辨析

---

## 3. 云原生 AI 基础设施

基于 Kubernetes 的 AI 基础设施构建方案，涵盖 NVIDIA Container Toolkit 与 Device Plugin 底层机制、Kueue/HAMi 细粒度 GPU 资源切分与池化、LWS/llm-d 分布式推理调度，以及 JuiceFS、DeepSeek 3FS 等高性能分布式存储系统的架构实践。详细内容请访问：**[云原生 AI 平台](04_cloud_native_ai_platform/README.md)**。

### 3.1 Kubernetes AI 基础设施

解析 Kubernetes AI 场景核心组件，包括容器运行时 GPU 支持底层机制、设备插件源码分析、Kueue 调度整合，以及基于 LWS 的大模型推理调度架构。

- [Kubernetes GPU 管理与 AI 工作负载](./04_cloud_native_ai_platform/k8s/README.md)：云原生 AI 基础设施建设指南与技术导图
- [NVIDIA Container Toolkit 原理](./04_cloud_native_ai_platform/k8s/01_nvidia_container_toolkit_analysis.md)：容器使用 GPU 的底层机制解析
- [Device Plugin 原理](./04_cloud_native_ai_platform/k8s/02_nvidia_k8s_device_plugin_analysis.md)：Kubernetes 设备插件机制源码分析
- [Kueue + HAMi 调度方案](./04_cloud_native_ai_platform/k8s/03_kueue_hami_integration.md)：云原生作业队列与细粒度 GPU 共享机制
- [vLLM + LWS：Kubernetes 上的多机多卡推理方案](./04_cloud_native_ai_platform/k8s/04_lws_intro.md)：Kubernetes 原生的大模型推理调度抽象
- [分布式推理框架](./04_cloud_native_ai_platform/k8s/05_llm_d_intro.md)：基于 Kubernetes 的 LLM 推理架构设计
- [Containerd 日志分析](./04_cloud_native_ai_platform/k8s/06_containerd_log_analysis.md)：云原生容器运行时的日志排查与分析

### 3.2 GPU 资源管理与虚拟化

提供异构算力环境下的 GPU 资源精细化管理方案，涵盖硬件级/内核态/用户态虚拟化机制、CUDA 流与 MPS 调度优化，并提供 HAMi 资源隔离、GPU 虚拟化实现对比与生产环境落地配置。

- [GPU 管理技术深度解析](./04_cloud_native_ai_platform/gpu_manager/README.md)：GPU 虚拟化与切分专题的子门户，按文档、代码、配置三条线组织内容

**基础系列文档**：

- [第一部分：基础理论篇](./04_cloud_native_ai_platform/gpu_manager/01_basic_theory.md)：构建技术认知框架，解析传统模式局限性与核心技术体系
- [第二部分：虚拟化技术篇](./04_cloud_native_ai_platform/gpu_manager/02_virtualization.md)：深入剖析硬件级、内核态与用户态虚拟化的核心实现机制
- [第三部分：资源管理与优化篇](./04_cloud_native_ai_platform/gpu_manager/03_resource_management.md)：探讨 GPU 切分、CUDA 流及 MPS 等高效资源调度与优化策略
- [第四部分：实践应用篇](./04_cloud_native_ai_platform/gpu_manager/04_practice.md)：涵盖环境部署、监控运维及云平台集成的生产落地指南

**HAMi 专题**：

- [HAMi GPU 资源管理完整指南](./04_cloud_native_ai_platform/gpu_manager/hami/hami-gpu-resources-guide.md)：异构算力管理与隔离实战指南
- [HAMi-WebUI 的 Prometheus 监控指标](./04_cloud_native_ai_platform/gpu_manager/hami/hami-prometheus-metrics.md)：构建完善的 GPU 虚拟化可观测性体系
- [KAI vs HAMi 对比分析](./04_cloud_native_ai_platform/gpu_manager/hami/KAI_vs_HAMi_Comparison.md)：以 KAI Scheduler 架构解析为主，含与 HAMi 的对比
- [GPU-Virtual-Service 与 HAMi-Core 实现对比](./04_cloud_native_ai_platform/gpu_manager/hami/flex_ai_intro.md)：解析 CUDA 劫持机制与 LD_PRELOAD 用户态虚拟化方案，附与 HAMi-Core 的源码级对比

**代码实现与配置**：

- [完整实现代码](./04_cloud_native_ai_platform/gpu_manager/code/)：GPU 调度器、虚拟化拦截与远程调用的参考实现代码
- [配置文件集合](./04_cloud_native_ai_platform/gpu_manager/configs/)：提供适用于生产环境和多云平台的完整部署与配置参考

### 3.3 高性能分布式存储

针对 AI 训练中海量小文件读取与跨节点共享的性能瓶颈，解析 JuiceFS 数据与元数据分离架构、DeepSeek 3FS 高性能设计及面向推理的 ICMS (KV Cache) 存储层机制。

- [AI 存储：训练 I/O 和推理 KV Cache 的数据底座](./04_cloud_native_ai_platform/storage/README.md)：JuiceFS、DeepSeek 3FS 与 ICMS 三个子专题的门户导航
- [JuiceFS 分布式文件系统](./04_cloud_native_ai_platform/storage/juicefs/README.md)：数据与元数据分离的架构设计，兼容 POSIX 接口
  - [文件修改机制分析](./04_cloud_native_ai_platform/storage/juicefs/01_juicefs_file_modification_mechanism_analysis.md)：底层数据一致性与写入流程解析
  - [后端存储变更手册](./04_cloud_native_ai_platform/storage/juicefs/02_juicefs_backend_storage_migration_guide.md)：生产环境下的存储运维与数据迁移指南
- [DeepSeek 3FS 设计笔记](./04_cloud_native_ai_platform/storage/deepseek_3fs/01_deepseek_3fs_design_notes.md)：高性能存储系统架构设计与特性分析
- [NVIDIA ICMS 架构解析](./04_cloud_native_ai_platform/storage/inference_context_memory_storage/01_icms_architecture.md)：面向推理的 KV Cache 存储层架构解析（NVIDIA 已于 2026-03 更名为 CMX，本文沿用发布时名称）

---

## 4. 底层计算与异构编程

系统级 AI 底层编程路径，剖析 GPU 并行架构、CUDA 线程/网格与流处理机制、SIMT 与 Tile-Based (TileLang) 编程模型对比、DPU/DOCA 编程，以及华为 Ascend NPU/CANN 编程。

### 4.1 GPU 与 CUDA 编程

涵盖 NVIDIA 容器镜像构建、CUDA 线程块/网格与流并发、SIMT 与 Tile-Based 编程模型、TileLang 算子开发、显存与 PCIe 带宽调优，以及 GPU 访问系统内存、跨 GPU 显存互访、GPU 访问 SSD 和多卡通信；并链接 200+ Tensor Core/CUDA Core 优化内核的进阶学习资源。详细内容请访问：**[GPU 编程基础](02_gpu_programming/README.md)**。

**开发环境配置**：

- [NVIDIA 容器环境配置](./02_gpu_programming/01_environment/01_nvidia_container_setup.md)：NVIDIA Container Toolkit 原理与构建指南
- [CUDA 镜像构建分析](./02_gpu_programming/01_environment/02_cuda_image_build_analysis.md)：大模型训练与推理框架的 GPU 镜像构建深度解析

**核心编程范式**：

- [GPU 编程入门指南](./02_gpu_programming/02_cuda/01_gpu_programming_introduction.md)：并行计算基础与 CUDA 编程模型
- [CUDA 核心概念详解](./02_gpu_programming/02_cuda/02_cuda_cores.md)：线程块、网格等基础概念的深度解析
- [CUDA 流详解](./02_gpu_programming/02_cuda/03_cuda_streams.md)：CUDA 并发编程之流处理机制
- [SIMT vs Tile-Based 编程模型对比](./02_gpu_programming/02_cuda/04_simt_vs_tile_based.md)：架构差异与演进分析

**多卡与显存访问**：

- [GPU 内存管理：从推理工程师的日常问题出发](./02_gpu_programming/02_cuda/12_gpu_memory_management.md)：虚拟内存、碎片化、DMA、UVM、拓扑与跨进程共享
- [GPU 访问系统内存：MMU、IOMMU、MMIO、mmap、ioremap 五种机制对照](./02_gpu_programming/02_cuda/19_gpu_system_memory_access.md)：GPU 页表、IOMMU、BAR、CUDA VMM 与 zero-copy / managed memory 的机制对照
- [GPU 显存互访：同进程 P2P、跨进程 IPC 与 VMM Fabric](./02_gpu_programming/02_cuda/20_gpu_peer_memory_access.md)：跨 GPU 访问的地址机制、性能边界，以及 FlashAttention 与 SGLang KV Cache 的选择
- [GPU 访问 SSD 的四种方式：CPU staging、GPUDirect Storage、BaM 与 MFlashKV](./02_gpu_programming/02_cuda/22_gpu_storage_access.md)：以谁发起读、数据经过谁、谁决定读什么三问对照四条路径，给出选型建议与适用边界
- [CPU 直接访问 GPU 显存：GDRCopy、BAR1 与写合并映射](./02_gpu_programming/02_cuda/28_cpu_direct_gpu_memory_access.md)：GDRCopy 把 cudaMalloc 显存经 BAR1 映射进 CPU 用户态，Pin 一次反复用；Ampere GPU 实测写 14.9 GB/s、读慢 23 倍、轮询往返 2.4 μs
- [GPU 访问网卡：GPUDirect RDMA、nvidia-peermem 与 ibverbs 注册链路](./02_gpu_programming/02_cuda/29_gpu_nic_access.md)：显存注册给 RDMA 网卡的四层链路（ibv_reg_mr → ib_core → peermem → nvidia_p2p）；Ampere GPU + CX-6 实测三层部署门槛（inbox ib_core 无 peer-memory 符号）——MLNX_OFED 存在的理由
- [Multi-GPU CUDA 编程：从 P2P 到 NCCL](./02_gpu_programming/02_cuda/15_multi_gpu_programming.md)：Peer Access、P2P 带宽、跨 GPU 同步与 NCCL 集合通信
- [手搓 Attention：从三行循环到看懂 FlashAttention](./02_gpu_programming/02_cuda/21_write_attention_from_scratch.md)：小白入门向，四版递进实跑验证，含 6 张手绘图
- [手搓 FlashAttention Forward：从 numpy 到 CUDA 的实测差距](./02_gpu_programming/02_cuda/23_flash_attention_forward_cuda.md)：把 online softmax 翻译成四个 CUDA kernel 版本，H100 实测 0.36→5.54 TFLOPS，与生产实现 20 倍差距的三层拆解
- [手搓 GEMM 优化阶梯：6 级从 naive 到 82.7% cuBLAS](./02_gpu_programming/02_cuda/25_gemm_optimization_ladder.md)：Ampere GPU 实测逐级归因，最大跳变在 1D→2D blocktiling（+47.9 pt），含三处与教科书口径相反的反直觉发现
- [手搓 FlashAttention Backward：dQ、dK、dV 与重算](./02_gpu_programming/02_cuda/26_flash_attention_backward.md)：23 篇的下半场，6 kernel 流水线对拍 CPU double ≤1.4e-6，重算/原子/融合三条生产路线的代价账
- [Triton 入门：从 CUDA 视角看 block-level 编程](./02_gpu_programming/02_cuda/27_triton_intro_vs_cuda.md)：4 个例子逐例对照与 PyTorch 基线实测，fused softmax 快 20%、naive matmul 达 cuBLAS 98%

**Tile-Based 编程**：

- [TileLang 快速入门](./02_gpu_programming/03_tilelang/01_tilelang_quick_start.md)：语法详解、算子开发实战与性能优化技巧
- [57 行代码的 FlashAttention](./02_gpu_programming/03_tilelang/02_tilelang_flash_attention.md)：TileLang 前向算子源码级拆解，online softmax 与软件流水演进，附 H100 实测
- [把权重压到 4-bit](./02_gpu_programming/03_tilelang/03_dequant_gemm_lowprecision.md)：反量化 GEMM 的两条路径与快速解码指令族，wgmma/TMA 发射形态实测

**Kernel 编译器与 Megakernel**：

- [launch、occupancy、overlap：什么时候手写 kernel，什么时候交给编译器](./02_gpu_programming/05_compiler/01_kernel-compiler-megakernel.md)：TVM（schedule 分离）、Mirage（三层联合超优）、MPK（整模型 megakernel）三级递进，配三 regime 决策轴与 launch-bound 微基准
- [PipeLink 调研：把 megakernel 拆成包，再用链接器合回来](./02_gpu_programming/05_compiler/02_pipelink.md)：PKU-DAIR 的 GPU kernel 链接器，stage 各自打包成 .plink 再合成 fused kernel，四个 showcase 实测接缝 ≤0.2%
- [大模型生成 GPU kernel 现状：常规算子能上线，极致性能仍靠人](./02_gpu_programming/05_compiler/03_ai-kernel-generation.md)：四类方案谱系（基准竞技场 / agentic / RL / 进化搜索）+ NVIDIA 官方动作 +「跨项目数字不可直读」口径分析
- [torch.compile 深拆：一行装饰器到 Triton kernel 的完整链路](./02_gpu_programming/05_compiler/04_torch_compile_inductor.md)：Dynamo 捕图 + Inductor codegen 两段式源码拆解（torch 2.12.0），三档 mode 的真实选项表与 GPU 实测
- [num_stages 到底调了什么：Triton 编译流水线源码拆解（3.6 口径）](./02_gpu_programming/05_compiler/05_triton_compiler_stack.md)：@triton.jit 到 cubin 五阶段逐 pass 拆解，水线只进 make_ttgir，实测 async_copy = 2×段数

**量化 GEMM 算子**：

- [Marlin 深拆](./02_gpu_programming/06_quant_gemm/01_marlin-deep-dive.md)：W4A16 反量化三笔税与三个设计（repack 布局/lop3 位技巧/双缓冲流水），配套 numpy CPU 语义复现
- [Humming 深拆](./02_gpu_programming/06_quant_gemm/02_humming-arch-jit.md)：蚂蚁 + vLLM 社区 JIT kernel 库，500 KB wheel 的按需编译链路与 SASS 位补丁解锁隐藏格式
- [UMMA 深拆](./02_gpu_programming/06_quant_gemm/03_umma-deep-dive.md)：tcgen05 时代 kernel 内部，五类线程分工与 TMEM 中央舞台，反量化结果直写操作数地盘

**性能分析与调优**：

- [nvbandwidth 最佳实践](./02_gpu_programming/04_profiling/01_nvbandwidth_best_practices.md)：显存带宽与 PCIe 传输带宽测量指南

**进阶学习资源**：

- [CUDA-Learn-Notes（现名 LeetCUDA）](https://github.com/xlite-dev/CUDA-Learn-Notes)：涵盖 200+ 个 Tensor Core/CUDA Core 极致优化内核示例 (HGEMM, FA2 via MMA and CuTe)
- [Nvidia 官方 CUDA 示例](https://github.com/NVIDIA/cuda-samples)：官方标准范例库
- [Multi GPU Programming Models](https://github.com/NVIDIA/multi-gpu-programming-models)：多卡编程模型示例

### 4.2 DPU 编程

基于 DOCA 框架的数据处理单元 (DPU) 开发指南，解析架构组件与网络加速、零拷贝 DMA、控制平面卸载、压缩、NVMe 模拟及近数据处理等典型场景的编程实践。详细内容请访问：**[DPU 编程](02_dpu_programming/README.md)**。

- **DOCA 框架**
  - [DOCA 编程入门](./02_dpu_programming/doca/doca_programming_guide.md)：涵盖架构简介、核心组件及典型场景编程实践

### 4.3 华为 NPU 编程

基于昇腾 NPU 硬件特性和 CANN 软件栈的系统级编程路径，涵盖 Da Vinci 架构、PyTorch NPU 适配与迁移、MindSpore 原生框架、Ascend 工具链、自定义算子开发，以及 RAG pipeline、FlashAttention、Mini-GPT、LLM 推理（Qwen2.5-0.5B）与 LoRA 微调（Qwen2.5-7B BF16）等端到端实战。详细内容请访问：**[华为 NPU 编程入门](02_npu_programming/README.md)**。

- [NPU 开发环境搭建](02_npu_programming/01_environment/README.md) - CANN 驱动、torch_npu 安装与版本对齐
- [RAG Pipeline on NPU](02_npu_programming/07_rag_on_npu/01_rag_pipeline_on_npu.md) - Embedding + FAISS + LLM 全链路 NPU 化
- [LLM 推理 on NPU](02_npu_programming/11_llm_inference/01_llm_inference_on_npu.md) - Qwen2.5 本地推理、ChatML、NaN 诊断
- [LoRA 微调 on NPU](02_npu_programming/13_finetune/01_lora_finetune.md) - BF16 + peft + 梯度检查点，HBM 峰值 16.4 GB
- 更多主题：[Da Vinci 架构与 CANN 软件栈](02_npu_programming/02_ascend_architecture/README.md)、[PyTorch NPU 适配](02_npu_programming/03_pytorch_npu/README.md)、[MindSpore 框架](02_npu_programming/04_mindspore/README.md)、[Ascend 工具链](02_npu_programming/05_tools/README.md)、[Ascend C 自定义算子](02_npu_programming/06_advanced/README.md)、[NPU 性能分析](02_npu_programming/08_npu_profiling/README.md)、[FlashAttention](02_npu_programming/09_flash_attention/README.md)、[Mini-GPT](02_npu_programming/10_mini_gpt/README.md)

---

## 5. 大语言模型应用开发与编排

探索以自然语言驱动与 Agent 自主决策为核心的 Software 3.0 开发范式，包含 Spring AI 企业级 Java 接入、LangGraph 有状态多智能体图计算模型，以及 Coze/n8n 无代码工作流编排技术。详细的深度探讨可参考 [大模型编程指南](98_llm_programming/README.md)。

### 5.1 Java AI 开发

剖析 Java 生态 AI 开发技术栈，通过 Spring AI 工程框架实现企业级 Java 应用对 LLM 能力的接入，并演示基于 Spring AI 构建高效 LLM 代理的工程实践。

- [Java AI 开发指南](98_llm_programming/java_ai/README.md) - Java 生态系统中的 AI 开发技术总览。
- [使用 Spring AI 构建高效 LLM 代理](98_llm_programming/java_ai/spring_ai_cn.md) - 基于 Spring AI 框架的企业级 AI 应用开发实践。

### 5.2 LangGraph 开发

LangGraph 通过图计算模型解决 LLM 应用在循环逻辑与状态持久化上的瓶颈，提供状态机机制以支持多轮推理、自我反思的复杂 Agent 工作流构建（如 AI 客服系统 Notebook 实战）。

- [LangGraph 框架学习资源](98_llm_programming/langgraph/README.md) - LangGraph 框架的学习资源与实践案例总览。
- [LangGraph 简介](98_llm_programming/langgraph/langgraph_intro.md) - LangGraph 的核心概念与入门指南。
- [AI 客服系统实战](98_llm_programming/langgraph/aics.ipynb) - 基于 LangGraph 构建的 AI 客服系统 Notebook 实战。

### 5.3 AI 工作流与编排

无代码/低代码（No-Code/Low-Code）AI 应用落地指南，包含 Coze 私有化部署配置、n8n 多智能体编排实践，以及 Dify、Ragflow 等主流开源编排平台的架构与商业许可对比。文章收录于 [7.5 工作流编排与应用平台](#75-工作流编排与应用平台-workflow)（文件在 `06_llm_theory_and_fundamentals/workflow/`）。

---

## 6. 机器学习基础

基于 NJU 与 SJTU 课程资源的系统化学习路径，涵盖线性代数与概率论等数学基础、SVM 与 HMM 等核心算法数学原理（《统计学习方法》《PRML》），并提供心脏病预测与房价评估等项目驱动的代码实战。

### 6.1 动手学机器学习

结合特征工程、模型评估与超参数调优，系统讲解监督/无监督学习、集成学习、推荐系统与概率图模型，配套心脏病预测、鸢尾花分类与房价预测等项目完成从理论推导到工程化实战的完整闭环。

[动手学机器学习](https://github.com/ForceInjection/hands-on-ML/blob/main/README.md) - 全面的机器学习学习资源库，包含理论讲解、代码实现和实战案例。

**核心特色：**

- **理论与实践结合**：以 NJU 课程为主线，辅以 SJTU 配套资源，从数学原理到代码实现的完整学习路径。
- **算法全覆盖**：涵盖监督学习、无监督学习、集成学习、推荐系统、概率图模型及深度学习。
- **项目驱动学习**：提供心脏病预测、鸢尾花分类、房价预测等实战案例。
- **工程化实践**：深入特征工程、模型评估、超参数调优及特征选择。

### 6.2 参考资料

汇集 3Blue1Brown 线性代数可视化、MIT 18.06 线性代数课程、李航《统计学习方法》、周志华《机器学习》与 Bishop《PRML》等经典教材，以及 Andrew Ng Coursera 入门课程、Stanford CS229 进阶课程与 Kaggle 竞赛实战平台资源。

**数学基础：**

- [线性代数的本质](https://www.bilibili.com/video/BV1ys411472E) - 3Blue1Brown 可视化教程，直观理解线性变换与矩阵运算。
- [MIT 18.06 线性代数](https://ocw.mit.edu/courses/mathematics/18-06-linear-algebra-spring-2010/) - Gilbert Strang 经典课程，深入矩阵分解与子空间理论。
- [概率论与统计学基础](https://book.douban.com/subject/35798663/) - 掌握贝叶斯定理、最大似然估计与概率分布。
- [Datawhale 数学基础](https://datawhalechina.github.io/math-for-ai/#/) - Datawhale 开源的 AI 数学基础教程，涵盖微积分、线性代数与概率论。
- [华东师大矩阵计算课程](https://math.ecnu.edu.cn/~jypan/Teaching/MC/index.html) - 华东师范大学潘建瑜教授的《矩阵计算》课程主页与讲义资源。

**经典教材：**

- **《统计学习方法》** - 李航著，系统阐述感知机、SVM、HMM 等核心算法的数学原理。
- **《机器学习》** - 周志华著（西瓜书），全面覆盖机器学习基础理论与范式。
- **《模式识别与机器学习》** - Bishop 著（PRML），贝叶斯视角的机器学习圣经。

**在线课程与实战：**

- [Andrew Ng 机器学习课程](https://www.coursera.org/learn/machine-learning) - Coursera 经典入门，强调直觉理解。
- [CS229 机器学习](http://cs229.stanford.edu/) - 斯坦福进阶课程，深入数学推导。
- [Kaggle](https://www.kaggle.com/) - 全球最大的数据科学竞赛平台，提供真实数据集与 Notebook 环境。

---

## 7. 大语言模型理论与基础

LLM 核心理论与架构基石，深入解析 Tokenizer 分词机制、Embedding 向量表示学习、混合专家模型 (MoE) 与模型压缩量化技术，并前瞻思维链 (CoT) 推理增强、基于 LLM 的意图识别及 Deep Research (深度研究) 前沿应用架构。

> 详细内容请访问：[LLM 理论与基础](06_llm_theory_and_fundamentals/README.md) - 核心文档门户，涵盖基础理论、深度研究与工作流编排。

### 7.1 基础理论与概念

拆解 LLM 底层运作机制，包括 Tiktokenizer 分词编码、大模型文件格式存储规范、Chain-of-Thought (CoT) 逻辑推理增强技术，以及模型幻觉 (Hallucination) 的成因分析与工程化应对策略。

- [基础理论与概念导航](06_llm_theory_and_fundamentals/llm_basic_concepts/README.md) - LLM 核心概念的完整学习路径。
- [Transformer 架构详解](06_llm_theory_and_fundamentals/llm_basic_concepts/transformer/transformer_architecture.md) - 从 RNN 串行瓶颈到自注意力机制，拆解 Attention、FFN、位置编码、LayerNorm 等核心组件，目标是读完能看懂 `modeling_llama.py`。
- [手搓 RoPE：一百行 numpy 讲透旋转位置编码](06_llm_theory_and_fundamentals/llm_basic_concepts/positional_encoding/hand_roll_rope.md) - 一百行 numpy 实测 RoPE 全部主张：配对约定差 3.385、相对不变性 3e-13、随机向量无衰减、三种外推策略频率谱，配 5 张手绘图。
- [当记忆成为模型状态：MemT-1.0 的架构、训练与边界](06_llm_theory_and_fundamentals/llm_basic_concepts/memory_native/memt_1_0_memory_native.md) - 记忆原生基础模型：local/hyper memory、GDN-2、34B token 训练与 11 项记忆基准，含源码核对与许可/部署边界。
- [EdgeRock-4B 拆解：把 KV Cache 变成固定容量记忆](06_llm_theory_and_fundamentals/llm_basic_concepts/memory_native/edgerock-4b-constant-memory.md) - 用 1024 token 局部窗口与 1024 条 RMA 锚点替换 8 层全注意力，历史固定 97.76 MiB/序列；拆 RMA 机制、训练路径、AIME/吞吐数据与口径边界。
- [Andrej Karpathy：Deep Dive into LLMs like ChatGPT（B 站视频）](https://www.bilibili.com/video/BV16cNEeXEer) - 深度学习领域权威专家的 LLM 技术解析。
- [大模型基础组件 - Tokenizer](https://zhuanlan.zhihu.com/p/651430181) - 文本分词与编码的核心技术。
- [LLM Token 技术指南](06_llm_theory_and_fundamentals/llm_basic_concepts/token/README.md) - Token 机制的深度解析与实践应用。
  - [解密 LLM 中的 Tokens](06_llm_theory_and_fundamentals/llm_basic_concepts/token/llm_token_intro.md) - Token 的基础概念与应用原理。
  - [手搓 Tokenizer：从字符级到 BPE](06_llm_theory_and_fundamentals/llm_basic_concepts/token/hand_roll_bpe_tokenizer.md) - 一百行 Python 手搓 BPE，压缩曲线与过拟合实测，tiktoken 同语料对照。
  - [Tiktokenizer 在线版](https://tiktokenizer.vercel.app/?model=gpt-4o) - 交互式 Token 分析工具。
- [一文读懂思维链（Chain-of-Thought, CoT）](06_llm_theory_and_fundamentals/llm_basic_concepts/cot/chain_of_thought_cot_intro.md) - 推理能力增强的核心技术。
- [大模型的幻觉及其应对措施](06_llm_theory_and_fundamentals/llm_basic_concepts/hallucination/llm_hallucination_and_mitigation.md) - 幻觉问题的成因分析与解决方案。
- [AI 水印：道高一尺，魔高一丈](06_llm_theory_and_fundamentals/llm_basic_concepts/watermark/ai_watermark_attack_and_defense.md) - AI 水印的攻防博弈：嵌入与检测技术、去除攻击与工程应对。
- [大模型文件格式完整指南](06_llm_theory_and_fundamentals/llm_basic_concepts/file_formats/llm_file_formats_complete_guide.md) - 模型存储与部署的技术规范。

### 7.2 嵌入技术与表示学习

离散文本到连续向量的表示学习体系，解析 Text Embeddings 的演变历史、距离度量算法，以及独立 Embedding 模型与 LLM 原生 Embedding 层的架构选型与应用权衡。

- [文本嵌入学习资源](06_llm_theory_and_fundamentals/llm_basic_concepts/embedding/README.md) - 深入探讨文本嵌入原理与应用的综合指南门户。
- [深入了解文本嵌入技术](06_llm_theory_and_fundamentals/llm_basic_concepts/embedding/text_embeddings_comprehensive_guide.md) - 全面解析 Text Embeddings 的演变、距离度量及应用。
- [LLM 嵌入技术详解：图文指南](06_llm_theory_and_fundamentals/llm_basic_concepts/embedding/LLM_embeddings_explained_visual_guide.zh-CN.md) - 可视化直观理解大模型 Embeddings。
- [文本嵌入技术快速入门](06_llm_theory_and_fundamentals/llm_basic_concepts/embedding/text_embeddings_guide.md) - 快速上手文本嵌入技术的实用指南。
- [大模型 Embedding 层与独立 Embedding 模型：区别与联系](06_llm_theory_and_fundamentals/llm_basic_concepts/embedding/embedding.md) - 嵌入层架构设计与选型策略。

### 7.3 高级架构与应用技术

探索提升模型性能与压缩比的关键技术，通过可视化指南解析 MoE 稀疏激活原理与量化加速机制，并结合 ChatBox 实战剖析基于 LLM 的语义理解与意图检测系统设计。

- [大模型可视化指南](https://www.maartengrootendorst.com/) - 大模型内部机制的可视化分析。
- [混合专家模型 (MoE) 可视化指南](06_llm_theory_and_fundamentals/llm_basic_concepts/moe/mixture_of_experts_moe_visual_guide.zh-CN.md) - 深入解析 MoE 架构原理。
- [量化技术可视化指南](06_llm_theory_and_fundamentals/llm_basic_concepts/quantization/visual_guide_to_quantization.md) - 模型压缩与加速的核心技术。
- [基于 LLM 的意图检测](06_llm_theory_and_fundamentals/llm_basic_concepts/intent_detection/intent_detection_using_llm.zh-CN.md) - 意图识别系统设计与实现。
  - 参见：[ChatBox 意图识别与语义理解](06_llm_theory_and_fundamentals/llm_basic_concepts/intent_detection/chatbox_intent_recognition_and_semantic_understanding.md) - ChatBox 中意图识别的实际案例分析。

### 7.4 Deep Research 深度研究

多步推理规划在复杂信息检索中的应用，解构 DeepWiki、通义 DeepResearch 与 Cursor DeepSearch 等主流系统架构，并提供面向科研助手与复杂订单履约场景的 Agent 需求分析与架构设计方案。

- [Deep Research 深度研究资源指南](06_llm_theory_and_fundamentals/deep_research/README.md) - Deep Research 相关的技术解析与实践案例总览。
- [《Building Research Agents for Tech Insights》深度解读](06_llm_theory_and_fundamentals/deep_research/research_agents/building_research_agents_for_tech_insights.md) - 技术洞察研究 Agent 构建指南。
- [DeepWiki 使用方法与技术原理](06_llm_theory_and_fundamentals/deep_research/deepwiki/deepwiki_usage_and_technical_analysis.md) - 技术实现细节与使用指南。
- [DeepWiki 深度研究报告](06_llm_theory_and_fundamentals/deep_research/deepwiki/deepwiki_research_report.pdf) - DeepWiki 的研究成果与深度分析报告。
- [通义 DeepResearch 深度分析](06_llm_theory_and_fundamentals/deep_research/research_agents/qwen_deepresearch_analysis.md) - 对通义 DeepResearch 的技术剖析。
- [Cursor DeepSearch 解析](06_llm_theory_and_fundamentals/deep_research/research_agents/cursor-deepsearch.md) - Cursor AI 深度搜索功能技术分析。
- [Databricks Data Agent](06_llm_theory_and_fundamentals/deep_research/research_agents/databricks_data_agent.md) - Databricks 数据 Agent 技术架构与实现。
- [科研助手 Agent 设计](06_llm_theory_and_fundamentals/deep_research/design/research_assistant.md) - 面向研究者全生命周期的智能助手设计方案。
- [订单履约 Agent 需求分析](06_llm_theory_and_fundamentals/deep_research/design/order_fulfillment_agent_requirement_analysis.md) - 复杂业务场景下的 Agent 系统需求分析。
- [订单履约 Agent 系统设计](06_llm_theory_and_fundamentals/deep_research/design/order_fulfillment_agent_system_design.md) - 复杂业务场景下的 Agent 系统架构与实现。

### 7.5 工作流编排与应用平台 (Workflow)

将 LLM 能力转化为自动化业务流，横向评测 Dify、AnythingLLM 等开源应用编排平台功能与商用许可，并提供基于 Coze 与 n8n 构建多智能体系统的私有化部署实践。

- [工作流编排指南](06_llm_theory_and_fundamentals/workflow/README.md) - 大模型应用编排平台与自动化工作流实践总览。
- [开源大模型应用编排平台功能与商用许可对比分析](06_llm_theory_and_fundamentals/workflow/open_source_llm_orchestration_platforms_comparison.md) - Dify、AnythingLLM、Ragflow 与 n8n 的深度横评。
- [使用 n8n 构建多智能体系统的实践指南](06_llm_theory_and_fundamentals/workflow/n8n_multi_agent_guide.md) - 基于 n8n 构建 Multi-Agent 系统。
- [Coze 部署和配置手册](06_llm_theory_and_fundamentals/workflow/coze_deployment_and_configuration_guide.md) - Coze 平台的私有化部署与配置指南。

### 7.6 参考书籍

精选《大模型技术 30 讲》《Hands-On Large Language Models》《百面大模型》等著作，涵盖从 Transformer 理论解构、模型从零预训练到全栈工程落地的系统性阅读指南。

- [从芯片到 Agent：AI 基础设施的阅读地图](99_misc/book-recommendations.md) - 按本仓库章节体系组织的系统书单，覆盖硬件、集群、云原生、GPU 编程、LLM 理论/训练/推理、Agent、RAG 全链路。
- [大模型技术 30 讲](https://mp.weixin.qq.com/s/bNH2HaN1GJPyHTftg62Erg) - 大模型时代，智能体崛起：从技术解构到工程落地的全栈指南。
  - 第三方：[大模型技术 30 讲（英文 & 中文批注）](https://ningg.top/Machine-Learning-Q-and-AI) - 带有中英文对照及批注的版本。
- [大模型基础](https://github.com/ZJU-LLMs/Foundations-of-LLMs)

  <img src="https://raw.githubusercontent.com/ZJU-LLMs/Foundations-of-LLMs/main/figure/cover.png" height="300"/>

- [Hands-On Large Language Models](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models)

  <img src="https://raw.githubusercontent.com/HandsOnLLM/Hands-On-Large-Language-Models/main/images/book_cover.png" height="300"/>

- [从零构建大模型](https://mp.weixin.qq.com/s/FkBjsQmeXEPlsdFXETYSng) - 从理论到实践，手把手教你打造自己的大语言模型。
- [百面大模型](https://mp.weixin.qq.com/s/rBJ5an0pr3TgjFbyJXa0WA) - 打通大模型求职与实战的关键一书。
- [图解大模型：生成式 AI 原理与实践](https://mp.weixin.qq.com/s/tYrHrpMrZySgWKE1ECqTWg) - 超过 300 幅全彩图示 × 实战级项目代码 × 中文独家 DeepSeek-R1 彩蛋内容。

---

## 8. 大模型训练

涵盖从 SFT 监督微调、RL 后训练到大规模预训练的完整工程路径，结合 70B 模型从零训练实战，剖析数据清洗、硬件集群配置、超参数优化 (CARBS)，以及面向 AIOps 场景的 Kubernetes 模型后训练 (Post-Training) 与评估框架设计。详细指南可参考：[模型训练与微调总览](05_model_training_and_fine_tuning/README.md)。

### 8.1 指令微调与监督学习

基于高质量指令-响应数据的模型行为对齐技术，包含 Qwen2 大模型的微调 Notebook 实战，以及垂直领域模型 SFT 的理论指南与最佳实践。

- [SFT 微调实战与指南](05_model_training_and_fine_tuning/sft_example/README.md) - 包含基于 Qwen2 的微调代码实战及垂域模型微调理论指南。
- [Qwen2 大模型指令微调实战](05_model_training_and_fine_tuning/sft_example/train_qwen2.ipynb) - 基于 Qwen2 的指令微调 Notebook 实践。
- [Qwen2 指令微调教程](https://mp.weixin.qq.com/s/Atf61jocM3FBoGjZ_DZ1UA) - 详细的图文教程。
- [一文入门垂域模型 SFT 微调](05_model_training_and_fine_tuning/sft_example/一文入门垂域模型SFT微调.md) - 垂直领域模型的监督微调技术与应用实践。

### 8.2 大规模模型训练实践

复盘 70B 参数模型从零训练全生命周期，深度解析开源数据集清洗与评估策略、裸金属基础设施配置与自动化脚本，以及扩展至超大规模参数的优化器选型策略。

- [Training a 70B model from scratch: open-source tools, evaluation datasets, and learnings](https://imbue.com/research/70b-intro/) - 70B 参数模型从零训练的完整技术路径与经验总结。
- [Sanitized open-source datasets for natural language and code understanding: how we evaluated our 70B model](https://imbue.com/research/70b-evals/) - 大规模训练数据集的清洗、评估与质量控制方法。
- [From bare metal to a 70B model: infrastructure set-up and scripts](https://imbue.com/research/70b-infrastructure/) - 大模型训练基础设施的搭建、配置与自动化脚本。
- [Open-sourcing CARBS: how we used our hyperparameter optimizer to scale up to a 70B-parameter language model](https://imbue.com/research/70b-carbs/) - 超参数优化器在大规模模型训练中的应用与调优策略。

### 8.3 模型后训练与评估

保障模型生产环境表现的评估体系，解析 AIOps 后训练策略、基于 Kubernetes 的自动化模型评估框架构建，以及基准测试数据集的生成方法。

- [AIOps 后训练技术](05_model_training_and_fine_tuning/ai_ops_design/aiops_post_training.md) - 面向智能运维场景的模型后训练技术与实践。
- [Kubernetes 模型评估框架](05_model_training_and_fine_tuning/ai_ops_design/kubernetes_model_evaluation_framework.md) - 基于 K8s 的大模型评估框架设计与实现。
- [Kubernetes AIOps 基准测试生成框架](05_model_training_and_fine_tuning/ai_ops_design/kubernetes_aiops_benchmark_generation_framework.md) - 自动化生成 AIOps 基准测试数据集的框架设计。

### 8.4 RL 后训练的系统约束

SFT 之后把推理能力推上去要靠 RL，而 RL 的 rollout 由推理引擎产生、梯度由训练框架计算——两个系统对同一份权重算出的 log-probability 并不相同，这个差异会直接把策略梯度带偏。

- [训练不稳，可能是推理引擎的锅：Miles 的三条对齐路线](05_model_training_and_fine_tuning/rl_training/miles-train-rollout-alignment.md) - 逐位对齐、量化路径统一、路由重放与重要性采样修正三条路线的源码级拆解，含各自的适用边界与实测数字。

---

## 9. 大模型推理

企业级大模型推理系统落地指南，解构 Mooncake 以 KV Cache 为中心的调度架构、vLLM/llm-d 核心推理框架底层机制，深度剖析 LMCache 多层存储体系与 Tair 跨实例缓存共享，并提供 DeepSeek 等前沿模型在多硬件平台的部署调优实践。

### 9.1 推理系统架构设计

剖析现代推理系统的底层架构创新，重点解构 Mooncake 等以 KV Cache 为中心的高效 LLM 调度系统设计模式与性能调优策略。

- [手搓 KV Cache：从静态预留到 PagedAttention 的页表](09_inference_system/kv_cache/01_concepts/01_basic/03_hand_roll_kv_cache.md) - 可运行模拟器实测三种显存管理策略：碎片入住失败与 5 倍容量的数字来源。
- [手搓 MLA：从 MHA 到 weight absorption](09_inference_system/kv_cache/01_concepts/01_basic/07_hand_roll_mla.md) - 四种注意力变体递进 + 真实权重验证吸收等价（fp32 逐位一致），KV 压缩三口径辨析。
- [手搓系列导航](hand_roll_series.md) - 手搓系列 5 篇的阅读顺序与实测产出汇总。
- [Mooncake 架构概览：以 KV Cache 为中心的高效 LLM 推理系统设计](09_inference_system/kv_cache/02_systems/04_mooncake/01_mooncake_architecture.md) - 新一代推理系统的架构创新与性能优化策略
- [当 KV Cache 装不进内存：FAST'26 五篇论文给出的五个不同答案](09_inference_system/kv_cache/03_fast26/01_fast26-kv-storage-five-scenarios.md) - FAST'26「AI and LLMs」九篇论文中五篇精读的五象限汇总：端侧/智能体/对话/数据中心/冷启动各自的核心矛盾、招式与数字，共同支点是可复现的 I/O 特征；附 4 篇单篇论文精读报告
- [GPU 访问 SSD 研究地图：BaM 之后的机制线与应用线](09_inference_system/gpu_ssd_io/02_gpu-ssd-research-map.md) - 机制线（AGILE/CAM/CoPilotIO/GORIO/uGDS）与应用线（Janus/Tutti/MFlashKV）两条谱系、对照总表与研究空白
- [BaM 深拆：GPU 主动发起 NVMe 访问的完整链路](09_inference_system/gpu_ssd_io/01_bam-deep-dive.md) - GPUDirect Async KI Storage 源码级拆解：队列对驻留显存、st.mmio 门铃、ticket 轮换缓存、二次读一致性屏障，与 MFlashKV 引擎同族对照
- [BaM 的算力账，CoPilotIO 来还：GPU 主动 I/O 的下一步](09_inference_system/gpu_ssd_io/03_copilotio-deep-dive.md) - OSDI '26 深拆：三类轮询停顿量化、SQ/CQ 分离与 barrier 挂起、自适应切绑不迁移，附公开仓库 5ac629b 的五点一手复验
- [没有进程、没有文件系统：把推理系统写成一个操作系统](09_inference_system/modelos-bare-metal-os.md) - ModelOS 裸机推理 OS 调研：九组抽象替换逐组对到源码，语义+控制权的 policy 论证与 Exokernel→MPK→ModelOS 谱系定位；亮点数字逐条对账 receipts，「以 GPU 为中心」两条路线判断
- [当 KV 装不进显存：五篇论文的五种内存账，与一个「统一命名空间 + 成本旋钮」的设想](09_inference_system/kv_cache/04_memory_tiering/01_memory-tiering-overview.md) - DirectKV / NEO / eLLM / Strata / FlatCake 五篇论文内存层级路线的横切总纲：去搬运 / 挪计算 / 并账本 / 重排调度 / 写时定位不迁移，附按条件选路的对号表与「数字怎么读」口径清单
- [当 KV Cache 跨过信任边界：三篇论文给出的三种泄露面，与一个「共享层级 + 默认加密」的设想](09_inference_system/kv_cache/05_kv_security/01_kv-security-overview.md) - 读行为 / 读数据 / 读时延三种取证位置：PromptPeek / Shadow in the Cache / Auditing Prompt Caching，附按角色选路的对号表，以及取证距离与防御动作同轴的成本账
- [当复用跨出同前缀与同模型：四条路线与四种对齐开销](09_inference_system/kv_cache/06_kv_reuse/01_kv-reuse-overview.md) - KVLink（文档级预计算 + link token）、DroidSpeak（跨微调变体共享 + 关键层重算）与 CacheBlend（免训练非前缀复用）四条路线与「数字怎么读」口径清单
- [四条路线，一条落地：vLLM 与 SGLang 的 KV 复用支持现状](09_inference_system/kv_cache/06_kv_reuse/04_framework-kv-reuse-support.md) - 三仓 HEAD 源码核对：路线 1 原生默认开且跨实例纵深（vLLM 18 connector / SGLang HiCache L3），路线 2 仅 LMCache 接线且与前缀缓存互斥（TODO 未解），路线 3/4 零实现，LoRA 被两家同构隔离
- [当压缩表示被继续使用：三篇论文给出的三种二次决策](09_inference_system/kv_cache/07_kv_compression/01_kv-compression-overview.md) - Self-Indexing KVCache / SALS / EchoKV 把压缩产物继续用作检索索引、token 选择场与重建素材
- [TTFT 多了 15 毫秒之后：一套实证过的 KV Cache 性能分析方法论](09_inference_system/kv_cache/08_methodology/01_kv-cache-perf-methodology.md) - 真机排查总结的六件工具与六类问题：时钟链闭合、排除链判死、仪器纪律、native 对齐，配操作清单与脱敏后的实测数字
- [从 TTFT 到 goodput：官方基准工具的口径与六个陷阱](09_inference_system/kv_cache/08_methodology/02_inference-benchmark-methodology.md) - vLLM serve.py 与 SGLang benchmark/serving.py 的指标口径对照、agentic-rollout 会话仿真器与 turn 级指标，六个源码级测错点：非流式 TTFT、百分位缺列、ignore_eos 默认相反、缓存污染、token 双轨、排队混入 TTFT
- [当 Agent 流量成为推理系统的主要负载](09_inference_system/agent_serving/01_agent-workload-serving.md) - KV 生命周期错配、调度语义失真、会话粘性与容量公式失效：Agent 负载下的四连锁问题与两引擎源码级现状
- [Phase 切换从 681 秒到 6.2 秒：Evolving Infra 论文精读](09_inference_system/agent_serving/02_evolving-infra.md) - 第一个 agent-adaptive serving 框架：对称引擎原地换相、共享 L2 池 RDMA 直读、KV 目录按活跃分支计数驱逐，对 Dynamo 吞吐 1.10–2.73×、E2E 延迟降最高 4.12×，附七条口径声明
- [基础设施的回应：当 serving 开始读懂 harness](09_inference_system/agent_serving/03_infra-response.md) - 四连锁与三件套逐项映射、SGLang role-switch 源码核对（opt-in/须排空/翻转清缓存）、九种 PD 适配方案的对照地图
- [约束解码的性能账单：vLLM 与 SGLang 的结构化输出实现拆解](09_inference_system/agent_serving/04_constrained-decoding-engines.md) - 结构化输出的编译账/每步账/交互账：双引擎实现逐项对照与 jump-forward 差异
- [线性注意力与推理系统](09_inference_system/linear_attention/README.md) - delta-rule 一脉（KDA/Gated DeltaNet）落地后的系统挑战：prefill 串行化、状态检查点缓存、状态语义深水区——总览 + 机制/调度/状态语义四篇
- [HBF 是 HBM 的替代吗？单位存储便宜了，Token 成本却可能更高](09_inference_system/kv_cache/04_memory_tiering/hbf-vs-hbm.md) - Hot Chips 2026 的 (β, α) 坐标系与 $/token 公式：单位容量便宜 8–16 倍、单位容量带宽只有 HBM 的 1/25，折算成带宽单价反而贵 1.7 倍，HBF 只在一个很窄的低带宽区间里划算
- [Engram：条件记忆与主机内存参数](09_inference_system/engram/README.md) - DeepSeek 条件记忆（N-gram Embedding）首篇源码深读：官方 422 行 demo + SGLang 巨页手术，LPDDR 换 HBM 的优势与代价逐项算账
- [DeepSeek 把家底搬上了昇腾：六个组件、三种双端模式与一份 950 微架构报告](09_inference_system/deepseek_ascend/deepseek-ascend-open-source.md) - 逐仓拆解 TileLang/DeepGEMM/DeepEP/TileKernels/FlashMLA/DeepSelect 的昇腾版：三种双端模式、950 微架构要点与诚实缺口清单
- [一座 384 卡的 TokenFactory：CloudMatrix384 论文精读](09_inference_system/cloudmatrix_infer/cloudmatrix384-tokenfactory.md) - 华为超节点 + SiliconFlow 推理栈：384 张 910 连成一台机器（UB 跨节点带宽损失 <3%）、PDC 三池分离、EP320 每 die 一个专家、EMS 内存池，prefill 6,688 / decode 1,943 tokens/s/NPU 附五条口径声明
- [KV 压缩推到极限：从架构改造到分层缓存](09_inference_system/kv_cache/07_kv_compression/README.md) - V4 与 K3 架构重写后的 KV 体积账（1M 上下文 250GB 量级 → 个位数 GB）、V4.1-Flash 技术报告精读（CED / CSA2 / FP4 KV）、HiCache 七池八池的系统后果，以及 LastKV「只留最后一层」的递归共享（36→3.75 GiB 口径拆解），四篇互为时间线
- [Prefill 与 Decode：两阶段的推理机制](09_inference_system/prefill_decode/README.md)（[交互可视化](09_inference_system/prefill_decode/prefill_decode_visual.html) · [校验脚本](09_inference_system/prefill_decode/prefill_decode_validate.py)） - 逐步标注每步矩阵形状与计算量，从 compute-bound vs memory-bound 推导 GQA、量化、PagedAttention、Offloading、PD 分离的必然性
  - [Continuous Batching 深度解析](09_inference_system/prefill_decode/continuous_batching.md) - 静态批处理的三重浪费、vLLM V1 的 token-level 统一调度与 SGLang prefill-first 主动驱逐
- [大模型推理并行策略](09_inference_system/parallelism/parallelism_strategies.md)（[交互可视化](10_ai_related_course/vllm_course/06-parallelism-ep/assets/parallelism-explorer.html)） - DP、TP、PP、EP、SP 五种策略的统一拆解与混合部署案例
  - [专家并行（EP）深度解析](09_inference_system/parallelism/expert_parallelism_deep_dive.md) - EP 独立深度文章：DP/TP/PP 为什么解决不了 MoE、All-to-All 通信模式、EP+DP 耦合、DeepEP 低延迟后端、EPLB 负载均衡、选型决策
- [从推理调度到 CXL 一致性：SOSP 2026 十三篇系统论文精读](09_inference_system/sosp2026/sosp2026-systems-review.md) - OS 顶会 13 篇综述（AI 相关 9 篇 + CXL 介质层 4 篇）：Janus 多 LLM 调度、Bedrock 全球多区域服务、LLM-42 确定性推理、ACDC 离线推理刻画、StreamEP 无屏障 MoE 解码、CrystalLLM 训练仿真、Ave agentic 内核优化、YoloFS Agent 原生文件系统、Skill VM、Borges CXL 共享日志、Disk-Based LSMs 索引、StarfishOS 单系统映像、XTRA 分布式事务，四条主线 + 适用边界，分篇笔记与 PDF 同目录归档
- [从 KV 分层到 GPU 副驾驶：OSDI 2026 推理侧 AI Infra 论文精读](09_inference_system/osdi2026/osdi2026-systems-review.md) - 推理侧 12 篇全部精读：Strata 分层缓存、ECHO 无损预取、DirectKV 零拷贝卸载、LMetric 乘法调度、Prism 显存气球、CoPilotIO GPU 副驾驶 I/O、MPK mega-kernel 编译、Twill 可证明最优调度、Local MoE 消费级混合、BatchGen 序列协程批量、Helmsman 全闪 ANNS、FlowANN GPU 向量检索，负载假设 → 四条线 → 跨线观察复核

### 9.2 核心框架与平台

云原生推理基础设施全景，涵盖基于 LWS 的 Kubernetes 多机多卡分布式推理调度，以及高性能 llm-d 框架在不同集群规模下的技术选型与最佳实践。

- [推理优化技术方案](09_inference_system/README.md) - 企业级推理优化全景指南，涵盖集群规模分析、核心优化技术及实施路径
- [vLLM + LWS：Kubernetes 上的多机多卡推理方案](04_cloud_native_ai_platform/k8s/04_lws_intro.md) - 大模型推理在 Kubernetes 上的最佳实践
- [云原生高性能分布式 LLM 推理框架 llm-d 介绍](04_cloud_native_ai_platform/k8s/05_llm_d_intro.md) - 云原生架构下的高性能推理服务栈
- **[nano-vllm](https://github.com/ForceInjection/nano-vllm) ★** — 从零构建的轻量级 vLLM 实现（~1400 行 Python），在极简代码中保留 PagedAttention、连续批处理、张量并行与 CUDA Graph 等核心机制，推理速度与 vLLM 相当。配套 8 课 **[在线 PPT 实战课程](https://forceinjection.github.io/nano-vllm/)**，逐步拆解 Sequence 生命周期、调度器队列、KV Cache 管理与注意力算子分支

### 9.3 KV Cache 核心技术

长文本与高并发推理的核心瓶颈突破，解析自回归生成机制、Prefix Caching 前缀缓存与 RadixTree 自动复用原理，并深度对比 LMCache 分层架构与阿里云 Tair KVCache 的企业级分布式部署方案。

- [KV Cache 技术体系](09_inference_system/kv_cache/README.md) - KV Cache 技术体系全景指南
- [KV Cache 原理简介](09_inference_system/kv_cache/01_concepts/01_basic/01_kv_cache_basics.md) - 自回归生成的挑战与 KV Cache 的工作机制
- [Prefix Caching 技术详解](09_inference_system/kv_cache/01_concepts/02_prefix_caching/02_prefix_caching.md) ([配套 PPT](09_inference_system/kv_cache/01_concepts/02_prefix_caching/02_prefix_caching.pptx)) - 从原理到 vLLM/LMCache 实践的前缀缓存技术
- [RadixAttention 技术详解](09_inference_system/kv_cache/01_concepts/02_prefix_caching/01_radix_attention.md) ([配套 PPT](09_inference_system/kv_cache/01_concepts/02_prefix_caching/01_radix_attention.pptx)) - 基于 Radix Tree 自动复用 KV Cache 的核心原理与 SGLang 实践

#### 9.3.1 LMCache 核心架构与后端实现

本小节详细解析 LMCache 的存储架构演进（v0.5.1 四层 in-process 架构与 v0.5.8 起的 MultiProcess 现行架构）及其在跨实例缓存复用中的技术细节。

**基础与架构概览**：

- [LMCache 源码分析指南](09_inference_system/kv_cache/02_systems/01_lmcache/README.md) - 完整学习路径与文档索引
- [LMCache 架构概览](09_inference_system/kv_cache/02_systems/01_lmcache/01_lmcache_overview.md) - 四层存储架构 (L1-L4)、核心组件交互与典型工作流（v0.5.1 in-process 架构，已于 v0.5.7–v0.5.8 移除）
- [LMCache v0.5.8 MultiProcess 现行架构](09_inference_system/kv_cache/02_systems/02_lmcache_v058/README.md) - MPCacheServer / Connector / Coordinator 四角色、数据面与控制面分离及两级存储的现行架构综述
- [vLLM KV Offloading 与 LMCache 深度对比](09_inference_system/kv_cache/01_concepts/07_offloading/01_kv_offloading.md) - 架构设计、存储层级及跨实例共享能力上的核心差异与性能权衡

**核心运行时组件**：

- [LMCacheEngine 源码分析](09_inference_system/kv_cache/02_systems/01_lmcache/03_lmcache_engine.md) - 核心调度中枢、异步事件管理与层级流水线
- [LMCacheConnector 源码分析](09_inference_system/kv_cache/02_systems/01_lmcache/02_lmcache_connector.md) - vLLM 集成适配器、视图转换与流水线加载
- [分层存储架构与调度机制](09_inference_system/kv_cache/02_systems/01_lmcache/05_lmcache_storage_overview.md) - StorageManager 调度器、Write-All 策略与 Waterfall 检索

**存储后端实现**：

- [LocalCPUBackend 源码分析](09_inference_system/kv_cache/02_systems/01_lmcache/06_local_cpu_backend.md) - 本地 CPU 内存后端与并发控制
- [LocalDiskBackend 源码分析](09_inference_system/kv_cache/02_systems/01_lmcache/09_local_disk_backend.md) - O_DIRECT 直通 I/O 与异步优化
- [P2PBackend 源码分析](09_inference_system/kv_cache/02_systems/01_lmcache/07_p2p_backend.md) - RDMA 零拷贝与去中心化传输
- [GdsBackend 源码分析](09_inference_system/kv_cache/02_systems/01_lmcache/10_gds_backend.md) - GPUDirect Storage 零拷贝
- [NixlStorageBackend 源码分析](09_inference_system/kv_cache/02_systems/01_lmcache/11_nixl_backend.md) - 高性能网络存储、S3 对象存储对接
- [Remote Connector 源码分析](09_inference_system/kv_cache/02_systems/01_lmcache/12_remote_connector.md) - Redis/S3/Mooncake 多后端适配
- [PDBackend 源码分析](09_inference_system/kv_cache/02_systems/01_lmcache/08_pd_backend.md) - 预填充-解码分离、Push-based 主动推送机制

**控制面**：

- [LMCache Controller (控制平面)](09_inference_system/kv_cache/02_systems/01_lmcache/04_lmcache_controller.md) - 集群元数据管理、ZMQ 三通道通信与节点协调
- [LMCache Server 源码分析](09_inference_system/kv_cache/02_systems/01_lmcache/13_lmcache_server.md) - 轻量级中心化存储服务、自定义 TCP 协议

**高级特性**：

- [CacheBlend 技术详解](09_inference_system/kv_cache/02_systems/01_lmcache/14_cache_blend.md) - RAG 场景下的动态融合机制、选择性重算与精度保持
- [CacheGen 技术详解](09_inference_system/kv_cache/02_systems/01_lmcache/15_cachegen.md) - KV Cache 压缩与流式传输、自适应量化与算术编码

#### 9.3.2 阿里云 Tair KVCache

本小节介绍阿里云企业级的 KVCache 管理系统架构及大规模部署实践。

- [Tair KVCache 架构与设计深度分析](09_inference_system/kv_cache/02_systems/02_tair_kvcache/01_tair-kvcache-architecture-design.md) - 阿里云企业级 KVCache 管理系统架构详解，包含与 LMCache 的全面对比分析、中心化管理模式及大规模部署最佳实践

#### 9.3.3 SGLang 推理引擎

SGLang 以 RadixAttention 前缀缓存和高效调度器著称，涵盖 KV Cache 管理源码系列（UnifiedRadixTree、KV Pool、HiCache、HiSparse）、调度器源码（Chunked Prefill、Overlap Scheduling）、版本解读、超大规模推理调优实践与交互式可视化演示。

- [SGLang 内容索引](09_inference_system/sglang/README.md) - 源码分析、案例研究与可视化演示导航
- [SGLang UnifiedRadixTree：一棵树，四种注意力](09_inference_system/sglang/sglang-unified-radix-tree.md) - 0.5.16 默认化的统一 Radix Tree：FULL/MAMBA/SWA 统一索引与可插拔缓存语义
- [SGLang 0.5.16 解读：一棵 Radix Tree 统一四种 Attention，DSpark 让投机解码不再一刀切](09_inference_system/sglang/sglang-0.5.16-release.md) - 574 个 PR 的重大版本：DSpark 置信度驱动投机解码与 Inkling 975B Day-0 支持，含破坏性变更清单
- [HiCache 深入详解](09_inference_system/sglang/hicache_deep_dive.md) - SGLang 分层 KV Cache 架构（L1/L2/L3）与 HiRadixTree 源码分析
- [SGLang KV Pool 管理：物理存储、Radix Tree 索引与请求视图](09_inference_system/sglang/sglang-kv-pool-management.md) - KV Pool/Radix Tree/ReqToTokenPool 三层结构与 L1→L2→L3 多级逐出
  - [KV Cache L1↔L2 数据流深度分析](09_inference_system/sglang/sglang-kv-cache-dataflow-analysis.md) - write_backup/eviction/load_back 逐操作代码路径与 CXL 场景适配
- [三本账：图解 GLM-5.3-Flash 的 KV Cache 布局](09_inference_system/sglang/glm53-flash-kv-layout.md) - 按一个 token、一个 request、HBM KV Pool + RadixTree、DRAM 四个问题拆 45 层里的三本账：11 层 MLA latent KV、11 层 DSA indexer、34 层 KDA state；含 7.26 KB/token 边界（KDA 默认 fp32、按 5 个 state slot/request 另算）、indexer page 布局、`value` / `host_value` 与 HiCache 覆盖范围（只换出 KV + KDA，indexer 和 compress tail 没有 HiCache 副本），配五张手绘图
- [SGLang 调度器](09_inference_system/sglang/sglang-scheduler.md) - Prefill > Decode 优先级决策、PrefillAdder 五种准入预算与 retract_decode 内存压力保护
- [SGLang Overlap Scheduling 深度解析](09_inference_system/sglang/sglang-overlap-scheduling.md) - CPU-GPU 双流水线：result_queue 打破串行依赖与 FutureMap relay 输入
- [SGLang HiSparse 深度解析](09_inference_system/sglang/hisparse_deep_dive.md) - 将 DSA 稀疏选择提升到系统 coordinator 层：page 级选择性加载与双模式索引转换
- [SGLang Scaling Pain 超大规模推理调优案例](09_inference_system/sglang/sglang-scaling-case-study.md) - 利用投机采样定位 PD 分离架构下的 KV Cache 竞态与时序缺陷
- [Chunked Prefill 原理与代码实现](09_inference_system/sglang/chunked_prefill.md) - 长 prompt 切分、PrefillAdder 截断决策、调度循环与 HiCache 协同的完整源码级分析
- [SGLang 推理流水线可视化](09_inference_system/sglang/assets/inference-pipeline.html) - 交互式 Prefill & Decode 流水线演示，追踪 HiCache 三级缓存全流程
- [SGLang 调度器可视化](09_inference_system/sglang/assets/scheduler-visual.html)（[GIF 预览](09_inference_system/sglang/assets/scheduler-visual.gif)） - 模拟多请求到达与 Chunked Prefill 的调度过程

### 9.4 推理优化技术体系

多维度提升推理吞吐的系统级技术，包含 vLLM 注意力机制演进 (MLA/NSA)、CUDA Graphs 与 Hybrid KV Cache 管理，结合参数显存占用估算、KV Block Manager 内存机制与 Layer-wise 流水线进行深度调优。

**vLLM 核心机制分析**：

- [vLLM 推理系统优化与分析](09_inference_system/vllm/README.md) - vLLM 底层机制和系统架构的深度解构
- [vLLM 注意力机制演进与支持全景](09_inference_system/vllm/module_analysis/06_attention_mha_mla_nsa.md) ([配套 PPT](09_inference_system/vllm/module_analysis/06_attention_mha_mla_nsa.pptx)) - 从 MHA 到 MLA 与 NSA 的架构解析及 vLLM 支持现状
- [vLLM 内置 KV Cache Offloading 模块解析](09_inference_system/vllm/module_analysis/01_native_kv_offloading.md) - 原生 KV Cache CPU Offloading 功能原理与实现
- [vLLM KVConnector 生态源码深拆：PD 传输、存储池与分层卸载](09_inference_system/vllm/module_analysis/02_kv_connector_ecosystem.md) - 树内 18 个连接器按 KV 去向三分（PD 传输/存储池/组合）：Nixl 双向传输 480s TTL、mooncake 两种形态之辨、HF3FS 连接器、OffloadingConnector 分层引擎与无 TTL 淘汰，附 FSOffloadingSpec 文档与源码版本差声明
- [vLLM Hybrid KV Cache Manager](09_inference_system/vllm/module_analysis/03_hybrid_kv_cache_manager_deep_dive.md) - vLLM 针对混合注意力架构的显存优化机制
- [权重加载慢在哪：vLLM 加载路径全链拆解](09_inference_system/vllm/module_analysis/05_weight_loading_deep_dive.md) - 默认路径逐帧慢放（mmap 流式 + 裸拷贝 + TP 读放大）、load_format 备选出口、两条 GDS 插件线与零拷贝重启
- [vLLM CUDA Graphs 深度解析](09_inference_system/vllm/module_analysis/04_cuda_graph_deep_dive.md) - 深入探讨 vLLM 解码阶段 CUDA Graphs 的核心机制与实践
- [vLLM Router 架构解析](09_inference_system/vllm/routing/router.md) - 高性能、轻量级请求转发系统
- [vLLM Semantic Router](09_inference_system/vllm/routing/semantic_router_deep_dive.md) - 基于语义的智能路由策略
- [vLLM 中的 DeepSeek V4：高效长上下文注意力](09_inference_system/vllm/module_analysis/07_deepseek_v4_attention_support.md) - 深入探讨 vLLM 对 DeepSeek V4 模型高效注意力机制的底层实现与算子优化
- [PagedAttention 退役的技术原因](09_inference_system/vllm/module_analysis/12_pagedattention_retirement.md) - 从 MLA 不兼容、两遍遍历浪费带宽、无原生 FP8 计算、模板爆炸等角度分析 PagedAttention 被取代的技术必然性
- [gpu-memory-utilization 的谢幕：vLLM 如何用「实测」替代「估算」](09_inference_system/vllm/module_analysis/13_gpu-memory-utilization-retirement.md) - VMM 机制、四步显存核算流程与可增长 KV Cache 的前瞻分析
- [MLA 的 TP 切分：为什么 8 张 GPU 存了同一份 KV cache](09_inference_system/vllm/module_analysis/14_mla_tp_kv_redundancy.md) - MLA 将 KV cache 压缩到标准 MHA 的 ~1.4%（FP8 口径），但 TP 对其显存节省为 0%，冗余率达 87.5%

**显存与缓存优化**：

- [LLM 显存占用分析与计算](09_inference_system/memory_calc/memory_analysis.md) - 模型参数、KV Cache 与中间激活值的显存估算方法
- [KV Block Manager 分析](09_inference_system/kv_cache/02_systems/03_kvbm/01_KVBM_Analysis.md) - KV Cache 内存管理机制深度解析
- [分层流水线技术](09_inference_system/kv_cache/01_concepts/07_offloading/02_layerwise_pipeline.md) - Layer-wise Pipeline 技术原理与性能优化

**网络与模型工具**：

- [模型优化导航](09_inference_system/model_optimization/README.md) - 模型优化技术概览与导读
- [NIXL 网络存储介绍](09_inference_system/kv_cache/02_systems/05_nixl/01_nixl_introduction.md) - 高性能网络存储架构与应用
- [NVIDIA 模型优化器](09_inference_system/model_optimization/06_nvidia_model_optimizer.md) - NVIDIA 模型优化工具链详解
- [图解投机解码](09_inference_system/model_optimization/01_illustrated-speculative-decoding.md) - Speculative Decoding 的核心思想、系统实现与工程调优要点
- [一次验证平均接受 4.8–5.7 个 token：DFlash 2 块扩散投机解码技术详解](09_inference_system/model_optimization/03_dflash-block-diffusion-speculative-decoding.md) - 块扩散式的投机解码架构与实现深度解析
- [draft 不再重建历史：DLite 的 history-free 投机解码](09_inference_system/model_optimization/04_dlite-history-free-speculative-decoding.md) - Agent 负载下把历史建模留给 target 的投机解码：2.07–2.74× 加速、两阶段训练与工程边界
- [vLLM GB200 优化](09_inference_system/vllm/hardware_optimization/gb200_optimization.pptx) - vLLM 在 GB200 硬件上的性能优化策略

### 9.5 推理优化参考设计

企业级 LLM 推理服务全流程实施指南，从集群规模特征评估、异构执行图调度架构设计，到边缘设备/多模态模型专项优化，并提供安全合规、指标体系与上线检查清单。

- [推理优化参考设计导航](09_inference_system/reference_design/README.md) - 企业级 LLM 推理服务架构设计全景导读

**基础理论与技术选型**：

- [背景与目标](09_inference_system/reference_design/01-背景与目标.md) - 推理优化的背景分析与核心目标
- [集群规模分类与特征分析](09_inference_system/reference_design/02-集群规模分类与特征分析.md) - 不同规模集群的特点与需求
- [核心推理优化技术深度解析](09_inference_system/reference_design/03-核心推理优化技术深度解析.md) - KV Cache、批处理、量化等核心技术
- [不同集群规模的技术选型策略](09_inference_system/reference_design/04-不同集群规模的技术选型策略.md) - 针对性的技术方案选择

**架构设计与评估体系**：

- [推理服务架构设计](09_inference_system/reference_design/06-推理服务架构设计.md) - 企业级推理服务架构设计方案
- [面向推理执行图的异构调度系统架构设计](09_inference_system/reference_design/15-异构调度系统架构设计.md) - 跨设备、跨阶段、跨模型的精细化调度方案
- [性能评估指标体系](09_inference_system/reference_design/05-性能评估指标体系.md) - 推理性能评估指标与方法

**专业领域优化**：

- [多模态推理优化](09_inference_system/reference_design/10-多模态推理优化.md) - 多模态模型推理优化策略
- [边缘推理优化](09_inference_system/reference_design/11-边缘推理优化.md) - 边缘设备上的推理优化方案
- [安全性与合规性](09_inference_system/reference_design/09-安全性与合规性.md) - 推理服务的安全与合规要求

**实施落地与运维**：

- [实施建议与最佳实践](09_inference_system/reference_design/07-实施建议与最佳实践.md) - 落地实施的指导建议
- [实施检查清单](09_inference_system/reference_design/13-实施检查清单.md) - 推理系统上线检查清单
- [常见问题解答（FAQ）](09_inference_system/reference_design/12-常见问题解答.md) - 常见问题与解决方案
- [参考资料与延伸阅读](09_inference_system/reference_design/08-参考资料与延伸阅读.md) - 推荐阅读与延伸资料
- [总结与展望](09_inference_system/reference_design/14-总结与展望.md) - 推理优化技术发展趋势

### 9.6 推理成本与容量规划

大模型推理成本的定量分析与容量规划决策，涵盖 API 按量计费、Coding Plan 包月订阅的定价数据建模、DeepSeek 推理集群的单卡生产经济学，以及基于业务前缀复用率的 KV Cache 各级存储（HBM/DRAM/NVMe）容量推演。

- [推理成本分析](09_inference_system/cost_analysis/llm_api_pricing_analysis.md) - 基于 OpenRouter 的多模型成本测算与动态抓取脚本
- [Coding Plan 订阅对比](09_inference_system/cost_analysis/coding_plan/coding_plan_report.md) - 11 款 AI 编程工具订阅成本与隐藏条款解析
- [DeepSeek 推理集群单卡经济学](09_inference_system/cost_analysis/deepseek_inference_cluster_unit_economics.md) - 155 万亿 tokens/天、96% 缓存命中、38 美元/卡时：单卡年收入 33 万美元、93–96% 运营利润率，附价格/成本假设与敏感性
- **[Token Factory：AI 推理的成本革命（图文讲解）](99_misc/token_factory_talk/talk-illustrated-1.0.md)** — 对外演讲的 PPT 24 页逐页配图讲解：AI 白菜化与 Token 单位化 → 从「算力房东」到「产品制造商」→ 提升产能的成本革命 → 让 token 更值钱，附国产算力差距的现场互动。配套素材库（可排练提纲 + 产能度量文档 + 12 份参考资料 + GPU/CPU 对比演示视频）见 [项目 README](99_misc/token_factory_talk/README.md)

  <img src="./99_misc/token_factory_talk/img/cover.jpg" width="600" alt="Token Factory：AI 推理的成本革命 — 演讲封面"/>

- **[6819 条 JD 里的 AI Infra 技能版图](99_misc/ai_infra_jd_survey/01-岗位技能版图.md)** — 抓取国内 12 家 AI 公司官方渠道的 6819 条在招岗位说明（逐条留出处）：算法/研发/测试/SRE/运维/产品与运营六类分布、公司画像、16 个方向（行业通用岗位名）、技能三视角谱系（主题覆盖率 / 技术栈 / 工作内容）、社招与校招双版图、六条分岗位学习路线。校招专册[02-校招岗位与技能](99_misc/ai_infra_jd_survey/02-校招岗位与技能.md)拆方向可及性与实习入口，技能分类体系设计见[设计文档](99_misc/ai_infra_jd_survey/docs/技能分类体系设计.md)。交互版[技能地图](99_misc/ai_infra_jd_survey/skill-map-society.html)、[岗位版图](99_misc/ai_infra_jd_survey/jobs-society.html)与[项目说明](99_misc/ai_infra_jd_survey/README.md)同目录，校招版[技能地图](99_misc/ai_infra_jd_survey/skill-map-campus.html)与[岗位版图](99_misc/ai_infra_jd_survey/jobs-campus.html)另册。

- [L1 KV Pool 与系统并发上限](09_inference_system/kv_cache/01_concepts/10_capacity_planning/01_hbm_kv_pool_concurrency.md) - 并发上限公式、三态记账与指标观测；为什么 L2 空余救不了 P99 TTFT（SGLang/vLLM 对照）
- [KV Cache 容量规划](09_inference_system/kv_cache/01_concepts/10_capacity_planning/03_glm5_kv_cache_capacity_planning.md) - GLM-5 显存容量推演与 ROI 评估
- [KV Cache 压缩技术](09_inference_system/kv_cache/01_concepts/06_compression/01_kv_cache_compression.md) - INT8/FP8 量化、稀疏化与注意力优化
- [Claude Prompt Caching 机制分析](09_inference_system/kv_cache/01_concepts/02_prefix_caching/03_claude_prompt_caching.md) - 提示词缓存的终端 Agent 源码实现与成本优化

### 9.7 模型部署与运维实践

跨硬件平台的模型服务化落地指南，涵盖 Mac 本地 DeepSeek-R1 运行、Ollama 架构原理，以及 DeepSeek-V3 MoE 在 H20、Qwen2-VL 在华为昇腾、B300 在 Blackwell Ultra 上的专项部署调优。

- [动手跑大模型](99_misc/mac-deepseek-r1.md) - 手把手教你如何跑大模型
- [Ollama 推理框架详解](99_misc/ollama/README.md) - Ollama 的架构原理与进阶配置
- [输出差了一点点？用 logprobs 分清「噪声」还是「bug」](09_inference_system/deployment/logprobs-precision-diagnosis.md) - logprobs 精度判别与推理排错实战
- [DeepSeek-V3 H20 推理优化：基于 vLLM 源码的深度分析](09_inference_system/deployment/deepseek_v3_h20_vllm_deep_dive.md) - PD 分离、EPLB、DP 适配、MTP 加速、FP8 量化的源码级分析
- [Qwen2-VL-7B 华为昇腾部署](09_inference_system/deployment/qwen2_vl_7b_huawei.md) - 国产硬件平台的部署优化
- [B300 上的模型部署与 KV Cache：官方手册最佳实践](09_inference_system/deployment/b300-deployment-and-kv-cache.md) - vLLM/SGLang 官方手册的推荐配置与调优判据：SM103 三道门槛、Kimi-K3/DeepSeek-V4 启动配方、-O0~-O3 与 2+N 物理核公式、KV 量化官方精度表、HiCache 配置选型、NVFP4 KV 禁用理由；含 §三 K3 从 16 卡到 64 卡的权重/KV/通信三笔账
- [大模型启动，七成时间花在加载权重上：FAST'26 论文用可编程页缓存把延迟砍了 79%](09_inference_system/deployment/fast26-programmable-page-cache.md) - FAST'26 华为论文精读：三个测量驱动的观察（SSD 带宽只用 17%、NUMA 亲和够不着、一次性读撞上 LRU），PPC 用 stacking 只读 FS 加用户态策略运行时满足透明/非侵入/无硬件依赖三约束，MAIO 以 I/O 模板驱动三机制拿下模型加载延迟 −79%、弹性吞吐 +36%；含 openEuler ModelFS 落地路径与 3 张手绘图

### 9.8 DeepSeek 专题

DeepSeek 模型极致性能优化实战，深度解析 vLLM 宽端点 (Wide Endpoint) 专有并行架构，以及在 Blackwell 等下一代高性能计算平台上的可扩展性评估与部署策略。

- [vLLM WideEP 架构](09_inference_system/vllm/hardware_optimization/deepseek_blackwell_wide_ep.md) - vLLM 宽端点 (Wide Endpoint) 架构解析
- [Scaling DeepSeek on Blackwell](09_inference_system/vllm/hardware_optimization/scaling_deepseek_blackwell.pptx) - DeepSeek 在 Blackwell 平台上的扩展性优化
- [从 MLA 到 CSA + HCA：DeepSeek 注意力架构的进化之路](09_inference_system/vllm/module_analysis/08_deepseek_attention_evolution_mla_to_csa_hca.md) - 结合 vLLM 推理引擎源码，深度解析 DeepSeek 注意力机制演进
- [155 万亿 tokens/天背后的引擎：DeepInfer 源码拆解](09_inference_system/deepinfer/deepinfer-source-deep-dive.md) - DeepSeek V4.1-Flash 生产推理引擎的源码级拆解：ZOS 异步流水线、DSpark 变长验证、YOCO/SWA 截断与 Wide-EP；引擎核心在仓库里，3FS KV 存储、Entrypoint 前缀匹配、请求级 LB 不在
- [118 元一卡一小时：DeepInfer 昇腾生产代码拆解（二）](09_inference_system/deepinfer/deepinfer-source-deep-dive-v2.md) - 六周演进（社区 SM120 移植、昇腾代码落地）与关键机制重写（含行号对照），分平台账本：950DT $17.6 vs SM100 $47.5

---

## 10. 企业级 AI Agent 开发

构建生产级 AI Agent 的系统化指南，涵盖 BDI 认知理论、ReAct/12-Factor 等架构模式，深度拆解动态上下文工程、MemoryOS 多层记忆架构与 MCP 互操作协议，并提供基于 LangGraph 的企业级多智能体系统与 Kagent 基础设施演进分析。

> 详细内容请访问：[AI Agent 开发与实践](08_agentic_system/README.md) - 核心文档门户，涵盖理论、架构与实战。

### 10.1 核心理论与架构设计

解析多智能体协作机制与企业级落地框架，包含 ReAct 推理机制、复杂写作/指代消解系统设计模式，并深度剖析世界模型认知引擎与 Data Agent 数据智能体的新兴架构范式。

**多智能体系统**：

- [理论基础与框架](08_agentic_system/multi_agent/02_part1_multi_agent_ai_fundamentals.md) - BDI 架构、多 Agent 协作机制与企业级落地
- [企业级构建实战](08_agentic_system/multi_agent/03_part2_enterprise_multi_agent_system_implementation.md) - 基于 LangGraph 的架构设计与企业级代码落地
- [Claude Code 多会话协作实践手册](08_agentic_system/multi_agent/01_claude-code-multi-session-playbook.md) - 从上下文隔离与多视角评审出发，跨窗口消息、Agent Teams 与 Dynamic Workflow 三种协作路线，含评判者设计与排错

**智能体设计模式**：

- [ReAct Agent 模式详解](08_agentic_system/agent_design/deep-dives/01_react-agent.md) - 推理与行动深度协同的经典机制
- [写作 Agent 设计](08_agentic_system/agent_design/deep-dives/03_writing-agentic-agent.md) - 针对复杂长文本内容创作的架构设计
- [指代消解系统设计](08_agentic_system/agent_design/deep-dives/04_coreference-resolution-dialogue-system.md) - 高级对话状态管理与多轮交互技术
- [12-Factor Agents](08_agentic_system/concepts/12-factor-agents-intro.md) - 构建高可靠、可扩展 LLM 应用的 12 要素原则
- [TradingAgents-CN 设计](08_agentic_system/agent_design/deep-dives/05_trading-agents-cn.md) - 交易领域的智能体设计与交互分析
- [AI Agent 设计模式](08_agentic_system/agent_design/deep-dives/ai-agent-design-patterns.pptx) - 企业级智能体架构设计模式
- [All Agentic Architectures 深入详解](08_agentic_system/agent_design/deep-dives/02_all-agentic-architectures-deep-dive.md) - 17 种 Agent 架构深度对比与实现解析

**数据智能体 (Data Agents)**：

- [数据智能体综述](08_agentic_system/data_agent/data-agent-survey.md) - Data Agent 综述深拆（arXiv v3）：L0–L5 分级、系统版图与 L2→L3 缺口
- [Agent 的领域知识工程：美团搜索运营本体实践深拆](08_agentic_system/data_agent/data-agent-knowledge-engineering.md) - 美团搜索运营本体生产案例：语义层知识供给、脚本门禁与独立 Verifier、长程任务分层评测
- [WrenAI 深拆](08_agentic_system/data_agent/wrenai-deep-dive.md) - WrenAI agent-native 换血架构：语义层 CTE 规划链、治理五层与生成外包
- [SQLBot 源码深拆](08_agentic_system/data_agent/sqlbot-deep-dive.md) - 问数系统五次调用管线、RAG 三层漏斗与 SQL 四道安全闸

**认知与基础理论**：

- [世界模型简介](08_agentic_system/concepts/world-model-introduction.md) - 解析智能体理解世界的内部引擎
- [递归自我改进：从 60 年的思想实验到 Gemini 4 的研发战略](08_agentic_system/concepts/recursive-self-improvement.md) - RSI 的三级工程台阶（AlphaEvolve 反哺训练基础设施、DGM 自改、2026 年实验室研发战略）、METR 时间线、三条边界、开源复现 OpenEvolve 与带适用边界的总评，数字经一手来源核对

### 10.2 核心工程组件与基础设施

解构构建高可靠 Agent 的底层支撑体系，涵盖动态上下文组装与压缩工程、Claude/Mem0 记忆架构机制、MCP 工具互操作协议规范，以及 Agent Sandbox 与 Kubernetes 运维智能体基础设施演进。

**上下文与记忆系统**：

- [上下文工程原理](08_agentic_system/context/context-engineering-principles.md) - 动态数据组装、压缩与检索技术
  - [快速入门](08_agentic_system/context/context-engineering-intro.md) | [Anthropic 指南](08_agentic_system/context/anthropic-context-engineering-zh.md) | [LangChain 实践](08_agentic_system/context/langchain-with-context-engineering.md) | [OpenViking 剖析](08_agentic_system/context/openviking-deep-dive.md) | [Claude Code 上下文压缩](08_agentic_system/context/claude-code-context-compression.md)
- [记忆系统架构总览](08_agentic_system/memory/README.md) - 赋予智能体长期记忆与个性化能力的核心机制
  - [理论与实践综述](08_agentic_system/memory/research/theory/ai-agent-memory-theory.md) | [大模型记忆综述](08_agentic_system/memory/research/theory/llm-agent-memory-survey.md) | [记忆系统演进思考](08_agentic_system/memory/research/theory/memory-systems-are-dead.md)
  - [MemoryOS 架构](08_agentic_system/memory/research/systems/memoryos-architecture-guide.md) | [MemMachine 深度解析](08_agentic_system/memory/research/systems/memmachine-deep-dive.md) | [Mem0 快速入门](08_agentic_system/memory/research/systems/mem0-quickstart.md) | [Hermes 内存架构解析](08_agentic_system/memory/research/systems/hermes-agent-memory-management.md)
  - [Claude Code: 记忆机制解析](08_agentic_system/memory/research/case-studies/claude-code-memory-analysis.md) | [Claude-Mem: 系统介绍](08_agentic_system/memory/research/case-studies/claude-mem-system-analysis.md) | [Claude Code: Agent 执行流程解析](08_agentic_system/memory/research/case-studies/claude-code-agent-execution-flow.md) | [SuperMemory: 集成分析](08_agentic_system/memory/research/case-studies/supermemory-agent-integration-analysis.md)

**工具及协议**：

- [Model Context Protocol (MCP)](08_agentic_system/mcp/docs/01_deep_dive_into_mcp_and_the_future_of_ai_tooling.md) - MCP 原理与 AI 工具化趋势解析，探讨 AI 工具链的未来
  - [用 agent 逆向一个 agent：REA 拆解 Codex.app 实战](08_agentic_system/mcp/docs/02_reverse_engineer_anything_in_practice.md) - 27 万 star 的逆向工程 MCP 本机实测：fail-closed 三道闸门、预算对照实验与视图投影阶梯，附手绘图

**Agent Skill**：

- [Claude Skills 开发指南](08_agentic_system/agent_skills/01_claude_skills_guide.md) - 扩展智能体能力的工具定义规范与最佳实践
  - [构建完整指南 (PDF)](08_agentic_system/agent_skills/01_the_complete_guide_to_building_skill_for_claude.pdf)
  - [一个人调度四个角色：多会话协作 Skill 的实测与边界](08_agentic_system/agent_skills/02_multi-role-agent-skill.md) - 四个角色各开一个会话：三层结构 + 端到端实测与边界
  - [12 小时、636 个测试：自驱型 Skill 能走多远](08_agentic_system/agent_skills/03_self-driving-skill-for-complex-projects.md) - 从 SPARQLite 实验切入，拆 Skill 的策略层与运行时：单会话有界任务可只用 Skill，跨 session 复杂项目要 Workflow 或 Agent SDK harness
  - [四分之一的 Agent Skill 有漏洞：NVIDIA 把安装前的扫描器开源了](08_agentic_system/agent_skills/04_skillspector-security-scanner.md) - SkillSpector 源码拆解：LangGraph 流水线 + 27 个分析器，静态打底、LLM 复核只升不降，含供应链与 MCP 投毒检测、退出码门禁合同与信任模型
- [Agent Skill 精选合集](https://github.com/ForceInjection/awesome-skills)（[在线版](https://forceinjection.github.io/awesome-skills/)）- 由原力注入博主维护的优秀认知技能（Agent Skill）合集，包含深度代码阅读、架构分析、文档评审等自动化工作流。
- [CUDA Code Skill](https://github.com/ForceInjection/cuda-code-skill) - 面向 AI IDE（Claude Code、Trae 等）的 CUDA 知识增强代码生成与性能分析技能库。
- [mmx-cli](https://github.com/MiniMax-AI/cli) - MiniMax AI 平台的 CLI 技能，支持文本、图片、视频、语音、音乐生成与 Web 搜索，遵循 agentskills.io 标准。

**AI Agent Infra**：

- [基础设施技术栈](08_agentic_system/agent_infra/01_ai-agent-infra-stack.md) - 全面梳理工具层、数据层与编排层
- [基础设施的崛起](08_agentic_system/agent_infra/02_the-rise-of-ai-agent-infrastructure.md) - 生态演进趋势与未来投资方向
- [OpenHarness 深入浅出：解密开源智能体基础设施](08_agentic_system/agent_infra/03_openharness-deep-dive.md) ([配套 PPT](08_agentic_system/agent_infra/03_openharness-deep-dive.pptx)) - HKUDS 开源智能体基础设施源码解读：以 Harness 能力等式（Tools + Knowledge + Observation + Action + Permissions）构建，含并发工具引擎与细粒度权限管控
- [4 个工具、42 家供应商、11 万 star：Pi 的极简 harness，与 DeepSeek Harness、OpenHarness 的路线对比](08_agentic_system/agent_infra/04_pi-agent-deep-dive.md) - 极简 harness 源码深读：默认 4 工具、系统提示 677 token、可替换协议与 42 家供应商；含与 DeepSeek Harness、OpenHarness 的三路线对比
- [Agent Sandbox 的演进与设计范式](08_agentic_system/agent_infra/08_agent-sandbox-design.md) ([配套 PPT](08_agentic_system/agent_infra/08_agent-sandbox-design.pptx)) - 探讨 Agent Sandbox 的核心设计理念，对比 OpenShell、Sandlock 等沙箱方案，揭示从「硬件级隔离」向「策略优先」演进的技术趋势。
- [深度解析 Kagent：以构建 Kubernetes 运维智能体为例](08_agentic_system/agent_infra/09_deep-dive-kagent-k8s-ops-agent.md) ([配套 PPT](08_agentic_system/agent_infra/09_deep-dive-kagent-k8s-ops-agent.pptx)) - 深度解析 Kagent 的核心架构与工作机制，并以「构建阿里云 ACK 运维智能体」为实战案例，展示大模型与运维工具的编排。
- [OpenClaw Operator 架构深度解析](08_agentic_system/agent_infra/10_openclaw-operator-deep-dive.md) - 云原生时代 AI Agent 运行时环境编排机制
- [DeepSeek-TUI 实战](08_agentic_system/agent_infra/12_deepseek-tui-in-practice.md) - 榨干 DeepSeek V4 长上下文红利的命令行编程 Agent 实战指南
- [Claude Code Sandbox 安全隔离机制解析](08_agentic_system/agent_infra/11_claude-code-sandbox.md) - Linux 环境下基于 Bubblewrap 的底层隔离架构
- [扩展托管智能体](08_agentic_system/agent_infra/13_scaling-managed-agents.md) - 让决策与执行解耦，各行其职的 AI 原生基础设施
- [在 Elasticsearch 之上实现虚拟文件系统](08_agentic_system/agent_infra/14_virtual-filesystem-elasticsearch_zh.md) - Elasticsearch 虚拟文件系统实现解析（[英文原文](08_agentic_system/agent_infra/15_virtual-filesystem-elasticsearch.md)）

### 10.3 实战代码与演示项目

从理论走向落地的工程实践代码库，包含基于异步通信总线的企业级多智能体系统、多轮指代消解微服务、MCP 客户端/服务端交互 Demo，以及结合 LangChain 的记忆功能与 PDF 智能翻译器实现。

**完整端到端系统**：

- [企业级多智能体系统](08_agentic_system/multi_agent/multi_agent_system/README.md) - 包含异步通信总线、状态监控与容错机制的完整 MAS 实现
- [多轮指代消解对话系统](08_agentic_system/agent_design/coref-dialogue-system/README.md) - 支持实体识别、状态管理与微服务部署的 NLP 实战

**专项工具与演示**：

- [MCP 智能体演示](08_agentic_system/mcp/mcp_demo/README.md) - MCP 服务端与客户端交互的完整示例
- [LangChain 记忆功能集成](08_agentic_system/memory/langchain/code/README.md) - 包含基础记忆类型、智能客服应用和 LangGraph 记忆管理的演示
  - [代码实现示例](08_agentic_system/memory/langchain/langchain_memory.md)
- [Agent Skill：PDF 智能翻译器](08_agentic_system/agent_skills/pdf_translator/README.md) - 提取 PDF 文本、交 LLM 翻译后回写 Markdown 的文档翻译 Skill
- [Agent Skill：多会话协作（评审/修改/测试/裁决）](08_agentic_system/agent_skills/multi-session-collab/README.md) - 跨窗口消息 / Agent Teams / Workflow 的协作协议与启动清单

### 10.4 前沿学术与行业研究

汇集对 24 个主流 Agent Workflow 系统的综述（五种编排模式）、Deep Research 深度研究架构等核心学术论文，以及 2025 年度 LangChain 开发者诉求与 Agent 工程化现状等权威行业报告。

**学习路径**：

- [Agent 学习课程 Hub](08_agentic_system/agent_course_hub/README.md) - 从零学 AI Agent 的课程与项目导航：七阶段学习路线图、系统课程与开源框架清单、27 个高频术语速查（[对外发布版路线图](08_agentic_system/agent_course_hub/2026-agent-learning-roadmap-blog.md)适合公众号等渠道转发）

**学术论文**：

- [Agent Workflow 综述](08_agentic_system/papers/agent-workflow-survey.md) - 对 24 个主流 Agent 工作流系统的权威系统性总结（五种编排模式）
- [Deep Research Agents](08_agentic_system/papers/deep-research-agent.md) - 探讨深度研究智能体的多步推理规划能力与核心架构
- [论文资源库汇总](08_agentic_system/papers/README.md) - AI Agent 领域必读核心论文持续更新索引

**行业报告**：

- [LangChain Agent 工程现状报告](08_agentic_system/reports/langchain-state-of-agent-engineering.md) - 2025 年度 Agent 领域最新技术趋势与开发者诉求

---

## 11. 检索增强生成与文档智能

解构从非结构化数据解析到高可信知识库构建的完整技术栈，涵盖 Agentic RAG 架构演进、Embedding 选型与 Chunking 策略，并深入 GraphRAG (Neo4j/KAG) 复杂关系推理与 MinerU/Marker 等文档智能解析引擎应用。

> 详细内容请访问：[rag 与工具生态](07_rag_and_tools/README.md) - 核心文档门户，涵盖 `RAG`、`GraphRAG` 与文档智能工具。

### 11.1 检索增强生成基础与进阶

RAG 技术全景演进导航，对比不同检索架构优劣势，系统评估文本分块 (Chunking) 策略，并提供面向中文场景的 Embedding 模型深度评测与选型指南。

- [rag 快速开发实战（从 0 到 1 搭建）](https://mp.weixin.qq.com/s/89-bwZ4aPor4ySj5U3n5zw) - `RAG` 技术全景导航，涵盖基础概念到进阶优化
- [agentic rag 策略对比](07_rag_and_tools/rag_basics/rag_comparison.md) - `Agentic RAG`（单智能体路由、多智能体、分层、自适应等）变体的优劣势对比
- [chunking 策略评估总结](07_rag_and_tools/rag_basics/evaluating_chunking_strategies_summary.md) - 检索分块策略的深度总结与最佳实践
- [中文 rag 系统 embedding 选型指南](07_rag_and_tools/rag_basics/chinese_rag_embedding_model_selection.md) - 面向中文场景的 `Embedding` 模型评测与推荐

### 11.2 图检索增强生成与知识图谱

解决复杂多跳关系推理难题的图计算架构，深度解析 GraphRAG 核心概念与 KAG 框架，并提供图数据库 Neo4j 安装配置与 Cypher 查询语言的实战教程。

- [graphrag 学习指南](07_rag_and_tools/graph_rag/graph_rag_learning_guide.md) - `GraphRAG` 的核心概念、架构原理与入门路径
- [kag 框架介绍](07_rag_and_tools/graph_rag/kag_introduction.md) - `Knowledge Augmented Generation`（`KAG`）框架深度解析
- [neo4j 实战指南](07_rag_and_tools/knowledge_graph/neo4j_handson_guide.md) - 图数据库 `Neo4j` 的安装、配置与企业级实战
- [neo4j cypher 教程](07_rag_and_tools/knowledge_graph/neo4j_cypher_tutorial.md) - `Neo4j` 查询语言 `Cypher` 完整教程

### 11.3 大模型与知识图谱协同应用

构建高可信、可解释智能应用的最佳实践，结合完整源码与图谱数据，深入剖析基于 LLM+KG 架构的银行反电诈智能风控系统设计方案。

- [银行反电诈智能系统设计](07_rag_and_tools/synergized_llms_kgs/anti_fraud_design.md) - 基于 `LLM` + `KG` 的金融风控系统设计方案，实战反欺诈场景
- [反欺诈 demo 源码](07_rag_and_tools/synergized_llms_kgs/demo/README.md) - 完整的反欺诈系统演示代码，包含数据生成、图谱构建与智能体推理

### 11.4 文档智能解析

突破 RAG 系统的数据质量瓶颈，解析 MinerU 与 Marker 等基于深度学习的复杂 PDF 布局检测与公式提取引擎，以及 Microsoft MarkItDown 跨格式文档转换工具。

- [mineru 文档解析](07_rag_and_tools/pdf_tools/miner_u_intro.md) - 上海人工智能实验室开源工具，助力复杂 `PDF` 高效解析
- [marker pdf 布局检测](07_rag_and_tools/pdf_tools/marker_zh_cn.md) - 基于深度学习的高精度 `PDF` 解析与布局分析引擎
- [markitdown 入门](07_rag_and_tools/pdf_tools/markitdown/markitdown_intro.md) - Microsoft 开源的文档转换工具，支持多种办公文档格式到 `Markdown` 的高质量转换

---

## 12. 课程体系与学习路径

系统化学习路径与进阶指南集合，涵盖 ZOMI 酱 AI System 全栈硬件架构、Trae AI 辅助编程实战、基于 LangGraph 的企业级多智能体培训，KV Cache 八讲与 vLLM 十讲两门推理系统专题课，以及微软 AI Agents for Beginners、哈佛 CS2680 Modern AI Systems 两门公开课资源。

### 12.1 AI System 全栈课程（ZOMI 酱）

ZOMI 酱主导的高分开源 AI 基础设施架构体系，从底层 AI 芯片架构、硬件加速器到 AI 编译器原理、推理性能调优与分布式框架设计进行深度解构。

[AISystem](https://github.com/chenzomi12/AISystem) - AI 系统全栈课程代码与资料库。

- [系统介绍](https://github.com/chenzomi12/AISystem/tree/main/01Introduction) - AI 系统概述、发展历程与技术演进路径。
- [硬件基础](https://github.com/chenzomi12/AISystem/tree/main/02Hardware) - AI 芯片架构、硬件加速器与计算平台深度解析。
- [编译器技术](https://github.com/chenzomi12/AISystem/tree/main/03Compiler) - AI 编译器原理、优化技术与工程实践。
- [推理优化](https://github.com/chenzomi12/AISystem/tree/main/04Inference) - 模型推理加速技术、性能调优与部署策略。
- [框架设计](https://github.com/chenzomi12/AISystem/tree/main/05Framework) - AI 框架架构设计、分布式计算与并行优化。

### 12.2 Trae 编程实战课程

系统掌握 AI 辅助开发工作流，从 IDE 环境配置与交互模式，进阶至 Web 开发、数据库设计与 DevOps 微服务架构等复杂场景的实战演练。

- [Vibe Coding 编程实战教程](10_ai_related_course/vibe-coding/README.md) - 面向 AI Native IDE（Cursor / Trae / Copilot / Claude Code）的通用 Vibe Coding 学习路径，实操以 Trae 为示例。

**课程结构：**

- **第一部分：Trae 基础入门**：环境配置、交互模式、HelloWorld 项目实战。
- **第二部分：常见编程场景实战**：前端开发、Web 开发、后端 API、数据库设计、安全认证。
- **第三部分：高级应用场景**：AI 模型集成、实时通信、数据分析、微服务架构。
- **第四部分：团队协作与最佳实践**：代码质量管理、项目管理、性能优化、DevOps 实践。
- **第五部分：综合项目实战**：企业级应用开发、核心功能实现、部署运维实战。

### 12.3 多智能体 AI 系统培训

面向企业研发团队的生产级架构指南，深度解析 LangGraph 核心调度机制、LangSmith 监控平台集成以及企业级 Multi-Agent 架构设计模式。

- [多智能体 AI 系统培训材料](10_ai_related_course/multi_agent_system/multi_agent_training/README.md)：涵盖 LangGraph 框架深度解析、LangSmith 监控集成及企业级架构设计。

### 12.4 KV Cache 八讲

从 token 账本、page/slot 口径到 nano-vllm / vLLM / SGLang 源码，再到 GLM-5.3-Flash 与 DeepSeek-V4.1-Flash 的容量分析。详见 [KV Cache 八讲](10_ai_related_course/kv_cache_course/README.md)。

- **课程结构**：8 讲 × 120 分钟；前四讲公式、分页与引擎，第五讲复用与分层，第六、七讲模型源码，第八讲容量规划与选型。
- **课程产出**：token/state 容量表、源码映射、Agent 长会话选型备忘。
- **术语与实验**：[术语表](10_ai_related_course/kv_cache_course/glossary.md)、[实验环境](10_ai_related_course/kv_cache_course/lab-environment.md)。

### 12.5 vLLM 十讲：从 nano-vllm 到生产推理引擎

nano-vllm 实战课程（8 课）的进阶篇：按主题对照推理机制从最小实现到生产形态的演进，最终目标是上手 vLLM 这类生产推理框架。详见 [vLLM 十讲](10_ai_related_course/vllm_course/README.md)。

- **课程结构**：10 讲 × 120 分钟；引擎总架构（单进程到三进程）、调度器、KV cache 管理（含 PagedAttention 退役）、注意力后端、CUDA Graph 与编译、并行与 EP、投机解码、量化、KV 分载与 PD 分离、生产运维与生态。
- **递进方式**：每讲四层——nano 已学形态回顾 → V0/V1/Model Runner V2 演进 → 当前版本源码走读（基线 vLLM `2f5d8a2b1`，v0.34.1rc0-84）→ 上手实验。
- **撰写状态**：十讲全部成稿，每讲 README 导读、syllabus（120 分钟安排与函数级阅读清单）、ppt-outline、课堂实验与课后作业齐备，第 1/2/3/5/10 讲附实验脚本（code/）；另配 [结课考试卷与参考答案](10_ai_related_course/vllm_course/exam/README.md)。

### 12.6 微软 AI Agents for Beginners 课程

由微软提供的初学者课程，旨在帮助学习者全面了解 AI Agent 的构建与应用。

- [AI Agents for Beginners 课程之 AI Agent及使用场景简介](10_ai_related_course/AI%20Agents%20for%20Beginners%20课程之%20AI%20Agent及使用场景简介.md) - 涵盖 AI Agent 基础概念、开发框架、设计模式与应用场景。

### 12.7 哈佛 CS2680 Modern AI Systems

哈佛 SEAS 2026 秋季课程（Juncheng Yang / MaDSys 组主讲），沿「Agent 循环 → LLM serving → 底层硬件」一条线讲 AI 系统优化。已收录 Efficient LLM serving basics 三讲：Intro to LLM、Intro to GPUs（roofline、nsys/ncu、FlashAttention 谱系）与 scheduling/paging/parallelism（TTFT/TPOT 口径、batching、PagedAttention、五种并行）。详见 [哈佛 CS2680 课件存档](10_ai_related_course/university_courses/harvard-cs2680/README.md)。

---

## 13. AI Native 全栈实践

以「认知性质决定技术分层」为裁断准则的 AI Native 方法论体系，包含应用架构（Agent / Skill / Tool 三层 + 七项工程实践）和 DevOps（AI 增强而非替代的全流程协同框架），通过真实电力交易场景推导可复用架构。详细内容请访问：[AI Native 全栈实践](11_ai_native_everything/README.md)，配套 DevOps 参考：[ai-native-devops](https://github.com/ForceInjection/ai-native-devops)（[在线版](https://forceinjection.github.io/ai-native-devops/)）。

### 13.1 AI 时代的软件工程

软件工程正向以 Agent First 与自主推理为核心的 **Software 3.0** 时代演进，涵盖驾驭工程 (Harness Engineering) 体系与 Spec 驱动开发工作流。

- [Agent First：软件工程的下一个范式转移](98_llm_programming/Agent_First.md) - 梳理编程范式的演变历史，探讨 Agent First 的核心理念与实战指南。
- [驾驭工程](98_llm_programming/Harness_Engineering.md) - 深度解析如何构建驾驭系统，提升 AI 编程助手的可控性与效能。
- [OpenSpec 实战指南](https://github.com/ForceInjection/OpenSpec-practise/blob/main/README.md) - Spec 驱动开发 (Spec-Driven Development) 的工程实践，演示了"意图 → Spec → AI → 代码 & 验证"的新一代开发工作流。

### 13.2 把 AI 交付到客户业务现场

AI 进入**开发流程**与**应用架构**之外，还有一条线：进入**客户的业务流程**。这一步发生在组织边界之外，靠的不只是工具链，还有人的派驻、语义层的沉淀和交付模式的设计。

- [模型不稀缺了，稀缺的是把模型塞进业务的人](11_ai_native_everything/fde/forward-deployed-engineer.md) - 从 80/95/99 规律出发讲清 FDE：是什么、不是什么（不是售前、不是驻场外包、不是咨询顾问、不是产品工程师）；三道成本门槛如何被 AI 拉低；本体层、Skill 与连接器如何构成规模化的地基。含腾讯研究院报告与范冰开源手册两份材料的用法指引
- [《FDE：AI落地实战指南》导读](11_ai_native_everything/fde/fde-ai-landing-guide.md) - 樊中恺（百度主任架构师、文心应用技术负责人）著，人民邮电出版社 2026 年 10 月出版。七篇三十章的骨架，五种死法、访谈提问法与"工作化石"三处要点，以及第 22 章按周复盘的案例写法
- [FDE 落地最大的难点：有结果责任，没有组织权力](11_ai_native_everything/fde/fde-result-responsibility-without-authority.md) - 把五种死法、24 个案例与 80/95/99 归结为责任、权力、激励三个错位；提出责任、权限、能力、知识四次移交，以及合同、效果基线与产品化闸门的落地做法
- [别让写代码的 Agent 评审自己：AI 代码评审的三道闸门](11_ai_native_everything/vibe_coding/docs/ai-code-review-three-gates.md) - 生成成本归零后评审成为新瓶颈：METR 实验自评 +20% 实测 −19% 的感知差、LLM 评审的否定盲区、假统计传播三个信号失真；给出机械门（确定性脚本）、流程门（六步自评审）、多 Agent 门（Builder–Critic 信息边界）三道闸门，融合 OpenCodeReview 三阶段架构与公开研究数据，含 6 张手绘图

---

## 14. 视频生成模型

- [视频生成模型综述：范式演化、流匹配底座与推理成本缺口](12_video_generation/01-video-generation-survey-map.md) - 基于 TMLR《Survey of Video Diffusion Models》（93 页）与《Controllable Video Generation: A Survey》（41 页）的地图式整理：范式演化（GAN/自回归→扩散→流匹配 DiT）、视频化三个新问题（时序一致/时空潜空间/数据算力）、VAE 演化线五阶段、可控性七类信号；第六节给出综述缺口（视频 DiT 推理成本）作为后续方向，综述 PDF 在 papers/surveys/ 归档（仅本地）

---

## Buy Me a Coffee

如果您觉得本项目对您有帮助，欢迎购买我一杯咖啡，支持我继续创作和维护。

| **微信**                                                 | **支付宝**                                            |
| -------------------------------------------------------- | ----------------------------------------------------- |
| <img src="./img/weixinpay.JPG" alt="wechat" width="200"> | <img src="./img/alipay.JPG" alt="alipay" width="200"> |

---

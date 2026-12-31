# GPU 编程

## 1. 概述

这一章想回答的是一个实际的问题：**从一张干净的 GPU 开始，到写出一个“跑得好”的 Kernel，中间要经历哪些环节？**

我们大致会走三步：

- **环境**：先把开发环境搭起来。生产环境主流走容器路线（NVIDIA Container Toolkit + CUDA 镜像，见 [环境准备目录](01_environment/README.md)）；无容器条件的工作站/教学机可走裸金属安装。
- **范式**：先从 CUDA SIMT 的基础入手，然后接触 Streams 带来的异步并发，最后过渡到以 Tensor Core 为中心的 Tile-Based 编程范式。
- **工具**：在真正写出代码后，用 nvbandwidth、Nsight Compute / Systems 等工具链来回答“快不快、为什么不快”。

走完这三步，就能独立完成从写 Kernel 到定位带宽/算力瓶颈的过程。

**学习路径**：正在找 CUDA 入门入口的读者，从 [CUDA 学习课程体系](99_courses/cuda-learning-path.md) 开始——它把外部开源课程（cuda-course、GPU-Puzzles、siboehm、LeetCUDA、gpu-mode、H100 课等）与本仓自研内容织成五阶段路径，每阶段带过关标准与本仓对照。重点课程单独建档于 [99_courses/ 课程目录](99_courses/README.md)（首个档案：FreeCodeCamp CUDA 课逐章导读）。

---

## 2. 环境准备

“工欲善其事，必先利其器”。在开始写 CUDA 代码之前，需要先把开发环境整顺。生产环境通常走容器路线（NVIDIA Container Toolkit + CUDA 基础镜像）；工作站/教学机等无容器条件的场景走裸金属安装——两条路线见下方条目与[环境目录](01_environment/README.md)。

这里有几个经常踩坑的关键点：

- **版本对齐**：驱动和用户态库（像 `libcuda.so`）版本必须匹配，否则会出现 ABI 不一致问题。
- **镜像变体选型**：`base` / `runtime` / `devel` 各有适用场景，选错了要么镜像臃肿、要么缺工具链。
- **构建优化**：多阶段构建能显著瘦身镜像，同时需要明确指定 CUDA 架构符号（如 `sm_80` / `sm_90` / `sm_100`）以匹配目标 GPU。

这也是 vLLM、TGI、Llama.cpp、DeepSpeed 这类框架能在生产集群上“可复现”的前提——一旦环境一致，高层框架的部署才会真正变得可预测。

- [NVIDIA GPU 容器环境：原理与构建指南](01_environment/01_nvidia_container_setup.md) - 讲清宿主机与容器的职责划分，以及从驱动安装到实战配置的全过程。
- [大模型训练与推理框架的 GPU 镜像构建深度解析](01_environment/02_cuda_image_build_analysis.md) - 对比 vLLM、TGI、Llama.cpp、DeepSpeed 四大框架的 Dockerfile，详解 CUDA 镜像变体选择与构建优化策略。
- [裸金属 CUDA 环境安装指南 (Ubuntu 22.04)](01_environment/03_cuda_metal_install_guide.md) - 不依赖 Docker/SLURM 的裸金属路线：Ubuntu 22.04 上安装 NVIDIA 驱动、CUDA Toolkit 与 NCCL，附环境验收清单。

---

## 3. 核心编程范式

GPU 编程发展到今天，主流上其实有两种思路，对应两种看待“计算负载”的视角：

- **SIMT 模型**是经典思路，从线程视角出发，以 Thread 和 Warp 为基本单位组织计算。
- **Tile-Based 模型**更贴近现代硬件，从数据块的视角出发，以 Block / Tile 为单位组织计算，直接面向 Tensor Core 这类现代张量加速单元。

两种范式并非互斥，而是从不同抽象层级描述同一块 GPU 上的计算。

### 3.1 [CUDA 编程基础](02_cuda/README.md)

不管你最终写的是 PyTorch 算子、vLLM 插件还是自定义核，CUDA 都是 NVIDIA GPU 上几乎所有深度学习框架与高性能算子的底层抽象，也是理解 GPU 行为的第一道关。

入门阶段主要要搞懂两件事：

- **执行层次**：Grid / Block / Warp / Thread 这四级结构有什么用、怎么落到硬件上；
- **异步并发**：如何用 Streams 让计算与 H2D/D2H 数据传输重叠，避免 GPU “空等数据”。

把这两点想通，后面再看任何 CUDA 代码基本都不会有理解障碍。

- **核心概念**：[CUDA 核心原理](02_cuda/02_cuda_cores.md) | [流处理机制](02_cuda/03_cuda_streams.md)
- **概念解析**：[GPU 编程导论](02_cuda/01_gpu_programming_introduction.md) | [SIMT 到 Tile-Based 编程范式的演进](02_cuda/04_simt_vs_tile_based.md)
- **进阶专题**：NUMA API、设备属性查询、Stream 并发、Launch 开销、CUDA Graphs、Reduction、Tensor Core GEMM、GPU 内存管理、GPU 访问系统内存、[GPU 显存互访](02_cuda/20_gpu_peer_memory_access.md)、[GPU 访问 SSD 的四种方式](02_cuda/22_gpu_storage_access.md)、Shared Memory 与 Bank Conflict、Warp-level Programming、Multi-GPU 编程、异步拷贝与 Pipeline、性能调优方法论、CUDA 调试实战、[手搓 Attention 入门](02_cuda/21_write_attention_from_scratch.md)、[MPS 多进程共享](02_cuda/30_mps_multi_process_sharing.md) 等共 23 篇，详见 [CUDA 目录](02_cuda/README.md)。

### 3.2 [Tile-Based 编程与 TileLang](03_tilelang/README.md)

Tile-Based 的思路是把数据块（Tile）做为编程单元，把原本需要手写的底层能力封装成更高层的原语——比如 Tensor Core 的 MMA 指令、共享内存的 Swizzle 排布、以及异步拷贝（`cp.async`）。

实际的收益很直接：手写高性能 GEMM 或 FlashAttention 这类算子时，之前要难做对的一大堆底层细节，现在能被编译器帮你处理掉一大半，工程门槛明显降低。

- [TileLang 快速入门](03_tilelang/01_tilelang_quick_start.md)
- [57 行代码的 FlashAttention：TileLang 前向算子源码级拆解](03_tilelang/02_tilelang_flash_attention.md) - online softmax 五状态递推、mask 预填与累加语义的配合，附 H100 实测（248/360 TFLOPs）
- [把权重压到 4-bit：TileLang 反量化 GEMM 源码级拆解](03_tilelang/03_dequant_gemm_lowprecision.md) - 寄存器与 shared memory 两条反量化路径、LOP3/twiddling 快速解码、wgmma 发射形态实测验证

---

## 4. [性能分析与优化](04_profiling/README.md)

GPU 性能分析不宜只看一个指标，实践上一般从三个视角交叉印证：

- **Nsight Compute 看单个 Kernel**：SM occupancy、L1/L2 命中率、memory throughput 等指标呈现中微观的执行质量。
- **Nsight Systems 看整个系统**：CPU 和 GPU 的时间线、NCCL 集合通信的调度和等待，看谁在等谁。
- **nvbandwidth 实测带宽**：验证 HBM 和 PCIe 实测带宽是否接近理论上限，以排除硬件或拓扑层面的瓶颈。

带宽上不去时，瓶颈常在硬件侧：PCIe 拓扑与 ACS、NVLink 状态、GPUDirect 路径的诊断方法见 [硬件架构模块](../01_hardware_architecture/README.md)（PCIe / NVLink / GPUDirect / DMA 各一节）。

- [nvbandwidth：用法、原理与测试项详解](04_profiling/01_nvbandwidth_best_practices.md) - 测量 GPU 显存与 PCIe 传输带宽，并解读各项测试的适用场景。
- [GPU 间数据传输方法实测](04_profiling/09_gpu_transfer_methods.md) - 4 种 GPU→GPU 传输方法 A100 实测，从 P2P (249 GB/s) 到 UM (2.1 GB/s)，差距 119×。含交互式可视化。
- [Profiling 示例代码](04_profiling/code/README.md) - PCIe/HBM/传输效率的可运行 benchmark 集合。
- 其余 7 篇（PCIe 带宽实测、HBM 带宽、功耗管理、传输效率曲线、ncu/nsys CLI、P2P 带宽）见 [性能分析目录](04_profiling/README.md)。

---

## 5. [Kernel 编译器与 Megakernel](05_compiler/README.md)

手写 kernel 到顶之后，性能还藏在三个地方：层级之间的联合重排、kernel 之间的边界、算子与硬件的乘积空间。收录的路线从三篇论文的递进出发（TVM 的 schedule 搜索、Mirage 的三层联合超优、MPK 的整模型 megakernel），延伸到 kernel 链接、AI 生成 kernel、torch.compile 与 Triton 的编译链路源码拆解，以及 cubit/sasskit 在编译器之下的 SASS 级工具链。

- [launch、occupancy、overlap：什么时候手写 kernel，什么时候交给编译器](05_compiler/01_kernel-compiler-megakernel.md) - 三篇论文递进拆解 + launch/天花板/overlap 三种 regime 的决策轴，配单卡 launch-bound 微基准（eager 2.35 μs/op → CUDA Graph 1.05 → fused 0.004）。
- [launch_overhead_bench.cu](05_compiler/01_launch_overhead_bench.cu) - 微基准源码，eager / CUDA Graph / fused 三模式等量工作对比，可复现。
- [PipeLink 调研：把 megakernel 拆成包，再用链接器合回来](05_compiler/02_pipelink.md) - PKU-DAIR 的 GPU kernel 链接器：stage 打包成 .plink（LTO IR + manifest），pipec2 合成 fused kernel，接缝 ≤0.2%；megakernel 拆 9 包重链 0.9996×、只换 attention 包 2.16×。
- [大模型生成 GPU kernel 现状：常规算子能上线，极致性能仍靠人](05_compiler/03_ai-kernel-generation.md) - 四类方案谱系（基准竞技场 / agentic 流水线 / RL 专用模型 / 进化搜索），含 NVIDIA 官方动作与「跨项目数字不可直读」的口径分析。
- [torch.compile 深拆：一行装饰器到 Triton kernel 的完整链路](05_compiler/04_torch_compile_inductor.md) - Dynamo 捕图 + Inductor codegen 两段式源码拆解（torch 2.12.0 逐条 file:line），三档 mode 真实选项表；GPU 实测 default −13.5% / reduce-overhead −16.7%。
- [num_stages 到底调了什么：Triton 编译流水线源码拆解（3.6 口径）](05_compiler/05_triton_compiler_stack.md) - @triton.jit 到 cubin 五阶段逐 pass 拆解：水线只进 make_ttgir、Blackwell 代际分叉、缓存键连 .so 都哈希。
- [绕过 ptxas：Blackwell SASS 级 GPU 编程的完整工具链](05_compiler/06_sass_programming.md) - cubit Rust 汇编器（严格往返门禁与 BUG 台账）、sm_120/sm_103a 微架构探针方法、sasskit 14-pass 编译后重写与四道认证门，vLLM-Moet 612 个 cubin 产物链端到端案例。
- [KDA 源码深拆：agent 写 CUDA kernel，验收怎么过](05_compiler/07_kda-kernel-design-agents.md) - NVlabs Kernel Design Agents 全流程逐条 file:line：任务隔离、五阶段 judge 的 A/B/A 计时与 CUDA Graph 换输入重放、五种高分捷径对六道验收闸、Engine 双向回灌（kernel 5.84× 端到端只 9.16%）。

---

## 6. [量化 GEMM 算子：从 Marlin 到 Humming](06_quant_gemm/)

量化推理的算力主力是反量化 GEMM。本系列从经典拆到 JIT：Marlin（W4A16 的教科书设计：repack 布局、lop3 位技巧、双缓冲流水）与 Humming（蚂蚁 + vLLM 社区的 JIT kernel 库，组合爆炸的路线解）。与 3.2 的 TileLang 反量化篇互为对读。

- [Marlin 深拆：反量化不是免费，但可以藏进访存里](06_quant_gemm/01_marlin-deep-dive.md) - W4A16 记号体系 + repack 布局/lop3 位技巧/流水线三设计深拆，配套 numpy CPU 语义复现（四组自验证），论文口径最高 ~3.87×。
- [marlin_toy.py](06_quant_gemm/marlin_toy.py) - 配套复现代码：repack 纯置换追踪、nibble 打包序、0x6400 魔数位技巧、GPU 存储序 GEMM 等价性，仅依赖 numpy。
- [Humming 深拆：不预制 kernel，把组合爆炸交给 JIT](06_quant_gemm/02_humming-arch-jit.md) - JIT 链路七环节源码走读（签名缓存/NVRTC/SASS 位补丁/cuModuleLoad）、隐藏浮点格式 E0M3/E3M4 的解锁与守卫、性能数字均为博客口径。
- [UMMA 深拆：tcgen05 上，反量化结果写进 TMEM](06_quant_gemm/03_umma-deep-dive.md) - SM100 系 kernel 内部：五类线程分工、TMEM 512 列布局账本、单 warp 异步发射、反量化 warpgroup 直写操作数、DP+Stream-K 混合调度。系列收官篇。

---

## 7. 学习资源库

这里的资料大致按 **快速入门 → 进阶实战 → 权威参考** 三个梯度组织，适合不同阶段按需取用：

- **官方权威**：NVIDIA CUDA C++ Programming Guide，词典式查阅的第一去处。
- **中文教材**：樊哲勇《基础与实践》、Professional CUDA C，适合系统性读。
- **优化范例**：CUDA-Learn-Notes 收集了 200+ 个 Tensor Core / CUDA Core 的极致优化内核，适合“照着拆解”。
- **活跃社区**：GPU Mode、CUDA Reading Group 等，能看到最新的工程讨论。

### 7.1 快速入门

- [并行计算、费林分类法和 CUDA 基本概念](https://mp.weixin.qq.com/s/NL_Bz8JB-LdAtrQake7EdA)
- [CUDA 编程模型入门](https://mp.weixin.qq.com/s/IUYzzgt6DUYhfaDnbxoZuQ)
- [CUDA 并发编程之 Stream 介绍](./02_cuda/03_cuda_streams.md)

### 7.2 进阶实战

进阶阶段的重心通常放在 Tensor Core MMA、CuTe 布局、寄存器复用，以及 Warp-Specialized 流水这类深度优化技巧上，适合已经熟悉 CUDA 基础、想再抓一点性能的开发者。

- [CUDA-Learn-Notes](https://github.com/xlite-dev/CUDA-Learn-Notes) - 涵盖 200+ 个 Tensor Core/CUDA Core 极致优化内核示例 (HGEMM, FA2 via MMA and CuTe)。

### 7.3 参考资料大全

以 NVIDIA 官方 Programming Guide 为权威基准，再配上经典中文教材、开源范例仓库和学术/社区讲座，如下几类资源可以按需组合，形成自己的参考矩阵。

**书籍与文档**：

- [《CUDA C++ Programming Guide》](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html) - NVIDIA 官方权威指南
- [《CUDA C 编程权威指南》](https://mp.weixin.qq.com/s/xJY5Znv3cuQi_UCd_XjJ4A) - 经典教材 (Professional CUDA C Programming)
- [《CUDA 编程：基础与实践 by 樊哲勇》](https://book.douban.com/subject/35252459/) - 中文经典实战教程
- [《CUDA 编程简介: 基础与实践 by 李瑜》](./02_cuda/references/CUDA%20%E7%BC%96%E7%A8%8B%E7%AE%80%E4%BB%8B%20-%20%E5%9F%BA%E7%A1%80%E4%B8%8E%E5%AE%9E%E8%B7%B5.pdf)
- [《CUDA 编程入门》](https://hpcwiki.io/gpu/cuda/) - 改编自北京大学超算队 CUDA 教程讲义

**代码仓库与示例**：

- [Nvidia 官方 CUDA 示例](https://github.com/NVIDIA/cuda-samples) - 官方标准范例库
- [书中示例代码 (Professional CUDA C)](https://github.com/Eddie-Wang1120/Professional-CUDA-C-Programming-Code-and-Notes)
- [学习笔记 (CudaSteps)](https://github.com/QINZHAOYU/CudaSteps)
- [示例代码 (CUDA_Programming)](https://github.com/MAhaitao999/CUDA_Programming)
- [Multi GPU Programming Models](https://github.com/NVIDIA/multi-gpu-programming-models) - 多卡编程模型示例

**社区与讲座**：

- [CUDA Reading Group 相关讲座](https://mp.weixin.qq.com/s/6sOrNzG0UeVBes8stWSoWA)
- [GPU Mode Reading Group](https://github.com/gpu-mode) - 活跃的 GPU 编程社区
- [樊哲勇主页](https://wlkxyjsxy.bhu.edu.cn/engine2/general/4146630/detail?engineInstanceId=656243&typeId=2986094&pageId=85748&websiteId=63087&currentBranch=1)
- [CUDA Processing Streams](https://turing.une.edu.au/~cosc330/lectures/display_lecture.php?lecture=22#1)

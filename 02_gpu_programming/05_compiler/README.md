# Kernel 编译器与 Megakernel

手写 kernel 到顶之后，性能还藏在三个地方：层级之间的联合重排、kernel 之间的边界、算子与硬件的乘积空间。本目录收录沿这三个方向接管优化的编译器路线。

- [launch、occupancy、overlap：什么时候手写 kernel，什么时候交给编译器](01_kernel-compiler-megakernel.md)：TVM（schedule 分离）、Mirage（三层联合超优）、MPK（整模型 megakernel）三级递进，配三 regime 决策轴与 launch-bound 微基准；事实核对基于三篇论文与 mirage-project 源码（2026-11-08）
- [01_launch_overhead_bench.cu](01_launch_overhead_bench.cu)：launch-bound 微基准，eager / CUDA Graph / fused 三模式等量工作对比，实测口径见文章 §六
- [PipeLink 调研：把 megakernel 拆成包，再用链接器合回来](02_pipelink.md)：PKU-DAIR 的 GPU kernel 链接器——stage 各自打包成 .plink（LTO IR + manifest，可二进制发布），pipec2 检查契约、求解资源、生成张量搬运，合成一个 fused kernel；四个 showcase 实测（megakernel 拆 9 包重链 0.9996×、只换 attention 包 2.16×、MoE 一套 op 包链 24 kernel、FA3 衍生 core 七变体含 MiniMax-M3 稀疏注意力），接缝 ≤0.2%；含与前作决策轴的对照与边界（2026-12-17）
- [大模型生成 GPU kernel 现状：常规算子能上线，极致性能仍靠人](03_ai-kernel-generation.md)：四类方案谱系（基准竞技场 / agentic 流水线 / RL 专用模型 / 进化搜索）——Kevin-32B（56%→82%）、Sakana 10-100× 翻车与 EvoEngineer 修复、AlphaEvolve 破 Strassen 56 年纪录、CUDA-Agent 对拍 Opus-4.6；含 NVIDIA 官方动作（GTC session / SOL-ExecBench / FlashInfer 赛事）与「跨项目数字不可直读」的口径分析（2026-12-17）
- [torch.compile 深拆：一行装饰器到 Triton kernel 的完整链路](04_torch_compile_inductor.md)：Dynamo 捕图 + Inductor codegen 两段式源码拆解（torch 2.12.0，逐条 file:line）——Scheduler 融合、三档 mode 的真实选项表（default 是空 dict、cudagraphs 默认关）、FX 图缓存与并行编译、动态 shape 代价；实测：CPU 小模型三档打平，GPU 上 default −13.5% / reduce-overhead −16.7% / max-autotune 调参 22 秒后与 default 持平（2026-12-18）
- [num_stages 到底调了什么：Triton 编译流水线源码拆解（3.6 口径）](05_triton_compiler_stack.md)：@triton.jit 到 cubin 五阶段（make_ttir → make_ttgir → make_llir → make_ptx → make_cubin）逐 pass 拆解——水线只进 make_ttgir、Hopper/Blackwell 代际分叉、specialization 已沉到 C++（「==1 重编译」在 Python 层无证据）、缓存键连 .so 都哈希、发射走 cuLaunchKernelEx；实测：async_copy = 2×段数（2026-12-18）
- [绕过 ptxas：Blackwell SASS 级 GPU 编程的完整工具链](06_sass_programming.md)：cubit Rust 汇编器（166,153 变体 ISA 表、1,811,600 条严格往返、fail-closed BUG 台账）、微架构探针方法（sm_120 ALU 实为三类共享子单元、sm_103a 未文档化 QFMA4 指令）、sasskit 14-pass 编译后二进制重写与四道认证门；以 vLLM-Moet 612 个 cubin 的生成器产物链为端到端案例（2026-12-22）
- [KDA 源码深拆：agent 写 CUDA kernel，验收怎么过](07_kda-kernel-design-agents.md)：NVlabs 开源的 Kernel Design Agents 全流程（HEAD `4917330`，逐条 file:line）——任务定义与 judge-only 目录分离、broker 快照隔离、五阶段 judge 的 A/B/A 计时与 CUDA Graph 换输入重放、按输出校准的精度门与「计时基线不兼正确性参考」、五种高分捷径对六道验收闸、单 shape 消融与 TMEM 竞态、Engine 双向回灌（kernel 5.84× 端到端只 9.16% 的稀释实数）（2026-12-24）

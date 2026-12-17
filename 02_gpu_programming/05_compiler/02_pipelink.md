# PipeLink 调研：把 megakernel 拆成包，再用链接器合回来

> **元信息**：分析对象为 GitHub 仓库 [PKU-DAIR/PipeLink](https://github.com/PKU-DAIR/PipeLink)（Apache-2.0，2026-10-08 创建，截至 2026-12-17 为 58★/5 fork，最后 push 2026-10-28；CUDA 13.3，Hopper 与 Blackwell）。论文：[PipeLink: Contract-Guided Linking of GPU Kernel Components](https://arxiv.org/abs/2610.37200)（Jize Guo、Xupeng Miao，arXiv:2610.37200）。分析日期 2026-12-17。口径声明：全部性能数字为项目作者自报（README 与论文），本文未复现；来源以 README 为主、论文为辅，逐处标注。

## 结论先行

PipeLink（PKU-DAIR）是 **GPU kernel 界的链接器**：把一个 fused kernel 的各阶段（装载、MMA 主循环、epilogue、跨卡通信）由不同团队、不同工具链（手写 CUDA / CUTLASS-CuTe / ThunderKittens / TileLang）**分别打包**成 `.plink` 包（LTO IR + manifest，支持纯二进制发布），再用 `pipec2` 链接器检查契约、求解资源、生成张量搬运，**合成同一个 kernel**。作者口径：跨四个 showcase，链接版与同源单编译单元相比最多慢 0.2%——「接缝零开销」。

它是[前作](01_kernel-compiler-megakernel.md)「三堵墙」中**墙二（边界锁死了重叠）**的一条工程解法：MPK 路线证明可以把整个模型编译成一个 kernel，但前提是单一翻译单元、单一团队；PipeLink 把这个前提拆掉——stage 间的 mbarrier 环、TMEM/寄存器搬运由链接器生成，跨算子的重叠因此可以被**多团队组合出来**。

## 一、解决什么问题：megakernel 的协作困境

megakernel 的性能账已经算清（前作 §二-§四）：kernel-per-operator 的边界锁死重叠，launch-bound 场景 fused 模式 0.004 μs/op 是理想下界；overlap-bound 场景把 collective 藏进 kernel 是 FLUX/MPK 共同验证的路。但现有 megakernel（MPK、HazyResearch 的 Megakernels、cursor 的 mixture-of-kittens）共享一个工程假设：**一个翻译单元、一个团队、一种工具链**。现实里一个 fused kernel 的阶段往往各有归属：attention 是一拨人用 ThunderKittens 写的，GEMM 主循环用 CUTLASS/CuTe，epilogue 用 TileLang，通信阶段又属于 infra 团队——谁也不想把别人的代码搬进自己的编译单元。

PipeLink 的回答是把这些阶段当作**组件**：每个 stage 声明自己提供什么、需要什么（契约），链接器负责检查每一道接缝、不匹配就报具名诊断（`L-PROTO` / `L-HANDLE` / `L-PHASE`……），而不是让 kernel 在运行时挂死。

## 二、机制：包 → 契约 → 资源求解 → 张量搬运

- **`.plink` 包**：一个 stage 编译成 LTO IR + manifest（声明角色、契约、导出符号），可选附带 provider 库与 C header（宿主侧初始化用）——**纯二进制也能被组合**，调用方看不到源码；
- **声明宏**：`PL_STAGE`（包名与版本）、`PL_PARAMS`（参数布局）、`PL_ROLE`（角色与 warp 数）、`PL_CALL`（导出/消费哪个设备函数）——链接器据此推导 launch geometry、参数布局与调用 trampoline，宿主不需要手写 launcher；
- **链接器三步**：契约检查（接口/句柄/相位不匹配即具名报错）→ 资源求解（warp 角色、Shared Memory、TMEM、寄存器、barrier、ring depth 在链接期定）→ **生成张量搬运**（TMEM ↔ SMEM ↔ 寄存器的 hand-off 代码自动生成，消费方不需要知道 accumulator 在哪）；
- **产出**：一个 fused kernel + 宿主启动代码。

## 三、四个 showcase 与实测数字（作者口径）

### 3.1 Llama-1B decode megakernel：拆 9 包重链（0.9996×）

[HazyResearch/Megakernels](https://github.com/HazyResearch/Megakernels) 的 16 层 Llama-1B decode megakernel（ThunderKittens）被拆成**指令解释器 + 八个 op** 共九个包，重链回一个 persistent kernel：sm103 锁频 1155 MHz 下达到同源单编译的 **0.9996×**（1.149 ms/token，1024-token reduced-KV），memcheck/racecheck/synccheck 零发现。

### 3.2 只换 attention 包：CUTLASS 版 2.16×

仅把九包中的 attention 包换成 CUTLASS/CuTe 实现，其余八个 ThunderKittens 包、指令调度与宿主代码全部不动：4096-token 上下文 decode **1.630 ms/token，吞吐 2.16×** 于 ThunderKittens-only，且与自己单编译版本的差距在 0.02% 内。

### 3.3 MoK MoE 训练 megakernel：四个 owner、一套 op 包链出 24 个 kernel

[cursor/mixture-of-kittens](https://github.com/cursor/mixture-of-kittens)（expert-parallel MoE 训练 megakernel）拆成框架解释器 + 三个 op 包（通信/GEMM/激活），**同一套 op 包链出全部 24 个 kernel**（前向/反向/重算 × BF16/MXFP8 × 1/4 卡）：计时的 12 个四卡 kernel 达同源单编译的 0.9988–1.0007×、上游 MoK 整步的 0.989–1.014×。通信 tile 的改动只需重链，激活 owner 换 GPT-OSS SwiGLU 不碰其他 owner 的源码。

### 3.4 CODA：三个 GPU 家族的 GEMM producer 共享一个 SwiGLU consumer

Qwen3-32B 的 MLP GEMM 与 SwiGLU 融合：每个 GPU 家族有自己打包的 GEMM producer，accumulator 留在硬件放置的位置——数据中心 Blackwell 用 tcgen05 双 SM GEMM（accumulator 在 TMEM）、Hopper 用三 warpgroup WGMMA（寄存器）、消费级 Blackwell 用 `mma.sync`（寄存器）。链接器生成 producer→consumer 的搬运，两个 consumer（手写 CUDA 与 TileLang）都不需要知道 accumulator 在哪；TileLang consumer 还能按 producer 的 manifest 特化布局，把寄存器搬运退化为寄存器拷贝。12 个计时 kernel 全部不慢于同源单编译 0.13% 以上；对 cuBLAS + 分离 SwiGLU：torch.compile 来源 **1.20–1.21×**、Liger 来源 **1.34–1.37×**（数据中心 Blackwell）；对手写融合 0.94–1.01×。

### 3.5 Attention 七变体共享一个 FA3 衍生 core（含 MiniMax-M3 稀疏注意力）

一个从 FlashAttention-3 衍生的 Hopper attention core 包不动，七种 attention kernel 各自只链接少量新 stage：滑窗是 19 行 mask；softcapping 是 20 行 score 函数；**MiniMax-M3 稀疏注意力（MSA）**与跨卡分割注意力各只需两个新 stage——

- **MSA**：新装载 stage 只访问被选中的 key 块、新 epilogue 写部分结果由小 kernel 合并。实测 **0.94–38× FA4、1.5–38× FlexAttention、1.6–4.5× [vLLM 的专用 Triton kernel](https://github.com/vllm-project/vllm/blob/3137ff07739f0cd19e06119506c6432a4a7e77ad/vllm/models/minimax_m3/common/ops/sparse_attn.py#L514)**——FA4 与 FlexAttention 把选块当 query tile 上的 mask 做（每个 tile 会算上该 tile 任何 query 选中的块），选块散开时最慢到 38×；前缀形态下 FA4 快 6%。
- **CP attention（kernel 内通信）**：通信 owner 的 stage 把 KV 分片推给其他 GPU，装载 stage 在读取前等待远端块——32K causal prefill 两卡 **1.95×**、四卡 **3.67×** 于单卡，比 Transformer Engine 的 context parallelism 快 1.20–1.31×（8K/32K）。

密集与滑窗 attention 的链接版达 FA3 的 84–99%，chunked attention 持平；对 Phi-3 块稀疏 attention 比测过的最快公开 kernel 快 2.3–2.7×。与 FA3 的剩余差距来自所有变体共享的那个 core 包，链接本身为 1.000×。

## 四、边界与诚实声明（README Scope 节）

1. **生成的代码只在 CTA 内搬数据、不做算术**：CTA 之间、GPU 之间的流量要写在 stage 代码里，链接器只检查并绑定计数器、信号与对端/组播内存；
2. **tensor import 一次交一代**：要多代在飞，得自己在 stage 代码里写 multi-slot ring（T2 教程）；
3. **链接器查声明、不查实现**：契约匹配了仍可能有数值错误——每个组合仍需数值验证与 sanitizer（这一条与 [18 篇](../02_cuda/18_cuda_debugging.md) 的 compute-sanitizer 流程正好衔接）；
4. **Triton 不在前端列表**：支持的 stage 语言是 CUDA、CUTLASS/CuTe、ThunderKittens 与 TileLang（T6，且需 TileLang 补丁版后端）；Triton stage 暂不可链。

## 五、与前作决策轴的对照

[前作](01_kernel-compiler-megakernel.md) §四 给了三 regime 决策轴，PipeLink 改变的是其中 overlap-bound 一格的**工程前提**：

- **overlap-bound 的解法此前都是单团队的**：kernel 内通信重叠（FLUX、MPK in-kernel all-reduce）与跨算子软件流水（MPK）要求把通信、GEMM、attention 写进同一个翻译单元——多团队协作时这一格基本不可达；
- **PipeLink 把「写进同一个 kernel」变成「链进同一个 kernel」**：owner 各自打包，契约检查保接缝，1.000× 的链接开销让这条路的性能论证成立。T7（通信 stage 链进 attention kernel，NVLink 重叠）正是 FLUX 场景的组件化版本；
- **静态分区牺牲弹性的代价仍在**：warp 角色/SMEM/寄存器在链接期求解（按目标 GPU profile），换卡要重链——前作 §五「静态分区牺牲弹性」的批评对 PipeLink 同样适用，只是从「launch 时固定」变成了「link 时固定」。

## 六、批判性观察

1. **早期项目**：58★/5 fork，10-28 之后未再 push；README quick-start 的 clone 地址指向 `alumkal/PipeLink`（另一 fork）而非 PKU-DAIR 本体——细节粗糙，生产采用需谨慎；
2. **数字均自报未复现**：0.2% 接缝开销与各倍数来自作者 README/论文，第三方无对拍；`evaluator/` 目录号称 parity harness 但尚无独立验证；
3. **CUDA 13.3 门槛**：nvcc + nvJitLink + C++17 + uv 的工具链很新，Hopper/Blackwell-only（sm_90a/100a/103a/120a/121a profile）；
4. **契约的表达力边界**：链接器查声明不查语义——契约写错了但恰好兼容的情况它抓不住，作者自己也把数值验证列为使用者的责任。

## 七、阅读路径与本仓落位

- 前置：[01 篇 launch、occupancy、overlap](01_kernel-compiler-megakernel.md)（三 regime 决策轴与三堵墙）
- 同目录对照：[03_tilelang/01 TileLang 快速入门](../../03_tilelang/01_tilelang_quick_start.md)（T6 的语言侧）、[27 篇 Triton 入门](../02_cuda/27_triton_intro_vs_cuda.md)（Triton 为何不在 PipeLink 前端列表——它是「生成 stage」的语言，PipeLink 目前链接的是 CUDA/CUTLASS/ThunderKittens/TileLang 写的 stage）
- 下游呼应：[MiniMax-M3 稀疏注意力](../../09_inference_system/minimax_m4/minimax-m4-report.md) 是 PipeLink attention showcase 的对象之一；MSA2 的 selected-block 模式与 showcase 的 selected-block load 同构
- 本篇落位：`05_compiler/02_pipelink.md`，作为 01 篇「三编译器」之后的第四条路线（组件链接）

## 参考与链接

- 仓库：[PKU-DAIR/PipeLink](https://github.com/PKU-DAIR/PipeLink) · 论文：[PipeLink: Contract-Guided Linking of GPU Kernel Components](https://arxiv.org/abs/2610.37200)（arXiv:2610.37200）
- showcase 涉及的上游：[HazyResearch/Megakernels](https://github.com/HazyResearch/Megakernels) · [cursor/mixture-of-kittens](https://github.com/cursor/mixture-of-kittens) · FlashAttention-3
- 本仓：[01 launch、occupancy、overlap](01_kernel-compiler-megakernel.md) · [TileLang 快速入门](../../03_tilelang/01_tilelang_quick_start.md) · [18 CUDA 调试实战](../02_cuda/18_cuda_debugging.md)

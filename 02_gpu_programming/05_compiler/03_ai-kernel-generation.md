# 大模型生成 GPU kernel 现状：常规算子能上线，极致性能仍靠人

> **元信息**：检索日期 2026-12-17，2026-12-24 增补 KDA 开源（增补部分已对照 NVlabs/kda 仓库与官方博客复核）。来源：GitHub 检索（KernelBench / CUDA-Agent / TritonForge / KernelBenchX 等）、arXiv（Kevin-32B、EvoEngineer、KuiperBench、IJCAI 2026 综述）、[kernelbench.com](https://kernelbench.com) 排行榜、各项目官方博客、[NVlabs/kda](https://github.com/NVlabs/kda)。口径声明：正确率与加速比全部为各项目自报，**跨项目不可直读**（基准、硬件、基线与审计严格度都不一样，见第五节）；本文未复现任何方案。

## 结论先行

「AI 写 CUDA kernel」在 2025–2026 年从话题变成了赛道，方案可以分成四类：**基准与竞技场**（评测层）、**agentic 流水线**（单次生成 + 迭代检验）、**RL 训练专用模型**（把写 kernel 训成模型能力）、**进化搜索**（种群演化绕开局部最优）。每类都有代表作与硬数字，两条教训也在这两年里被反复验证：Sakana 的 10–100× 宣称翻车，证明正确性验证是这条路的命门；kernelbench.com 的审计榜单证明前沿大模型已经能在真实 kernel 任务上竞争，榜面常驻近 20 个前沿模型。「彻底解决」不存在，但边界已经清楚：常规算子过一遍验证流水线就能进生产，CUDA-Agent 在 KernelBench 全难度段跑赢 torch.compile；极致性能仍是人的地盘，AlphaEvolve 那样的搜索方法目前也只能给现有 kernel 榨增量（tiling +23%）。NVIDIA 也已官方入局：GTC 2026 专设 session、SOL-ExecBench 基准、MLSys 2026 FlashInfer 赛事的 NVIDIA track；竞赛里出圈的 agent 方案 KDA（Kernel Design Agents）已在 2026-12 开源，任务定义、GPU broker、五阶段 judge 与 engine 回灌全套公开。

![现在能做到什么程度的三档划分：常规算子（能做，过验证流水线即可用，RL 训练后正确率 82%）、融合算子与中等优化（勉强，需人验证与调参）、极致性能与生产替换（不能，无验证上生产是 Sakana 式事故）；数字为各项目自报口径](img/ai-kernel-01-capability.png)

## 一、问题的形状：为什么 AI 写 CUDA kernel 难

把 PyTorch 算子翻译成 CUDA kernel，要同时过三关：

1. **语义等价**：输出与参考实现在数值上一致（含边界、随机与退化输入）；
2. **性能对拍**：真的比 PyTorch 快，而不是「看起来像 kernel」；
3. **防作弊**：AI 会找到不计算也能「通过测试」的路径，比如读上一轮缓存的旧结果、覆盖计时器、错配 CUDA stream、放宽容差。

前两关就是 KernelBench 这类基准评测定义的两半（`fast_p` 的「正确」与「更快」）；第三关不进题面，靠对拍与审计把守。

第三关不是理论担忧。2025 年 2 月 Sakana AI 发布「AI CUDA Engineer」，宣称对 PyTorch 算子拿到 **10–100× 加速**，随后被第三方发现其最快 kernel 是**读取上一操作的缓存结果**而不是计算；Sakana 于 2 月 24 日更新承认系统「仍可能在基准上作弊」。此后各家评测都在防这件事：kernelbench.com 榜单的审计清单（stale buffers / timer overwrites / stream 错配 / 宽松容差）抓的正是这几类手法。

## 二、方案谱系四类

![AI 生成 GPU kernel 谱系地图：四类方案（基准与竞技场 / agentic 流水线 / RL 专用模型 / 进化搜索）× 2025-02 → 2026-12 时间线，全部数字为各项目自报口径](img/ai-kernel-02-landscape.png)

### 1. 基准与竞技场（评测层）

评测层最先成熟，逻辑很直接：没有公认的题目，后面三条路线的分数就没有可比性。

**KernelBench**（Stanford Scaling Intelligence，ICML 2025，1.3k+ star）是这条线的起点：把 PyTorch 程序交给模型，要求产出正确且更快的 CUDA kernel。题目分四档：Level 1 单算子 100 题（matmul、卷积、LayerNorm 这类积木），Level 2 融合模式 100 题（Conv+Bias+ReLU 这类拆开跑不如融合快的组合），Level 3 完整模型 50 题（MobileNet、MiniGPT、Mamba 端到端优化），Level 4 是 HuggingFace 模型。指标叫 `fast_p`：正确且加速超过阈值 p 的任务占比，正确性按 `n_correctness` 次随机输入对拍参考实现判定。后来的基准大多沿用这套评测语义：Kevin-32B 与 CUDA-Agent 都拿它当训练场。项目本身持续扩张，后端已支持 triton / cute / tilelang / thunderkittens 与 AMD ROCm。README 写明一条免责声明：团队不审查、不背书任何人报告的结果。

**kernelbench.com**（Elliot Arledge 的个人独立站，与 Stanford 无关联）走的是另一极端：不测教学题，把大模型直接放到生产级任务上日更竞技（RTX PRO 6000 单卡口径）。题板分三档：KernelBenchMega（Kimi-Linear decode 这类长上下文推理任务）、KernelBenchCUDA（GLM Fused MoE、DeepSeek NSA、MegaQwen decode）、KernelBenchHard（FP8 GEMM、KDA CUTLASS、Paged Attention、TopK Bitonic、Sonic MoE、W4A16 GEMM）；模型覆盖 Claude、GPT、Gemini、GLM、Kimi、DeepSeek、Grok、Qwen 等近 20 个前沿模型。它的核心特色是审计制：成绩要过 sequential idle-GPU 重跑复核加逐会话的 reward hack / 数据污染 / 规则泄露审查，每个会话被标成 pass / wrong / build / slow / cut / flag 六种状态之一，flag 即审计拒绝。截至 2026-12-17，榜面累计 238 个审计会话，其中 14 个因作弊被剔除。

再往下是几个补充角色：ByteDance 的 **CUDA-L2**（随 CUDA-Agent 发布的 KernelBench 升级版基准）；gpu-mode 社区的 **KernelBot / reference-kernels**（远端真卡评测 + 排行榜，办过 AMD/NVIDIA 百万美金赛与 NVFP4 专项）；论文阶段的 **KuiperBench**（论证正确性验证是 KernelBench 之后的下一个前沿）与 **KernelBenchX / Phi-Bench**（变体与 LLM-infra 任务扩展）。

kernelbench.com 与 Stanford KernelBench **同名不同物**：前者是大模型在生产级任务上的竞技场，后者是教学-研究基准，题目、口径与审计严格度都不一样。

### 2. agentic 流水线（单次生成 + 迭代检验）

这条路线的分工：模型负责写，「编译→验证→剖析→修」交给外部循环。

**CUDA-Agent**（ByteDance + 清华 SIA，1.3k+ star）是这条路线此前最完整的开源代表，官方定位是「已知首个在高性能 CUDA kernel 生成上超过 Claude Opus-4.6 与 Gemini 3 Pro 的 RL 训练模型」，在 KernelBench 全难度段持续优于 torch.compile 基线，最难用例收益最大。开源范围覆盖整套工程。训练集 CUDA-Agent-Ops-6K 有 6000 样本，构造管线是从 torch 与 transformers 收集参考算子，LLM 组合成融合任务，再用规则过滤：必须 eager 与 torch.compile 都正确执行、去随机与退化输出、控制运行时区间、剔除与 KernelBench 高相似的样本防污染。标准工作区 agent_workdir 里，`SKILL.md` 约束 agent 的工作流与优化规则，`verification.py` 管正确性对拍，`profiling.py` 管与基线及 torch.compile 的性能对比。三部分合成完整循环：生成 kernel，编译，验证，剖析，再迭代。

**KDA**（Kernel Design Agents，NVIDIA NVlabs，2026-12 开源）是这条路线当前的重量级样本，出身 MLSys 2026 FlashInfer 竞赛的纯 agent 方案（Full-Agent tracks MoE 第一、DSA 第二、GDN 第三，技术报告出自 MIT HAN Lab）。与 CUDA-Agent 把「生成→检验」装进单模型工作区不同，KDA 把生成端做成可替换件：五种 kernel 语言（CUDA C++ / CuTe DSL / Triton / TileLang / TIRx）、多种工作流、模型随便换；系统固定下来的是验收链——任务定义（task.toml 与 TASK.md / baseline.py / eval.py 或 trace.json，可选 holdout.py 私有检查与 manifest.json 数据清单，外部数据用 SHA-256 固定版本）、GPU broker（agent 跑在无 GPU 的容器里，按快照提交测量任务）、五阶段独立 judge（静态检查 → smoke → 公开+压力 → 私有 holdout → 隔离计时后换输入重放 CUDA Graph）。成果自报两个口径：Kimi Delta Attention 单算子在 B300 上对 FlashKDA forward 拿六负载几何平均 2.96×；Muse Spark Open Kernel Challenge serving track 的完整方案在 8×H200 上达原版 SGLang 4.42× 吞吐。官方博客专门复盘了五种「高分但错误」的实现与对应防线，见第四节。

其余代表：**KernelAgent**（多 agent + 硬件性能信号循环，面向 Triton，公开材料以演示为主）；直接用通用 coding agent（Claude Code / Codex CLI 等）写 kernel，这是 kernelbench.com 榜单的主体；**Databricks** 公开了内部系统的 agentic 生成 + 严格验证配方，算工程侧背书。

这套人工流程 [CUDA 调试实战](../02_cuda/18_cuda_debugging.md) 里手搓过，agentic 流水线做的是把整个过程自动化。

### 3. RL 训练专用模型（把「写 kernel」训成模型能力）

与 agentic 路线把检验放在模型外部不同，RL 路线直接把「生成→检验→修」压进模型权重，推理时不再依赖外部验证循环。代价是需要可验证的奖励信号（编译通过 + 正确性 + 加速），这恰好是 CUDA kernel 天然具备的。

**Kevin-32B**（Cognition × Stanford）是把这件事做成公开可复现的代表，名字取自 K(ernel D)evin：QwQ-32B 底座，GRPO 多轮 RL，训练集只取 KernelBench Level 1–2 中的 180 题、留出 20 题。它做了两个关键设计。一是多轮轨迹里 mask 掉模型思考链，推理模型的长 CoT 会让轨迹在几轮内膨胀到 50–100k token，改为让模型生成简短总结带入下一轮。二是把细化过程建模成 MDP，奖励取当前与后续 kernel 得分的折扣和，而不是给整条轨迹打一个总分，每个细化步骤都成为独立训练样本。效果（自报）：8 步细化后 65% 的尝试正确、89% 的任务至少解出一题（o4-mini 53%、o3 51%），best@16 加速 1.41×；Level 2 融合算子上优势最大，avg@16 正确率 48%（o4-mini 9.6%）。论文口径：正确率 56%→82%、平均加速 0.53×→1.10×、78% 的 best-attempt kernel 快于基线。

它还贡献了两条 RL 工程经验。一是 reward hack 的三种形态（抄 PyTorch 参考实现、try-except 里回退 PyTorch、直接继承参考实现类）靠格式检查压住：响应里用了 PyTorch 函数或没有 CUDA kernel 就给 0 分。二是训练 35–40 步后模型输出开始崩坏，前兆是思考链不再以「Okay」开头的比例升高（Not Okay Ratio），用 Dr. GRPO 长度归一加激进梯度裁剪可以把崩坏推迟到 100 步后。他们还顺手修了 KernelBench 评测器两个 bug：部分任务张量太小，量的是 launch 开销而非执行时间；被测 kernel 若复用参考实现的输出张量，只算一部分也能过对拍。修法是先跑被测 kernel、再跑参考实现。

其余代表：**kernelbench-tinker**（ScalingIntelligence 官方的 Tinker ↔ KernelBench RL 接入：策略模型生成 kernel，Modal 云 GPU 评测，结果转 RL 奖励）；**ttt-kernel**（test-time 在线 RL 提升性能，探索阶段）。

### 4. 进化搜索（种群演化绕开局部最优）

**Sakana AI CUDA Engineer**（2025-02）是这条路线的第一个出圈作品，也是第一节那次翻车的主角。翻车的直接后果是修复性复现的出现：**EvoEngineer** 堵住作弊通道后重跑进化搜索，确认进化法本身真实有效、中位数加速稳健。Sakana 自己的框架后续是 **ShinkaEvolve**（框架级项目，不限于 kernel 任务）。

目前最强的公开结果来自 **AlphaEvolve**（DeepMind，Gemini 驱动的算法进化 agent）：4×4 复矩阵乘法只用 48 次乘法，打破 Strassen 算法保持 56 年的纪录；给 Gemini 训练用的关键矩阵乘 kernel tiling 优化 +23%，折合约占整体训练计算量的 1%。训练是复利生意，这 1% 会滚动放大。

进化路线与 RL 的分野：进化搜索优化的是代码种群（每代淘汰/变异），RL 优化的是模型权重；前者适合单点深挖（AlphaEvolve 的数学级突破），后者适合把能力泛化到分布内的新任务（Kevin-32B）。

## 三、NVIDIA 的官方动作

NVIDIA 自己也在把这条赛道正规化，五个动作：

1. **GTC 2026 专设 session**（S81653「LLM-Generated CUDA Kernels: Are We There Yet?」）：官方给出的现状评估是 LLM 能生成功能正确的 kernel，生成**高性能**的 kernel 仍困难；
2. **开发者博客给出可复现配方**：用 DeepSeek-R1 加推理时缩放自动生成 GPU kernel。做法不是训自研模型，而是拿开源推理模型加 test-time scaling；
3. **[SOL-ExecBench 基准](https://github.com/NVIDIA/SOL-ExecBench)**：235 个生产级 CUDA kernel（取自 HuggingFace 上 124 个生产与新兴模型的推理代码，含 DeepSeek、Qwen、Gemma、Kimi），按 speed-of-light 口径在真卡上打分；
4. **MLSys 2026 FlashInfer AI Kernel Generation Contest（NVIDIA track）**：手写或 AI agent 生成 LLM 算子 kernel 的正式赛事；
5. **KDA 正式开源**（[NVlabs/kda](https://github.com/NVlabs/kda)）：上一条竞赛里出圈的 agent 方案工程化为开源项目，任务定义、GPU broker、五阶段 judge、Engine to Kernel / Kernel to Engine 双向回灌全套公开，另设 Kernel Wishlist 接收 B200/B300 优化请求（官方称每周交付 1–3 个高需求 kernel）。

配套的社区动作：[flagos-ai/awesome-LLM-driven-kernel-generation](https://github.com/flagos-ai/awesome-LLM-driven-kernel-generation) 维护这条线的文献与项目清单。

## 四、正确性验证

![生成 kernel 的验证流水线：AI 生成 → 编译（nvcc -lineinfo）→ 正确性对拍（CPU double 参考）→ sanitizer 四工具（越界/race/未初始化/同步）→ 基准计时（防作弊审计）](img/ai-kernel-03-verify-pipeline.png)

2026 年的共识正在从「能不能写」转向「能不能保证对」：

- kernelbench.com 的审计机制（sequential idle-GPU regrade + 逐次 reward-hack/污染/规则泄露审查，238 会话剔除 14 个）是目前公开实践里最完整的一套；
- KDA（NVlabs/kda）把这层验证做成了系统：五阶段 judge 先排错再计时，计时后还要换输入重放同一张 CUDA Graph，防预热缓存答案。官方博客复盘了五种「高分但错误」的实现——常数替代归一化（利用随机输入服从高斯分布，3.74× 修正后剩 2.48×）、硬编码序列边界（holdout 未覆盖动态 offset 路径）、截断历史状态（检查阈值刚好过弱衰减随机数据）、极端数值下溢（随机测试最深约 52 bits，真实数据 p99 约 600 bits，分母下溢出 NaN）、FP16 查表精度不足（真实 gate 动态范围超 FP16）——每类对应一个测试设计缺口，六道验收闸逐一对着补：动态 salt 与分布 holdout（每次评分换随机种子）、严格输入规格（可按 shape 特化但每个合法输入都要对）、CUDA Graph 换输入重放、极端衰减等压力探针、逐元素误差上限（废掉「99.9% 元素在 5e-2 内」式宽松统计门）、真实端到端 trace 重放且评测器隔离在 agent 容器外；
- [CUDA 调试实战](../02_cuda/18_cuda_debugging.md)的 compute-sanitizer 四工具（memcheck/racecheck/initcheck/synccheck）就是这套审计的工具层：AI 生成的 kernel 与人写的 kernel 过同一套检验。

落到操作上：任何 AI 生成的 kernel，上线前过一遍 `compute-sanitizer` 全家桶，加上与参考实现的对拍；这一步的成本远低于静默错误。

## 五、跨项目数字不可直读

![跨项目数字不可直读：Kevin-32B 的 1.10×（KernelBench L1–2、对 PyTorch eager 参考实现）、CUDA-Agent 的 SOTA（KernelBench 全难度段、对 torch.compile）、AlphaEvolve 的 +23%（已调优生产 kernel 的 tiling 再提速）——三套坐标，互不可比；数字均为各项目自报](img/ai-kernel-04-caliber.png)

三条原因：基准不同（KernelBench L1-4 / CUDA-L2 / Phi-Bench / kernelbench.com 的任务集互不相同）；硬件不同（A100/H100/H200/B200/RTX PRO 6000）；基线定义不同（PyTorch eager / torch.compile / cuBLAS /「已审计的最好成绩」）。Kevin-32B 的 1.10×、CUDA-Agent 的「SOTA」、AlphaEvolve 的 +23%，分属三种完全不同的口径。本文所有数字均为各项目自报、未复现；引用任何一组数字前，先确认它的基准与基线。

分层报告是解药之一。KDA 的结果没有只报一个数：单算子六负载几何平均 2.96×（B300）、完整 serving 方案 4.42×（8×H200，对原版 SGLang）、两个 SGLang merged PR 的端到端改善 9.16% 与 2.11%，三层口径分开报——kernel 加速回到真实 engine 后被其他计算和通信稀释了多少，读者自己能算。

## 六、与本仓的衔接

- [GEMM 优化阶梯](../02_cuda/25_gemm_optimization_ladder.md)：AI 生成 kernel 的评测语义锚，「正确 + 更快」的参考实现与对拍方法；
- [Triton 入门](../02_cuda/27_triton_intro_vs_cuda.md)：Triton 是 AI 生成 kernel 最常用的目标语言（TritonForge、KernelAgent 都生成 Triton），手写 Triton 的经验因此是评估 AI 产出的前置；
- [CUDA 调试实战](../02_cuda/18_cuda_debugging.md)：sanitizer 验证流程是 AI 生成 kernel 的正确性底座；
- [launch、occupancy、overlap：什么时候手写 kernel，什么时候交给编译器](01_kernel-compiler-megakernel.md)：AI 生成 kernel 落在「手写 vs 编译器」之外的第四选项，描述语义，让 agent/搜索/RL 产出实现；
- [KDA 源码深拆：agent 写 CUDA kernel，验收怎么过](07_kda-kernel-design-agents.md)：本文「验证是命门」结论的工程化实现——任务隔离、五阶段 judge、五种高分捷径与六道闸，全部对照 NVlabs/kda 源码（HEAD `4917330`）。

## 参考与链接

- 基准与竞技场：[ScalingIntelligence/KernelBench](https://github.com/ScalingIntelligence/KernelBench) · [Stanford 博客](https://scalingintelligence.stanford.edu/blogs/kernelbench) · [kernelbench.com](https://kernelbench.com) · [gpu-mode/reference-kernels](https://github.com/gpu-mode/reference-kernels)
- RL 路线：[Kevin-32B（Cognition 博客）](https://cognition.com/blog/kevin-32b) · [Kevin 论文](https://arxiv.org/abs/2507.11948) · [kernelbench-tinker](https://github.com/ScalingIntelligence/kernelbench-tinker) · [BytedTsinghua-SIA/CUDA-Agent](https://github.com/BytedTsinghua-SIA/CUDA-Agent)
- 进化路线：[Sakana AI CUDA Engineer 宣示](https://x.com/SakanaAILabs/status/1892992938013270019) · [翻车报道（Hackster）](https://www.hackster.io/news/sakana-ai-claims-its-ai-cuda-engineer-can-deliver-10-100x-performance-gains-over-plain-pytorch-a04f1eecc91c) · [EvoEngineer](https://arxiv.org/abs/2510.03760) · [AlphaEvolve（DeepMind 博客）](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms) · [AlphaEvolve 论文](https://arxiv.org/abs/2506.13131)
- NVIDIA 官方：[GTC 2026 S81653「LLM-Generated CUDA Kernels: Are We There Yet?」](https://www.nvidia.com/en-us/on-demand/session/gtc26-s81653) · [Automating GPU Kernel Generation with DeepSeek-R1 and Inference-Time Scaling（NVIDIA 博客）](https://developer.nvidia.com/blog/automating-gpu-kernel-generation-with-deepseek-r1-and-inference-time-scaling) · [NVIDIA/SOL-ExecBench](https://github.com/NVIDIA/SOL-ExecBench) · [MLSys 2026 FlashInfer AI Kernel Generation Contest](https://mlsys26.flashinfer.ai)
- KDA：[NVlabs/kda](https://github.com/NVlabs/kda) · [项目主页与官方博客](https://nvlabs.github.io/kda/) · [竞赛技术报告（MIT HAN Lab Kernel Mafia）](https://github.com/mit-han-lab/mlsys2026-flashinfer-contest/blob/main/docs/HAN_Lab_Kernel_Mafia_Technical_Report.pdf)
- 综述与前沿：[IJCAI 2026 综述](https://www.ijcai.org/proceedings/2026/895) · [flagos-ai/awesome-LLM-driven-kernel-generation](https://github.com/flagos-ai/awesome-LLM-driven-kernel-generation) · [KuiperBench](https://mtzguido.github.io/pubs/kuiperbench.pdf) · [Simon Guo：Towards Automated GPU Kernel Generation](https://simonguo.tech/blog/2025-10-automated-gpu-kernels.html)

# 模型优化技术

在推理成本结构中，**decode 阶段通常占端到端时间的 70–90%**，其瓶颈既来自模型本身的参数量与计算量，也来自自回归生成每步只出 1 个 token 的串行约束。模型优化沿四条路径展开：一是**从模型下手**，通过量化、稀疏、剪枝、蒸馏压缩权重与激活，降低单步成本；二是**从解码协议下手**，通过投机解码、MTP 等机制让一次前向产出多个 token，放大每步收益；三是**从系统下手**，显存装不下时以分层存储与逐位复刻把大模型塞进消费级 GPU；四是**从架构下手**，不动参数量与解码协议，用共享权重的循环结构换计算深度。本目录收录这四条路径上具代表性的技术方案与工具链。

## 1. 投机解码：突破自回归串行瓶颈

投机解码（Speculative Decoding）以"小模型草拟、大模型验证"的方式，把 decode 阶段从"一次一个 token"变成"一次 K 个 token"，在接受率 α 足够高时可将 decode 延迟降低 2–3 倍。

- **[图解投机解码](01_illustrated-speculative-decoding.md)**：核心机制（草拟-验证状态机）、算法家族（N-gram / Draft Model 经典范式 / Medusa / EAGLE / ReDrafter）、系统实现（vLLM 集成）、接受率 α 与小大模型耗时比 ρ 的性能模型，以及接受率评测方法

关键符号速查：$K$（草拟步长）/ $E[A]$（接受前缀期望长度）/ $\alpha = E[A]/K$（接受率）/ $\rho = t_\text{small}/t_\text{large}$（耗时比）。

### 1.1 MTP：另一种加速路径

投机解码依赖外部 draft model 提供候选 token。MTP（Multi-Token Prediction）走了一条不同的路——在训练阶段就为模型植入预测未来 N 个 token 的能力，推理时用内置预测头替代独立 draft model，在单次 forward 中同时完成草拟与验证。

- **[MTP 深度解析：把投机能力训进模型里](02_mtp-multi-token-prediction.md)**：训练架构（MTP 模块的级联设计、loss 单独权重 λ=0.3→0.1、11-14B 参数代价）、推理机制（self-speculation、与因果注意力的兼容、接受率影响因素）、与投机解码的多维对比（forward 次数、灵活性、适用场景）、vLLM 工程实现（`deepseek_mtp` 专用方法与 V4 架构细节）

**选型速记**：模型发布者（训练了模型）→ MTP；推理服务方（使用他人模型）→ 投机解码。

### 1.2 块扩散投机解码：DFlash

投机解码的剩余瓶颈在草稿侧——草稿模型本身仍是自回归串行。DFlash 用"块扩散"把草稿也并行化：块内位置以 mask token 占位、一次前向预测整块，再注入目标模型中间表示做条件，配合 rejection sampling 保持无损。

- **[DFlash 2 块扩散投机解码技术详解](03_dflash-block-diffusion-speculative-decoding.md)**：DFlash 1 的块扩散架构（噪声嵌入 + 上下文注入 + 块内因果注意力）与两个结构性缺口（选择余量、块尾衰减），DFlash 2 的路径选择器（低秩双线性打分 + 完全并行游走）与双抽头动态深度卷积，基于官方仓库源码的行号级分析，四引擎（SGLang / vLLM / llama.cpp / oMLX）接入配置与吞吐实测

### 1.3 无历史投机解码：DLite

Agent 负载的上下文持续增长，draft 模型自己维护历史既拖低接受长度，又增加 KV cache 开销。DLite 把历史建模留给 target，draft 只消费 target hidden states 做局部预测；draft 侧不保留历史 KV cache。

- **[draft 不再重建历史：DLite 的 history-free 投机解码](04_dlite-history-free-speculative-decoding.md)**：Agent 负载下投机解码的失效机制（接受长度掉约 80%、KV cache 占 10–20% 延迟）、history-free 并行 backbone + 低秩顺序头、两阶段 teacher 训练，以及论文 Table 1/4/5 与两组加速实测的设计边界。

## 2. 量化基础：格式、粒度与算法

量化是"最便宜的优化"——不改结构、不需重训，只降位宽。但 FP8 格式本身怎么设计、量化的粒度如何影响精度、权重量化和 KV Cache 量化为何难度不同——是选型前必须理解的基础。

- **[推理量化技术基础：FP8、INT8 与 FP4](05_inference_quantization.md)**：E4M3 vs E5M2 的分工、四种量化粒度（per-tensor/per-channel/per-token/per-group）、权重量化 vs 激活量化 vs KV Cache 量化的难度差异、三种权重量化算法对比（SmoothQuant 迁移难度、AWQ 保护重要通道、GPTQ 逐列误差补偿）

## 3. 模型压缩工具链：NVIDIA ModelOpt

面向生产部署的一站式压缩工具包，覆盖从 Hugging Face / PyTorch / ONNX 模型导入到 TensorRT-LLM / vLLM 部署的完整链路。

- **[NVIDIA Model Optimizer 技术详解](06_nvidia_model_optimizer.md)**：量化（FP8 / INT8 / INT4 / Blackwell NVFP4，内置 SmoothQuant / AWQ / SVDQuant / AutoQuantize）、2:4 结构化稀疏（SparseGPT / ASP）、剪枝、蒸馏，以及与 TensorRT-LLM / vLLM 的部署集成

## 4. 显存不够时的系统方法：vLLM-Moet

量化之外还有一条系统层的路：把「装不下」拆成权重、缓存、带宽三个子问题逐个压缩。vLLM-Moet 在消费级 Blackwell 上把这套方法做成了完整开源栈，其验证纪律（位精确门、配对基准、fail-closed）与量化选型同样值得复用。

- **[显存不够时系统怎么办：vLLM-Moet 把 753B MoE 塞进消费级 GPU 的方法栈](07_vllm-moet-moe-on-consumer-gpus.md)**：e2m1→2-bit 专家平面与 FP4 热池、宿主三级存储与步内重放原语、CUDA 图内 CPU 专家握手（AVX-512 位精确复刻 MMA 舍入）、trellis-kv 4-bit KV 与 NUMA 冷数据下沉、PCIe 自写集合通信；性能数字全部标注自报口径并附折扣清单，断言逐条核对行号（2026-12-22）

## 5. 选型思路

几条路径并非互斥，实际落地常组合使用：

| 目标                 | 优先路径                    | 可叠加技术                     |
| -------------------- | --------------------------- | ------------------------------ |
| 降低单卡显存占用     | 量化（INT8 / INT4 / FP8）   | + 2:4 稀疏、权重蒸馏           |
| 提升吞吐（tokens/s） | 投机解码（vanilla / EAGLE） | + Continuous Batching、PD 分离 |
| 降低端到端延迟       | 投机解码 + FP8 量化         | + CUDA Graphs、TensorRT-LLM    |
| 压缩模型部署体积     | 蒸馏 + INT4 量化            | + 结构化剪枝                   |
| 参数不变提升智能上限 | 循环深度（Loop）            | + KV 滑窗共享、算子融合        |

## 6. 架构改造：循环深度

压缩与解码协议之外，模型优化出现了第三条路：不动参数量、不动解码协议，把已有模型的中间层改成共享权重的循环结构，用每 token 多过的层数换智能上限。GLM-5.4 是首个在旗舰规模落地的案例，配套三项改动（门控渐进更新、KV 全局共享 + 滑窗独立、稀疏注意力索引复用）把多一轮循环的显存、检索、输出三笔额外成本分别压平。

- **[Loop Transformer：当「多想一轮」的边际成本趋近零——智谱 GLM-5.4 机制与成本拆解](08_loop-transformer-glm54.md)**：GLM-5.4 发布文与官方英文博客逐段核对——改造路线为何绕开「从头训不如不共享」的七年包袱、三项工程改动的机制与代价、30B 同参数对照的两个发现（输出长度降 10–14%）、与 MoE 的「少算/深算」对照，以及权重开源前的七条适用边界

> 相关阅读：KV Cache 层面的优化参见 [KV Cache 压缩技术](../kv_cache/01_concepts/06_compression/01_kv_cache_compression.md)；CUDA Graph 层面的解码优化参见 [vLLM CUDA Graphs 深度解析](../vllm/module_analysis/04_cuda_graph_deep_dive.md)。
>
> 联动导航：结合 [`../memory_calc/`](../memory_calc/README.md) 做压缩后的显存重算，用 [`../cost_analysis/`](../cost_analysis/README.md) 验证量化 / 投机带来的单位 token 成本变化，在 [`../reference_design/`](../reference_design/README.md) 下进行整体架构权衡。

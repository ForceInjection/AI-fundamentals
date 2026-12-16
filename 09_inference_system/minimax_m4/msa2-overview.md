# MiniMax Sparse Attention 2（MSA2）全解：架构、训练与推理系统

> **元信息**：本文整合三个同源口径写成——MSA2 论文 [arXiv:2612.07395v1](https://arxiv.org/abs/2612.07395)（2026-12-04，本地归档 [papers/msa2-2612.07395.pdf](papers/msa2-2612.07395.pdf)，关键参数与消融已抽样核对）、MiniMax 官方公众号设计自述（Xunhao.Lai，2026-12-15，[原文链接](https://mp.weixin.qq.com/s/gtyUV1xXc3Cbj39qs7gCFQ)）、MiniMax-M4 技术报告 78 页（口径基准见 [M4 报告精读](minimax-m4-report.md)）。分析日期 2026-12-15。全文数字均为 MiniMax 厂商口径，未复现；论文与公众号口径不一致处逐处标注。

## 结论先行

MSA2 是 MiniMax-M4（2.74T 总参 MoE，1M 上下文）**每一层 attention 使用的稀疏注意力架构**，是 MSA v1（驱动 MiniMax-M3）的全面重设计。它保留了 MSA 的两分支结构——轻量 **Indexer** 打分选块 + **Main Branch** 对选中的 KV 块做精确注意力——但两条分支围绕三个硬件瓶颈重新设计：矩阵算术强度（决定块粒度）、特殊函数单元（SFU）吞吐（低精度下 softmax 指数成为瓶颈）、计算/通信/访存的编排。配套两套系统组件：**MagiSparse**（训练侧 CP 框架）与 **MFlashKV**（推理侧 KV 卸载到 SSD，见 [mflashkv-paper.md](mflashkv-paper.md)）；公众号另首次公开 **Tree-MSA**（Agent RL 轨迹前缀树训练，暂未见论文）。

架构速查：

| 项目                 | MSA（v1，M3）        | MSA2（M4）                          |
| -------------------- | -------------------- | ------------------------------------ |
| 主分支               | GQA，组内精确注意力  | Shared-KV MQA：128 query 头共享 1 个 KV 向量 |
| 共享向量             | —                    | 256 维 = 64 维 RoPE + 192 维非旋转；K 用全 256，V 只取 192 |
| KV 块大小 B          | 128（大块少选）      | 16（小块多选）                       |
| 每 query 选块数 k    | —                    | 128 块 = 2,048 token 预算            |
| Indexer              | 1 组 1 个 query 头   | 16 query 头共享 1 key 头（d=128），FP4 矩阵乘 + FP16 Max 打分 |
| 索引键               | token 级缓存         | Softmax Pool 4:1 压缩                |
| Lookahead            | 无                   | 提前 2 层（MoE 前切入）              |
| kernel（vs MSA）     | —                    | BF16 前向 3.98× / 反向 1.54×；FP8 prefill 4.48× / decode 8.00× |

## 一、为什么重设计：MSA v1 的四个规模瓶颈

MSA v1 是基于 GQA 的两分支块稀疏注意力（驱动 MiniMax-M3）：Index 分支每组一个索引 query 头，对 128-token 的块按「索引 logit 最大值」打分选 Top-k，Main 分支对选中块做精确注意力；Index 分支用 KL 损失对齐组平均的 Main 分支分布、输入从主干 detach。放大到更长上下文与更大 batch 后暴露四个瓶颈（论文 §2.1）：

1. **组太小填不满 MMA tile**：G=16 时每个 KV 位置只有 16 个 query 头，头维度撑不起矩阵单元 tile；MSA 用 KV-outer kernel（跨位置聚合 query）绕开，代价是必须用 128 的大块维持算术强度；
2. **多 KV 头 + K/V 分离 → KV cache 占用大**；
3. **Indexer 仍在 token 级扫描全历史**（点积与索引键缓存），长上下文下成为计算与访存主瓶颈；
4. **索引打分与选中块加载都在每层关键路径上**，decode 阶段一旦把 KV 卸出显存，传输延迟直接暴露。

公众号版本把前三条归为更一般的五条硬件约束（补两条：片上缓存容量、反向梯度原子累加），作为全部设计决策的推导起点。

## 二、Main Branch：Shared-KV MQA

每个 token 只缓存一个 256 维向量 c_j，同时充当 key 与 value。RoPE 只施加在 64 维上，把 c_j 切成旋转/非旋转两段：**key 用完整 256 维，value 只取未旋转的 192 维**（论文式 2）。选块集合确定后，128 个 query 头对同一 token 集合做精确 softmax 注意力（式 3）。

三个设计依据（论文 §3.1，公众号叙事互相印证）：

- **算术强度**：MQA 组尺寸 G=128 使每份 KV 读摊到 128 个 query 头的矩阵计算，计算强度正比于 Q/KV 头数比——这让 kernel 从 KV-outer 回到 **Q-outer**（按 query 并行），从而允许 16 的细粒度块；
- **SFU 掩盖**：head dim 增大不增加指数调用次数，却线性增加矩阵计算量——256 维给 softmax 留出被流水线掩盖的余量；但反向的片上缓冲随 head dim 膨胀会迫使 tile 变小，256 是平衡点（论文有 d_v 256 vs 192 的消融，Table 2：更窄的 value 向量质量几乎无损）；
- **数值安全**：旋转后的 Key 直接当 Value、输出端逆旋转，在 BF16/FP8 下放大舍入误差——只取未旋转的 192 维避开这个问题，顺带把 V 投影与输出投影各砍掉 1/4。

## 三、Index Branch：多头 Indexer 与「去 softmax」的打分

Indexer 有 16 个索引 query 头、共享 1 个索引 key 头（d=128）。在 2 层 lookahead 下，第 n 层的 Index 分支读取第 n−2 层 attention 之后、MoE 之前的残差流（前两层读自身输入）。

**打分**：一个可学习的 per-layer probe query 把每 4 个连续索引 key 压缩成 1 个（权重为 probe 与各 key 的 softmax 注意力），块得分取「16 个索引头 × 压缩键」上的最大 logit，全程 FP16——**只用低精度矩阵乘与 Max 归约，没有任何 exp**。为什么不用 softmax 打分：SFU 吞吐在低精度下成为瓶颈，且索引打分没有矩阵计算可以掩盖它；Max 归约彻底绕开（论文附录 C 还评估了「learned LSE 估计器」备选方案）。

**跨头可比性**：Max 跨头取最大要求各头 logits 在同一数值基准上，否则个别头会主导。MSA2 在训练的 KL 对齐中约束各头 logits 对齐统一基准与尺度——推理期零开销。

**4:1 压缩**把索引键 cache 与打分成本各降 4 倍；加上 Softmax Pool 的窗口划分，候选块 ID 在 1M 上下文下恰好 65,536 个、塞进 16-bit，Top-k 把 16-bit 保序分数与块 ID 打包成 32-bit key 用原生指令比较。论文附录 F 分析压缩 Indexer 的行为，附录 E 对比 Average Pool 与 Softmax Pool，附录 G 给出 K-Means 聚类备选。

## 四、Lookahead 与 KV Offload

推理引擎把完整 KV Cache 从 HBM 卸载到内存/SSD（[MFlashKV](mflashkv-paper.md)），按需只拉回选中块。层内串行执行会让「Indexer 打分 → 等 KV → 算 attention」全在关键路径。**2 层 lookahead**（第 n 层 Indexer 读第 n−2 层 attention 后、MoE 前的残差）是权衡点：提前 1 层会与本层 attention 抢算力且只剩 MoE 半层窗口；提前更多层净掩盖窗口不增还伤能力。这样 Indexer 计算落进第 n−1 层 MoE 的 EP 通信空隙，KV 预取异步藏进后续 attention/MoE 窗口。

16-token 块在 FP8 KV 下恰好 4 KB，对齐 SSD 物理页——MFlashKV 的页对齐布局与缓存分配以此为公共单元（详见 [mflashkv-paper.md](mflashkv-paper.md)）。论文附录 A 从 prefix-cache 命中动力学推导 KV 预算，附录 D 探索跨层/跨 query 的索引复用。

一个工程口径：**lookahead 与索引键压缩都可以在训练中途引入**，短暂 continual pre-training 后快速恢复完整长上下文能力——不必从头训练。

## 五、kernel 与推理实测

论文 §4.2：前反向 kernel 都通过片上 Sparse Gather 把离散逻辑块拼成连续计算分块，**稀疏选择粒度与矩阵计算粒度解耦**；forward 流水线把一个 KV tile 的 softmax 与相邻 tile 的 QKᵀ/PV 累加重叠，中间分数与权重留在片上，全部选中 tile 处理完后统一归一化输出。

实测（论文 Figure 13，对比 QSA、GLM 等实现）：**BF16 前向 3.98×、反向 1.54× 于 MSA；FP8 prefill 4.48×、decode 8.00× 于 MSA**——公众号补充：推理算子来自 FlashInfer、训练算子来自 cuDNN，均为同类方法中最高效率。

## 六、MagiSparse：训练侧 CP 框架

稀疏注意力省了计算量，但训练 CP（context parallel）下完整 KV 仍然存在：朴素 all-gather CP 不省 KV 通信量，且 Indexer 的二次方计算负载不均。MagiSparse（论文 §4.3）是通用组件——MSA1/MSA2 乃至其他 Sparse Attention 都能用。

- **CP dispatch**：两个均衡目标（token 数、二次方计算负载）+ 一个通信目标。非通信瓶颈用 MagiAttention 式 min-heap LPT solver；通信瓶颈用 hierarchy solver——中等长度 document 约束在高速互联域内、超长 document 连续大块切给相邻节点。同等负载均衡下跨机通信量比 min-heap 低 66%（公众号 4 机×2 卡示例口径）。
- **fragment_indices**：dispatch 后单 rank 持有同一 document 的多个不相邻 chunk 并共享 KV prefix，`cu_seqlen` 表达不了重叠区间——引入 fragment_indices 记录共享 KV 起点，kernel 重定向 KV 区间并还原逻辑前缀长度以复用 bottom-right 因果掩码。
- **三种 KV 通信**：all-gather（最简、量最大）→ 按 varlen causal mask 的稀疏 all-to-all-v（省 68.7%，采用）→ 按实时 Top-k idx 并集 fetch（再省 10%，公众号口径，实现最难）。
- **3-stage hierarchical 通信**：跨机同轨去重 + 域内复制；机内网卡间发送量均衡；机内 copy engine、跨机 host RMA，少占计算资源。
- **调度**：MoE 负载不均时把 KL 提前到 MLP 空隙、Indexer 调进通信 bound 位置；512K 批次下每层 KV 通信量 −68.7%、剩余跨机流量再 −77.2%。

## 七、Tree-MSA：Agent RL 轨迹前缀树（博客口径，暂未入论文）

多轮 Agent RL 中同轨迹多轮调用共享长历史后分叉，无法合并成单条序列：**重分词**（黑盒 harness 走文本 API 切出不同 BPE token）、**上下文管理**（滑动窗口丢旧截图/折叠工具输出）、**重试与改写**。先做全前缀合并后，剩余序列仍有 **25%–83%** 的 token 跨分支重复。

Tree-MSA（公众号首次公开，MSA2 论文未含）把同轨迹分支合并成前缀树、树掩码隔离可见历史，公共前缀只算一次。三个关键设计：

1. **16-token block 对齐建树**：只有输入 token、预测 target、图片输入完全一致才合并——保证每分支的块划分与 Top-k 结果和独立训练完全一致；token 保留原路径逻辑 position id，反向梯度在共享前缀累加后与拆独立序列训练严格一致；
2. **Heavy-first DFS 打包**：超过 packing 上限时按子树总 token 数优先拆分，主干连续、短分支靠后，可见祖先通常只有 2–3 段（M=7 块示例比插入序少复制 2 个根块）；
3. **树掩码预编译**：按 Indexer 计算粒度把树掩码预编译成 Empty（跳过）/ Full（无掩码归约）/ Partial（bitmask 解码过滤）三类 tile——**选出的物理块下标直接传给原有主分支与 KL kernel，主分支算子零改动**。

CP 切分按每 query chunk 的可见祖先扫描量（Path Mask 真实扫描量 W(C)）降序分配：CP=16 真实场景最慢卡/均值从 **1.65 降到 1.05**，Indexer 耗时 **−40%**。效果：512K 真实打包序列（CP=64）上 Indexer 前向平均 **3.09×**（重分词 4.41× / 上下文压缩 2.49× / 图片裁剪 1.71×）；M4（512K–1M）多 harness Agent RL 训练**单步 1.4×–2.5×**，收敛曲线一致。

## 八、口径与边界

1. **参数口径**：论文与 M4 技术报告均为 2.74T 总参 MoE；公众号称「3T 量级」——量级表述差异，以 2.74T 为准。MSA2 部署于 M4 每一层 attention（论文 Main contributions 明示）。
2. **Tree-MSA 仅博客口径**：论文未含，预计后续论文/技术报告版本收录；数字未第三方复现。
3. **全部数字为厂商口径**：kernel 倍数（vs MSA）、MagiSparse 通信降幅、Tree-MSA 加速均自报；第三方信源仅 SemiAnalysis InferenceX（见 [m4-deployment-stack.md](m4-deployment-stack.md)）。
4. **质量代价未量化**：Max 归约、KL 对齐、Heavy-first 拆分对模型效果的影响只在「收敛曲线一致」一句带过；论文附录 A-G 是唯一的质量侧材料（d_v 消融、压缩 Indexer 行为分析等）。
5. **开源栈门槛**：MSA2 kernel、索引器、MFlashKV I/O 引擎、FP8/FP4 QAT 全套为定制组件，通用框架短期只能低配复现（见 [MFlashKV 开源解析](mflashkv-open-source.md) 的开源范围边界：I/O 引擎 ✅，MSA2/planner/serving ❌）。

## 九、阅读路径

- 参数与设计链的核对基准：[M4 报告精读](minimax-m4-report.md)（78 页报告逐节精读，MSA2 设计链推演）
- 推理侧 KV 分层：[MFlashKV 论文解读](mflashkv-paper.md)、[MFlashKV 开源解析](mflashkv-open-source.md)、[与 memory-tiering 的路线对照](mflashkv-vs-tiering.md)
- 部署侧：[m4-deployment-stack.md](m4-deployment-stack.md)（五对策与硬件归属）
- 本系列对照：[25 手搓 GEMM 阶梯](../../02_gpu_programming/02_cuda/25_gemm_optimization_ladder.md)（稠密 fp32 阶梯，理解 MSA2 kernel 优化的前置直觉）、[10 Reduction](../../02_gpu_programming/02_cuda/10_reduction.md)

## 参考与链接

- 公众号原文：[MiniMax Sparse Attention 2：从硬件第一性原理到超长上下文训推与 Agent RL 系统](https://mp.weixin.qq.com/s/gtyUV1xXc3Cbj39qs7gCFQ)（Xunhao.Lai，2026-12-15）
- MSA2 论文：[arXiv:2612.07395](https://arxiv.org/abs/2612.07395)（v1，2026-12-04）· 本地归档 [papers/msa2-2612.07395.pdf](papers/msa2-2612.07395.pdf)
- MSA v1（MiniMax-M3）：Lai et al., 2026（论文引用，本仓未归档）
- 本目录：[M4 报告精读](minimax-m4-report.md) · [部署栈拆解](m4-deployment-stack.md) · [MFlashKV 论文解读](mflashkv-paper.md) · [MFlashKV 开源解析](mflashkv-open-source.md) · [路线对照](mflashkv-vs-tiering.md)

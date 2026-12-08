# MFlashKV 论文解读

> **元信息**：基于论文文本层全文通读（pdftotext 抽取 3,926 行，逐节数字复核；文本层读法用于消除读页面图像可能带来的数字误读）。论文：_MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving_，35 页，[papers/mflashkv-minimax.pdf](papers/mflashkv-minimax.pdf)（随开源仓库 docs/ 归档）。开源仓库 HEAD `d9abc9d`（2026-12-06）。全部性能数字为 MiniMax 厂商口径（自建测试床自测），本文未复现；论文全文对硬件中性、零厂商词。核对日期 2026-12-08。

## 〇、这份文件是什么

35 页技术报告，MiniMax 与北京大学、国科大署名，是 M4 报告的 **companion paper**：M4 报告 §3.3 只交代「实现列在 Zhenwu M890 与 Ascend 950DT supernodes 一节、支持 local or remote SSDs」，评估明确转给本文（原文：「Our companion paper, MFlashKV, further details the cache management policies, local and remote I/O protocols, and evaluation」）。论文全文对硬件完全中性：零厂商词，连 DOCA、UDMA、Hopper 都不出现，「NVIDIA」仅在相关工作里作为 GPUDirect Storage 的引文存在。

两份原文对硬件的说法分开核对：

| 维度          | NVIDIA 生态                                                             | 昇腾生态                                                        |
| ------------- | ----------------------------------------------------------------------- | --------------------------------------------------------------- |
| 开源发起端    | 跨节点：CUDA/RoCEv2（DOCA GPUNetIO、GPUDirect RDMA、Hopper+）           | 本机：AIV → UDMA → CPU URMA endpoint；跨主机发起端无代码        |
| 论文中的存在  | 评估协议与 CUDA 后端逐条对应，测试床硬件未标注（推断 NVIDIA，推断口径） | 全文未提及                                                      |
| M4 报告的存在 | 未单独提及                                                              | 实现列于 §3.3「Zhenwu M890 与 Ascend 950DT 超节点」，评估转本文 |
| 数字          | 下文全部评估（厂商口径）                                                | 无                                                              |

![论文 Figure 1：各稀疏注意力 serving 设计的每 token 速度与 KV 容量/放置对照——GPU HBM($220/GB)→Host DRAM($10-34/GB)→本地 SSD($1.25/GB)→disaggregated SSD pool($1.25/GB)，MFlashKV 以模型-存储协同设计达到 PB 级容量与 HBM 级速度](img/paper-fig01-cost-capacity.png)

_论文图源：Figure 1 · 原文第 1 页（papers/mflashkv-minimax.pdf）_

## 一、问题：三个观察

测试床为 MiniMax-M4（3T 级、68 层）加 DeepSWE coding-agent 真实 trace 回放（429 个会话、51,225 个请求，平均 prompt 114.4K token = 113.8K 历史 + 0.65K 新输入，平均输出 0.77K），KV 池为 4 节点 32 块 NVMe SSD 走 RoCEv2。动机部分给出三个量化观察：

**观察一：跨节点 SSD 抬高延迟与处理器占用，稀疏注意力的小随机读放大两者。** 4 KiB 读中位延迟本地 32.3μs、跨节点 65.6μs（§3 Table 1）；CPU 驱动 4 KiB 随机读，8 盘打满要 42.4 个等效 fio 核且吞吐不再涨（Figure 3b）；GPU 发起可到 28.2 MIOPS，但 BaM 式同步自旋会让线程在整次读期间占住算力，CoPilotIO 把轮询挪回 CPU 又只覆盖本地 PCIe。稀疏读还支付粒度税：每 token 256B 的条目要传整个 4 KiB 页，93.8% 字节浪费；16 块串行 802.1μs、打包 137.0μs，每块 50.1μs → 2.1μs。

**观察二：稀疏注意力把瓶颈转移给索引器。** 索引扫描 O(L²) 对注意力本身 O(Lk)；1M 上下文 decode 时索引器占每层时间 16%（bs2）→ 56%（bs64）→ 63%（bs128），append prefill 同样 17%→66%。HBM 足迹上，主 KV 卸载后索引键占每请求 KV 内存 53%–95%（FP4 量化后仍从 0.30GiB@64K 线性涨到 4.78GiB@1M）；朴素 4×AvgPool 不重训把 RULER-32K 多键检索从 81.8% 降至 28.2%。

**观察三：不训模型，看得越远越贵。** 直接采用早期选择：1-A/2-M/2-A 三个取点 miss 率 12.4%/16.0%/18.0%（最差层 47–54%），RULER-32K MK 降至 74.8/70.2/70.0；不纠正则损失精度、纠正则回到关键路径。解法的关键依据：早期隐状态在目标层归一化下与目标层输入余弦相似度 0.85–0.90，索引器可以学着从早期状态选准。

![论文 Figure 5：training-free lookahead 的两难。(a) 三个取点的选择遗漏率 CDF；(b) 不纠正不重训直接消费早期选择时 RULER-32K MK 降至 74.8/70.2/70.0](img/paper-fig05-lookahead-dilemma.png)

_论文图源：Figure 5 · 原文第 9 页（papers/mflashkv-minimax.pdf）_

背景数字（§2）：DeepSWE trace 中位会话占 5.48 GB；按 Little's law 两节点服务单元承载 1,700–4,000 个这类会话需要 9.4–21.9 TB，为 4 TB DRAM 的 2.4–5.5 倍；DRAM 单价约为 SSD 的 22 倍。

## 二、设计：一个时间预算，四件咬合的事

预算公式（§4.2）：A_ℓ = T^MoE_{ℓ−2} + T^layer_{ℓ−1}，充分调度为 T^sel ≤ T^MoE_{ℓ−2}、T^fetch ≤ T^layer_{ℓ−1}。预算只影响性能：注意力等一个就绪依赖，晚到的读只会延迟执行，从不丢弃已选块。

![论文 Figure 6：MFlashKV 架构与逐层 KV 读路径——serving GPU 三模块（lookahead 索引器/缓存规划器/GPU 驱动 I/O 引擎）与 disaggregated SSD pool，I/O 绕过远端 CPU 核](img/paper-fig06-architecture.png)

_论文图源：Figure 6 · 原文第 10 页（papers/mflashkv-minimax.pdf）_

1. **2 层 lookahead 索引器（§5.1–5.2，即 MSA2 的存储接口面）**。层 ℓ 的 Index Branch 对层 ℓ−2 的 pre-MoE 残差做 stop-gradient，用层 ℓ 自己的 RMSNorm 参数重归一化后投影出索引 Q/K：H_I=16 个索引查询头、单一共享索引键头 d_idx=128、k=128 块、exp-free 最大点积对 16-token 块打分。选出的 Top-k 就是注意力消费的最终读集，目标层重索引与纠正读在结构上消失。调度上索引器跑 side stream，恰好填 EP 专家并行时 MoE 块的 all-to-all 空隙；层 0–1 无两层前的来源（索引自己的输入、KV 留 HBM），层 2–5 借 4 个 dense 层做 lookahead（小批量有轻微读停滞）。prefill 不走 issue/finish 路径，直接在 HBM 里跑同一个选择器，并记录尾部 Top-k 供 decode 预热。

![论文 Figure 7：2 层 lookahead——层 ℓ 索引器重归一化层 ℓ−2 的 detached pre-MoE 残差，注意力直接消费 Top-k 集，KL 边仅训练期存在](img/paper-fig07-two-layer-lookahead.png)

_论文图源：Figure 7 · 原文第 12 页（papers/mflashkv-minimax.pdf）_

![论文 Figure 8：卸载层调度——层 ℓ 索引器与层 ℓ−2 的 MoE 块重叠，KV 读与层 ℓ−1 重叠并在层 ℓ attention 前完成；斜纹框为 all-to-all](img/paper-fig08-schedule.png)

_论文图源：Figure 8 · 原文第 13 页（papers/mflashkv-minimax.pdf）_

2. **SoftmaxPool 索引压缩（§5.3）**。可学习 probe 对每 4 个相邻索引键做 softmax 加权池化（公式 4），FP4 存储；16-token 块索引 4,096B → 288B（14.2×，对未池化 FP4 再 4×）。全量压缩索引常驻 HBM，选择过程不访问 SSD。
3. **页对齐共享 KV（§5.4）**。128 query 头共享一个 256 维存储向量：RoPE 只作用于前 64 维，后 192 维无旋转、直接复用为 value，不单独存储也不做逆旋转。FP8 下 16 token × 256B = 4,096B，恰为一个 SSD 页与一个 HBM 槽，选择、缓存、传输三方同一单位。

![论文 Figure 9：读路径上的一个 16-token 块——SoftmaxPool 池化索引从 HBM 选块，HBM miss 的已选块付出一次 4 KiB 读](img/paper-fig09-block-read-path.png)

_论文图源：Figure 9 · 原文第 15 页（papers/mflashkv-minimax.pdf）_

4. **全局 LRU 规划器 + GPU 驱动 I/O 引擎（§6–7）**。规划器三阶段 Resolve / Access / Emit（去重、命中搬热端并给 miss 占冷槽、产出块表与 miss 清单），256-slot 描述符冷热序避免指针追逐，generation 计数 O(1) 作废整条历史；三块表环形（一块执行、两块预规划）。全局池把最差层命中率 85.2%→89.3%（L64 达 92.9%，无限缓存上界 94.8%），忙碌层每步 3.1K 块（P99 4.3K），比隔离分区少 30%。I/O 引擎每队列对五段 RDMA 区域（SQ/CQ/暂存/两门铃），depth-256 队列 = 1 MiB 载荷 + 20 KiB SQ/CQ；issue 内核发「写 SQ 命令 → 8 字节读回 → 栅栏写门铃」的 RDMA 链后立即返回，finish 内核一条链读 CQE + 搬页 + 写 CQ 门铃；写路径复用同协议（载荷在链头）、FUA、低优先级独立队列。

![论文 Figure 10：四种 exact-LRU 池化范围与无限缓存的逐层命中率——全局池把最差层从 85.2% 提到 89.3%](img/paper-fig10-hit-rate.png)

_论文图源：Figure 10 · 原文第 16 页（papers/mflashkv-minimax.pdf）_

![论文 Figure 11：缓存预热——(a) 前 20 步命中率爬坡（稳态 91.5%）；(b) step-1 命中率对预加载量的曲线，Top-k union 512 MiB 达 84%](img/paper-fig11-warmup.png)

_论文图源：Figure 11 · 原文第 18 页（papers/mflashkv-minimax.pdf）_

架构上还有一条容易忽略的表述（§4.1）：**host DRAM 不是 KV 层**：存储端点只暴露注册过的 NVMe 队列、门铃与有界暂存槽；本地 SSD 也统一走 RDMA（经 RNIC loopback），KV 放置与消费 GPU 解耦。

## 三、评估复核（数字全部经文本层验证）

- **768 会话**（KV 尚可完整驻留 HBM）：MFlashKV 达全 HBM 吞吐的 99.3%（38.5K vs 38.8K tok/s），读停滞仅 1.7%；Janus 同盘停滞 23.4%；MFlashKV 对其 1.71× 吞吐、中位 TPOT 低 48.9%。
- **1,152 会话**（超出 HBM）：全 HBM 基线失效，吞吐降至 2.1K tok/s（逐出历史重算、prefill 饱和）；HiCache 从 host DRAM 复制 29.9 TB（每 rank 3.1 GB/s）维持 38.6K；MFlashKV 仅上升 20.3% TPOT 到 17.1ms，吞吐 47.6K（+23.6%），停滞 0.8%。
- **1,920 会话**（只有 SSD 能承载）：53.8K tok/s，停滞 0.2%；对 Janus 1.5–1.6× 吞吐、约一半中位 TPOT；完成 agent 轮次 70.0 vs 42.9 req/s（1.63×）。
- **Table 3**（≤25ms 中位 TPOT 下最高合格吞吐）：全 HBM 38.8 / HiCache 38.6 / MFlashKV(DRAM) 42.9 / Janus 无资格 / MFlashKV 53.8 K tok/s，即分别为其 1.25×、1.39×、1.39×；摘要的 1.5–1.8× 区间来自高负载点。
- **消融（§8.3）**：配额从 64K 降至 12K，读量涨 6× 而步时只涨 ≤1.7%（8K 时 7–8%、6K 时 18–24%、4K 时步时增至 3.8–5.6×）；fetch 调度消融里 MFlashKV 将 28–31ms 的选择+规划+读隐藏于计算之后、仅暴露 2.2–2.4ms（其中 KV 读 0.6–0.9ms），无 lookahead 时同工作在关键路径、步时 1.30×（64K）/1.59×（8K），Janus 1.37×/1.64×。Janus 慢的第二个原因：预测读约占其读字节 70%，与模型核并行执行拖慢注意力 1.5×、MoE 1.3×。

![论文 Figure 15：decode 步时分解（64K/8K 配额）——无 lookahead、0.5 层、Janus(d=1/d=2)、MFlashKV 的暴露索引/暴露 KV 读/其他开销/模型计算占比](img/paper-fig15-fetch-schedule.png)

_论文图源：Figure 15 · 原文第 25 页（papers/mflashkv-minimax.pdf）_

- **预热（§6.3）**：随机预热几乎无用（step-1 命中 18%）；32K recent KV 只有 49%；prefill 自身选择的 64-token union 把 step-1 命中翻倍到 74%（512K 以上仍 >71%），512-token union（512 MiB）达 84%/90% 基本抹平爬坡。设计取「最后 min(L_ext, 512) prompt token 的选择」（atomicMax 记录最后选中它的 token），整轮平均命中 81.6%→90.5%、decode 期 SSD 读减 25%，代价是每请求 512 MiB 的 GPU-to-GPU RDMA 且在取数窗口外完成。
- **I/O 微基准与扩展性（§8.5）**：单盘 64/192 批 = 单读的 2.1×/3.9×（64 读均摊 2.14μs/块，对比单读 65.6μs）；8 盘同 64 读/盘时批量 64→512、整批延迟 137.02→176.13μs，吞吐 6.1×（理想线性的 76%）；链式提交把 median 提交 55.26→16.22μs（3.4×）、整批 151.39→110.11μs（−27%）；推迟 finish 每层省 16.0–75.2μs（2.8–5.6%），估算全模型每步省 1.1–5.0ms（SSD 步时的 2.7–4.4%）；8 盘聚合带宽 7.92×（线性效率 99%）；1→32 GPU/SSD 对 P50/P99 仅 +6.6%/+4.4%（8 本地→32 跨节点 +1.6%/+1.2%）；520 万次调用零 I/O 错误、无超 5ms 服务时间。论文自己的限定原话：并发结果「demonstrate stable post-admission service latency, not linear sustained throughput or guaranteed model deadlines」。
- **固定批对照（§8.3 Figure 14）**：同批量下达全 HBM 的 95.1–97.5%；128 请求/rank 时 59.1K tok/s，比 MFlashKV(DRAM) 最好值（64 时 51.2K）高 15.5%；读量 5.9→205.9 MB/rank/step，去重 miss 率 <0.9%→2.32%，层 32 的 KV 始终比 attention 提前 0.12–0.28ms 就绪。

## 四、模型质量：这是模型改造，不是外挂

训练自由直接叠加（2-M + SoftmaxPool）：MK **32.8**、CWE 48.5（选择性检索显著退化），但 PPL 1.19638 与 SWE-bench 24.54 基本不动（Table 4）；单独看，AvgPool 降至 28.2 而 SoftmaxPool 保 53.2，验证查询对齐池化的必要性。解法是两阶段中期续训（不重置优化器与学习率日程，LM loss 连续、lookahead 切换时 matched-batch loss 仅差 0.002）：恢复后 RULER-32K MK 100.0%、128K MK 97.6→99.8%、256K 均值 76.8→79.9、512K 均值 70.2→78.2、LongBio 64.6→72.1（约 420B token 内追平或超过切换前），MRCR-512K 全程 10.5–11.0（本来就难）。post-SFT（Table 6，同配方三变体）：AIME 87.39 / 91.32 / 88.52（±0.49–1.13pp），MMMU-Pro 73.86 / 74.23 / 73.37，**DeepSWE 40.22 / 40.22 / 43.48——MFlashKV 最高、超基线 3.26pp**，且这正是长上下文稀疏选块被重度使用的工作负载。

## 五、开源仓库对照

论文四组件中，仓库只含 I/O 引擎与 target（MIT，45 文件约 3,000 行，HEAD `d9abc9d`）：issue/finish 内核、后端无关批描述符（IoRequest 24B、IoStatus 64B 五态）、五段 RDMA 区域协议、昇腾 UDMA 本机路径、target 接管模块。规划器三阶段、MSA2 索引器、SoftmaxPool、serving 集成不在内。论文 §7 与 CUDA 后端逐条对应（命令构造、门铃 peer-write、暂存、fenced readback 均能对到 `rdma.cuh` 与 `batch_kernels.cu`）；昇腾路径是仓库独有，论文零着墨。详见 [mflashkv-open-source.md](mflashkv-open-source.md)。

![论文 Figure 12：serving GPU 与远端 SSD 的异步 I/O 时序——issue 写命令与 SQ-tail 门铃（RDMA），SSD 独立执行，finish 一条 RDMA 链取完成与数据页并应答，attention 使用 HBM 中的 KV；I/O 绕过远端 CPU](img/paper-fig12-rdma-sequence.png)

_论文图源：Figure 12 · 原文第 20 页（papers/mflashkv-minimax.pdf）；与开源解析篇的手绘图 [cuda-rdma-path](img/cuda-rdma-path.png) 互为对照_

## 六、论文没解决的（原文自己的边界）

- 层 0–1 无窗口、层 2–5 只有部分窗口，小批量有轻微读停滞（§5.2、§8.2）；
- L5–L8 与 L64 两个命中率谷来自 first-touch miss，无限缓存也只能到 91.5%，只能依靠预热缓解（§6.1）；
- 冷启动爬坡、MRCR-512K 持续 10.5–11.0（§8.4）；
- 并发扩展实验的限定原话：证明的是「stable post-admission service latency」，不是线性持续吞吐或模型 deadline 保证（§8.5）；
- 讨论节向硬件提方案：SSD 挂到配对 NIC 的 PCIe switch 下绕开 CPU root complex（现有八 GPU 服务器上 SSD 聚合带宽只有 GPU 接口的四分之一，§9）。

## 适用边界

1. 全部性能数字为 MiniMax 厂商口径（自建测试床回放录制的 agentic 会话），本文未复现；论文测试床硬件未标注，推断为 NVIDIA GPU 集群（推断口径），昇腾侧只有代码与公告表述、无论文数字，M4 报告也仅将其实现列于超节点一节而未给数字。
2. 「每输出 token 耗时与全 HBM 一致」的准确含义：KV 可完整驻留 HBM 时为全 HBM 吞吐的 95.1–99.3%，超出后全 HBM 基线失效而 SSD 方案继续扩展（容量转化为吞吐）；对比对象与负载见第三节。
3. 引用「对 Janus 1.5–1.8×」时注意它来自 1,536–1,920 会话的高负载点；768 会话（KV 可完整驻留 HBM）时为 1.71×。
4. 并发扩展性数字证明的是准入后服务时延稳定（论文原话），不能读成线性吞吐或 deadline 保证。
5. 本文与 [mflashkv-open-source.md](mflashkv-open-source.md)（开源解析）、[mflashkv-vs-tiering.md](mflashkv-vs-tiering.md)（路线对照）、[minimax-m4-report.md](minimax-m4-report.md)（M4 精读）互为系列；本篇聚焦论文本身。

## 参考

- 论文：_MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving_，35 页，[papers/mflashkv-minimax.pdf](papers/mflashkv-minimax.pdf)（文本层全文核对，2026-12-08）
- 开源仓库：[MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)（HEAD `d9abc9d`，2026-12-06；GitHub 元数据截至 2026-12-07）
- 官方公告：[MiniMax 开源 MFlashKV：用国产 SSD 将 KV Cache 成本降低约 99%](https://mp.weixin.qq.com/s/CZPsRTL-NxZDkKAEw8kMEw)，抓取 2026-12-07
- 系列内：[minimax-m4-report.md](minimax-m4-report.md) · [mflashkv-vs-tiering.md](mflashkv-vs-tiering.md) · [mflashkv-open-source.md](mflashkv-open-source.md) · [本目录门户](README.md)

# MiniMax M4 的 KV Cache 搬进 SSD：MSA2 + MFlashKV 与五篇系统侧论文的路线对照

> **元信息**：本文是 [KV Cache 内存层级系列](../kv_cache/04_memory_tiering/01_memory-tiering-overview.md)（DirectKV/NEO/eLLM/Strata/FlatCake 五篇精读 + 总纲）的模型侧对照篇，对象是 MiniMax M4 的 MFlashKV。MFlashKV 侧数字转自 M4 技术报告（78 页 PDF 逐节精读见 [minimax-m4-report.md](minimax-m4-report.md)，PDF 在 [papers/](papers/minimax-m4-technical-report.pdf)），全部为厂商自报口径；论文侧数字转自该系列五篇精读笔记（论文自测口径）。两侧跨硬件、跨负载、跨精度，**不可直接互比**。框架支持现状为 2026-12-04 快照：本地 vLLM 仓库 `2f5d8a2b1`、SGLang 仓库 `f4de6abee6`，上游信息来自 GitHub PR 检索。整理日期 2026-12-04。后续进展：MFlashKV 已于 2026-12-06 开源，代码走读见 [MFlashKV 开源解析](mflashkv-open-source.md)，论文逐数核对见 [MFlashKV 论文解读](mflashkv-paper.md)，部署栈全景见 [算力受限下的万亿 MoE：M4 的五个系统对策](m4-deployment-stack.md)。本文注 = 本文推断；未核实 = 查不到支撑。

## 一、同题作文：五个系统侧答案，与一个从模型里长出来的答案

Strata 在局限节里写了一句话（§6，p.13）：「当前只隐藏 host DRAM→HBM 的延迟。只覆盖标准注意力的 dense KV，sparse/linear 等 hybrid 模型不在范围内。」这句边界声明是本文的起点：五篇论文在「标准注意力」假设内把 KV offload 做得相当精细，而 MiniMax M4 站在这个假设之外，带来了不同的答案。

五篇论文与 MFlashKV 解的是同一道题：KV cache 按上下文线性增长，HBM 装不下之后怎么办。五篇的答案全部落在系统层：去搬运（DirectKV）、挪计算（NEO）、并账本（eLLM）、重排调度（Strata）、不迁移（FlatCake）。M4 的答案落在模型层：MSA2 稀疏注意力让「decode 时每层要读哪些 KV」提前两层变成确定清单，MFlashKV 据此把全量 KV 的一级居所直接放到 SSD。

判断先给（适用边界见 §六）：是第六条路线，成立条件也最苛刻。它把系统侧路线一直在对付的访问不可预测问题，从源头挪进了模型设计；代价是这条路向「自带确定性访存的模型」开放，五篇论文服务的其他模型都走不上去。

## 二、系统侧路线的公共前提：访问不可预测

五篇论文各自动手的细节不同，对付的公共敌人是同一个。把它拆开是三层：

1. **读集不可预测**。需求驱动的 offload 里，下一步要读哪些 KV 页没人提前知道。Strata 测到的两个数字最能说明代价：8,192 个 token 的 KV 从 CPU 搬回 GPU，只吃到 PCIe 5.0 理论带宽的约 22%（页大小 32，p.3）；即使换上接近理论带宽的 I/O 机制，prefill 执行时间里仍有最高 24% 卡在加载上（p.2、p.4）。调度器为补救这个不可预测性，长出了 cache-aware 三件套（delay hit 规避、均衡批、气泡填充），而这三个组件的存在本身就是前提失效的症状：Mooncake 的 agent trace 里 38% 的请求在 1 秒窗口内共享长前缀，本应命中的后到者被当成 miss 重算（p.4）。
2. **搬运粒度错配**。PagedAttention 为命中率把页切到 1–32 token，单页几十 KB 喂不饱互联；放大页换传输效率，命中率塌掉（页 1→512，P90 TTFT 最高涨 2.9×，p.3）。Strata 的 GPU-assisted I/O 把高效粒度压到 128 bytes 才绕开这个两难，但页大小依然是系统侧要调的旋钮。
3. **staging 与淘汰的次生成本**。FlatCake 对这层账算得最狠：Mooncake 在生产 trace 上命中率从 87.9% 跌到 64.26%（手握 4 TiB SSD），根因是 staging 内存按 O(上下文 × 并发) 增长、高载下撤销 prefetch 转重算；淘汰序写入让同一 session 的 block 散布盘上，SSD 读放大 6.5×–6.7×。

五个答案可以压进一张表（数字口径见总纲 §六，两侧不可互比）：

| 路线     | 论文（venue）                | 动手位置                      | 代表账本（论文自测）                      |
| -------- | ---------------------------- | ----------------------------- | ----------------------------------------- |
| 去搬运   | DirectKV（OSDI '26）         | 删 staging buffer，零拷贝直读 | 传输量 −50%、显存 −43%、端到端 1.2×       |
| 挪计算   | NEO（MLSys 2025）            | decoding attention 下移 CPU   | T4 合成峰值 7.5×、在线 563%（对 vLLM）    |
| 并账本   | eLLM（DAC '26）              | activation/KV 统一池互借      | 解码吞吐 2.32×、goodput 2.5×              |
| 重排调度 | Strata（OSDI '26）           | GPU-assisted I/O + 调度三件套 | 同 TTFT 峰值最高 5×、带宽 40.3→150.5 GB/s |
| 不迁移   | FlatCake（arXiv 2610.38355） | 写时定位、DRAM/SSD 对等       | 命中率 94.2%+、SSD 读放大归零             |

这些方案里模型与系统的分工相同：模型只管算，从不告诉系统自己接下来要读什么，系统只好用缓存猜测（LRU/ARC）、调度启发式（delay hit 规避、气泡填充）或换介质关系（FlatCake）来补。总纲 §五把这层补丁命名为「翻译层」，并设想了它的终局：硬件提供统一命名空间与成本旋钮，翻译层收敛成一个调度器。MFlashKV 走的是另一条路：不等硬件，让模型自己把翻译层最需要的信息交出来。

## 三、MSA2 + MFlashKV：四个咬合点，一套协同设计

MSA2 是 M4 全部 68 层注意力使用的稀疏注意力，保留双分支范式：轻量的索引分支按块给因果上下文打分，选出每层要读的块；主分支对选中的约 2,048 个 token 做精确 softmax 注意力。它的四个架构决定（共享 KV 的 MQA、细粒度块稀疏、压缩索引器、lookahead 索引）各自对应存储栈的一个需求；反过来，MFlashKV 的每个构件（HBM 里留什么、页怎么对齐、预取怎么规划、I/O 怎么执行）都是这四个决定的收件人。报告原文就把两者并列为 HBM 约束下的配套答案，本文按同样的方式成对讲述：每个咬合点写清 MSA2 侧的决定与 MFlashKV 侧的收件。机制细节已在精读报告（§三、§四）逐条核过，这里不复述参数，只讲依赖。

![MSA2 架构：双分支稀疏注意力，索引分支选块、主分支精确计算、中间 KV Cache 只读选中块](img/msa2-architecture.png)

### 3.1 咬合点一：MQA 解耦，细粒度选块才在 kernel 上成立

系统侧的一切两难都源于「选择粒度」与「搬运粒度」必须分开对待：选得细（token 级）才能省计算，搬得大（MB 级）才能吃满带宽。上代 MSA 用大块（128 token × 16 块）保算术强度，粒度粗到捕获不了分散证据。

MSA2 侧：128 个 query 头共享一个 KV 头，score 矩阵的行方向被 128 个头填满，MMA tile 不再依赖块大小，KV 足迹同时相对上代降 4×。MFlashKV 收件：16 token 的细粒度块第一次在 kernel 效率上可行，SSD 页对齐有了前提。

反事实：没有这一环，稀疏注意力就得用大块。大块放进 SSD 的世界，读放大立刻回来（FlatCake 测过淘汰序布局的读放大是 6.5×–6.7×；大块稀疏至少救回一部分，但 128 token 的块放进 4 KiB 页系统，碎片化躲不开）。

### 3.2 咬合点二：表示即布局，256 字节 × 16 token = 一个 SSD 页

MSA2 侧：每 token 每层只缓存一个 256 维共享向量（FP8 下 256 字节）。这个表示形式是选出来的：KV 既然要常住 SSD，它的字节形状就必须与传输粒度咬合。MFlashKV 收件：16 token 的块正好 4 KiB，即一个 SSD 页；选择粒度与搬运粒度被锁成同一个数，系统侧的页大小旋钮（Strata 用一整节论述的两难）在这里没有存在空间。

反事实：块 32 token 就要跨 2 页，块 8 token 就要半页合并；读放大、合并排序、盘上布局设计（FlatCake 的 FC-CIO 三个组件做的事）全都要回来。

### 3.3 咬合点三：lookahead 索引，模型把读计划算出来交给存储

MSA2 侧：索引分支在第 n−2 层就为第 n 层选好块（取其注意力后、MoE 前的隐状态），留出两个 MoE 块加一个注意力块的调度窗口；训练时索引分支与主干 detach、用 KL 损失对齐注意力分布，是学出来的路由器而非启发式。MFlashKV 收件：planner 拿真实选块清单去重、解析缓存命中、预留 HBM 槽位并发起预取。

这一环是 MFlashKV 与全部五篇论文的分水岭：Strata 的调度三件套处理的是「不知道读集」的后果（delay hit、加载停顿、批失衡），MFlashKV 直接取消了前提，decode 的存储访问从缓存问题变成按清单执行的 DMA 计划。FlatCake 用 write-once 性质在写侧做了同一件事（写入时理想盘上布局已知，落位后永不迁移）；MFlashKV 在读侧做了对称的事（读出时理想读取集已知，预取即查表）。

反事实：没有 lookahead，预取窗口只剩一层注意力，SSD 延迟藏不进计算，需求驱动的缓存与调度全部回归。

### 3.4 咬合点四：异步 I/O，两层窗口的执行者

MSA2 侧：lookahead 留出的窗口里装着两个 MoE 块加一次注意力计算，SSD 读被安排在这段计算之下完成。MFlashKV 收件：提交 kernel 发出批量读后即返回（无常驻轮询 kernel），消费注意力执行前由独立完成 kernel 校验并建立可见性；prefill 阶段的选块预热 decode 缓存。这一环与 Strata 的 GPU-assisted I/O 思路同源（千线程搬小块、kernel 里做轻计算），但 Strata 需要 cache-aware 三件套护航整个批形成过程，MFlashKV 不需要：工作集已知，delay hit、均衡批、气泡填充要对付的现象都不存在了。

反事实：有计划没有执行器，lookahead 的两层窗口不够盖住同步 SSD 读，方案退化为论文级的构想。

四个咬合点合起来解释了精读报告里的那句话为什么成立：SSD 随机读从不可规划的开销变成可预取的确定性工作集。1M 上下文每层只取 2,048 token（约 0.2%），且哪些 0.2% 提前两层已知。

![MSA2 + MFlashKV 四位一体：模型侧决定与存储侧收件成对出现，红色为缺环反事实](img/mflashkv-four-links.png)

## 四、范式对照：第六条路线补在地图的哪个位置

把 MFlashKV 放回总纲的坐标系，三点观察。

其一，它是继 FlatCake（不迁移）之后的第六条路线：计划暴露。总纲给五篇的命名是去搬运、挪计算、并账本、重排调度、不迁移；MFlashKV 的动手位置在模型结构里，做法是把未来的读请求清单提前交给存储层。它与 FlatCake 的亲缘最近：两者都利用 KV 的领域性质把「事后策略」变「事前计划」，FlatCake 靠 write-once 定写侧，MFlashKV 靠稀疏加 lookahead 定读侧。读写两端的不确定性都被消除之后，分层缓存的两大机制（DRAM 时间过滤、staging 合并）就同时失去了存在理由，这解释了为什么 MFlashKV 敢把 SSD 当一级居所而 HBM 只留压缩索引与热块。

![FlatCake 定写侧，MFlashKV 定读侧：读写两端的不确定性都被领域性质消除](img/mflashkv-write-read-symmetry.png)

其二，它是对总纲「统一命名空间 + 成本旋钮」设想的一个软件侧回应。总纲设想硬件提供「地址段即层级标签」与可查询的带宽档位；FlatCake 用 64 位 GVA 把介质标签烤进地址，是写侧的字面实现。MFlashKV 没有做统一命名空间，它暴露的是另一种信息：未来的读集合。效果等价于成本旋钮设想里的显式预取接口，只是信息源从硬件元数据换成了模型前向。本文注：这个对照是本文的整理观点，报告原文只陈述自身设计。

其三，通用性与上限的交换划定了边界。五篇论文对任意标准注意力模型生效（其中 DirectKV 硬绑 NVLink-C2C、NEO 硬绑大 CPU 内存、Strata 硬绑 SGLang 生态，但注意力结构是通用的）；MFlashKV 只对「从预训练起就带确定性访存的模型」生效，且收益依赖完整定制栈（MSA2 kernel、索引器、页对齐布局、I/O 引擎）。一张表说清分工：

|                  | 系统侧五篇                                      | MFlashKV                      |
| ---------------- | ----------------------------------------------- | ----------------------------- |
| 适用模型         | 标准注意力（dense KV）通用                      | 自带稀疏 + lookahead 的模型   |
| 上限             | 被介质带宽差压着（带宽差 4×–60×，总纲 §五口径） | 每层读集 0.2%，SSD 即一级居所 |
| 系统侧要做的     | 缓存 + 调度 + I/O 全套                          | 按清单执行的预取规划器        |
| 前提变更时的韧性 | 硬件变了重算账（总纲原话）                      | 模型结构变了整条路重修        |

## 五、框架现状与移植路径（2026-12-04 快照）

### 5.1 支持现状

- 本地 vLLM（课程基线 `2f5d8a2b1`）：`vllm/model_executor/models/minimax_m2.py` 提供 M2 支持；`mflashkv`、`msa2` 全仓检索零命中。
- 本地 SGLang（`f4de6abee6`）：M2/M3/M3-VL 三代齐备（`python/sglang/srt/models/minimax_{m2,m3,m3_vl}.py`）。
- vLLM 上游（GitHub PR 检索）：已有 `vllm/models/minimax_m3/` 目录与索引器实现（`nvidia/indexer_msa.py`，经 PR #60930、#68207 的文件列表确认），含 FP8 索引器 prefill 的 CuTe 优化与 FlashInfer 索引器端到端 CI 测试；M4 相关 PR 为零。
- SGLang 上游：M3 系与 MiniMax-H3 图像模型活跃，M4 为零。
- M4 官方仓库：仅技术报告 PDF，无模型代码，无推理栈代码。

### 5.2 先例与缺口

先例：MSA2 与 M3 的稀疏注意力同属「双分支 + 学习索引器」家族，vLLM 上游为 M3 建立的接入路径（模型实现 + 索引器 kernel + 精度测试）大概率可以延伸到 M4 的模型侧。缺口在存储侧：MFlashKV 的规划器吃的是 MSA2 每层 lookahead 产出的**逐层块级选块清单**，而 vLLM 现有 offload 抽象是请求级前缀粒度的：`OffloadingManager`（`vllm/v1/kv_offload/base.py:329`，`prepare_load` 在 :379）与 `OffloadingWorker`（:741，`submit_load` :753）按请求匹配前缀、按方向提交搬运，主调度器每请求问一次 `get_num_new_matched_tokens`（`vllm/v1/core/sched/scheduler.py:1159`）。接口层级对不上：块级逐层预取的语义，现有连接器协议里没有位置。

三条可能路径，均为推断而非事实：

1. 官方放独立 serving 栈（照报告 §3.3 的 Fast MegaEngine 形态），通用框架只接模型不接存储栈。本文注：报告的全部吞吐数字都在自研栈上取得，这条路对厂商最省事。
2. vLLM 侧扩展 KVConnector 语义，允许模型前向把逐层选块清单下发到连接器（需要新的元数据通道与生命周期约定，改动不小）。
3. 稀疏模型专用 connector（M 系列与 DeepSeek CSA 系各自实现，重复建设）。

### 5.3 硬件前提：超节点与不可平移的部分

报告声称的吞吐数字（950DT 上 1,589 tps/卡 @ 100 tps/用户）全部在国产超节点上取得。超节点指华为昇腾 950DT、平头哥真武 M890 这类把大量卡经高速互联组成逻辑单机的形态，报告对其特性的概括是「inter-device communication is extremely fast and compute and memory bandwidth are tightly balanced」（卡间通信极快、算力与显存带宽紧平衡，§3.3.1）。这个前提直接改写了优化取舍：索引器拆到独立设备组的前提是超节点内通信快到 overlap 不划算（延迟约 −10%、吞吐约 −2%）；Fast MegaEngine 的跨卡交接走对端映射显存。部署在非超节点设备上时，报告的对应方案是注意力-FFN 分离（AFD，§3.3.3），报告自己区分了这两个世界。适用边界第 1 条的「不可平移」即指此：普通集群没有这个互联前提，超节点专属的取舍与吞吐数字都不能照搬。950DT 的绝对规格由报告 Figure 1 内嵌图直接给出：144 GB HBM、4 TB/s 带宽，恰为 GB300（288 GB / 8 TB/s）之半，与正文「GB300 的 50%」比例一致；FP4 峰值算力 13% 为报告口径。

### 5.4 三个观察点

1. 权重放出时附带的推理栈范围：是否包含 MFlashKV I/O 引擎与 Fast MegaEngine，还是只有 MSA2 kernel。这决定「开源后能不能低成本复现报告吞吐」。
2. DeepSeek V4-Pro CSA 与 GLM DSA 是否也配了 SSD 侧预取（报告未提：未核实）。若他们也做了，「SSD 一级居所」就不是 M4 独有，第五节的抽象错位会变成两个框架同时要解的问题。
3. vLLM 的 KVConnector 协议在 2026 年内是否会为稀疏模型加块级预取语义（可盯 minimax_m3 目录与 kv_offload 目录的并行改动）。

## 六、总评与适用边界

**判断**：MFlashKV 是本系列地图上的第六条路线（计划暴露），它把系统侧路线的公共前提（访问不可预测）变成了模型侧的设计产出。四个咬合点（MQA 解耦、页对齐、lookahead、异步 I/O）是 MSA2 与 MFlashKV 必须合在一起讲的缘故，也是它区别于「又一个稀疏注意力」的实质：缺任何一环，方案退回系统侧世界。它与 FlatCake 的对称性（写侧定位对读侧计划）和与 Strata 边界声明的互补（dense 通用 vs sparse 专用），指向同一个结论：MFlashKV 提供的不是更好的通用搬运机制，是让 offload 变得简单的前提条件。对五篇论文服务的标准注意力模型，本系列的全部结论不受影响。

适用边界（引用本文任何对比时建议带上）：

1. MFlashKV 侧数字全部为厂商自报；权重未开源（截至 2026-12-04），第三方不可复现；吞吐数字（1,589 tps/卡）依赖超节点与完整自研栈。
2. MFlashKV 有专门的 companion paper 讲缓存管理与评测，本文未读，「不引入额外开销」的量化证据缺口仍在：未核实。
3. DeepSeek CSA / GLM DSA 是否配 SSD 预取未核实；若同样配置，本文「读侧计划」的首创性表述需要打折。
4. 两侧数字跨硬件、跨负载、跨精度（厂商自报 vs 论文自测），本文所有对照只讲机制与前提，不讲性能高低。
5. 0.2% 选块率的召回质量决定方案成立与否，报告含消融但本文未逐项复核：未核实。
6. 框架现状为单日快照（2026-12-04），vLLM/SGLang 上游演进快，第五节的「零支持」随时可能过期。
7. 五篇论文自身的口径限定（自实现基线、「up to」最优点、单机评估等）见总纲 §六与本目录各篇诚实声明，本文未重复展开。

## 七、诚实声明

- 本文 MFlashKV 侧内容转自 MiniMax M4 技术报告（厂商自报口径，PDF 在 [papers/](papers/minimax-m4-technical-report.pdf)）；论文侧内容转自该系列五篇精读笔记（论文自测口径）。两侧未做任何复现或交叉验证。
- 「第六条路线」「读写两端不确定性消除」「与 FlatCake 的对称性」「对总纲设想的软件侧回应」均为本文的整理观点，报告与论文原文只陈述各自设计。
- vLLM/SGLang 支持现状的三个证据源（本地仓库 commit、GitHub PR 文件列表、关键词检索）均为 2026-12-04 状态；本地基线早于上游 HEAD，上游信息以 PR 检索为准。
- 第五节的三条移植路径与三个观察点中的条件判断，均为推断，已逐条标注。

## 参考资料

- M4 技术报告：[papers/minimax-m4-technical-report.pdf](papers/minimax-m4-technical-report.pdf) · [GitHub 仓库](https://github.com/MiniMax-AI/MiniMax-M4) · 系列内精读：[minimax-m4-report.md](minimax-m4-report.md)
- 系列总纲：[当 KV 装不进显存：五篇论文的五种内存账](../kv_cache/04_memory_tiering/01_memory-tiering-overview.md)（含 DirectKV/NEO/eLLM/Strata/FlatCake 五篇链接与数字口径注解）
- 框架代码：vLLM `2f5d8a2b1`（`vllm/v1/kv_offload/base.py`、`vllm/v1/core/sched/scheduler.py`）、SGLang `f4de6abee6`（`python/sglang/srt/models/minimax_m3.py`）、vLLM 上游 PR [#60930](https://github.com/vllm-project/vllm/pull/60930)、[#68207](https://github.com/vllm-project/vllm/pull/68207)
- 相关内容：[KV Offloading 架构对比](../kv_cache/01_concepts/07_offloading/01_kv_offloading.md) · [稀疏注意力 × KV Offloading 的八个问题](../kv_cache/01_concepts/07_offloading/04_sparse_attention_driven_offloading_problems.md) · [FAST'26 KV × 存储五场景](../kv_cache/03_fast26/01_fast26-kv-storage-five-scenarios.md)

# 10 · BatchGen：序列协程模型的批量推理

> OSDI '26 论文精读笔记。来源：`../papers/10_batchgen-batch-inference-coroutine.pdf`（USENIX 官方 proceedings，2026-12-22 下载）。文中数字均为论文口径（作者实测或论文引用）。

## 一句话

爱丁堡大学与腾讯把批量推理里的每条序列重新定义成一个可以 yield、combine、partition、migrate 的细粒度协程，调度器因此在共享 GPU 池上获得了重组计算的自由：attention 算完先挂起、凑出够大的专家批再跑 MoE，长尾序列拆到空闲卡上加速。128 GPU 集群上批量完成时间最多降 2.3×，24 GB 的 A5000 上比最强 offloading 基线最多快 9.6×（Abstract，p.1125）。系统已开源，并声明部署在生产集群（§1，§6.4，p.1126，p.1137）。

## 问题与背景

批量推理和在线 serving 优化的是两个不同的目标函数。批量场景里用户提交一批序列，整批做完才拿结果，系统优化批量完成时间 BCT；需要增量返回时按 sub-batch 划分，定义出单序列完成时间 SCT。在线 serving 优化的是 TTFT 和 TPOT 这类响应性指标（§2.1，Figure 1，p.1126-1127）。OpenAI Batch API、AWS Bedrock、Azure batch endpoints 都是前一种形态，批量规模横跨三个量级：test-time scaling 几十条，RL rollout 几千条，大规模离线推理到百万条（§2.1，p.1127）。

两个负载波动是全文的立论基础，作者强调它们只在运行时才暴露出来。其一是序列内的不均衡，来自 MoE 稀疏性：每 token 只激活几百个专家中的少数几个，同一条序列内部不同 token 走不同执行路径，百万 token 的全局批分解到单个专家头上批量很小。实测中 SGLang 即使开了 PD 分离，GPU 仍欠利用约 50%，而此时输入批量已有足够多的序列（Insight 1，Figure 2b，p.1127）。其二是序列间的长尾，test-time scaling 和深度推理把它放大：DeepSeek-R1 在一份生产数据集 trace 上，输出长度 P99 是 P95 的 3.78 倍，最大值是 P95 的 9.2 倍；解码逐 token 串行，这几条长尾决定整批完成时间，其余 GPU 提前跑完闲置。生产负载里现有引擎及其分离式变体因此损失 10% 到 70% 的可达性能（Insight 2，Figure 2c，p.1127）。

作者把根源归结为执行模型。vLLM、SGLang、TensorRT-LLM 从交互式 serving 继承了延迟优先的设计，把每条序列的计算和 KV 状态静态绑定到一块 GPU，forward pass 原子执行：层与层之间没有暂停点，不能在 attention 之后攒一批再跑 MoE；跨 forward pass 序列也不能搬家，迁移被当成昂贵的例外，序列一旦进批就跟到底（§3，p.1127）。作者认为改良路线没有动这个根基：continuous batching 只重组 micro-batch，序列仍钉在原卡；DistServe、Splitwise、Mooncake 的 PD 分离是阶段级静态放置；MegaScale-Infer 把 attention 和专家拆开依旧是固定放置；NanoFlow 这类内核优化不碰调度（§3，Table 1，p.1129）。由此引出设计问题：能否把序列计算建模成细粒度协程，放进吞吐导向的事件驱动架构（§3，p.1128）。

## 核心设计

### 序列协程模型与表达原语

每条序列是一个协程，状态数据结构含 seq_id、phase（prefill/decoding）、status（init/active/inactive/done）、KV-cache 和模块间传递的 hidden states，足以在任何调度点恢复执行（Figure 4a，§4.1，p.1129）。模型给四个原语（§4.1-4.2，Figure 5，p.1129-1130）：

- **yield**：类似 Python 的 await。挂起序列、检查点化状态、释放 GPU，调度器随即可以在同一张卡上恢复另一条挂起序列。
- **combine**：把多条挂起序列的中间态张量拼接成一个大张量再执行，恢复语义隐含在合并里，不单设 resume。这是放大稀疏模块有效批量的手段。
- **partition**：把一条长序列按张量并行摊到多块卡上加速完成，并行组可在节点内也可跨节点。
- **migrate**：异步把 KV-cache 和元数据搬到别的物理设备做负载均衡，宿主内存上的序列同样适用。

工程入口是 module wrapper：模型初始化时对选中模块包一层，保留 torch.nn.Module 语义的同时自动生成协程步进（Figure 4b，§4.1，p.1129）。协程产出后进全局任务队列，调度器从队列挑挂起协程派发到 GPU 池；多对一映射是 combine，一对多是 partition，一对一就是普通恢复（Figure 4c，§4.1，p.1129）。

### yield 点的选择

MoE 模型有三个候选粒度（Figure 6，§4.3，p.1131）：A 把 attention+MoE 整层当一个协程单元，中间态最少但专家批扩不起来；B 把 attention 和 MoE 拆成两个单元，能在 MoE 处动态放大批量而 attention 侧内存可控；C 每个专家一个协程，并发最大，但百万级协程的内存代价不可行。BatchGen 取层次化组合：MoE 批量用 B，长尾缓解叠加 A（yield 时已做的状态检查点让迁移和并行度重配变轻）。intra-forward yield 点由模型计算特性决定，每个模型静态选一次；inter-forward yield 点由运行时状态决定，比如显存不够时挂起 decode 长度超限的序列（§4.3，p.1130-1131）。用户回调可注入序列局部逻辑，例如按序列动态量化 KV-cache（§4.3，p.1131）。

### 调度算法与内存模型

调度循环见 Algorithm 1-2（§5.1，p.1131）：attention 按 `Battn` 切片执行并 yield，MoE 处 combine 成 `Bmoe` 的大批；批量规模由模块级 roofline 模型在内存约束内静态规划。两个回调管长尾：`OnRefillNode` 在 GPU 利用率下滑时补入新 prefill 序列；`OnLongTail` 在无挂起序列可补时触发，等目标卡上所有活跃序列 yield 并检查点后重配并行度，把剩余序列 partition 到空闲卡。

内存布局（§5.2，Figure 7，p.1132-1133）把 host 内存当唯一事实源，放共享参数和全部序列的 KV；GPU 侧分常驻参数区和暂存 buffer，KV 与参数是否常驻由吞吐收益是否盖过搬运代价决定。prefill 逐层异步把 KV 卸到 host、立即回收显存，任意时刻 GPU 上最多两层 KV，省出的预算给大批量；decode 每序列只预留两页 KV 懒增长，把活跃序列数顶到最大。每解码一页（64 token）跑一个四相位循环：同步异步 KV 追加、驱逐完成序列、到期序列续页或挂起、从挂起池 combine 补批（§5.3，p.1133）。要挂起时优先挑解码进度最多的序列，因为它们的 KV 大部分已检查点到 host、离完成最近（§5.3，p.1133）。straggler 按剩余数量选并行方式：多条走数据并行，单条走张量并行；MLA 的压缩 latent KV 直接复制，MHA/GQA 按注意力头切（§5.3，p.1133）。调度计划（批量、buffer、yield 点）不靠手调：profile 单个代表层拟合 roofline 模型，把每层 forward pass 建成 DAG，枚举候选配置取关键路径最短者，每层 DAG 不到 100 个节点，遍历开销可忽略（§5.4，p.1133）。

### 原语开销

高频操作微秒级：hidden state 检查点 512 序列约 7 MB、小于 5 µs；yield 的 CUDA event 同步小于 1 µs，CPU 元数据更新小于 10 µs（Table 2，§5.5，p.1133-1134）。带 offload 的 combine 每序列每层约 0.2 ms（10K token、PCIe 5.0），只在补批时发生并被大批量摊薄。两个毫秒级操作有明确的使用条件：partition 重配并行度要 5-10 秒，只在长尾出现时每批触发一次，而 BCT 通常超过 10 分钟；跨节点同步每 64 token 花 5-10 ms，约占这段计算时间的 0.1-0.2%。migrate 是机会性的，144 MB 的 MLA KV 在 400 Gb/s InfiniBand 上约 2.9 ms，不到它所重叠的 prefill 计算（约 112 ms）的 3%（§5.5，p.1134）。

### 成本敏感与内存受限 GPU 上的利用率

offloading 是设计目标的一部分而非补丁。8×H20 共 768 GB HBM，FP8 的 DeepSeek-R1 权重约 642 GB 占掉大头，基线的批量被压到 8-16 条序列，BatchGen 靠 KV offload 把批量抬到 1800+；单卡 A5000 上更进一步，专家全部 offload，attention 直接挪到 CPU 跑（§6.1，§6.5，p.1135，p.1137）。宿主侧配合了 2 MB 大页（TB 级内存池初始化从分钟级降到秒级）和 ServerlessLLM 的 mmap 检查点格式来加快冷启动，这是为 spot 实例场景准备的（§5.6，p.1135）。

## 效果与代价

评估环境（§6，p.1135）：NVIDIA H20 与 H200 服务器，8 到 128 GPU，节点内 NVLink 加 PCIe 5.0、2 TB host 内存，节点间 200 Gb/s RDMA InfiniBand。主基线 SGLang v0.5.5.post3、vLLM v0.11.2，另测穷调过的 SGLang-Optimized（16 路 DP-attention、内存份额调到 OOM 阈值、按需裁剪 CUDA graph）；offloading 基线 DeepSpeed、FlexGen、MoE-Lightning，后两者为作者按论文复现并接进自己 runtime 的版本。模型覆盖 Mixtral-8×7B/8×22B、DeepSeek-R1 671B、Kimi-K2 1T。

批量完成时间（Table 3，§6.1，p.1135）：LongBench 6K 序列，16×H20 与 8×H200 上对 SGLang-Optimized 1.25-1.66×；8×H20 上 DeepSeek-R1 1.31-1.85×，Kimi-K2 全部基线 OOM，BatchGen 是唯一能完成的系统。一个反直觉观察：offloading 模式下参数量约 1.5 倍的 Kimi-K2 吞吐与 R1 几乎持平，因为此时瓶颈是 PCIe 带宽而非算力，两模型每 token KV 量接近，可达批量与吞吐随之收敛（§6.1，p.1135）。对 TensorRT-LLM 在 16×H20 的 8K-2K 配置上赢 10%（§6.1，p.1135）。

SLO 场景（Table 4，§6.2，p.1136）：RSA test-time scaling，16×H20，30 分钟 SLO 下多服务 1.25-1.57× 序列，60 分钟 SLO 下 1.66-1.75×。SLO 收紧时 BatchGen 被迫压低 MoE 批量到饱和阈值以下，收益收窄但仍然全胜基线，论文据此把适用区定为分钟到小时级的宽松 SLO（§6.2，p.1136）。

RL rollout（§6.3，p.1136）：VeRL 加 DeepSeek-R1 加 16×H20，每迭代 256 条 rollout；尾序列（生成超 40K token）占 30-80% 的 rollout 时间、平均每卡只剩 0.5 条活跃序列，`OnLongTail` 触发 partition 加 FP8 decode 后每迭代省 5-10%。rollout 占训练时间 60-80%，这部分节省直接落到端到端训练上。

集群规模（Table 5，§6.4，p.1136-1137）：10K 请求 DeepSeek-R1，对 SGLang-Optimized 在 12K-4K 负载 1.71-1.82×、6.5K-2.8K 负载 2.2-2.3×。BatchGen*（换成 SGLang 内核、只留协程 runtime）仍拿到大部分收益，作者以此证明增益主要来自调度而非内核。单实例收益在 64 GPU 后见顶，因为 MoE all-to-all 通信随卡数增长，128 GPU 部署实为两个 64-GPU 实例分摊输入（§6.4，p.1137）。与 PD 分离对比（Table 6，p.1137）：128×H20 上七个 P:D 配比里 PD 最优的 4:4 也要 38.6 分钟，BatchGen 17.5 分钟、不做配比调优即胜 2.2×，对最差配比 7.9×。

内存受限（Table 7，§6.5，p.1137）：单张 A5000（24 GB）加 28 核 CPU 加 1 TB host 内存。Mixtral-8×22B 的 ChatBotArena 上 MoE-Lightning 要 295.0h，BatchGen 30.8h，约 9.6×；DeepSeek-R1 671B 所有基线 OOM 或超 1000 小时，BatchGen 用 41.3h（GSM8K 8.5K 样本）到 328.5h（ChatBotArena 36K 样本）跑完。作者归因：FlexGen 与 MoE-Lightning 把整个 MoE 层留在设备上，per-expert 批量比饱和需求小 40-1000 倍，BatchGen 用 yield 攒批加专家全 offload 把专家批量推回 compute-bound 区间（§6.5，p.1137）。

生产就绪声明有两处：摘要与 §1 声明已在生产集群部署并开源（github.com/batchgen-project/batchgen，p.1125-1126）；§6.4 给出部署形态（厂商口径，不可独立复核）：跑在产业伙伴生产集群上、由工业定制 Ray 管理的独立实例，调度器故意过量投递请求，让实例常驻一个大序列池供 combine 挑选、GPU 永不排空（p.1137）。实现规模 13K 行 C++ 加 49K 行 Python，API 兼容 OpenAI Batch API，定位是现有批量管线的 drop-in 替换；故障恢复在迁移 KV 与重算之间按性能模型选快的路径（§5.6，p.1134-1135）。

## 总评

这篇论文的价值在架构层而非优化层。它指出的错配是真实的：主流引擎的执行模型都为「单序列尽快出结果」设计，而批量推理的度量是「整批何时做完」，目标函数不同，调度自由度本该不同。协程模型能成立靠两条观察：模块边界是天然的 yield 点；序列状态是张量化的自包含数据，可拼接可搬运。这两条对 transformer 成立，于是 Apache 到 NGINX 的类比（§1，p.1126；§3，p.1129）虽然野心不小，机制上站得住。评估里最有品味的一项是 BatchGen*：内核换回 SGLang 的、只留协程 runtime，收益大体保留，把架构贡献和内核贡献干净地分开了（Table 5，p.1136）。限制一节也写得坦率，decode 批量常态是 best-effort 这点值得所有引用 2.3× 的人记住。

不能外推之处：

- 收益结构绑定 MoE。attention 与 MoE 的批量需求差是 yield 点存在的前提，稠密模型没有这个层间差，可用的只剩长尾缓解一条；论文承认当前实现只针对 transformer MoE，VLM 与跨模型流水线是 future work（§7，p.1138）。
- decode 侧饱和批量难以达到。MoE 门控饱和需要 16384 token，prefill 一条 16K 序列就够，decode 则要 16384 条并发请求，生产拿不到，所以 decode 实际跑在内存允许的最大批量上，limited-memory 场景测过的 6000 也受 host 内存约束（§7，p.1138）。
- offloading 模式的性能由 PCIe 带宽决定（§6.1，p.1135），换 PCIe 4.0 或更弱的 CPU，批量与吞吐同步缩水；单卡数字还依赖 attention 下放 CPU 这一仅在单 GPU 启用的优化（Table 7 ‡ 注，p.1137）。
- SLO 收紧收益立刻缩水，30 分钟档最低 1.25×，因为 deadline 压着批量规模（§6.2，p.1136）。
- 128 GPU 的结果是两个 64-GPU 实例（§6.4，p.1137），不代表单实例跨 128 卡的调度能力。

仓内关联：本篇与 [Local MoE](09-local-moe-cpu-gpu-hybrid.md) 同属这批 OSDI '26 的推理部署形态线，但各占一端：Local MoE 在消费级单机（双路 EPYC 加两张 5090）上为单流延迟优化，BatchGen 在 128 GPU 集群上为整批完成时间优化。两者都把 host DRAM 用满，用法相反：Local MoE 拿它当权重仓库，GPU 只留激活与 KV；BatchGen 在 prefill 卸 KV 换批量、在 decode 卸 KV 换并发，省出的 HBM 全部变现为 batch size。与仓内 vLLM 课程对照，[第 2 讲调度器](../../../10_ai_related_course/vllm_course/02-scheduler/README.md)讲的 waiting/running 队列、chunked prefill、抢占，正是 BatchGen 在 §3（p.1127）批评的那套延迟优先模型：vLLM 的离线批量推理只是给在线引擎换个入口，序列绑卡、forward pass 原子、迁移当例外的执行模型原样保留，BatchGen 的主张是这个执行模型本身要换。课程[第 9 讲 KV offload 与分离](../../../10_ai_related_course/vllm_course/09-kv-offload-disagg/)对应的则是论文眼里的改良路线，即保留了静态放置假设的那一类（§3，p.1129）。

## 疑点与待核

1. §6.5 的 FlexGen 与 MoE-Lightning 基线是作者按论文复现并集成进自己 runtime 的版本（Table 7 的 † 标注，MoE-Lightning 未开源），9.6× 的对手并非原版代码，复现保真度文中无法验证（p.1135，p.1137）。
2. Table 5 里 BatchGen* 全面快于 BatchGen 自带内核（128 GPU 的 12K-4K 为 26.3 对 33.5 分钟，6.5K-2.8K 为 14.6 对 15.5 分钟），论文未解释这一现象。它反而说明协程 runtime 套在 SGLang 内核上更快，论文自研内核在这两个负载上拖了后腿（p.1136）。
3. SGLang 与 vLLM 在 16 GPU 以上跑 DeepSeek-R1 有稳定性问题，基线扩展方式是多个独立 16-GPU DP 组聚合吞吐（§6.4，p.1137）。BatchGen 是单实例跑 64 卡，基线 BCT 受扩展方式拖累的程度未讨论。
4. Table 4 的「Number of sequences served」数值从 7.3 到 121，RSA 一轮只有 8-16 个候选，若单位是「条」，16×H20 半小时只服务 16 条序列不合常理，疑为千条（×10³）但表头未标注，需回查原版排版（p.1136）。

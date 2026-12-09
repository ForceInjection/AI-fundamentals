# 算力受限下的万亿 MoE：M4 的五个系统对策

> **元信息**：基于 MiniMax M4 技术报告（78 页，[papers/minimax-m4-technical-report.pdf](papers/minimax-m4-technical-report.pdf)，GitHub MiniMax-AI/MiniMax-M4 归档，2026-12-04 抓取）§3.3 与 §4.2 逐节核对，核对日期 2026-12-09；存疑项另对照 arXiv 版（arXiv:2612.11484）、MiniMax 官方博客、Forge V2.0 博客与 UltraEP 论文。全文部署数字均为 MiniMax 厂商口径（自报实测或解析模型推演，逐处标注），本文未复现；本文自算数字单独标「推算」。第三方材料仅 SemiAnalysis InferenceX（转引自报告脚注）、UltraEP 论文与阿里灵骏公开信息（用于存疑核对，不承载性能断言）。前作：[M4 技术报告精读](minimax-m4-report.md)、[MSA2 + MFlashKV 与五篇系统侧论文的路线对照](mflashkv-vs-tiering.md)、[MFlashKV 开源解析](mflashkv-open-source.md)、[MFlashKV 论文解读](mflashkv-paper.md)。

## 结论先行

M4 把 2.74T 总参、66B 激活的 MoE 推到多种加速器上 serving，报告 §3.3 给出的部署栈是五个对策，各自对准一类约束：国产超节点上通信极快，让重叠类设计失去收益（三项内核优化）；长上下文的 KV 历史超出 HBM 容量（MFlashKV）；非超节点设备上 attention 与 MoE 的高效工作点互相牵制（AFD）；持续高负载先于算力上限触及功耗墙（功耗感知调优）；小批 decode 下权重流量难以摊销（Fast MegaEngine）。五个对策取得的硬件各不相同，数字不能跨硬件互读。

| 对策（报告节）            | 对准的约束                                   | 硬件归属                      | 核心数字（厂商口径）                         | 代价                              |
| ------------------------- | -------------------------------------------- | ----------------------------- | -------------------------------------------- | --------------------------------- |
| 三项内核优化（§3.3.1）    | 超节点通信极快，重叠类设计失效               | 真武 M890 + 昇腾 950DT 超节点 | 内核提速 ~10% / 延迟 −10% / 延迟 −8%         | indexer 独立部署损失 <2% 吞吐     |
| MFlashKV（§3.3.2）        | KV 历史超出 HBM 容量                         | CUDA 与昇腾双生态             | 见 companion paper，本文不重复               | 见前作两篇                        |
| AFD（§3.3.3）             | 非超节点 decode：attention 与 MoE 工作点耦合 | 非超节点设备（报告未点名）    | 每专家 token 负载 ≈ `b·R_A/(12g)`            | combine 先于 FFN 算力上限成为瓶颈 |
| 功耗感知调优（§3.3.4）    | 持续 prefill 触及功耗墙，算子延迟不可加      | 未点名                        | 多层 prefill 延迟 −6%                        | 局部变慢，换下游频率余量          |
| Fast MegaEngine（§3.3.5） | 小批 decode 下权重流量难以摊销               | 未点名（8 路 TP 形态）        | 报告仅机制；Forge V2 博客给 835 tok/s 单请求 | 报告未给                          |

![本文手绘：五个对策总览。左侧为每类硬件约束，右侧为对应报告章节与硬件归属；底部强调数字不能跨硬件互读](img/m4-deploy-overview.png)

## 一、算力受限的具体形态

报告开篇（§1）给的是三个数字与一条路线：2.74T 总参、66B 激活、1M token 上下文；路线是「deep model–system codesign」，把可用算力扩展到更多种类的加速器上。报告用 Figure 1 的内嵌图直接对比 950DT 与 GB300：

| 项目         | 昇腾 950DT | NVIDIA GB300 | 比值  |
| ------------ | ---------- | ------------ | ----- |
| HBM 容量     | 144 GB     | 288 GB       | 0.50× |
| HBM 带宽     | 4 TB/s     | 8 TB/s       | 0.50× |
| FP8 峰值算力 | 1 PF       | 5 PF         | 0.20× |
| FP4 峰值算力 | 2 PF       | 15 PF        | 0.13× |

四项短板不是同一类，部署侧的对策也分两路。HBM 容量与带宽减半卡的是 decode：并发会话的 KV 驻留量、每步读 KV 的流量，都随这两个数线性受限，于是有了把 KV 挪去 SSD 的 MFlashKV；FP8/FP4 算力只剩两成与一成三，卡的是 prefill 与吞吐上限，对应的是省算术的内核设计（投机 online softmax 跳过归约、MSA2 只算选中块）与把每瓦算力用满的功耗管理。

serving 结果是同一张图里的一个点：950DT 上 2.7T 的 M4 在每用户 100 tps 的约束下打到每卡 1,589 tps，报告的表述是「matching GB300 peers and beating all GB200 baselines」。GB200/GB300 一侧的数据来自 SemiAnalysis InferenceX（报告脚注 2，报告性能数字唯一的第三方信源），950DT 一侧为厂商自报。这个点反过来推出另一面：每用户 100 tps 的约束下，单卡同时服务约 16 路这样的用户（推算：1,589 ÷ 100 ≈ 15.9），decode 的每步预算只有毫秒级，吞吐工程全部围绕这个量级展开。

![报告 Figure 1b 原图：950DT 与 GB300 的每卡 decode 吞吐对比。内嵌框给出四项规格差（HBM 容量/带宽 0.50×、FP8 0.20×、FP4 0.13×），M4（2.7T，950DT）在 100 tps/用户处达 1,589 tps/卡](img/m4-report-fig1b-serving.png)

模型侧有四个前提，决定了后面四个对策的形态（§4.2）：68 层（前 4 层 dense），hidden 7,168；注意力全部用 MSA2，每 query 只取 2,048 个 token 的稀疏读集，KV 流量不随上下文线性增长；每层单 KV 头、head dim 256、块大小 16，页对齐出 4 KiB 读单元；384 个路由专家选 4 个，外加 1 个共享专家，专家 FFN 中间维 5,120。这四条各自对应一个部署侧的抓手：稀疏读集让「取哪些 KV」可以提前算出来（MFlashKV 的预取依据，也让 AFD 的专家聚合不必背全量 KV 流量）；4 KiB 页对齐让 SSD 读与 HBM 槽位共享同一粒度；单 KV 头把 KV 足迹压掉，完整历史才放得进 SSD；专家形状（h、f、FP4）决定 AFD 里聚合是否有利可图（公式 19）。MSA2 与紧凑 KV 的展开见前作精读，本文不重复。

## 二、超节点上的内核优化：通信极快改变设计取舍

§3.3.1 的部署对象是真武 M890 与昇腾 950DT 超节点。真武 M890 是阿里平头哥（T-Head）自研 GPU，MiniMax 官方博客的称呼是「T-Head's Zhenwu M890 SuperNode」；超节点公开规格为单计算单元 64 卡、平头哥自研交换芯片互联、实例内存 9 TB、实例内互联带宽 51.2 TB/s（灵骏公开信息，2024-11 报道口径）。报告对这两类平台的定性是「设备间通信极快、算力与内存带宽紧平衡」。这个定性把优化优先级重排了：在通信慢的池子里靠重叠通信藏延迟的设计，在这里收益归零；算力与带宽紧平衡，中间结果多过一次显存就是净损失。三项优化分别处理稀疏注意力计算、索引器调度与 TP 显存流量。

**投机 online softmax（内核提速 ~10%）**。它省掉的是逐块重缩放。标准 online softmax 逐块扫 KV 时要维护运行最大值 m：每读入一个新块，若块内出现更大的 logit，已累积的全部未归一化权重要按 `exp(m_old − m_new)` 整体重缩放一遍。M4 的稀疏遍历一次最多读 128 块（每 query 取 2,048 token ÷ 块大小 16，按 §4.2 参数推算），未排序时最坏情形要做 127 次这样的全量重缩放；长序列多块时这笔开销随块数线性涨。内核利用 indexer 的两个经验性质把这笔账清零：indexer 打高分的 token 与主注意力打高分的大体重合；TopK 按分数降序发射 KV 块，最先访问的块几乎总包含真实最大值。而 online softmax 本身对参考值 m 的选择不变，只要分子分母共用同一个 m，首块之后就可以假定 m 不再更新，逐块 max 归约与输出重缩放全部跳过。假定被破坏时回退完整更新，数值精度不受影响，代价只剩回退那一次。

**2 层 lookahead indexer 独立部署（延迟 −10%，吞吐 <2% 损失）**。indexer 原设计与通信重叠执行，设计前提是通信慢、有足够长的通信窗口把索引计算藏进去。超节点把前提抽掉了：通信快到重叠收益有限，indexer 反而成了主模型关键路径上的串行步骤，每一层都要等它选完块才能动。解法是把它从主模型拆出、放到独立设备组，按分配比例与主模型前向并行，索引计算不再占主模型的墙钟。延迟收益约 10%，代价是吞吐下降不到 2%（设备被 indexer 占用）。与前一条合起来看是同一个教训的两面：overlap 类设计的价值正比于被隐藏资源的稀缺度，超节点上通信不稀缺，重叠就从收益变成纯开销。

**TP GEMM 融合（延迟 −8%）**。小批 decode 里 QK 与 O 两个 GEMM 都是 memory-bound，权重分片主导显存流量，省显存往返就是省时间。做法是 QK 沿输出维分片、O 沿输入维分片；各设备原本分属不同 DP 组、各持不同 token，凑成 TP 组前需要 token 布局变换与输入量化，这一步与通信重叠执行，不额外占墙钟。真正的收益在融合：QK GEMM 把后续的 RMSNorm、RoPE、FP8 量化与 KV 写入全部折进 kernel 尾部，省掉每个后处理各一次「读激活—算—写回 HBM」的往返；融合还有一个次序约束，单个 256 维头的列分布在各 rank 与 tile 上，per-head RMSNorm 要等全部 tile 写完、读回对端列才能做，内核据此安排等待。O GEMM 融合后续 reduce-scatter，免掉部分和先写 HBM、再读回做归约的往返。端到端延迟约 −8%。

indexer 一例说明同一机制的价值随硬件参数改变：overlap 类设计在通信慢的设备池是收益，在通信极快的超节点上只剩开销。部署栈跨硬件搬运时，每一项都要重新核对它的硬件前提。

## 三、MFlashKV：用 SSD 扩展 KV 容量

部署栈视角的定位（§3.3.2）：SSD 配置下，完整会话历史放在本地或远端 SSD，HBM 保留三类热数据，即活动会话的压缩索引、pinned 的 sink 与 local 块、以及缓存的热历史 KV。这个分层是「容量换位置」：索引常驻保证选块不落盘，sink/local 块保证注意力归径的固定部分不迁移，热历史缓存吸收重复访问；冷历史全部下沉，容量随 SSD 扩展而不随 HBM 封顶。

![论文 Figure 6 原图：MFlashKV 架构与逐层 KV 读路径。serving GPU 三模块（lookahead 索引器/缓存规划器/GPU 驱动 I/O 引擎）与 disaggregated SSD pool，I/O 绕过远端 CPU 核](img/paper-fig06-architecture.png)

逐层取数的流程（§3.3.2）：规划器用 MSA2 lookahead 提前两层的实际选块结果排程，逐请求逐层去重选块、解析缓存命中、为缺失块预留 HBM 槽位；prefill 的选块顺带预热 decode 缓存，压低初始 miss。取数走两段内核：提交内核发出全部计划读后即返回，模型计算继续；完成内核在消费注意力于预留槽位建立数据可见性。全程无常驻轮询内核，I/O 与计算的重叠由 lookahead 窗口保证：注意力等全部选中块就绪后才启动，迟到只造成等待，不改变模型的选择。

![论文 Figure 15：decode 步时分解（64K/8K 配额）。无 lookahead、0.5 层、Janus(d=1/d=2)、MFlashKV 的暴露索引/暴露 KV 读/其他开销/模型计算占比](img/paper-fig15-fetch-schedule.png)

部署形态分两条：本地 SSD 直挂（companion paper 的 GPU 直发 NVMe 路径）与远端 SSD 池走 RoCEv2 网络；昇腾侧是 AIV 经 UDMA 直连本机 NVMe 的路径，有开源实现、无论文数字（companion paper 测试床为 NVIDIA 集群，推断口径）。本系列已把这一环拆过两遍：机制与代码见[MFlashKV 开源解析](mflashkv-open-source.md)，论文数字逐项核对见[MFlashKV 论文解读](mflashkv-paper.md)。在五个对策里，它是唯一同时有开源实现与独立论文的一环。

## 四、AFD：非超节点的吞吐工程

并发 decode 的聚合吞吐受制于一个耦合：attention 是 memory-bound，小批就进入高效区；MoE 专家是算力密集，批越大越接近算力 roofline。同池部署把两者的 batch 与并行配置绑在一起，互相迁就，迁就的方向永远是牺牲一边：attention 扩批满足专家，延迟 SLO 破掉；专家挨小批，权重读白做。AFD 把两者拆成两个设备池，微批流水连接，小 attention 微批供给大专家批（§3.3.3）。报告明确这一节针对**非超节点设备**，池内硬件未点名。

![本文手绘：AFD 两池结构。attention 池各 rank 出小微批，经 dispatch 汇入 FFN 池的 EP16 组，combine 回程吞吐封住聚合上限](img/m4-deploy-afd.png)

聚合有利的根据是一个算术强度模型。路由专家 hidden 维 `h = 7168`、中间维 `f = 5120`，块缩放 FP4 每元素 `β₄` 字节（含量化元数据），单个专家处理 `n_e` 个 token 做 `6·h·f·n_e` FLOPs，权重读 `3·β₄·h·f` 字节，公式 19 给出算术强度 `I_ffn(n_e) = 6·h·f·n_e / (3·β₄·h·f + c·n_e)`，半饱和点 `n_{1/2} = 3·β₄·h·f / c`（c 为每 token 激活流量：FC1 的 FP4 读、FP4 中间写读、BF16 输出写）。结构上看公式 19：`n_e` 小时分母被权重读项 `3β₄hf` 支配，算术强度随 `n_e` 线性涨；`n_e` 越过半饱和点后激活流量接管，涨势放缓、逼近 `I_max = 6hf/c` 的屋顶。`n_e` 远小于半饱和点时专家权重读主导，每专家多处理 token 只小幅增加延迟。AFD 聚合的正是这一段「几乎免费的批量」：每路 attention rank 出微批 `b`，`R_A` 路 attention 的 token 经 dispatch 汇入 `g` 个 EP16 FFN 组（共 `16g` 个 FFN rank），公式 20 给出每专家 token 负载 `n_e^AFD = s·K·b·(R_A/g)/E ≈ b·R_A/(12g)`（E=384、K=4；系数 s 报告未在公式旁定义，见第七节）。举一个示意数：`R_A = 64`、`g = 4`、`b = 8` 时每专家每聚合批约 11 个 token（推算示意），attention 侧每路仍只出 8 个请求的小微批；同池部署要做到同等专家负载，就得把每路 batch 扩到多路聚合的量级，SLO 不允许。

![报告 Figure 12 原图：EP8/16/32 三档下 FFN 与 INT8 combine 的相对代价。(a) 加宽 EP 降低 FFN-combine 交叉负载与段时间；(b) 按每专家负载归一后三档 EP 的 combine crossover 相同，加宽 EP 不提高每专家 token 上限。曲线为解析模型推演，非实测](img/m4-report-fig12-ep-crossover.png)

EP 宽度选 16 是三档对照的结论，两头都要顾。往窄看，EP8 使 FFN 权重读时间相对 EP16 翻倍：384 个专家摊在更少的 rank 上，每 rank 背更多权重列，层延迟变长，直接限制 decode TPS。往宽看，EP32 并不提高每专家 token 上限（三档 EP 的 combine crossover 相同，Figure 12b：交叉点由 combine 通信量决定，与组宽无关），同时把 FFN-combine 交叉时间约减半；要吃到更短的 FFN 段时间，就必须缩小 attention 微批，attention 落在高效区间之外，池子反而变慢。EP16 保住两头。要注明的是，Figure 12 是解析模型推演（图注明示「analytical estimates … rather than measurements」），不是实测曲线。

配套的协同设计有四项：跨微批共享专家融合（共享专家的输出要到 dispatch-FFN-combine 完成后才被消费，多微批的输入可合并进单个 GEMM，摊薄权重读）；小批 MSA2 内核配 INT8 combine（combine 流量相对 16-bit 减半）；两级均衡（粗配置对齐两侧处理容量，运行时在 FFN 平坦的 memory-bound 延迟区调微批数量与大小）；EP16 组宽本身。上限同样明确：各 EP 宽度下 combine 都先于 FFN 算力 roofline 成为瓶颈，聚合量由 combine 吞吐封顶。

AFD 为什么是「非超节点」的对策，报告只给了对象没给论证（推断口径）：超节点互联极快，dispatch/combine 的往返代价小，同池耦合的损失也小；非超节点通信贵，聚合的收益与代价都集中在 combine 一条路上，所以才需要 EP16 定交叉点、INT8 减流量这套围绕 combine 的设计。前人设计（异构 GPU 分池、放松 MoE 稀疏度）都以全注意力的 KV 流量随上下文线性增长为前提；MSA2 的稀疏读集打破了这个前提，AFD 的设计空间由此不同（报告相关工作节）。

## 五、功耗墙：算子延迟不再可加

消除 memory stall 与流水线气泡之后，持续 prefill 先于算力 roofline 触及设备功耗上限（§3.3.4）。这一步改变的是测量学：功耗墙下，设备频率被功率约束压住，孤立测量的算子延迟不能相加，A 算子快 10% 不代表端到端快 10%，因为它跑完把频率状态留给 B 时，B 的实际频率取决于 A 刚才用了多少功率。跨算子的调优要按端到端口径评测。

![本文手绘：功耗外部性传导链。高功耗投影内核把压低的频率状态留给后继 MSA2/MoE 内核；占位投影消融隔离出功耗变量，下游提速约 10%](img/m4-deploy-power.png)

机制上，microbenchmark 归因出两类时间尺度的硬件调频：高瞬时功率下的快速保护限频，以及跨多个观察窗口累积功耗的慢速自适应调频。频率状态跨处理资源共享，于是高功耗的投影内核会把压低的频率状态留给后继的 attention 与 MoE 内核：中强度的 MSA2 与 MoE grouped GEMM 本可以从标称加速频率起步，却因继承的频率状态逐层慢下来。报告称之为功耗外部性（power externality）。

多层 prefill 消融把外部性量化了。实验设计先说清楚：占位计算是时长匹配的（持续张量计算与访存、功耗受控但算术不变），时长匹配排除了缓存热度与调度差异的干扰，占位与真投影唯一的差别是功耗汲取方式，下游算子因此提速约 10%，而这一收益超过直接跳过投影执行的收益。整形一个内核的功耗（让它少占功率预算），比删掉它的工作更能帮助后继。

报告给出三个实践。其一，接受硬件降频：动态功耗近似 `P_dyn ∝ f^κ`（κ>2 为有效指数，电压随频率上调所致），单操作能量 `E_op ∝ f^(κ−1)`：降频省的是每操作能量，代价是时间，让硬件自管降频是省能耗的有效手段；主动限制计算资源或串行化流水线虽能消除功耗墙处的运算，却把同样的工作塞进更窄的执行面，使受限内核自身延迟增加约 60–150%，实测均为严格回归。其二，能量中心的内核调优：对频率不敏感的功耗受限投影，以 tile 排序、数据布局变换与协同复用减少片外访存，降低其 `E_op`；attention 输出投影省出的功耗预算被调频机制转成下游 MSA2 与 MoE 内核的更高频率，多层 prefill 延迟降近 6%，过半收益来自下游算子；孤立评测这个投影会判它「没变快」，端到端口径才看得出价值。其三，流水线级功耗预算：多流计算通信重叠时，通信在关键路径上就故意压低并发计算流的资源占用，为关键路径保频率余量；候选内核以 ABBA 顺序交错评测对消热漂移与频率历史，局部持平或略慢的内核只要下游频率恢复的收益大于局部成本就采纳。

## 六、Fast MegaEngine：小批 decode 的持久内核链

§3.3.5 处理的是与聚合吞吐相反的场景：交互与 agent serving 需要在批很小的情况下维持高的单请求出 token 速率，此时权重流量与固定执行开销缺乏摊销。Fast MegaEngine 的形态：8 路 TP，8 卡中 1 卡专供 indexer；decode 一步执行为一条持久内核链。

每层每卡两个持久内核（attention 侧与 MoE 侧），各是一个 compute unit 一个 workgroup 的网格。「持久」指内核常驻、逐层消化工作，不逐层发射：传统逐内核发射模式下，136 次发射与同步的固定开销没有批量去摊，小批 decode 恰恰最缺摊销。workgroup 按阶段定角色，拆成驱动矩阵单元 MMA 的消费者线程组，与经异步批量拷贝引擎把权重页、KV 行流入 barrier ring 的生产者线程组，权重的搬运时间被藏在 MMA 执行背后。TP 通信折进内核：输出投影与 MoE 输出的 all-reduce 化为 reduce-scatter 加 all-gather（各 rank 持有自己的切片），以 16 字节 epoch-tagged 记录直接推入目标 rank 的 arena（映射进所有 GPU 地址空间的缓冲）；接收方只轮询自己需要的 tag，数据与 tag 用单次 copy-atomic 读出。这套记录推送取代了栅栏与集合通信库：同步粒度从「全体到齐」降到「我要的那几条到了」。全程无 grid 栅栏、无集合通信库、无 host 同步。68 层一步共 136 个内核（indexer rank 上 137），串成早启动依赖链：消费者线程在触发后继前才等前驱网格，先完成的 workgroup 把计算单元让给下一层内核；整步重放为两张捕获执行图，中间无 host 工作。

![报告 Figure 13 原图：持久内核链的 decode 时间线（单请求）。Rank 0 走索引分支，在层 n 的内核里完成层 n+1 的选块并推送块 ID；ranks 1–7 走主干，注意力内核精确预取选中 KV 块；AR 为内核内 TP all-reduce](img/m4-report-fig13-megakernel-timeline.png)

2 层 lookahead 在这里的作用是给出依赖余量：有了它，索引选择与 KV 加载才能同主干计算重叠。rank0 持有全部 68 层的索引投影与压缩索引缓存，单独服务索引头；其余 rank 共享主干的 128 个 query 头。层 n+1 的索引输入 `x′_{n−1}` 在层 n−1 的 MoE 内核完成后即不再变化，rank0 因此在层 n 的内核内完成层 n+1 的索引：attention 侧内核从三槽残差环读入、归一化、投影、量化并追加索引键；精确 top-128 选块放在没有路由专家工作的 MoE workgroup 上执行；块 ID 以记录推入各 attention rank 层 n+1 的 arena。后者的生产者线程发现块 ID 已就位，等前驱 MoE 排空后精确预取 2,048 个被召回 token，消费者线程同步做归一化与投影。头两层没有 lookahead 可用（§4.2：前两层省略 indexer lookahead），选择在关键路径上；自层 2 起，上下文相关的选块与主干注意力重叠。

数字声明：报告本节只给机制，无性能数字。性能数字在官方 Forge V2.0 博客（RL 基础设施篇）：DSpark 投机解码接受长度 5 下，单请求超过 835 tok/s；32 并发请求聚合吞吐 4,550 tok/s；长尾轨迹推理时间约缩短 60%，端到端 rollout 提速 1.2–1.3×。两组吞吐数字摆在一起能看到这个引擎的取舍：835 单请求是延迟极值，32 并发下折合每请求约 142 tok/s（推算：4,550 ÷ 32），聚合换延迟的交换点由上层调度控制，Forge 里由 RL Scheduler 按预测剩余轮数与阻塞程度决定谁进 MegaEngine。博客同时说明生产实现是多批持久内核加静态执行图，融合稀疏注意力、MoE 与 DSpark 投机解码，面向真实多请求并发（「prior megakernel efforts have largely targeted single-request benchmarks」），报告 Figure 13 的单请求时间线是图示口径。博客未点名硬件。

## 七、边界与口径

五个对策的数字各在什么硬件上取得，一表分清：

| 报告节 | 对策            | 硬件                                                                | 数字性质                            |
| ------ | --------------- | ------------------------------------------------------------------- | ----------------------------------- |
| §3.3.1 | 三项内核优化    | 真武 M890 + 昇腾 950DT 超节点                                       | 厂商自报实测                        |
| §3.3.2 | MFlashKV        | CUDA 与昇腾双生态；companion paper 测试床为 NVIDIA 集群（推断口径） | companion paper 实测                |
| §3.3.3 | AFD             | 非超节点设备，未点名                                                | 解析模型 + 厂商自报                 |
| §3.3.4 | 功耗感知调优    | 未点名                                                              | 厂商自报实测（microbenchmark 归因） |
| §3.3.5 | Fast MegaEngine | 未点名，8 路 TP 形态                                                | 报告仅机制；Forge V2 博客给性能数字 |

超节点一节的数字不可外推到非超节点或其他国产芯片；AFD 的 EP 宽度结论建立在 M4 的专家形状（`h=7168`、`f=5120`、FP4）与报告的通信假设上，换形状或换硬件需重新权衡。全部数字随报告版本与硬件形态变化，引用前建议对照最新版报告复核。

五个对策合起来看有一个共同的形状（本文的整理观点）：把一类硬件约束转译成一条可执行的决策。三项内核优化按通信与算力的相对价格重排算子边界，该跳过的跳过、该拆出的拆出、该融合的融合；MFlashKV 把 KV 的居所交给 indexer 算出的读计划；AFD 把两个算子的 batch 解耦；功耗管理把频率当作跨内核共享的全局资源来预算；MegaEngine 把同步折叠成记录推送。约束不可选，对策可选。

存疑与口径说明：

1. **公式 20 的系数 s**：公式 20 是第四节 AFD 的每专家负载公式（报告 §3.3.3 p.23），即 `n_e^AFD = s·K·b·(R_A/g)/E ≈ b·R_A/(12g)`，其中 `n_e` 为聚合后每个专家分到的 token 数，决定专家是否喂进算力饱和区。`s` 在公式旁未定义，报告两版（GitHub PDF 与 arXiv:2612.11484）均无符号表。按 `K=4`、`E=384` 朴素推导应得 `b·R_A/(96g)`，与印刷的 `12g` 恰差 8 倍，故 `s=8`，相当于把公式里每个 token 的有效专家占用从 `K=4` 抬到 `sK=32`。s 的含义有两种读法，均未经报告证实。其一，流水线在途微批数：公式 20 所在段落的首句是「With sufficient micro-batches in flight and full stage overlap」，两级均衡也把微批数量当运行时旋钮，s=8 与训练调度器的 8 微批一致。其二，热专家复制带来的负载集中度：UltraEP 论文（arXiv:2606.04101）实测热专家副本数均值 6.8–8.5，与 s≈8 数值相容；但该机制只覆盖训练与 serving prefill，M4 推理侧是否采用未说明。本文按公式原样引用，不采纳任一读法。
2. **Figure 13 的 rank 范围**：图注本身无 rank 范围（arXiv 版同）；「ranks 1–15」出自图内图例，与图内行标「Ranks 1–7」及正文 8 路 TP（rank0 索引 + ranks 1–7 主干）冲突，全文无其他 16 卡表述，应为 16 卡变体的残留标注（推断口径）。本文按正文与图内行标口径。
3. **真武 M890**：阿里平头哥（T-Head）自研 GPU，MiniMax 官方博客原话「T-Head's Zhenwu M890 SuperNode」；超节点公开规格为 64 卡/计算单元、9 TB 实例内存、51.2 TB/s 实例内互联（灵骏公开信息，2024-11 报道口径），见第二节。
4. **950DT 绝对规格**：正文只给比例（§1），Figure 1 内嵌图给绝对值（144 GB、4 TB/s、1 PF、2 PF），本文取内嵌图口径。
5. **Fast MegaEngine 性能数字**：报告本节无数字；官方 Forge V2.0 博客给出 835 tok/s 单请求（DSpark 接受长度 5）、4,550 tok/s @32 并发、长尾推理约 −60%、rollout 1.2–1.3×（含投机解码加成，硬件未点名），见第六节，与报告本节口径分开引用。

## 适用边界

1. 本文全部数字为厂商口径，本文未做任何复现；第三方材料仅 SemiAnalysis InferenceX（转引自报告脚注）、UltraEP 论文与阿里灵骏公开信息，后两处只用于存疑核对。文中标「推算」「推断口径」的段落为本文自算或推断，不来自报告原文。
2. 五个对策的数字不可跨硬件互读：超节点三项优化属于真武 M890/950DT 超节点形态，AFD 属于未点名的非超节点池，功耗调优与 Fast MegaEngine 未点名硬件。
3. AFD 的 EP 宽度论证是解析模型推演（报告图 12 自证），不能当实测数据引用。
4. Fast MegaEngine 的性能数字全部来自官方 Forge V2.0 博客，含 DSpark 投机解码加成且硬件未点名，报告本体无数字，无法独立验证。
5. M4 权重截至本文写作未开源（官方称「未来几周」），架构数字全部来自报告文本；权重发布后应以实际 config 复核 §4.2 规格。

## 参考

- MiniMax-M4 技术报告（78 页）：[papers/minimax-m4-technical-report.pdf](papers/minimax-m4-technical-report.pdf)，本文依据 §3.3（部署栈五节）、§4.2（架构规格）、Figure 1（第 1 页，serving 效率与规格对照）、Figure 12（第 24 页）、Figure 13（第 26 页）；arXiv 版 [arXiv:2612.11484](https://arxiv.org/abs/2612.11484) 用于存疑核对（s 未定义、图注无 rank 范围，两版一致）
- MiniMax 官方博客 [MiniMax M4: The Intelligence Frontier Under Compute Constraints](https://www.minimax.io/blog/m4)（2026-12-03）：真武 M890 归属（「T-Head's Zhenwu M890 SuperNode」）
- MiniMax 官方博客 [Forge V2.0](https://www.minimax.io/blog/forge-v2)：Fast MegaEngine 性能数字（835 tok/s 单请求 @DSpark 接受长度 5、4,550 tok/s @32 并发、长尾推理 −60%、rollout 1.2–1.3×）
- UltraEP: Unleash MoE Training and Inference on Rack-Scale Nodes with Near-Optimal Load Balancing（[arXiv:2606.04101](https://arxiv.org/abs/2606.04101)，开源实现 [Dots-Infra/UltraEP](https://github.com/Dots-Infra/UltraEP)）：热专家动态副本机制，实测副本数 6.8–8.5，覆盖训练与 serving prefill
- 阿里灵骏真武 M890 超节点公开报道（[2024-11](https://www.aastocks.com/en/stocks/analysis/stock-aafn-con/09988/AAFN/NOW.1558290/hk-stock-news)，乌兰察布 2024-08 首亮相）：64 卡/计算单元、平头哥自研交换芯片、9 TB 实例内存、51.2 TB/s 实例内互联、可扩 10 万卡集群
- MFlashKV companion paper（35 页）：[papers/mflashkv-minimax.pdf](papers/mflashkv-minimax.pdf)，§三两图（Figure 6 架构、Figure 15 时分解）取自仓内已提取版本
- 本系列前作：[M4 技术报告精读](minimax-m4-report.md) · [MSA2 + MFlashKV 与五篇系统侧论文的路线对照](mflashkv-vs-tiering.md) · [MFlashKV 开源解析](mflashkv-open-source.md) · [MFlashKV 论文解读](mflashkv-paper.md)

## 报告章节索引

| 章节          | 页码     | 内容                                                        |
| ------------- | -------- | ----------------------------------------------------------- |
| §1 / Figure 1 | p.1, p.3 | 定位、三设计理念、950DT vs GB300 规格与吞吐                 |
| §3.3          | p.20     | 推理框架总起：五件套导览                                    |
| §3.3.1        | p.20–21  | 超节点三项内核优化                                          |
| §3.3.2        | p.21–22  | MFlashKV 部署与执行时间线（Figure 11）                      |
| §3.3.3        | p.22–23  | AFD：公式 19/20、EP 宽度对照（Figure 12）、四项协同设计       |
| §3.3.4        | p.23–24  | 功耗墙：外部性、占位投影消融、三个实践                      |
| §3.3.5        | p.25–26  | Fast MegaEngine：持久内核链（Figure 13）、专用 indexer rank |
| §4.2          | p.27     | 架构规格：68 层、MSA2 参数、384 选 4 专家                   |

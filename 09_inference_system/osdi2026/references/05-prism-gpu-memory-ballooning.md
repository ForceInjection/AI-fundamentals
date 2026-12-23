# 05 · Prism：显存气球驱动的多 LLM 共存服务

> OSDI '26 论文精读笔记。来源：`../papers/05_prism-gpu-memory-ballooning.pdf`（USENIX 官方 proceedings，2026-12-22 下载）。文中数字均为论文口径；Prism 的 kvcached 已开源并部署于生产环境（10K+ GPU 口径），部署数字属厂商口径。

## 一句话

Prism 把 GPU 显存当成虚拟化里那种可以充放气的资源：闲置模型被收回显存，活跃模型拿去扩 KV cache 或者换入新权重，一套机制同时撑起 space-sharing（共置）和 time-sharing（换入换出）。同等 GPU 数量下 TTFT SLO 达标率最高提 3.3×、TPOT 最高 2×，同等达标率下省一半以上 GPU 或多扛 3.5× 请求（§1，p.76）。气球驱动 kvcached 已开源，论文称被工业界用于 10K+ GPU 的生产集群（§1，p.76–77，厂商口径）。

## 问题与背景

推理服务商要同时挂几千个 base 和微调模型，其中大量低流量模型又必须随时可用；为了 SLO，业界惯例是给每个模型一个独占的 model-parallel GPU group，代价是 GPU duty cycle 普遍低于 30%（§1，p.75，引 Aegaeon 与 ServeGen 的生产分析）。论文认为核心矛盾不是硬件贵，而是慢性低利用。

出发点是四条生产 trace 的刻画（Table 1，p.77）：Hyperbolic（24 模型、4 个月）、Novita AI（16 模型、1 个月）、Chatbot Arena 的 Battle（129 模型、16 个月）与 Chat（84 模型、11 天）。两个层面的事实。模型层面是 bursty-group：请求以短促不规则的突发落到一小撮模型上，这一撮随时间漂移，与进程工作集的漂移一个道理；四条 trace 平均有 23%–50% 的模型同时活跃，活跃集合每小时变换 54–766 次，Novita 最少也接近每分钟一次，Arena-Chat 每几秒一次（§3.1，p.78；§A.1，p.92，Figure 12a）。成因被归到 compound AI 与 agentic pipeline 的结构：一个中央推理大模型常驻活跃，周围一圈微调或 LoRA 小模型只在工具调用、校验这类特定环节被触发（§3.1，p.78）。请求层面是极端波动：很多模型的请求率变异系数超过 1，每小时出现 40–100 个超过 10 秒的空闲区间；更麻烦的是同一模型前后两天同时刻的请求率 Pearson 相关聚在零附近，历史规律基本指望不上（§3.2，p.78；§A.1，p.92，Figure 12b/13）。

两组现有策略各输一半。Space sharing（MuxServe、静态切分）适合持续被访问的小模型，但适应不了长空闲：Novita trace 里模型平均空闲超过 70% 的时间，静态预留之下 50% 的显存被占用却没人用（§1，p.76；§3.1，p.78）。Time sharing（QLM、Aegaeon）适合零星请求，但几秒量级的换入延迟在请求交错时变成抖动源：把 Figure 1(c) 那段两模型交错的 trace 喂给 QLM，GPU 时间大量花在 PCIe 传输和引擎重启上，负载峰值还没到，SLO 违约先冲高；换成静态切分，交错段稳了，负载转成单模型突发后，空闲方的权重锁着显存，活跃方扩不了 KV cache，排队延迟推高违约（§3.3，p.79，Figure 2a/2b）。论文的判断是这两种失效来自同一负载的两面，系统必须运行时在两种模式之间流动切换（§3.4，p.79）。

## 核心设计

**统一视角（§1，p.76）**。GPU 显存是共同瓶颈，两类共享各管一段：time-sharing 关心怎么高效换入权重，space-sharing 关心怎么在共置模型之间伸缩 KV cache 容量。既然都落在显存上，就可以像 hypervisor 的 balloon driver 一样从闲置模型充气收回显存，再决定给谁：给换入的新模型就是 time-sharing，给活跃模型扩 KV pool 就是 space-sharing，甚至可以只对共置组里的一个子集做 time-sharing（§1，p.76）。弹性内存分配由此成为两种共享的统一机制。

**气球驱动 kvcached（§5.2，p.80–81，Figure 4）**。kvcached 是引擎与 GPU 显存之间的 shim，接管 LLM 服务的全部物理显存（权重与 KV pool 都算），给每个引擎预留一大段连续虚拟地址空间，冒充独占显存；物理页按需创建、懒惰映射（Figure 4，p.80）。收益是把「引擎要 100GB」从物理承诺降级成虚拟声明：缩模型等于解除页映射，扩模型等于补映射，重分配粒度 2MB、毫秒级开销，attention kernel 零改动（§1，p.76）。四个设计点对着四条需求（§5.1，p.80）。D1 统一权重与 KV pool 的编址，跨引擎重分配不区分语义，另用动态物理上限在模型激活时立刻压住同卡其他模型的分配额、腾出空间（§5.2，p.81）。D2 内部 KV cache manager 把各家形状不一的 token block（Llama3-8B 每层 K/V 形状 (32,8,128)，GPT-OSS-120B 是 (36,8,64)，§2，p.77）映射到统一的虚拟/物理页上，并把不同模型的 token block 隔到不同页，避免尺寸冲突（§5.2，p.81）。D3 三项开销与碎片优化：把所有层的 K/V 在虚拟空间排成连续布局，一次批量分配 2L 个页（2L× 提速）；预分配线程异步备一小缓冲物理页，归还的页先进缓冲，超限或需要给新模型腾地才真正释放；用 2MB 页并优先复用半满页（§5.2，p.81）。D4 引入 eTensor 抽象，走 PyTorch extension 接口，用起来与普通 tensor 无异，兼容 CUDA graph（§5.2，p.81）。

**快速换入（§5.3，p.81–82）**。换出只是释放内存，换入才是贵的那头：引擎初始化加权重加载，朴素做法几十秒，远超几秒以内的 TTFT SLO。两招。引擎池把引擎生命周期与模型解耦，模型驱逐后引擎带着虚拟地址空间和分布式上下文回池待命，激活时直接取一个开始加载；因为现有引擎按索引访问 token、依赖模型特定的内存布局，Prism 加了一个 KV cache virtual memory manager，把预留的虚拟空间按新模型的布局重新对齐（一次性开销），再在其上建 kvcached（§5.3，p.81）。权重加载方面，作者观察到朴素的 `cudaMemcpyAsync` 打不满互联带宽、多线程也无效，归因猜测是同一 GPU 的此类操作在驱动与硬件层串行；于是把权重按单个 tensor 切块，先并行搬到同节点其他 GPU，再经 NVLink 聚合到目标卡，流式加载每卡只需约 30MB 缓冲（§5.3，p.81–82）。

**内存中心控制面（§6，p.82–84）**。气球给了机制，策略决定显存给谁。联合优化 placement、请求调度与内存分配的 ILP 不可解，作者的化简是把一切都折到内存争用上，分两级（§6，p.82）。全局是负载感知放置（§6.1，p.82–83）：以 KVPR（KV 压力比）为指标，分子是各模型的 SLO 加权 token 内存增速（token_rate×token_size 除以 TPOT SLO，新请求的输入 token 与在跑请求的 decode token 都计入），分母是卡上可共享的 KV 显存；Algorithm 1（p.83）按该权重降序逐个把模型放到放置后 KVPR 最小的卡上，改善不超过阈值 τ 就不迁移。直觉是把重负载模型与轻负载模型配对，给前者留出膨胀空间。TP 模型按分片拆成多个调度单元并加反亲和约束（§6.1，p.83；§A.2.2，p.93）。模型闲置且资源紧张时驱逐，阈值凭空闲区间分布经验设定，约 45 秒最优（§6.1，p.83；§A.4，p.93，Figure 15）；迁移不中断服务，源实例一直服务到目标就绪，NVLink 下 8B 模型的权重加在途 KV 约 20ms，没有 NVLink 就退回驱逐加重激活，<70B 模型至多几秒（§6.1，p.83；§7.5，p.88）。GPU 本地是 slack 感知请求仲裁（§6.2，p.83–84）：不用每模型独立队列，改用共享的 per-GPU 队列，按请求 deadline（到达时间加 TTFT SLO）排序做 Moore-Hodgson 准入，一旦超期就踢出执行时间最长的请求，最小化违约数（Algorithm 2，p.84）。调度只优化 TTFT，论文的理由是 TTFT 卡准入、decode 阶段的 TPOT 由内存余量决定，放置层压住争用后 TPOT 顺带受益（§6，p.82；§6.2 分析，p.84）。Prism 自认与 autoscaling 正交，管副本间的 GPU 共享，副本增减交给外部系统（§4，p.79）。

**实现（§7，p.84）**。约 10,400 行 Python 加 774 行 C++，跑在 SGLang 上。弹性内存管理库建在 CUDA VMM API 上，经 Python 绑定暴露标准 KV cache 分配接口，对接 SGLang 只改了 22 行。前端用 Redis 队列收请求；全局调度器是独立进程，经 ZeroMQ 与引擎通信，下发驱逐与激活决策；TP 模型的本地调度只在第一 rank 跑，决策广播到其余 rank。

## 效果与代价

环境（§7.1，p.84–85）。四节点集群，每节点 8 张 H100-80G（600GB/s NVLink），节点间 100Gbps Ethernet，Ubuntu 22.04 加 CUDA 12.4。基线四个：静态切分 SPartition、MuxServe++（原版 MuxServe 基于 vLLM 只支持 Llama-2，作者移植到 SGLang 并用 kvcached 泛化其内存机制；Table 2，p.84 用三个 Llama-3.1-8B 验证移植不亏）、QLM、ServerlessLLM。负载取 Hyperbolic 与 Arena-Chat 两条 trace 按倍数放大，共 58 个模型，其中 43 个在 1B–3B 档，31B 以上只有 4 个（Table 3，p.85）。SLO 标定是先在独占 GPU 上测每个模型的 P95 TTFT/TPOT（TTFT 0.04–0.13s，TPOT 5.2–50.9ms），再乘 scale 因子扫场景。

主要数字（作者实测）：

- 同 GPU 数下的达标率：§1 口径为 TTFT SLO 达标最高 3.3×、TPOT 最高 2×（p.76）。具体实验里，8 模型共置 2 卡，Hyperbolic trace 上 Prism 在 99% 达标率下比 MuxServe++/静态切分多扛 2.3×/3.5× 请求，Arena-Chat 上比所有基线多 3× 以上（§7.2，p.85，Figure 5）。
- SLO 放宽也救不了基线：SLO scale 扫到最大，表现最好的 MuxServe++ 也只有 84.79%/67.22% 的 TTFT 达标（两条 trace），Prism 较快到 99%（§7.2，p.85）。
- GPU 缩减：18 个 1B–8B 模型，Prism 在两条 trace 上分别用 4 卡和 5 卡达到 99% 的 TTFT/TPOT 双达标，所有基线 8 卡都到不了 99% TTFT（§7.2，p.85）。
- 大规模（§7.4，p.87，Figure 9）：58 模型 32 卡（32B 用 TP=4、70B 用 TP=4/8），Prism 16 卡就近 99% TTFT，MuxServe++ 要全部 32 卡；同 99% 口径下 Prism 16 卡（TTFT scale 5/TPOT scale 2.0），MuxServe++ 要 20 卡且 SLO scale 得放到 30 以上。TPOT 侧最好的基线是静态切分的 20 卡，QLM 与 MuxServe++ 至少 29 卡。
- 开销（§7.5，p.87–88；§A.3，p.93，Figure 10/14）：激活时延 1B–8B 不超 0.7s、14B 1.3s、70B 1.5s；十分钟窗口内 2 次空闲触发激活、3 次跨卡迁移，迁移约 20ms（8B）。最坏情形（恒定速率、无协调机会）下，双 Llama-3.2-3B 共置 A100-40G，32 req/s 时 TTFT 多 3ms（4%）、TPOT 多 4ms（13%），平均增幅 3–5%。
- 生产（§7.6，p.88，Figure 11，厂商口径）：截至 2025 年 12 月部署于多个组织，评估方法是把同一条线上流量镜像到两个同构集群、一边跑 Prism 一边不跑的 shadow workload replay。A 公司内部集群在共享 GPU 池上跑 3B–70B 模型，不改动现有推理引擎，数周平均 per-GPU token 吞吐 3.89×，无 SLO 违约、尾延迟不变；B 公司对外服务商按官方 token 单价折算，per-GPU 收入 2.86×。加上 §1 的 10K+ GPU 集群口径（p.76–77），规模声明都出自作者方。

论文自述边界：TTFT 与 TPOT 会互相干扰，Prism 明确保 TTFT 优先（§6，p.82）；应用无关的通用 GPU 共享系统（MPS、MIG 等）不直接比较，理由是粒度与目标不同（§7.1，p.85）；驱逐阈值与迁移阈值是经验设定，敏感性分析见 §A.4（p.93）。全文没有独立的 limitations 节。

## 总评

这篇的重心在数据面。真正的新东西是 kvcached：把虚拟/物理解耦下沉到 GPU runtime 层，用一个 balloon 语义统一两种共享，零 kernel 改动、22 行接入 SGLang。类比找得准，PagedAttention 管得住模型内部的页，管不了模型之间的边界，这层空洞此前没人补（§5.1，p.80），vAttention/vTensor 虽然同样用 CUDA VMM 但服务于单 LLM 的编程效率（§8，p.88）。控制面相比之下常规：贪心 KVPR 放置加 Moore-Hodgson 准入都是教科书部件，亮点在 KVPR 把 SLO 折进内存需求的建模方式。§3 的 trace 刻画是全文最扎实的部分，四条 trace、完整 CDF 放附录，比不少多 LLM 论文拿 Poisson 到达凑数可靠得多（§3，p.77）。

不能外推的地方：评测模型严重偏小，43/58 在 1B–3B，GPU 缩减实验只用装得进单卡的 1B–8B（§7.2，p.85），70B 只在 §7.4 以 TP=4/8 出现。两个 70B 权重就逼近一张 80GB 卡的容量，在这种多卡一模型的场景里气球还能挤出多少 KV 余量，论文没有单独回答。SLO 全是 P95 基准乘 scale 的相对口径，绝对达标率对 scale 选择敏感。折扣清单：3.3×/2× 是摘要级峰值口径，评估节落点在请求容量倍数与 GPU 数上；MuxServe++ 是作者改造过的基线（有 Table 2 自证，但毕竟非原版）；QLM 被批评换入需引擎重启，引证是其仓库代码而非论文（§7.4，p.87，引 [37]）；生产数字无第三方复核、无绝对规模。

对本仓库读者：Prism 与本专题的 [Strata](01-strata-hierarchical-context-caching.md)、[ECHO](02-echo-kv-offloading-lossless-prefetching.md) 和 DirectKV（零拷贝 KV 卸载，笔记待写，见[专题 README](../README.md)）处在一条光谱的两端。那三篇把单个模型的 KV 在 GPU/CPU/SSD 之间纵向分层搬运，Prism 把多个模型的整块显存（权重加 KV pool）在共置实例之间横向腾挪；对照 kv_cache 系列（../../kv_cache/README.md）读时，值得把「同一模型的分层」与「多模型的共享」这两个维度分开记。GPU 池化的视角则与 04_cloud_native 的 HAMi 线呼应：HAMi-core 在 device plugin/runtime 层给容器切显存配额（../../04_cloud_native_ai_platform/gpu_manager/02_virtualization.md 的 HAMi-core 节，另有 gpu_manager/hami/ 专题），切完基本是静态的；kvcached 在 CUDA VMM 层让同一张卡上的一组 LLM 引擎之间动态借还。前者管「卡怎么分给租户」，后者管「分到一起的模型怎么共享」，两层拼起来才接近 multi-LLM serving 省钱的完整含义。

## 疑点与待核

- 模型数口径对不上。§1 说四条 trace 覆盖「11 days to 16 months across 58 heterogeneous models」（p.75），Table 1（p.77）加总是 24+16+129+84=253 个；58 与评测集（Table 3，p.85）一致，疑为写作时把评测集口径带进了 trace 刻画段。
- 评测偏小模型。43/58 为 1B–3B；GPU 缩减实验全部是单卡装得下的 1B–8B（§7.2，p.85）；大模型只经 TP 进入 §7.4。多张 70B 共卡争抢显存时气球的实际收益没有实验覆盖，而 provider 场景里 70B 恰恰是显存压力的主要来源。
- KVPR 界的表述与证明有落差。§A.2.1（p.92）称算法的最大 KVPR 被 optimal placement 约束（bounded by），但 §A.2.2（p.93）的最终式含一个大于 1 的增益因子（PDF 文本抽取下公式有乱码，准确形式待核），严格说证的是近似界而非等界。
- 生产数字全部厂商口径：10K+ GPU、3.89×、2.86× 均无第三方复核；Company A/B 匿名，未披露 GPU 数量与绝对吞吐，时长只说 several weeks，改造前基线形态未说明；shadow replay 只描述了方法，原始数据未公开（§7.6，p.88）。

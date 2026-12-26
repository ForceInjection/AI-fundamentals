# GORIO：远端 GPU-centric 存储访问精读

> 论文：GORIO: GPU-Centered Remote I/O for Graph ANNS over NVMe-oF。[arXiv:2607.04415](https://arxiv.org/abs/2607.04415)（v1 2026-07-05，v2 2026-07-07，cs.DC + cs.DB），本地 [PDF](pdf/gorio.pdf)。作者 Gen Zhang、Wenhao Gu、Shan Huang、Xinhai Chen，四人同属 NUDT（国防科技大学）。文档类型判定：技术报告，标题页与页眉自标 "Technical Report"，arXiv 页无 Comments、无 venue；摘要与结论均自称 "a system study"；全文含参考文献 6 页，其中参考文献约 1.5 页、正文约 4.5 页，属系统研究短文，WIP 性质，不是完整会议论文。PDF 下载 2026-12-25。文中数字均为论文口径，两个关键倍数经本仓复算核对（第三节）。

## 一、问题与负载假设

负载是图 ANNS（HNSW/DiskANN 一类），服务向量数据库与 RAG。问题假设立在一条上：下一次访存地址在 GPU 上的图遍历里才确定。每个查询反复扩图节点、算向量距离、更新候选前沿，然后才发现下一批要取的页（§1、§2.2）。把缺页处理交给 CPU 居中的远端 I/O 路径，GPU 恰好在负载最不规则的地方丢掉搜索调度权（§1）。

远端拓扑按 §5.1 与 Table 1 如实转录：

| 组件             | 配置                                         |
| ---------------- | -------------------------------------------- |
| 服务器           | 两台                                         |
| CPU              | Intel Xeon Silver 4316，每台 40 核           |
| 内存             | 每台 512 GB                                  |
| GPU              | NVIDIA L40S，48 GB                           |
| 网络             | NVIDIA ConnectX-6 InfiniBand，200 Gbps       |
| 远端 SSD         | Huawei HWE6AP443T8L00LN，3.84 TB 企业级 NVMe |
| OS / CUDA / SPDK | Ubuntu 22.04 / CUDA 13.0 / SPDK 25.09        |

接法：GPU 服务器作发起侧，SPDK（用户态）作 NVMe-oF initiator，经 RDMA InfiniBand 连到存储服务器上的 NVMe namespace（§3.1、§4）。一次远端缺页要跨 RNIC、远端队列对、目标端传输栈、远端 NVMe namespace，数据可见后才能回到 GPU（§2.1）。目标端软件栈论文只写 "target-side NVMe stack"（§1）与 "remote NVMe namespace"，没指明是 SPDK target 还是内核 target；initiator 用 SPDK，target 推断同为 SPDK 栈，待核（第五节）。

两个动机（§1、§2.1、§2.2）：

1. 本地机制搬不过去。BaM 证明 GPU 线程能直接发起细粒度存储访问，但一次远端 miss 的链路里，队列对由主机管理，本地设计没回答 GPU 生成的 miss 怎么发布给远端传输、完成怎么对 GPU 代码可见（Motivation 1）。
2. 光有 GPU-direct 数据搬运不够。图 ANNS 还要页缓存驻留、miss 跟踪、GPU 侧 pending/resume 语义；朴素的远端 BaM 路径退化成「GPU 缺页、提交远端读、原地忙等页就绪」，查询之间没有重叠空间（Motivation 2，§1）。

容量动机与测试负载之间有落差。动机说索引超出单 GPU 服务器内存（§1），测试负载 SIFT1M 是 100 万条 128 维向量的合成基准，索引量级在 1 GB 上下（向量约 512 MB 加图邻接数百 MB，推断口径），远小于 48 GB 显存，解聚合是人为放置。容量扩张的动机没有被负载检验，作者在 §7.2 自己承认评估要扩到更大索引。

## 二、机制拆解

三个模块（§3.1，Figure 1）：远端存储（RDMA NVMe-oF 容量）、GPU 侧优化（页缓存、ready 表、pending 状态、resume 队列，全在 GPU 可见内存）、CPU 传输代理（提交、轮询、发布 ready）。

GPU 持有的四件事，逐一对应到机制：

- 查询演化（query evolution）：常驻调度内核（persistent scheduler kernel，§3.3）。search block 反复领活、做图遍历；候选队列、图前沿、查询终止的判断全部留在 GPU，CPU 代理被明确禁止碰这三样（§3.3）。
- 缺页生成（page-miss generation）：遍历步发现缺页时，GPU 代码分配一个缓存槽位，原子占一个请求描述符槽位；描述符记录页号、目标缓存槽位、恢复依赖所需的元数据，ready 位置位后对 CPU 代理可见（§3.2）。无锁描述符是贡献列表里的四个组件之一（§1）。
- pending 状态：缺页的查询标记 pending 并让出 block，调度内核转去跑其他 ready 查询，而不是原地等（§3.3）。
- 恢复决策（resume）：每个缓存槽位对应一条 GPU 可见的 ready 表项；CPU 完成远端读并填页后置位，GPU 恢复时按槽位逐个测试（§3.2）。这个设计把完成发布与查询调度解耦，GPU 搜索路径上不出现共享完成队列。

split-phase 语义贯穿两层：发出 miss，受影响的工作转 pending，独立图工作继续，远端页在 GPU 缓存可见后恢复依赖工作（§2.2、§5.2）。

CPU 传输代理的职责边界（§3.3、§4）：消费 ready 描述符，经 SPDK 提交 RDMA NVMe-oF 读，轮询完成，把返回数据填进 GPU 可访问缓存页，置位 ready 表项；做提交与完成的批处理、控制 outstanding 深度。存在的原因是 NVMe-oF/SPDK 队列对进展由主机管理（§3.3），GPU 驱动不了 QP。

与本地线的接口差异是理解这篇论文的关键一步：

- BaM（本地）：GPU 直接驱动 NVMe 队列，命令构造与完成等待都在 GPU，发起线程自旋（[BaM 深拆](../03_bam-deep-dive.md)口径）。
- CoPilotIO（本地）：NVMe SQ 留显存，命令构造仍在 GPU；CQ 挪主机内存交 CPU 轮询，barrier 唤醒等待 warp（[CoPilotIO 深拆](../05_copilotio-deep-dive.md)口径）。
- GORIO（远端）：GPU 不再构造 NVMe 命令，只发布页级描述符；命令构造、QP 推进、完成轮询全部由 CPU 代理承担。接口抽象从「NVMe 命令」退到「页级描述符加 ready 位」，这是跨 fabric 加队列对主机管理双重约束下的代价。

一处机制空白：论文说返回数据直接进 GPU 可访问缓存页，不经 host 侧 staging buffer 拷贝（§4），但 RNIC 到显存的物理路径（GPUDirect RDMA、BAR1 映射写、还是 pinned 主存中转）全文未写，与 §3.3 CPU worker "fills the corresponding GPU cache slots" 之间缺一环，列入疑点。

## 三、实验与数字

负载（§5.1）：SIFT1M，合成基准（100 万条 128 维 SIFT 向量），DiskANN 式图索引，10,000 查询，recall@10 评估。指标为端到端搜索时间、吞吐（QPS = 10000/时间）与 Recall@10；时间口径是应用自己打印的 benchmark search time，无重复次数、方差与预热说明（§5.1 Metrics）。

五条执行路径的定义（§5.2）：

- GustANN：作者的 SPDK 移植版 GustANN，充当 "state-of-the-art remote-I/O reference"。
- G-Gust：保留 GustANN 式异步查询调度器，后端换成调优过的 GORIO 远端 I/O 路径，隔离子strate 收益。
- BaM：BaM 式 demand-paged 执行模型跑在 NVMe-oF 上，GPU 缺页后发远端读并等页就绪。
- G-ABaM：在 BaM 衍生远端路径上加 ANNS 专属 GPU 调度与 CPU 代理机制，隔离调度层收益。
- GDS：页读基线。

Table 2 全表转录（论文口径，§5.2）：

| 系统    | 时间     | QPS    | 加速                          |
| ------- | -------- | ------ | ----------------------------- |
| G-Gust  | 0.99 s   | 10,058 | 1.31× vs GustANN；121× vs GDS |
| GustANN | 1.30 s   | 7,680  | 参照                          |
| G-ABaM  | 1.77 s   | 5,650  | 4.89× vs BaM；68× vs GDS      |
| BaM     | 8.66 s   | 1,155  | 14× vs GDS                    |
| GDS     | 120.19 s | 83     | 基线                          |

复算（本仓）：1.313、4.893、121.4 / 67.9 / 13.9，全部与论文数字吻合，内部一致；G-Gust 对 G-ABaM 为 1.79×，论文未列这个比值。

两个倍数的对照物与公平性判定，这是引用这张表时最需要的口径：

- 1.31× 的对照物是作者的 SPDK 移植版 GustANN，不是已发表的远端系统。GustANN 本尊是 NSDI '24 reordered pipelining 论文的系统（对应 GORIO 参考文献 [31]；正文提到 GustANN 处不带引文编号，系统名对应外部仓库 thustorage/GustANN，外部口径）。两条路径共用 GustANN 式异步调度器，对比隔离的是远端 I/O 子strate，实验设计成立；但一侧是 "tuned GORIO remote I/O path"，另一侧调参情况（批处理、outstanding 深度、QP 数）未报告，调优不对称的风险存在。
- 4.89× 的对照物是作者自构的 BaM 式阻塞路径。BaM 原系统只支持本地 NVMe，远端版只能是作者移植；其原地忙等行为正是论文 Motivation 2 点名的退化模式，属自设基线。4.89× 证明的是 split-phase 调度层优于阻塞退化路径，不是与任何已发表远端系统的对比。
- GDS 行是类差展示。GDS 是页读路径，本身不提供队列化、页缓存驻留、miss 跟踪、GPU 侧 resume（§5.2 自己说了），121×/68×/14× 反映的是路径类别不同；且 GDS 在两机 NVMe-oF 场景里怎么接入（本地盘？网络块设备？）论文没写，拓扑不明。
- 汇总判定：两个关键倍数的对照物全部为作者自设或自移植路径，全文没有与任何已发表远端 GPU ANNS 或远端存储系统的直接对比。作者的隐含理由是方向无先例（"first" 主张出现两次，§1 与贡献列表），但引用时数字应按自设基线打折。

## 四、归因拆解

标题机制是 GPU-centered remote I/O，主张 GPU 持有搜索调度。数字拆开看（Table 2，论文口径）：

- 最大的单项收益来自调度层对阻塞路径的替换（4.89×），证明 split-phase 优于原地忙等；收益来源论文归为「主成本不在远端带宽，而在遍历等页时丢失的可用 GPU 工作」（§5.2），这个归因有对照支持（同一子strate 上的 A/B）。
- 子strate 替换只带来 1.31×（对 SPDK 移植 GustANN），来源被归为 GPU 可见数据放置加轻量 SPDK/NVMe-oF 传输路径（§5.2），这一句没有测量支撑，两个成分各占多少未拆。
- 最能打的配置 G-Gust（10,058 QPS）用的是 GustANN 式调度器。全 GPU 调度版 G-ABaM 只有 5,650 QPS，差 1.79×（本仓复算），论文正文零字讨论这个内部差距。按论文自己的表，GPU 持有调度的主张在与一个像样的 CPU 侧调度器共享子strate 时尚未被证实；且 G-Gust 的后端是 tuned 版、G-ABaM 的是未言明的 BaM 衍生路径，二者调度器与后端同时不同，1.79× 不构成纯调度器 A/B（推断口径）。
- §7.1 写 "GORIO moves this ownership into GPU-resident execution"，对照表格，这句是对着次优配置说的，讨论节的三个优势（查询状态贴近计算、CPU 省给多 GPU 多租户、合并与选择性检索更易表达）全部没有测量。
- 表述层面，§5.2 的两个对比各隔离一层，设计是干净的；摘要与结论把两层收益打包成 GORIO 的成绩单，引用时要拆开。

6 页篇幅的实验完整度评估：

- 全文一张图（架构 Figure 1）、两张表（平台、结果），评估零图；一个五行端到端表是全部性能证据，微基准零个。
- 单数据集、单召回点、10k 查询；时间无重复与方差说明。
- 贡献列表里列了四个组件（persistent GPU scheduling、controlled CPU proxying、completion-ready tables、lock-free request descriptors，§1），没有逐项消融，全部打包在 G-ABaM 对 BaM 的 4.89× 里。
- 作者自评（§7.2）：评估要扩到 SIFT1M 之外；并开出四个未做的优化方向（lane/页 miss 细调度、miss 合并、target 侧按需物化、多路径 steering）。miss 合并缺席意味着当前版本里跨 lane 重复页请求会原样进传输层。

完整度评级：低，符合 WIP 技术报告水位。机制描述可采信，性能主张建议按自设基线加小样本评估打折引用。

## 五、口径与疑点

短文常见的缺失项逐一检查，共十五条：

1. 对照物公平性：1.31× 与 4.89× 的对照物全部是作者自设或自移植路径（SPDK 移植 GustANN、远端自构 BaM），没有已发表远端系统对照（第三节已详述）。
2. 调参对等性：tuned GORIO 路径对阵移植 GustANN，后者的批处理、QP、队列深度参数未报告。
3. recall 缺失：结论称 "with the same recall"（§8），§5.1 只说做了 recall@10 评估，Table 2 无任何 recall 数值。
4. 无消融：四个调度机制打包进一个对比，无逐项拆分。
5. 无敏感性：缓存容量、outstanding 深度、批大小、QP 数、缓存命中率全部未报；fabric 单次延迟、单 miss 延迟等微基准没有。
6. 端到端与微基准比例：全端到端，微基准零个，评估图零张，性能证据就是一个五行表。
7. 负载规模与动机错位：SIFT1M 为合成基准，索引量级约 1 GB（推断口径），远小于 48 GB 显存，容量解聚合动机未被负载检验；作者自认（§7.2）。
8. 数据物理路径空白：RNIC 到 GPU 缓存页如何 DMA 落地未说明，「不经 host staging buffer」（§4）与 CPU worker 填缓存页（§3.3）之间缺机制环节。
9. 计时口径：应用打印的单次 search time 直接进表，无重复、方差、预热。
10. 目标端栈未指明：initiator 用 SPDK，target 侧只写 "target-side NVMe stack"（§1），SPDK target 属推断。
11. 内部对比未讨论：G-Gust 10,058 QPS 对 G-ABaM 5,650 QPS（1.79×）与标题主张存在张力，正文无解释。
12. 参考文献卫生：[2] GNStor 与 [16] Phoenix 书目元数据缺失（标 "local PDF copy"）；GNStor 是 GPU-native 远端全闪阵列，与本文同题，与 GORIO 的关系无法核对。
13. 无开源与 artifact 声明：全文无仓库链接。
14. 正文引用悬挂：GustANN 多处出现但不带引文编号，对应关系靠跨对参考文献 [31] 与外部 GitHub 仓库确认（本仓已核，外部口径）。
15. "first" 主张两次出现（§1、贡献列表），related work（§6）只用一句「先前的盘驻留 ANNS 系统不提供 GPU-direct 远端路径」支撑，无系统性对照梳理。

## 六、与机制线的位置

机制线（[研究地图](../04_gpu-ssd-research-map.md)）走到 GORIO 是第六站：BaM 发起权进 GPU（本地、自旋）、AGILE 异步化（本地）、CAM GPU 发起 CPU 托管（本地）、CoPilotIO 完成轮询回 CPU（本地 PCIe）、GORIO 整条路径上远端（NVMe-oF）。地图机制线一节的 GORIO 条目前是摘要口径，本篇将其升为全文精读口径。

可迁移的机制：

- GPU 页缓存与缺页生成：BaM 抽象原样保留（§3.1），本地线资产不动。
- split-phase issue/pending/resume：AGILE、CoPilotIO 异步语义的跨网推广；fabric 延迟把 pending/resume 的重要性放大，论文自己在 related work 里这样定位（§6 末段）。
- 描述符环加 per-slot ready 表：GPU 可见内存充当 CPU 与 GPU 的契约，与 CoPilotIO 的 barrier-table 按 cid 查回是同族接口模式，粒度从命令降到页；任何「CPU 代理服务 GPU 请求」的场景可复用。

依赖 RDMA 部署、本地场景用不上的：

- CPU 代理加 SPDK NVMe-oF initiator 整套，QP 主机管理是远端特有的约束；
- RNIC（ConnectX-6 200G InfiniBand）、独立存储服务器、目标端 NVMe-oF 栈；
- 换回本地 NVMe，这些部件全部退化，GORIO 还原成 BaM 衍生路径。

推广成本：从 CoPilotIO 到 GORIO，分工再退一步。CoPilotIO 保 SQ 在显存，命令构造仍在 GPU；GORIO 连命令构造都交给 CPU，GPU 只发页级描述符。跨网能力用接口抽象换的。边界方面：远端化验证只此一家，且停在图 ANNS 一个负载、自设基线口径；§7.1 的多 GPU 多租户优势无数据；MFlashKV 的远端 RDMA 是另一家且为厂商口径，跨硬件不互证（对照地图第五节的第三个研究空白）。

## 疑点与待核清单

- [ ] GustANN 移植版调参（批处理、QP、outstanding 深度）与 GORIO 侧是否对等，待作者后续版本或仓库披露
- [ ] RNIC 到 GPU 缓存页的数据物理路径（GPUDirect RDMA？BAR1 写？pinned 主存中转？）
- [ ] recall@10 数值全文缺失，待补
- [ ] 目标端是否 SPDK NVMe-oF target
- [ ] GDS 基线在两机拓扑中的接入方式
- [ ] GNStor（参考文献 [2]）与 GORIO 的关系，书目信息缺失待外部核对
- [ ] 开源情况：全文无仓库链接，2026-12-25 止未见公开代码
- [ ] 后续版本动向：v2 2026-07-07 之后至 2026-12-25 无 v3，是否投会议待跟踪

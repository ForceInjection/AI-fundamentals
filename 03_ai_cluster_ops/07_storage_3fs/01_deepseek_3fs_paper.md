# DeepSeek 3FS 论文拆解：1 EiB 生产存储的带宽、一致性与兼容性

> **元信息**：核对日期 2026-12-19。源码基线：`deepseek-ai/3FS` 仓库 2026-12-18 版（论文随仓库重新发布入库：`docs/3fs_paper.pdf`，734 KB）；佐证论文：DeepSeek Elastic Compute（DSec），arXiv:2609.22978（v1，2026-09-19）。所有论文断言带行号（pdftotext 文本行），仓库断言带 `file:line`。本文数字全部来自论文与 README，未做独立复测；README 与论文摘要口径不一致处（第七节）已分别标注。

## 结论先行

DeepSeek 在 2026-12-18 重新发布的 3FS 仓库里，把一份专门的系统论文放进了 `docs/3fs_paper.pdf`：《Deployed System: 3FS: A High-Bandwidth Distributed File System for AI Infrastructure》。论文回答的问题是：为什么「堆更多存储服务器」买不来带宽。3FS 当前存了约 1 EiB 数据（含约 100 PiB 专用 KV Cache 实例），聚合 KV Cache 读带宽超过 10 TiB/s（均值 6.3、峰值 10.8 TiB/s）；支撑它的三个设计支点分别是：数据解耦的 FUSE 客户端（元数据走 FUSE、数据走共享内存直通）、FoundationDB 元数据加三条绕开 I/O 路事务的机制、以及 BIBD 组合数学预计算的链表放置。两个月前的 DSec 论文（arXiv:2609.22978，ACM SIGOPS ATC 2026 一审中）又给 3FS 加了一个新角色：agentic 训练 sandbox 的共享镜像存储。

## 一、论文时间线：从开源周仓库到「Deployed System」

3FS（Fire-Flyer File System）在 2025 年 2 月的 DeepSeek 开源周第五天开源，同批发布的还有基于 DuckDB 的数据预处理框架 smallpond（社区分析见[开源周 Day 5 解读](https://substack.com/home/post/p-158109566)与 [Tom's Hardware 报道](https://www.tomshardware.com/pc-components/storage/deepseek-releases-powerful-new-parallel-file-system-fire-flyer-fire-system-made-open-source)）。

这次的新东西是论文本体。2026-12-18，`deepseek-ai/3FS` 仓库以重整后的历史重新发布，`docs/3fs_paper.pdf` 随之入库：标题冠以「Deployed System」，按生产系统论文的规格写，全部评测数据来自生产实例（论文：`All evaluations are collected from or conducted on our production instances, without a dedicated test cluster`）。另一条时间线上的佐证是 DSec：DeepSeek 在 2026 年 9 月挂出 arXiv:2609.22978（v1），arXiv 页面备注其处于 ACM SIGOPS ATC 2026 Operational Systems Track 一审阶段；3FS 论文反过来也引用了它（论文行 229-232：`our agent sandbox platform (i.e., DSec [22]) to store container base images and workspaces`）。两篇论文互相印证（见第九节）。

3FS 的早期设计文档（2025-03 版 design_notes，四组件视角：cluster manager / metadata / storage / client 与 RDMA 组网）本仓已有拆解：[04_cloud_native_ai_platform/storage/deepseek_3fs/01_deepseek_3fs_design_notes.md](../../04_cloud_native_ai_platform/storage/deepseek_3fs/01_deepseek_3fs_design_notes.md)。本文按新论文讲设计动机与生产数字，与那篇互补不重复。

## 二、问题三角：带宽、一致性、兼容性

论文摘要给出的 workload 锚点是一个专用 KV Cache 实例：存约 100 PiB 的 KV Cache，可观测 TTL 为 API 3 天、chatbot 7 天，平均命中率高于 95%；KV Cache 块粒度约 440 KiB（DeepSeek-V4-Flash）。这种负载要求高随机读写带宽，而论文的判断是：带宽不是加服务器就能线性买到的（论文行 13：`achieving high bandwidth is not merely a matter of adding more storage servers`）。

约束来自三角：**一致性**（数据预处理、训练、在线服务都依赖 3FS，不能做成 eventual consistency）；**兼容性**（集群里异构客户端 x86/ARM、不同内核版本都要能挂载）；**带宽**（随机读为主）。三者互相顶：兼容性最好的 FUSE 客户端并发受限，随机读拉不满带宽；像 Lustre 那样做内核模块性能好，但调试维护复杂、升级可能要停机重启（论文行 507-511）。整篇论文的设计就是在这三角里找解。

## 三、客户端：data-decoupled FUSE

![3FS 三角色：客户端 data-decoupled FUSE（元数据走 FUSE kernel module，性能数据走应用与 daemon 间共享内存 Iov/Ior、io_uring 式、RDMA 直传、batch 凑批按 chunk server 聚合 RPC）；元数据服务 ×3 挂 FoundationDB 与 cluster manager；chunk servers 全 Direct I/O、CoW + RocksDB 原子提交、BIBD 链表放置](assets/storage3fs-01-architecture.png)

3FS 的客户端把「元数据路径」和「数据路径」拆开（论文行 527-545）：

- **元数据与通用访问走 FUSE**：POSIX 兼容、异构内核兼容，负责 open/close、目录操作与资源回收；
- **性能 I/O 走共享内存直通**：应用与用户态 FUSE daemon 之间维护两类共享结构：`Iov`（共享数据缓冲区，daemon 直接把它注册给 RDMA NIC，网卡与 Iov 间直传）；`Ior`（submission/completion 队列对，请求里写 Iov 区域、文件句柄与偏移）；
- **交互模型照搬 io_uring 的 submission-completion**：数据不经过 FUSE kernel module，也消掉了应用到 daemon 的那次拷贝。

批处理是为一等公民设计的：注册 Ior 时可指定 batch size，凑批后 daemon 一次取走、按 chunk 边界拆成 chunk I/O，指向同一 chunk server 的请求聚合成单个 RPC（论文行 550-553），正好对上 KV Cache 按块批量随机读的形态。仓库里这条接口叫 USRBIO（README.md:15：`Provides FUSE and USRBIO (user-space ring-based I/O) interfaces`），fio 引擎实现在 `benchmarks/fio_usrbio/`，核心源码在 `src/fuse/BlobUsrbio*.h/cc`。

## 四、元数据：FoundationDB 与绕开 I/O 路事务的三条机制

元数据存 FoundationDB 换一致性，代价是元数据操作会落到 I/O 路上：文件读需要 open、文件写需要 size 更新，各占一个 FDB 事务（论文行 23-27）。论文给出三条缓解机制（§3.4）：

1. **只读 open 不持久化**：降级为一次 stat，没有任何 FDB 写，代价是放宽了 POSIX 的 unlink 语义（论文行 681-684）；
2. **size/mtime 批量上报**：客户端本地记录最大写位置与最新 mtime，默认每 5 秒向 metadata service 合并上报；需要精确值时（fsync/close）由 metadata service 反查 chunk server 重建（论文行 691-694、648-654）；
3. **rendezvous hashing 分区**：同一 inode 的 size/mtime 更新被路由到固定的 metadata service 串行合并，减少 FDB 事务冲突（论文行 655-661）。

## 五、数据面：chunk server 的纪律

文件切成 fixed-size chunks，跨多台 chunk server 组成 chains（多副本）或 EC stripe。chunk server 本身的写法很克制（论文行 497-517），五条纪律：

- 全量 Direct I/O：不用页缓存，也不自建数据缓存；
- chunk 更新走 copy-on-write：新数据写进新分配的块，再原子更新 RocksDB 里的元数据，这一步就是提交点；
- 空间不够用 `fallocate` 扩本地文件；
- 为提高 fallocate 并发，每个 chunk size 维持约 256 个本地文件；
- append 绕过 CoW，直接追加。

chunk 的块分配用 RocksDB 里的 bitmap 管理。

## 六、BIBD 链表放置：把组合数学写进存储

![BIBD 链表放置：7 节点 Fano 平面示例（v=7 k=3 λ=1）的 chain table 矩阵：每节点进 3 条 chain、任意两节点同现恰 1 次；节点 A 故障时其流量按 chain 均匀摊到 B–G，没有热点替补；chain table 离线预计算，文件按 inode 伪随机选 chain 子集](assets/storage3fs-02-bibd.png)

副本与 EC 的数据放置被统一成一个问题：构造一张 chain table。chain 是「存一个 chunk 副本组（或 EC stripe）的服务器集合」，chain table 是全部 chain 的集合。论文把它形式化为 BIBD（Balanced Incomplete Block Design，论文行 733-741）：存储节点是点、chain 是块，要求每个节点出现在约相同数量的 chain 里、任意两个节点同现的次数也相同。这样任一节点故障，它的流量会均匀摊到其余所有节点，而不是砸到少数替补上。chain table 离线预计算，每个文件按 inode 做伪随机从中选 chain（论文行 716-724）；EC 场景下一条 chain 就是一个 stripe 的服务器集合（论文行 118-119）。

## 七、生产部署：240 节点、1 EiB 与周期性的写突发

![生产数字卡：~1 EiB 全实例总量、240 存储节点（两副本 ~64 PiB）、KV Cache 聚合读 >10 TiB/s（均值 6.3 峰值 10.8）、集群级读峰值 4.67 TiB/s、写峰值 3.23 TiB/s（每 20 分钟突发 ~6 秒 = checkpoint）、KV Cache 读中位延迟 14.7 ms、TTL 3 天/7 天、命中率 >95%、Smallpond GraySort 110.5 TiB 用时 30m14s](assets/storage3fs-03-production.png)

**集群配置**（论文行 929-935）：240 个存储节点，单节点 1× EPYC 9A85（96 核）+ 12× 96GB DDR5-6400 + 20× 30.72TB PCIe 5.0 SSD + 2× ConnectX-7 400Gbps，RoCE 组网，两副本下约 64 PiB 容量；这个实例主要存训练/推理 checkpoint、训练数据集与研究者临时数据。三个 metadata service 部署在独立物理节点上，同机还跑 FoundationDB 与 cluster manager。

**带宽数字**要分场景读：

- 集群级（Figure 3，一天内的生产数据）：读均值 0.96 TiB/s、峰值 4.67 TiB/s；写均值 0.25 TiB/s、峰值 3.23 TiB/s。**写是高度突发且周期的：每 20 分钟抬升到约 3 TiB/s 持续约 6 秒，对应 checkpoint 写入**（论文行 1030-1036）。注意 3.23 TiB/s 是写峰值，它与「>10 TiB/s」不是同一口径：后者是 KV Cache 实例的聚合**读**带宽（均值 6.3、峰值 10.8 TiB/s，论文行 53-55、1325-1327）。
- KV Cache 读延迟：每请求中位延迟 14.7 ms（论文行 1329）。
- 数据预处理：smallpond（基于 DuckDB 的分布式数据处理引擎，DeepSeek 自研）经 3FS 的 FUSE 接口读写 checkpoint，GraySort 基准 110.5 TiB 用时 30 分 14 秒，3FS 峰值读 1105.3 GiB/s、写 230.05 GiB/s（论文行 1180-1187、1074-1079）。

**口径提醒**：仓库 README 与论文摘要的数字不完全一致：README.md:58 写 KV Cache 专用实例为 300 节点、TTL「至少 2.7 天（API）/7.7 天（chatbot）」、命中率 95.0%（V4-Flash）/97.6%（V4-Pro）、写带宽 530 GiB/s（峰值 858 GiB/s）；论文摘要写 3 天/7 天、>95%。两组数字来源不同（README 是另一实例/另一时点口径），引用时必须注明出处，不可混用。论文正文 Figure 7 还给出最低命中率 94.1%/96.2%（论文行 1219-1221）。

## 八、需求层面的取舍：可丢弃的 KV Cache 与传统分布式文件系统

**传统分布式文件系统（HDFS、Ceph、Lustre）的核心需求是数据不可丢**：SLO 写的是持久性，复制与纠删码是第一等公民，文件系统语义里没有「过期」这个概念。一个块只要还在，就必须能正确读出。

3FS 最主要的 workload 需求恰好相反。KV Cache 是可丢弃数据：块丢了可以重算或回源，损失的是性能（命中率下跌、回源带宽），不是正确性；TTL 就是它的需求语义（API 3 天、chatbot 7 天），命中率高于 95% 才是 SLO。这两种需求没法用同一套默认配置满足，这也是 KV Cache 走专用实例（约 100 PiB）、与 checkpoint 和训练数据集分开部署的原因：各自的容量、淘汰策略与命中率目标互不牵制。

3FS 在需求层面的选择，是保留一套带一致性的文件系统、把「保存多久、丢了怎么办」交给部署层按 workload 回答（KV Cache 专用实例、checkpoint 走通用实例），而不是为可丢弃数据单独砍掉一致性、造一个「缓存专用文件系统」。丢可以，不一致不行：缓存块被多个推理副本共享读取，版本互相不一致是正确性问题。

**对比口径**：本节只在需求层面对比；实现层面（3FS 的 chain 复制与 FDB 元数据 vs 传统系统的具体机制）论文没有给出正面对照基准，我们也没有实测数据，不做结论；支撑这套需求的机制拆解见 [03 篇 chain 复制与故障恢复](03_chain_replication.md)。相关工作引用的只有 Lustre 内核模块路线的取舍（论文行 507-511）。

## 九、3FS 的新角色：DSec 里的 sandbox 镜像存储

DSec（arXiv:2609.22978）是 DeepSeek 为大规模 agentic 训练建的沙箱基础设施，与 RL 训练框架协同设计，已部署多套规模单元集群。它与 3FS 的关系在存储：sandbox 的 base image 与 workspace 都以 3FS 为共享后端（DSec 论文行 277、462）；镜像数据存 3FS、启动与运行时按需拉取（DSec 论文行 385）；容器镜像离线转成 EROFS、数据留在 3FS，MicroVM 磁盘镜像以 OverlayBD 格式叠在同一存储上（DSec 论文行 462-465）。3FS 论文侧的对应表述是把它称作 `our agent sandbox platform (i.e., DSec [22])`（论文行 229-232）。存储层的通用性让它在训练基础设施之外又长出了一个 agentic 基建的用法。

## 十、落地衔接

- 本文与本仓 [22 篇 GPU 存储访问](../../02_gpu_programming/02_cuda/22_gpu_storage_access.md) 互补：22 篇讲 GPUDirect Storage 的单机直通路径，论文并未给 3FS 配 GPUDirect Storage（全文无 GPUDirect 表述，论文行 183 只提 checkpoint I/O 受 GPU 节点 PCIe 带宽限制），3FS 的客户端直通走的是 RDMA + 共享内存；
- BIBD 放置与第六节的 chain table 思路，对自建分布式存储（如 Ceph 的数据分布调优）是一个可借鉴的参照系；
- DSec 一审中的 ATC 2026 若录用，值得跟进其正式版：sandbox 存储这一节大概率会补充 3FS 的生产运维细节。

## 参考与链接

- 3FS 论文：[docs/3fs_paper.pdf](https://github.com/deepseek-ai/3FS/blob/main/docs/3fs_paper.pdf)（仓库 2026-12-18 版；本地存档 `papers/3fs-paper-2026-12-18.pdf`，本文行号以此为基准）
- 3FS 仓库：[deepseek-ai/3FS](https://github.com/deepseek-ai/3FS)（10,777★，as-of 2026-12-19）
- DSec 论文：[arXiv:2609.22978](https://arxiv.org/abs/2609.22978)（ACM SIGOPS ATC 2026 一审中，见 arXiv 页面备注）
- 开源周 Day 5 社区解读：[In-Depth Analysis of 3FS and Smallpond](https://substack.com/home/post/p-158109566)
- 3FS 性能实测笔记：[Henry Zhu: 3FS Performance Journal](https://maknee.github.io/blog/2025/3FS-Performance-Journal-1)
- 本仓相关：[22 篇 GPU 存储访问](../../02_gpu_programming/02_cuda/22_gpu_storage_access.md)

## 源文件索引

| 文件                                                                    | 关键内容                                       | 引用点                                                                                                                  |
| ----------------------------------------------------------------------- | ---------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `papers/3fs-paper-2026-12-18.pdf`（本地存档，上游为 [docs/3fs_paper.pdf](https://github.com/deepseek-ai/3FS/blob/main/docs/3fs_paper.pdf)；行号为 pdftotext 提取文本行） | 论文全文：问题三角、三角色设计、BIBD、生产部署 | 行 8-14、22-37、497-553、566、648-694、699-741、799-802、913-935、1028-1036、1074-1079、1180-1187、1219-1221、1325-1331 |
| `deepseek-ai/3FS/README.md`                                             | USRBIO 接口说明、300 节点 KV Cache 口径        | `:15`、`:52`、`:58`                                                                                                     |
| `deepseek-ai/3FS/src/fuse/BlobUsrbio*.h/cc`                             | USRBIO 共享内存接口实现                        | 文件名级                                                                                                                |
| `deepseek-ai/3FS/benchmarks/fio_usrbio/README.md`                       | fio USRBIO 引擎（hf3fs_usrbio.so）             | `:1`、`:18`                                                                                                             |
| `papers/dsec-2609.22978.pdf`（本目录存档；行号为 pdftotext 提取文本行） | DSec：sandbox 镜像存储在 3FS、EROFS/OverlayBD  | `:277`、`:385`、`:462-465`                                                                                              |

# 存储专题：DeepSeek 3FS

DeepSeek 的高带宽分布式文件系统 3FS（Fire-Flyer File System）：为 AI 训练与推理 workload 设计，元数据存 FoundationDB，数据面全 Direct I/O + CoW，客户端走 data-decoupled FUSE 与 USRBIO 共享内存直通。2026-12-18 仓库重发时随 `docs/3fs_paper.pdf` 公开了专门的系统论文。

- [DeepSeek 3FS 论文拆解：1 EiB 生产存储的带宽、一致性与兼容性](01_deepseek_3fs_paper.md)：论文全文拆解（行号定位）：问题三角（带宽/一致性/兼容性）、data-decoupled FUSE 客户端（Iov/Ior 共享内存、io_uring 式、按 chunk server 聚合 RPC）、绕开 I/O 路事务的三条元数据机制、BIBD 链表放置、240 节点生产集群实测（~1 EiB、KV Cache 读峰值 10.8 TiB/s、写每 20 分钟突发 = checkpoint）、README 与论文口径差异标注、DSec（ATC 2026 一审）里 sandbox 镜像存储的新角色，以及可丢弃 KV Cache 与传统分布式文件系统在需求层面的取舍对比（2026-12-19）
- [USRBIO 源码深拆：3FS 怎么把 FUSE 的数据路径搬进共享内存](02_usrbio_io_ring.md)：vnext 分支源码逐跳拆解（HEAD `690c46a`）——应用侧 C API 六步初始化序、共享内存两条建立协议（/dev/shm symlink 与 memfd fd-reg）、ring 布局与 ioLen bit63 提交位、自创管道门铃、daemon 三 watcher 与凑批三模式（io_depth 同名不同义）、按 chunk 拆分与按 {NodeId, ChainId} 聚合、-EAGAIN 背压无 overflow、blob 目录第二协议面；与 io_uring 逐点对照（2026-12-20）
- [chain 复制与故障恢复源码深拆：3FS 的读写提交语义](03_chain_replication.md)：写路径四步（doUpdate → doPersist → forward → doCommit，HeadTarget + reliableForwarding）、CoW 双版本承载「已传播未提交」、LoadBalance 读任意 SERVING 副本、chunk engine 已重写为 Rust（单 WriteBatch 原子）、心跳判死与 FDB 租约主选举（无 ZooKeeper）、generateNewChain 重排与版本化拉取路由、CR→EC 双形态与 ec_worker 后台转换、三个 GC 层面辨析（2026-12-20）
- 附：02 篇篇末「FUSE 本身是怎么回事」一节以 securefs（透明加密 FUSE 文件系统）为活例讲 FUSE 架构与两层 API，并与 3FS 的路径拆分对照

## 实测与复跑材料

- 论文 PDF：[deepseek-ai/3FS 的 docs/3fs_paper.pdf](https://github.com/deepseek-ai/3FS/blob/main/docs/3fs_paper.pdf)
- DSec 论文：[arXiv:2609.22978](https://arxiv.org/abs/2609.22978)

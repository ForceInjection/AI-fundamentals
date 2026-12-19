# 存储专题：DeepSeek 3FS

DeepSeek 的高带宽分布式文件系统 3FS（Fire-Flyer File System）：为 AI 训练与推理 workload 设计，元数据存 FoundationDB，数据面全 Direct I/O + CoW，客户端走 data-decoupled FUSE 与 USRBIO 共享内存直通。2026-12-18 仓库重发时随 `docs/3fs_paper.pdf` 公开了专门的系统论文。

- [DeepSeek 3FS 论文拆解：1 EiB 生产存储的带宽、一致性与兼容性](01_deepseek_3fs_paper.md)：论文全文拆解（行号定位）：问题三角（带宽/一致性/兼容性）、data-decoupled FUSE 客户端（Iov/Ior 共享内存、io_uring 式、按 chunk server 聚合 RPC）、绕开 I/O 路事务的三条元数据机制、BIBD 链表放置、240 节点生产集群实测（~1 EiB、KV Cache 读峰值 10.8 TiB/s、写每 20 分钟突发 = checkpoint）、README 与论文口径差异标注，以及 DSec（ATC 2026 一审）里 sandbox 镜像存储的新角色（2026-12-19）

## 实测与复跑材料

- 论文 PDF：[deepseek-ai/3FS 的 docs/3fs_paper.pdf](https://github.com/deepseek-ai/3FS/blob/main/docs/3fs_paper.pdf)
- DSec 论文：[arXiv:2609.22978](https://arxiv.org/abs/2609.22978)

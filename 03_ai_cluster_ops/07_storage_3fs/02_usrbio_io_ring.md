# USRBIO 源码深拆：3FS 怎么把 FUSE 的数据路径搬进共享内存

> **元信息**：核对日期 2026-12-20。源码基线：`deepseek-ai/3FS` vnext 分支 HEAD `690c46a`（2026-12-18，本地完整克隆逐文件核对，所有断言带 `file:line`）。姊妹篇：[01 篇 3FS 论文拆解](01_deepseek_3fs_paper.md)（论文口径）、[04_cloud 的 design_notes 拆解](../../04_cloud_native_ai_platform/storage/deepseek_3fs/01_deepseek_3fs_design_notes.md)（2025-03 版设计笔记）。本文按「为什么搬 / 怎么搬 / 效果如何 / 有什么要注意」四问组织；GPUDirect 与存储后端不在口径内。

## 结论先行

3FS 客户端有两条路：元数据与常规文件操作走标准 FUSE（兼容性的来源，见第一节）；性能数据的读写不进内核，应用把请求写进一块与用户态 FUSE daemon 共享的内存环形队列（这套机制叫 USRBIO）。这条共享内存链路的运转方式：应用往 `IoArgs` 槽位里填请求、推一个 `sqeHead` 指针、再向一根管道写 1 字节「门铃」；daemon 扫描到就凑批处理，完成写回 `IoCqe` 并 `sem_post`，应用收割后还要向门铃写 1 字节归还槽位。全程零内核 FUSE 数据路径、零应用到 daemon 的数据拷贝。拆完这条链路（vnext HEAD `690c46a`），有三个超出直觉的事实：顶层 `hf3fs_fuse/` 目录是 Python SDK 不是 daemon 源码（daemon 在 `src/fuse/hf3fs_fuse.cpp`）；`iov_limit`（默认 1_MB）限制的是注册条数不是共享内存字节数；CQ 没有 overflow 机制，用 `-EAGAIN` 背压代替，应用必须把「队列满」当常态处理。

## 一、为什么搬：先说为什么是 FUSE，再说为什么绕开它的数据路径

3FS 客户端首先是一个 FUSE 文件系统，这是兼容性约束下的选择：mount 之后任何应用都能用标准 POSIX 接口读写，训练框架、数据预处理与在线服务不必为 3FS 改造一行代码；集群里的异构客户端（x86/ARM、不同内核版本）也只要内核支持 FUSE 这个通用框架即可挂载（论文行 22-27）。

问题出在数据路径。3FS 最吃带宽的场景是 KV Cache 的批量随机读：块粒度约 440 KiB（DeepSeek-V4-Flash），一次推理要按块读一大批，目标是打满 RDMA 网卡的带宽（论文行 8-14）。论文摘要对 FUSE 的判词是「provides the compatibility we need, but its limited concurrency makes it difficult to achieve high bandwidth for random reads」（论文行 20-22）：兼容性给足了，随机读带宽拉不满。

具体到 FUSE 的数据路径，坎有三道：

1. **内核往返**：每次读写都要进 FUSE kernel module 再转到用户态 daemon，请求路径绕一圈内核；
2. **数据拷贝**：数据要从 daemon 缓冲拷到应用缓冲，多占一跳内存带宽；
3. **并发受限**：daemon 逐个处理内核转来的请求，并发上不去。

「改内核模块」是一条现成的性能路（Lustre 路线），但 3FS 明确放弃了：跨异构硬件与多内核版本维护内核模块的工程复杂度高，内核态 bug 直接威胁生产稳定性，升级可能要停机甚至重启（论文行 507-511）。剩下的解法就是把兼容性和带宽拆开：**元数据与通用访问留在 FUSE（量小、吃兼容性），性能数据路径搬进共享内存（量大、吃带宽）**，这套数据接口就是 USRBIO。

## 二、怎么搬（上）：数据缓冲（Iov）与两条建立协议

USRBIO 的「数据缓冲」不是一个指针数组，是一整块应用与 daemon 共享的大内存：应用侧结构 `hf3fs_iov`（`src/lib/api/hf3fs_fuse_io.h:17-26`）只有 `base` 指针、`size`、`block_size`、`numa` 与一个 16 字节 `id`；daemon 侧对应 `ShmBuf`（`src/lib/common/Shm.h:21-97`）。请求里用 `(bufId, bufOff)` 二元组定位这块内存中的位置（`src/lib/api/FuseIo.cc:1267-1272`）。

缓冲的建立走 `src/lib/api/FuseIo.cc` 的固定初始化序（第一步）：

- 协议 A（默认）：应用 `shm_open` 创建 `/dev/shm/hf3fs-iov-<uuid>`（`FuseIo.cc:401-407`），再在挂载点虚拟目录建 symlink `<mount>/3fs-virt/iovs/<uuid>[.b<bs>][.r|w<depth>][.t<timeout>][.f<flags>]` 指向它（`FuseIo.cc:431-448`），daemon 读 symlink 目标 mmap（`src/lib/common/Shm.cc:170-202`）；ring 注册完成后应用 unlink shm 文件（`FuseIo.cc:449-451`），路径只在建立时用一次；
- 协议 B（`iov_fd_register=true` 且 features 列出 `fd-reg`）：`memfd_create` + `ftruncate` + 三重封印（`F_SEAL_SHRINK|F_SEAL_GROW|F_SEAL_SEAL`），控制文件里写 `fd:<n>[,<doorbellRead>]`，daemon 经 `/proc/<tgid>/task/<tid>/fd` 直接打开（`FuseIo.cc:181-237`、`src/fuse/IovFdRegister.h:12-17`）；`HF3FS_USRBIO_FD_REG=0` 强制回协议 A（`FuseIo.cc:100-102`）。

完整的初始化序是六步（`FuseIo.cc`）：`hf3fs_iovcreate*`（`:353-474`）建缓冲 → `open()` 拿 fd → `hf3fs_reg_fd`（`:1158-1206`）注册 → `hf3fs_iorcreate2/3/4/5`（`:1025-1092`）建 ring（flags 支持 `HF3FS_IOR_ALLOW_READ_UNCOMMITTED=1`、`FORBID_READ_HOLES=2`、`STRICT_BATCH=4`，`hf3fs_fuse_io.h:202-204`）→ `hf3fs_prep_io`（`:259`）+ `hf3fs_submit_ios`（`:268`）提交 → `hf3fs_wait_for_ios`（`:277-281`）收割。不想写 C 的用户有三层封装可选：C++ 高层 `src/lib/api/HighLevelFuseIo.h`（默认 16 线程 / 32 MiB / 1024 深度，`:12-19`）、顶层 Python 包 `hf3fs_fuse/io.py`、以及 fio 引擎 `benchmarks/fio_usrbio/`。

上限方面有一个名字容易误导的配置：`iov_limit` 默认 `1_MB`（`src/fuse/FuseConfig.h:111`）限制的是 **iov/ior 注册条数**（`FuseClients.cc:121-122`），不是共享内存字节数。daemon 对单个缓冲的大小没有配额，只检查非空与 ring 可容纳（`src/fuse/IovTable.cc:172-179`）。

## 三、怎么搬（下）：Ior 提交、门铃与凑批

![USRBIO 提交与完成：应用（hf3fs_prep_io 填 IoArgs → addSqe 推 sqeHead → submit_ios 置 ioLen bit63 → 门铃管道写 1 字节）— 共享内存（IoArgs/IoSqe/IoCqe 数组 + cqeSem 信号量 + atomic_ref 控制指针）— FUSE daemon（信号量/门铃双 watcher、scanIoRings → iojq 1024 队列 128 协程 → jobsToProc 凑批 → PioV chunkIo → buildBatches → addCqe + sem_post）；背压用 -EAGAIN 无 overflow](assets/usrbio-01-ring.png)

**ring 布局**（`src/fuse/IoRing.h:31-63`）：`IoArgs` 是 SQE 载荷（`bufId[16]` + `bufOff` 定位 Iov 内区域、`fileIid` 是 inode 号、`fileOff`/`ioLen`、`userdata`）；`IoSqe` 只有 `index + userdata`（指向 IoArgs 槽位的间接层）；`IoCqe` 是 `index / reserved / result / userdata`。并发控制用 `std::atomic_ref<int32_t>` 的 `sqeHead/sqeTail/cqeHead/cqeTail`（`:338-345`，默认 seq_cst）。

**提交是显式的**，这是与 io_uring 的关键差异。`hf3fs_prep_io` 填好 `IoArgs` 后 `addSqe()` 写入 `sqeSection[h]` 并推进 `sqeHead`（`IoRing.h:273-289`），此时请求还未提交；`hf3fs_submit_ios` 对最后一条 `setSubmit(true)`（实现是 `ioLen |= (1ULL << 63)`，`:42-50`）再推 `sqeHead`（`:303-308`）。bit63 就是提交标志，strict batch 模式靠它切批。

**门铃也是自创的**。`src/fuse/IoRingDoorbell.h:14-20` 的注释逐字：

```text
// The doorbells of io rings registered by fd. A client library makes one pipe
// per process and mount and names it in every ring registration; it writes a
// byte to it when it submits IOs or frees CQ slots, in place of posting the
// /dev/shm submit semaphore.
```

门铃是每进程每 mount 一根匿名管道：应用 `write` 1 字节（管道满 EAGAIN 被有意忽略，`src/lib/api/FuseIo.cc:855-864`）；fd 不可用时退化为 `/dev/shm/sem.hf3fs-submit-ios.<uuid>` 的 `sem_post`（`IoRing.h:433-444`，`.ph`/`.pl` 路径别名兼容旧客户端）。daemon 侧 `IoRingDoorbell.cc:111-153` 用 `epoll_wait` 等所有管道，读到 N 字节就欠 N 轮扫描，单次唤醒最多补 `kMaxRoundsPerWakeup = 1024` 轮。

**daemon 侧**的扫描循环在 `src/fuse/FuseClients.cc:479-504`（`scanIoRings`），两条唤醒路径：信号量 watcher `watch()`（`:528-570`，`sem_timedwait` 超时 `submit_wait_jitter` 默认 1 ms，`FuseConfig.h:142`；可选忙等 `io_watch_spin_us` 默认 0，`:165`）与门铃 watcher `watchDoorbells()`（`:515-526`，epoll 无限期阻塞）。扫到未认领的 SQE 就打成 `IoRingJob` 丢进 `iojq`（容量 `io_jobq_size = 1024`，`:189`），由 `batch_io_coros = 128` 个协程消费（`:195`）。

![daemon 侧管线：唤醒路径（信号量 watcher sem_timedwait 1ms / 门铃 watcher epoll 等管道 / 可选忙等 io_watch_spin_us 默认关）→ scanIoRings 打包 IoRingJob 入 iojq 1024 由 128 协程消费；jobsToProc 三模式（io_depth>0 等满一批 = 论文的 drains one batch / 0 ASAP / <0 限量+timeout）；fio 的 ior_batch=1 走 STRICT_BATCH 按提交位切批；处理管线 PioV::chunkIo 拆 → buildBatchesFromOps 聚合 → batchRead/Write](assets/usrbio-02-daemon.png)

**凑批三模式**由注册时编码进 ring 名的 `io_depth` 决定（`src/fuse/IoRingQueue.cc:54-136` 的 `jobsToProc`）：`> 0` 等满 `io_depth` 个再处理（`cqeAvail` 不够就先不取，对应论文的 `drains one batch`）；`= 0` 来多少处理多少（ASAP）；`< 0` 每次至多取 `-io_depth` 个且带 timeout 等待。fio 引擎的 `ior_batch=1` 走另一条路：`hf3fs_iorcreate5` 强制 `io_depth=0` 加 `HF3FS_IOR_STRICT_BATCH`（`FuseIo.cc:1078-1092`），批的边界由每条 SQE 的提交位切分（`jobsToProcStrict`，`IoRingQueue.cc:27-52`）。论文里「凑满一批」对应的是 `io_depth>0` 路径，两者机制不同。

凑批之后进入数据面：`IoRing::process` 调 `PioV::chunkIo`（`src/fuse/PioV.cc:164-208`）按文件 layout 的 `chunkSize` 把文件 I/O 拆成 chunk I/O（`chunkOff = off % chunkSize`，超 `chunkSizeLim` 再切）；再进 `src/client/storage/StorageClientImpl.cc:866-880` 的 `buildBatchesFromOps`，按 `{NodeId, ChainId}` 分组，同节点的请求合成一个 RPC。

**完成与错误**：daemon 每批完成后 `addCqe` 加 `sem_post`（`IoRingQueue.cc:183-198`）；应用 `hf3fs_wait_for_ios` 先扫 CQ 再 `sem_timedwait`（1 ms 粒度，`FuseIo.cc:1425`），也可选 FUSE_POLL 路径：`hf3fs_ior_get_fd` 打开 `poll-ior` 虚拟文件并 `ioctl` 绑定 ring（`FuseIo.cc:1335-1350`，需 `enable_fuse_poll = true`，默认 false，`FuseConfig.h:29`；实现 `src/fuse/IoRingPoll.h:148-159`）。错误码经 CQE 的 `result` 以负 errno 传回（`IoRingQueue.cc:190`）。

## 四、效果如何：机制收益与论文口径的数字

![一次 KV Cache 块读的完整链路（USRBIO）：1 open() 走 FUSE 元数据路径（仅一次）→ 2 hf3fs_prep_io 填 IoArgs 槽位 → 3 提交（ioLen bit63 + 推 sqeHead + 门铃）→ 4 daemon 凑批与 chunkIo 拆分 → 5 buildBatchesFromOps 聚合 batchRead RPC → 6 RDMA 数据直写 Iov → 7 chunk servers Direct I/O 读 NVMe → 8 addCqe + sem_post 应用收割](assets/usrbio-03-full-flow.png)

机制上的收益有三笔账，都能从代码结构直接读出：数据不再进内核 FUSE 路径，省掉内核往返与上下文切换；应用与 daemon 共享内存，RDMA NIC 直接读写 Iov，省掉 app→daemon 的整块数据拷贝；凑批加按 chunk server 聚合，把批量随机读压成少量大 RPC。

论文没有给出「FUSE 路径 vs USRBIO 路径」的单独对照基准，端到端数字只能按整体口径引用：KV Cache 实例聚合读带宽超过 10 TiB/s（均值 6.3、峰值 10.8 TiB/s，论文行 53-55、1325-1327）；KV Cache 每请求读中位延迟 14.7 ms，同时保持命中率高于 95%（论文行 1329）；数据预处理框架 smallpond 经 3FS 接口跑 GraySort，110.5 TiB 用时 30 分 14 秒，峰值读 1105.3 GiB/s、写 230.05 GiB/s（论文行 1180-1187、1074-1079）。这些是端到端口径，不能单独归因给 USRBIO；本仓也未做独立复测。

## 五、有什么要注意

**权限模型与常规文件系统不同**。SQE 里放的是 inode 号而不是 fd，内核对它不做任何校验；fd 只在 `hf3fs_reg_fd` 注册时用一次（`FuseIo.cc:1158-1206`）。校验由 daemon 自己做：`src/fuse/UserOpens.h:13-15` 的注释逐字：`A usrbio ring names its files by inode id rather than through a file descriptor, so the kernel checks nothing for it: IoRing::process() asks here whether the ring's user holds the file open for the IO.`。未 open 且 `usrbio_enforce_access`（默认 true，`FuseConfig.h:40`）时回 `-kNoPermission`（`FuseClients.cc:157-175`）。chunk 列表每次 IO 现算（`PioV::chunkIo`），不依赖 open 时缓存的 fd。

**背压是常态而非异常**。CQ 没有 overflow 列表：daemon 认领前计算 `cqeAvail`（`IoRingQueue.cc:90`），CQ 满时 `hf3fs_prep_io` 返回 `-EAGAIN`（`FuseIo.cc:1261-1264`），应用必须处理「队列满」重试。ring 的 `timeout` 参数只在 `io_depth < 0` 时约束凑批等待，不是 per-IO 超时；重试与故障转移由存储客户端的 `RetryOptions` 承担（`src/client/storage/StorageClient.h:620-646`）。

**`io_depth` 同名不同义**：`> 0` 等满一批再处理、`= 0` ASAP、`< 0` 至多取 `-io_depth` 个且带 timeout（`IoRingQueue.cc:93-118`），与 NVMe 语境的 iodepth 不是一回事。`HF3FS_IOR_STRICT_BATCH` 模式下 ring 必须**单线程**使用；非 strict 时同 uid 多进程可共用 ring 但要串行 prep（`hf3fs_fuse_io.h:253-258`）。

**生命周期与共享**：缓冲归属按 `(pid, pidStartTime)` 记录，应用进程关闭 `3fs-virt/iovs` 句柄触发 `RELEASEDIR` 清扫（`src/fuse/virt/IovsNode.cc:264-299`，注释明确 `releases may also arrive late... iovs are matched by (pid, start time), not by pid alone`）；访问控制按 uid（`FuseClients.cc:158`）。同一 buffer 可跨 mount 共享（`hf3fs_fuse_io.h:108-111`），但每个 mount 自建 ior、ring 不共享；daemon 与 mount point 是 1:1（`src/fuse/FuseMainLoop.cc:126`）。

**另外两条**：blob 目录有论文没提的第二个协议面：控制文件 `.hf3fs_usrbio` 的记录协议（`BlobUsrbioRecord.h:23-31`，op ∈ READ/PUT/PUT_EXCL/DELETE，单记录上限 4 GiB，`:18`，执行在 `BlobUsrbio.cc:140-162`），把对象存储的 PUT/GET 语义也塞进了同一个环形队列；ring 优先级机制已整体移除（`FuseConfig.h:136-138` 注释：`usrbio ring priorities are gone: all rings share one job queue`），所有 ring 共享一个由 128 协程消费的任务队列。

## 六、与 io_uring 逐点对照

| io_uring 概念                | USRBIO 对应                                   | 差异                        |
| ---------------------------- | --------------------------------------------- | --------------------------- |
| SQ ring（sqes + index 数组） | `IoSqe sqeSection[]` + `IoArgs ringSection[]` | 双数组间接层                |
| SQE 提交（推进 tail 即提交） | `ioLen` bit63 显式提交位 + 推 `sqeHead`       | 3FS 自创，strict batch 必需 |
| doorbell（硬件寄存器）       | 每进程管道写 1 字节 / POSIX 信号量            | 用户态自创                  |
| eventfd 完成通知             | shm 内无名 `sem_t` + 可选 FUSE_POLL fd        | 3FS 自创                    |
| CQ overflow（NODROP）        | 无，`-EAGAIN` 背压                            | 应用需处理队列满            |
| `io_depth`                   | 语义不同：>0 整批、0 ASAP、<0 限量+超时       | 同名不同义                  |

## 七、附：FUSE 本身是怎么回事（以 securefs 为例）

USRBIO 把数据路径搬出了 FUSE，但整个 3FS 客户端仍以 FUSE 文件系统的形态存在：mount、open、目录操作都还在 FUSE 上。这一节把 FUSE 本身的架构讲清楚，用一个开源项目做活例：[securefs](https://github.com/ForceInjection/securefs)（透明加密文件系统，上游自 2015 年维护至今、847★）。

**FUSE 的基本架构是「内核模块 + 用户态 daemon」**：内核侧的 FUSE 模块把文件操作请求（open/read/write/readdir 等）经 `/dev/fuse` 转给用户态 daemon，daemon 完成实际工作后把结果交回内核，内核再返回给应用。应用全程只看到标准 POSIX 接口，感知不到后面是一个用户态进程在干活。3FS 客户端与 securefs 都是这个架构的实现。

**FUSE 提供两层 API**，securefs 同时用了两层：

- high-level API：填充一张 `fuse_operations` 回调表（getattr/readdir/read/write 等操作对应的函数指针），交给 `fuse_main` 启动，框架负责解析请求。securefs 的实现在 `sources/fuse_high_level_ops_base.cpp:395` 的 `build_ops`（该文件 878 行，覆盖全套操作）；
- low-level API：直接持有 `fuse_session`，应用自己从会话收原始请求缓冲、解析后回复。securefs 在 FUSE2 下走这条路：`sources/fuse2_workaround.cpp:65` 的 `worker_loop` 用多个 worker 调 `fuse_session_receive_buf`（`:80`）收请求、`fuse_session_process_buf`（`:96`）处理。这个文件名本身就说明它是针对 FUSE2 缺内置多线程的 workaround。

**securefs 的工作方式**：把一个真实目录 mount 到挂载点，挂载点看起来是普通文件系统；读写时 daemon 在中间做透明加解密（认证加密 + 概率加密），底层目录里存的是密文。对照 3FS：同样是 FUSE 文件系统，securefs 让**全部 I/O 都走内核 FUSE 路径**（换透明加密与完全兼容），3FS 把**数据路径搬进共享内存、只留元数据在 FUSE**（换带宽）。同一个框架，按 workload 拆路径，这是两份代码共同的设计模式。

## 参考与链接

- 源码仓库：[deepseek-ai/3FS](https://github.com/deepseek-ai/3FS)（vnext 分支 HEAD `690c46a`，2026-12-18）
- 论文与本仓姊妹篇：[01 篇 3FS 论文拆解](01_deepseek_3fs_paper.md) · [design_notes 拆解](../../04_cloud_native_ai_platform/storage/deepseek_3fs/01_deepseek_3fs_design_notes.md)
- FUSE 实例（第七节）：[ForceInjection/securefs](https://github.com/ForceInjection/securefs)（透明加密 FUSE 文件系统，上游 2015 年起维护）
- 应用侧手册：仓库 README（USRBIO 接口与 fio 引擎说明）

## 源文件索引

| 文件                                      | 关键内容                                                       | 引用点                                                                                                                                                   |
| ----------------------------------------- | -------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/lib/api/hf3fs_fuse_io.h`             | 应用侧 C 结构与 API、flags、io_depth 语义                      | `:17-55`、`:37-43`、`:74-80`、`:186-219`、`:202-204`、`:253-258`、`:259-281`                                                                             |
| `src/lib/api/FuseIo.cc`                   | iov/ior 创建、两协议、reg_fd、prep/submit/doorbell/wait        | `:82-87`、`:100-102`、`:181-237`、`:353-474`、`:401-451`、`:855-864`、`:1025-1092`、`:1158-1206`、`:1261-1272`、`:1335-1350`、`:1352-1447`、`:1402-1405` |
| `src/fuse/IoRing.h`                       | IoArgs/IoSqe/IoCqe、提交位、atomic 控制字段、shm 公式、信号量  | `:31-63`、`:42-50`、`:181-201`、`:230-247`、`:273-289`、`:303-308`、`:338-345`、`:362-375`、`:389-444`                                                   |
| `src/fuse/IoRingQueue.cc`                 | jobsToProc 三模式、strict 切批、addCqe/sem_post、cqeAvail 背压 | `:27-52`、`:54-136`、`:90`、`:183-198`                                                                                                                   |
| `src/fuse/IoRingDoorbell.h/.cc`           | 管道门铃与 epoll 消费                                          | `.h:14-20`、`.cc:111-153`                                                                                                                                |
| `src/fuse/IoRingPoll.h`                   | FUSE_POLL 订阅与重试线程                                       | `:49-50`、`:85`、`:148-159`                                                                                                                              |
| `src/fuse/FuseClients.cc`                 | 三 watcher、scanIoRings、权限校验、iovs/iors 表初始化          | `:121-122`、`:157-175`、`:158`、`:189`、`:195`、`:479-504`、`:515-570`、`:423-427`                                                                       |
| `src/fuse/IovTable.cc`                    | 注册名解析、容量校验                                           | `:66-76`、`:78-88`、`:172-179`、`:185`                                                                                                                   |
| `src/lib/common/Shm.h/.cc`                | ShmBuf、shm/memfd mmap                                         | `.h:21-97`、`.cc:170-202`                                                                                                                                |
| `src/fuse/PioV.cc`                        | chunk 拆分（chunkIo）                                          | `:29-69`、`:119-208`                                                                                                                                     |
| `src/client/storage/StorageClientImpl.cc` | buildBatchesFromOps 聚合                                       | `:855-880`、`:866-880`                                                                                                                                   |
| `src/client/storage/StorageClient.h`      | RetryOptions                                                   | `:620-646`                                                                                                                                               |
| `src/fuse/UserOpens.h`                    | open 校验注释与实现                                            | `:13-15`、`:26-30`                                                                                                                                       |
| `src/fuse/virt/IovsNode.cc`               | poll 绑定、RELEASEDIR 清扫                                     | `:218-299`、`:244`、`:256-262`、`:264-299`                                                                                                               |
| `src/fuse/virt/BlobUsrbioNode.h`          | blob 目录控制文件                                              | `:8-13`                                                                                                                                                  |
| `src/fuse/BlobUsrbio*.h/.cc`              | blob USRBIO 记录协议与执行                                     | `.h:18`、`:23-31`、`.cc:76-78`、`:140-162`                                                                                                               |
| `src/fuse/FuseConfig.h`                   | iov_limit、watcher/poll/背压相关默认值                         | `:18`、`:29`、`:35`、`:40`、`:42`、`:111-165`、`:277`、`:305-308`、`:136-138`                                                                            |
| `benchmarks/fio_usrbio/hf3fs_usrbio.cpp`  | fio 引擎选项与行为                                             | `:24-68`、`:88-115`、`:169-197`、`:234-252`、`:289`                                                                                                      |
| `src/lib/api/HighLevelFuseIo.h`           | C++ 高层封装默认值                                             | `:12-19`                                                                                                                                                 |

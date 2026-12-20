# chain 复制与故障恢复源码深拆：3FS 的读写提交语义

> **元信息**：核对日期 2026-12-20。源码基线：`deepseek-ai/3FS` vnext 分支 HEAD `690c46a`（2026-12-18，本地完整克隆逐文件核对，所有断言带 `file:line`）。姊妹篇：[01 篇 3FS 论文拆解](01_deepseek_3fs_paper.md)、[02 篇 USRBIO 源码深拆](02_usrbio_io_ring.md)。本文拆复制写路径、读写提交语义、故障检测与恢复；CRAQ 理论论文（OSDI 2004）为背景引用，不逐行核对。

## 结论先行

3FS 的可靠性不是一个组件，是四层叠出来的：写沿 chain 从 head 逐跳向 tail 传播，每跳「落盘 → 转发 → 后继确认 → 本地 commit」，后继没确认就 Discard：CRAQ 式「已传播未提交」的中间态由 CoW 双版本承载，读永远只见已提交版本；节点故障靠 mgmtd 心跳判死（10 秒发送、30 秒窗口、60 秒判死）；主 manager 用 FoundationDB 租约选举（60 秒租约、10 秒续租），没有 ZooKeeper；故障之后 mgmtd 的 `generateNewChain` 把不可用目标排到链尾并递增路由版本，客户端按版本拉取新拓扑。源码里还有一个论文没写的事实：vnext 分支的 chunk engine 已经重写为 Rust，persist 与 commit 合并为单个 RocksDB WriteBatch 原子落盘。

## 一、CRAQ 理论 30 秒

Chain Replication with Apportioned Queries（OSDI 2004）的核心是两条：写进 head、沿链传到 tail，tail 确认后整条链才对外提交；读则分摊到链上的任何副本（apportioned queries），每个副本都持有完整数据。3FS 的落地与论文口径一致，代码上还保留了 CRAQ 的标志性行为：副本里同时存在「已传播未提交」与「已提交」两个版本（第四节），读路径默认只见已提交那份。

落地的三个角色：client 固定选 chain head 发写请求（`src/client/storage/StorageClientImpl.cc:1953`，`TargetSelectionMode::HeadTarget`）；storage 节点各管自己 chain 上的 segment；mgmtd（cluster manager）维护拓扑与目标状态。

## 二、写路径四步：doUpdate → doPersist → forward → doCommit

![一条 chain 上的写与读：client 写请求固定进 HEAD（HeadTarget），HEAD 的 handleUpdate 四步（doUpdate → doPersist → forward → doCommit），中间经 reliableForwarding/forwardWithRetry 向 MIDDLE、TAIL 传播；读按 LoadBalance 选任意 SERVING 副本，batch_get 只返回已提交版本；CoW 双版本并存，查询未提交 chunk 返回 commitVer = chunk_ver - 1；后继失败走 MetadataOp::Discard，写重试幂等](assets/chain-01-write-path.png)

复制写的全部逻辑在一个协程函数里：`src/storage/service/StorageOperator.cc:1869-1981` 的 `handleUpdate`，四步顺序执行：

1. **doUpdate**：接收本副本的写；
2. **doPersist**：数据落盘（chunk engine 的 CoW 写入 + 元数据进 RocksDB，见第四节）；
3. **forward**：沿 chain 转发给后继（`reliableForwarding.forwardWithRetry`，`StorageOperator.cc:1881`；实现在 `src/storage/service/ReliableForwarding.cc:221-228`）；自己是链尾时返回 `kNoSuccessorTarget` 并视为成功（`:1953-1954`）；
4. **doCommit**：后继确认后才本地 commit（`:1959-1981`）；后继失败则走 `MetadataOp::Discard`（`:1968-1970`）丢弃本副本的未提交版本。

这份实现还有两个语义细节。其一，**写重试是幂等的**：`updateVer` 必须等于已提交版本 +1，已提交的更新重试会返回 `kChunkCommittedUpdate` 并按成功处理（Rust 引擎 `chunk_engine/src/core/engine.rs:723-736`、`StorageOperator.cc:1787-1793`）。其二，**失败即丢弃**：后继不确认就 Discard，本副本不留下半成品。

## 三、读路径与提交语义：CoW 双版本

读与写不对称：client 的读请求默认按 **LoadBalance** 策略选 chain 上任意一个 SERVING 副本（`src/client/storage/TargetSelection.h:40-51` 枚举了 Default/LoadBalance/RoundRobin/Random/Head/Tail/Manual/PreferHead/PreferTail，策略工厂在 `TargetSelection.cc:138-163`）：LoadBalance 按「每节点累计 IO 数最少」挑目标（`TargetSelection.cc:14-46`），把读负载摊满整条链；写与元数据查询固定 HeadTarget。

读看见什么由 CoW 双版本决定。chunk engine 里 writing（未提交）与 committed 两个 chunk 并存；查询元数据时，未提交 chunk 返回 `commitVer = chunk_ver - 1`、状态 CLEAN（`src/storage/store/ChunkEngine.cc:250-252`）；`batch_get` 默认 `allow_uncommitted = false`，只取已提交行（`chunk_engine/src/core/engine.rs:419-510`，未提交在 `:1763` 被过滤）。`readUncommitted` 仅在 BYPASS_DISKIO + BYPASS_RDMA 的调试模式下为真（`StorageOperator.cc:611`）。

服务端还会校验读目标的状态与 chain 版本：目标不在 SERVING 或版本过期就拒绝（`read target is not up to date`，`StorageOperator.cc:646-665`）。没有「让 client 重试」的显式信号：有 pending 写时直接返回 CoW 保留的旧 committed 版本，不会读到半个写；已提交数据的时效由 head 串行化与 chain 版本校验保证。

## 四、chunk engine 已经是 Rust

vnext 分支里论文说的「RocksDB 元数据原子更新」有了更明确的落点：chunk engine 重写为 Rust（`src/storage/chunk_engine/`，C++ 经 cxx.rs FFI 调用）。关键变化是 **persist 与 commit 合并为单个 RocksDB WriteBatch 原子落盘**（`chunk_engine/src/core/engine.rs:1285-1345` 的 `persist_and_commit_chunks`）：「先持久化数据再原子提交元数据」这两步不再有中间态。启动时的恢复逻辑处理未提交分配：`occupy/vacate_uncommitted_positions`（`engine.rs:106-154`）。chunk engine 的 README 对提交语义的原话：`Using RocksDB's WriteBatch ensures **atomic** updates`。注意这个 RocksDB 是本机 chunk 元数据存储，与元数据层的 FoundationDB 无关。

server 侧的磁盘读也有对应设施：`src/storage/aio/` 是异步读线程池（`AioReadWorker` 默认 32 线程、队列 4096、`min_complete 128`，`AioReadWorker.h:25-58`），每个线程持有一个 io_uring ring（`AioStatus.h:41-61`）：server 侧同样在用 io_uring。

## 五、故障检测与主选举：心跳参数与 FDB 租约

心跳链路：storage 侧每 1 秒发送心跳（`src/storage/worker/CheckWorker.h`，`configs/storage_main.toml:313`）；mgmtd 侧的判定参数在 `src/mgmtd/service/MgmtdConfig.h:17-25`：`send_heartbeat_interval` 10s、`heartbeat_timestamp_valid_window` 30s、`heartbeat_fail_interval` 60s；`src/mgmtd/background/MgmtdHeartbeatChecker.cc:27-46` 扫出超时节点触发 `onNodeFailed`。

主 manager 的选举没有 ZooKeeper/etcd：用 FoundationDB 上的租约。`src/mgmtd/background/MgmtdLeaseExtender.cc` 原子扩展租约并校验 `expectSelfPrimary`；默认 `lease_length` 60s、`extend_lease_interval` 10s、写路径校验租约（`MgmtdConfig.h:11-34`）。部署上以 PRIMARY_MGMTD 节点状态对外确认主（`deploy/demo/fs/README.md:120`）。

## 六、故障之后：generateNewChain 与版本化拉取

![节点故障之后：心跳超时 60s → MgmtdHeartbeatChecker onNodeFailed → generateNewChain 不可用目标排链尾 → 路由版本 +1；重排后目标顺序 SERVING/LASTSRV/SYNCING/WAITING/OFFLINE；SYNCING 副本由前驱 ResyncWorker 分页补齐后转 SERVING；路由下发为版本化拉取（10s 轮询，不匹配即刷新重试）；EC 侧 liberasurecode + ISA-L、先复制写后台转 EC、降级读 k+1；主 manager 用 FDB 租约选举](assets/chain-02-recovery.png)

BIBD 链表是静态离线生成的（`deploy/data_placement/` 下的 tabu search C++ 程序，经 `upload-chains` / `upload-chain-table` 上传 CSV）。节点故障后的运行时重排在 mgmtd：`src/mgmtd/service/updateChain.cc:27-101` 的 `generateNewChain` 把不可用目标排到链尾，恢复中的目标走 SYNCING → SERVING；重排后的目标顺序固定为 `SERVING, LASTSRV, SYNCING, WAITING, OFFLINE`（`:97-101`）。每次重排路由版本递增。

拓扑下发是**版本化拉取**而非推送：client 与 storage 携带自己缓存的 `RoutingInfoVersion` 轮询 `GetRoutingInfo`（client 默认 10 秒，`src/client/mgmtd/MgmtdClient.h:55`）；心跳响应不带路由信息。链版本不匹配时服务端拒绝操作（`kRoutingVersionMismatch`），客户端刷新后重试（`src/storage/service/TargetMap.cc:174-188`），与论文行 851-858 的描述一致。

## 七、EC：liberasurecode、ISA-L 与后台转换

EC 编解码走 liberasurecode 库（ISA-L/Jerasure 后端包装，`src/erasure_coding/ErasureCode.cc:11-27` 支持 RS_CAUCHY/VAND 等）加 ISA-L 直调。参数没有代码默认：`add-cr-ec-mapping` 管理命令必填 `--data-fragments` / `--parity-fragments`（`src/client/cli/admin/CrEcMapping.cc:20-22`）。

vnext 分支的 EC 是「CR→EC 双形态」子系统：数据先按复制写，独立的 `ec_worker` 进程后台扫描并转换为 EC：转换参数 `convert_older_than` 默认 1 天（`src/ec_worker/service/EcWorkerConfig.h:33-42`；论文举例的 30 分钟是示例值，语义一致、可热更）。降级读在 client：EC 分片读拿 k+1 个响应、取最先返回的 k 个重建（`src/client/storage/blob/Reconstruct.cc`，设计注释见 `StorageClient.h:404`）。

## 八、补齐与迁移：ResyncWorker 与 migration 工具

副本补齐由 `src/storage/sync/` 的 `ResyncWorker` 承担：它运行在故障目标的**前驱**上（前驱是 source of truth），分页比较 chunk 元数据，把缺失或陈旧的 chunk 整块推给 SYNCING 状态的后继（`ResyncWorker.cc:275-320`、`:865-890`）；`VerifyWorker` 负责校验并产出 legalDataLag / illegalDataLag / remoteExcess 差异清单（`VerifyWorker.h:25-53`）。

`src/migration/` 不是故障自动迁移，是运维触发的「文件级迁移到新 chain table」批处理工具：指定目标链表、新 chunk/stripe size、`transitionSecs`（迁移完成后延迟删除源 chunk，默认 3600 秒）与 cutoff 条件，作业持久化在 SQLite（`migration/migration.toml`）。

## 九、三个 GC 别混淆

3FS 的「回收」有三个不同层面：其一，CoW 旧 chunk 块的回收在 chunk engine 的 allocator 里（先持久化回收事件再改内存状态，见 chunk_engine 的 README）；其二，meta 侧的 `GcManager` 维护文件/目录回收站（`trashDir_` / `orphanDir_`，`src/meta/components/GcManager.h:91`、`:226`）；其三，`src/gc_worker/` 是独立的 KV-cache blob GC 服务：按容量预算、空闲时限与 LRU 规则删除 blob（删除用元数据 etag 做 CAS），与 CoW 回收无关。测试覆盖见 `tests/storage/sync/`、`tests/mgmtd/`（含 `TestUpdateChain`、`TestMgmtdLeaseExtender`）、`tests/storage/client/`（failover/路由刷新/故障注入）。

**回到 01 篇的设计取舍**：[01 篇](01_deepseek_3fs_paper.md) 第八节讨论过，KV Cache 是可丢弃数据（TTL 语义、命中率是 SLO），checkpoint 是不可丢数据（持久性是 SLO）。本文拆的这套机制同时服务两者：一致性是多副本共享读取的正确性前提，块丢了可以重算，版本不一致不行；故障后的 generateNewChain 重排与 ResyncWorker 补齐恢复的则是冗余度本身。冗余回来了，可丢弃 workload 的损失上限是故障窗口内的重算，不可丢 workload 的损失上限是零。01 篇「按 workload 分实例部署」的结论，前提正是文件系统这一层不因数据可丢弃而缩减语义。

## 参考与链接

- 源码仓库：[deepseek-ai/3FS](https://github.com/deepseek-ai/3FS)（vnext 分支 HEAD `690c46a`，2026-12-18）
- CRAQ 理论：[Chain Replication with Apportioned Queries (OSDI 2004)](https://www.usenix.org/legacy/event/osdi04/tech/full_papers/vanrenesse/vanrenesse.pdf)
- 姊妹篇：[01 篇 3FS 论文拆解](01_deepseek_3fs_paper.md) · [02 篇 USRBIO 源码深拆](02_usrbio_io_ring.md)
- 本仓相关：[04_cloud 的 design_notes 拆解](../../04_cloud_native_ai_platform/storage/deepseek_3fs/01_deepseek_3fs_design_notes.md)

## 源文件索引

| 文件                                                             | 关键内容                                                       | 引用点                                                                     |
| ---------------------------------------------------------------- | -------------------------------------------------------------- | -------------------------------------------------------------------------- |
| `src/storage/service/StorageOperator.cc`                         | handleUpdate 四步、Discard、版本幂等、读校验                   | `:611`、`:646-665`、`:1787-1793`、`:1869-1981`、`:1953-1954`、`:1959-1981` |
| `src/storage/service/ReliableForwarding.cc`                      | forward 与链尾语义                                             | `:221-228`                                                                 |
| `src/client/storage/StorageClientImpl.cc`                        | HeadTarget 写、LoadBalance 读                                  | `:1884`、`:1953`、`:855-880`                                               |
| `src/client/storage/TargetSelection.h/.cc`                       | 目标选择枚举与策略                                             | `.h:40-51`、`.cc:14-46`、`:138-163`                                        |
| `src/storage/store/ChunkEngine.cc`                               | CoW 双版本、commitChunks                                       | `:250-252`、`:352-355`、`:561-599`                                         |
| `src/storage/chunk_engine/`（Rust）                              | persist_and_commit_chunks、版本约束、启动恢复、README 提交语义 | `engine.rs:106-154`、`:419-510`、`:723-736`、`:1285-1345`、`:1763`、README |
| `src/mgmtd/service/MgmtdConfig.h`                                | 心跳与租约参数                                                 | `:11-34`、`:17-25`                                                         |
| `src/mgmtd/background/MgmtdHeartbeatChecker.cc`                  | 超时节点判定                                                   | `:27-46`                                                                   |
| `src/mgmtd/background/MgmtdLeaseExtender.cc`                     | FDB 租约续期                                                   | 全文                                                                       |
| `src/mgmtd/service/updateChain.cc`                               | generateNewChain 重排状态机                                    | `:27-101`、`:59-67`、`:97-101`                                             |
| `src/client/mgmtd/MgmtdClient.h`                                 | 路由拉取间隔                                                   | `:55`                                                                      |
| `src/storage/service/TargetMap.cc`                               | 链版本校验与刷新重试                                           | `:174-188`                                                                 |
| `src/erasure_coding/ErasureCode.cc` + `IsalErasureCodeHelper.cc` | 编解码后端                                                     | `:11-27`、`:5`                                                             |
| `src/client/cli/admin/CrEcMapping.cc`                            | EC k+m 必填参数                                                | `:20-22`、`:52`                                                            |
| `src/ec_worker/service/EcWorkerConfig.h`                         | EC 转换参数默认                                                | `:33-42`                                                                   |
| `src/client/storage/blob/Reconstruct.cc`                         | EC 降级读                                                      | 全文                                                                       |
| `src/storage/sync/ResyncWorker.cc` + `VerifyWorker.h`            | 分页补齐与差异清单                                             | `.cc:275-320`、`:865-890`、`.h:25-53`                                      |
| `src/meta/components/SessionManager.cc`                          | 死 session 清扫与合成 close                                    | `:57-71`、`:199-201`、`:240-270`                                           |
| `src/meta/components/GcManager.h`                                | meta 回收站                                                    | `:91`、`:226`                                                              |
| `src/storage/aio/AioReadWorker.h` + `AioStatus.h`                | server 侧 io_uring 读线程池                                    | `.h:25-58`、`:41-61`                                                       |
| `src/fdb/FDBTransaction.h` + `FDBRetryStrategy.h`                | FDB 事务封装与重试                                             | `.h:41-63`、`:14-18`                                                       |

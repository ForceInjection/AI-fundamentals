# vLLM KVConnector 生态源码深拆：PD 传输、存储池与分层卸载

> **元信息**：核对日期 2026-12-20。源码基线：vLLM `2f5d8a2b14`（2026-11-25，main）、SGLang `f4de6abee6`（2026-09-28），本地克隆逐文件核对，机制断言带 `file:line`。官方博客数字标「博客口径」，官方文档描述标「文档口径」，与基线源码不一致处（第四节、第六节）如实标注。本文是 [框架支持现状篇](../../kv_cache/06_kv_reuse/04_framework-kv-reuse-support.md) §1.3 那张 connector 表的展开：只写跨请求这一层，引擎内前缀缓存与路由层分别见 04 篇与 [agent_serving/05 网关路由对照](../../agent_serving/05_gateway-routing.md)。

## 结论先行

vLLM 把「KV 放哪、怎么取」做成了插件生态：一个基类（`KVConnectorBase_V1`）、一个工厂（`KVConnectorFactory` 惰性注册）、树内 18 个名字（`factory.py:185-286`）。按 KV 的去向分三类：PD 传输型（Nixl、Mooncake、MoRIIO）搬的是同一个请求的 KV，从 prefill 实例送到 decode 实例；存储池型（Mooncake Store、HF3FS、FlexKV、UMBP、LMCache）把前缀 KV 放进跨请求共享的池子；组合型（MultiConnector）按配置顺序取第一个报告命中的子连接器加载、保存则广播给全部（`multi_connector.py:142-148`）。卸载主力 OffloadingConnector 自带分层引擎：CPU 主层加文件、对象存储、P2P 三类次层，淘汰是容量驱动的 LRU/ARC，没有任何 TTL；仓内唯一的 KV 条目 TTL 在 NixlConnector 的双向传输里（`decoder_kv_blocks_ttl` 默认 480 秒，固定不续期）。还有一处文档与源码的版本差值得留意：稳定版文档描述的 `FSOffloadingSpec`（GDS 直存）在 11-25 基线中尚未落地，其实现（RFC #54777、PR #66805）已合入主线。

![vLLM KVConnector 生态全景：引擎经 KVConnectorFactory 接 18 个连接器，按 KV 去向分三类：PD 传输型（Nixl pull/push、Mooncake TransferEngine、MoRIIO）把同一请求的 KV 从 prefill 送到 decode；存储池型（Mooncake Store 共享池、HF3FS 文件系统、FlexKV/UMBP/LMCache）跨请求共享前缀 KV；组合型 MultiConnector 串联两类。卸载引擎 OffloadingConnector 在存储池型之下自带 CPU 主层与 fs/obj/p2p 次层](assets/kv-connector-ecosystem.png)

## 一、接入面：一个基类，一个工厂

连接器接口是单个抽象基类 `KVConnectorBase_V1`（`vllm/distributed/kv_transfer/kv_connector/v1/base.py:182`），文件头 docstring 把方法分成两侧：scheduler 侧负责「要不要取、取多少」（`get_num_new_matched_tokens`、`update_state_after_alloc`，`base.py:569`、`:622`），worker 侧负责「真正搬数据」（`start_load_kv`、`wait_for_layer_load`、`save_kv_layer`、`wait_for_save`，`base.py:386`、`:403`、`:417`、`:439`）。角色区分靠 `KVConnectorRole` 枚举（SCHEDULER/WORKER，`base.py:140-145`），没有独立的两个基类。

注册在 `KVConnectorFactory`（`factory.py:27-40`）：名字到「模块路径 + 类名」的惰性映射，用到才 import。树内注册表（`factory.py:185-286`）共 18 个名字；外部连接器可以不经注册表、直接用配置字段 `kv_connector_module_path` 注入（`factory.py:115-117`，字段定义 `vllm/config/kv_transfer.py:110`）。一个特例：`NixlConnector` 按 extra_config 里的 `transfer_mode` 在工厂内部改写成 `NixlPullConnector` 或 `NixlPushConnector`（`factory.py:135-139`），pull 模式由 decode 侧按需拉，push 模式由 prefill 侧主动推。

## 二、PD 传输型：同一个请求的 KV 搬家

这一类连接器对应 PD 分离部署：prefill 实例算完 prompt 的 KV，送到 decode 实例继续生成。搬运动作是每请求一次、方向单一。

NixlConnector 基于 NIXL 传输库，`nixl/` 目录下 13 个文件分 pull/push 两种调度器与 worker。它的特殊之处是支持双向传输：传统方向只有 P 到 D，双向模式新增 D 到 P 的返还路径，让 prefill 实例在下一轮直接读 decode 实例保留的 KV，省掉对上一轮响应 token 的重算。官方博客给的流程是六步（博客口径，2026-10-12）：decode 生成结束后保留符合条件的 KV 块、在流式响应末尾返回块元数据、router 按 `conversation_id` 缓存元数据并附到下一轮请求、prefill 在本地前缀缓存查找之后检查远端可复用 KV、可复用 token 数达到阈值才排队接收、计算剩余后缀前执行 D→P 读取。三个参数的源码落点：`bidirectional_kv_xfer` 默认 false（`nixl/base_scheduler.py:178-181`）；`decoder_kv_blocks_ttl` 默认 480 秒，日志原文写明单位与语义「KV blocks on D are released after a TTL of %d seconds」（`base_scheduler.py:183-186`）；`kv_recompute_threshold` 默认 64 token，注释原话「minimum number of remote tokens to amortize the xfer latencies」（`:169-173`），低于阈值的散块本地重算反而更便宜。配套示例代理在 `examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py`，文件头自述其职责是让多轮对话的每一轮经双向传输复用上一轮 decode 节点的 KV 块。博客口径的收益：Qwen3-32B 长上下文 TTFT 最多降 1.6 倍、GLM-5-FP8 最多降 3.3 倍（8×H200 1P1D 环境）。

MooncakeConnector（`mooncake/` 目录）走 Mooncake 的 TransferEngine 做点对点传输：worker 侧把本节点的 KV cache 区域注册给 RDMA 网卡（`mooncake_connector.py:802-805`，返回 `KVCacheAccess.REGISTERS`），传输由引擎后台线程完成。**MoRIIOConnector**（`moriio/moriio_connector.py:284`）同样做 P2P RDMA，差异点在支持异构 TP 配置间的传输。

## 三、存储池型：跨请求共享的 KV 池

PD 传输搬完就结束，存储池型的目标是让**下一个请求**命中：前缀 KV 被写进一个带索引的池子，后续请求按前缀哈希查池取回。

`mooncake` 与 `mooncake_store` 两个目录的名字容易混，`mooncake_store/connector.py:1-5` 的 docstring 一句话分清：MooncakeConnector 做直接 P2P 传输，MooncakeStoreConnector 用 `MooncakeDistributedStore` 做共享 KV 池，靠哈希去重实现前缀缓存，生产与消费实例互不直连。集群架构是 master 管块元数据、客户端各自管理本地内存并通过 RDMA 互联成池（博客口径，2026-05-06）。真实 agentic trace 实验（Kimi-2.5 NVFP4、GB200 1P1D 共 12 卡）缓存命中率从 1.7% 提到 92.2%，吞吐 3.8 倍，12 到 60 卡近线性（博客口径，测试条件如列）。

HF3FSKVConnector（`hf3fs/hf3fs_connector.py:3-5`）的 docstring 原话：「uses the 3FS for storing and retrieving KV cache data」。目录里除连接器本体（含后台异步存取线程）外，还带一个 key-based 元数据服务器（`hf3fs_metadata_server.py`）。这是 DeepSeek 3FS 在 vLLM 侧的接入落点：3FS 侧的 KV Cache 语义（TTL 是需求语义、可丢弃、命中率是 SLO）见 [3FS 论文拆解](../../../03_ai_cluster_infra/07_storage_3fs/01_deepseek_3fs_paper.md)第八节，数据面共享内存通道的源码深拆见 [USRBIO 篇](../../../03_ai_cluster_infra/07_storage_3fs/02_usrbio_io_ring.md)。

其余存储池型连接器一句话带过：`FlexKVConnectorV1` 把 KV 卸载到 FlexKV（`flexkv_connector.py:35-36`）；`UMBPStoreConnector` 接 UMBP 对象式存储（`umbp/connector.py:101`）；`HiSparseConnector` 做稀疏 KV 卸载（`hisparse/connector.py:225`）；`LMCacheMPConnector` 是 LMCache 多进程模式的连接器（`lmcache_mp_connector.py:486-487`），单进程模式走 `lmcache/lmcache_connector.py:68` 的 `LMCacheConnectorV1`。SGLang 侧的对应物是 L3 存储后端注册表（mooncake/hf3fs/nixl/aibrix 等 12 个后端）与 radix-cache 整体替换两条路，[§1.3](../../kv_cache/06_kv_reuse/04_framework-kv-reuse-support.md) 已有对照表，不重复。

## 四、卸载引擎：OffloadingConnector 与分层 KV

存储池型里最特殊的是 OffloadingConnector：它不依赖外部服务，卸载引擎就在仓内（`vllm/v1/kv_offload/`），连接器文件（`v1/offloading_connector.py:56`）只是一层包装，按 `spec_name` 选择具体规格后交 `OffloadingSpecFactory` 创建（`:92`）。

CPU 卸载核心的机制细节（OffloadingManager 的 LRU/ARC 实现、Worker 侧 handler、配置参数与调优建议）已有专篇：[Native KV Offloading 解析](01_native_kv_offloading.md)，本文不重复。该篇写作基线较早（v0.18.0 口径），文末「仅支持 CPU 内存」的限制已过时：分层规格与文件、对象存储、P2P 次层在其后的版本落地，本文写的正是这部分增量。

规格注册表只有两个名字（`vllm/v1/kv_offload/factory.py:62-69`）：`CPUOffloadingSpec`（默认，`cpu/spec.py:50`）单一 CPU 层；`TieringOffloadingSpec`（`tiering/spec.py:90`，继承前者）在 CPU 主层之外挂文件、对象存储、P2P 三类次层，次层没有 GPU 直达通路、须经 CPU 中转（文档口径）。淘汰策略可配 `lru` 或 `arc`，默认 `lru`（`cpu/spec.py:177`，策略注册 `cpu/policies/factory.py:89-92`）。传给次层的接口刻意收窄到四个方法（lookup / submit_store / submit_load / get_finished_jobs，博客口径 2026-09-10），自定义层经 `module_path` 注入。

传输效率的关键在内存布局。物理块原本按层碎片化，一个逻辑块被拆成 num_layers 个小块；布局改造（博客口径引 PR #27743）把所有层的 KV 合并成连续物理块，块尺寸从几十 KB 提到约 0.5-2 MB，正好喂饱 DMA：GPU 与 CPU 间的 `cudaMemcpyAsync` 双向并发时测得 83.4 GB/s（博客口径，2026-01-08，H100 环境）。同篇博客的端到端数字：CPU 加载使 TTFT 降为 1/2 到 1/22，并发吞吐最高 9 倍；分层版博客补了容量维度的账，并发会话超过 128、CPU 层也满时，storage 卸载保持高命中率、吞吐翻倍以上（Qwen3.6-35B-A3B、2×H100、本地 NVMe，博客口径）。

一处版本差要如实交代：稳定版[使用文档](https://docs.vllm.ai/en/stable/features/kv_offloading_usage)描述了第三个规格 `FSOffloadingSpec`，GPU 与文件直接互传（GDS/cuFile 后端，不经主存）。11-25 基线源码里没有这个类：spec 工厂只注册 CPU 与 Tiering 两个规格，FS 次层的 worker 是线程池实现（`fs/worker.py:229`，`ThreadPoolFSWorker`，400 线程上限）。对应实现（RFC #54777、PR #66805，GDS 传输在 PR #48504）已合入主线，属「文档与主线同步、本地基线落后」的情形。GDS 直存的机制与坑见 [GPU 存储访问篇](../../../02_gpu_programming/02_cuda/22_gpu_storage_access.md)。

## 五、时间语义盘点：池子里的 KV 什么时候消失

「KV 放进池子之后活多久」在仓内有三套并存的答案，写代码前值得分清：

容量驱动，无 TTL。OffloadingConnector 体系没有任何 KV 条目过期机制（源码全路径搜索 TTL 只命中 P2P 层的 ZMQ 心跳套接字选项，与缓存无关）。一个 chunk 的生命周期从 store 或提升完成开始，到容量淘汰结束；重新 store 同一块会重置 residency（文档口径）。淘汰策略按「是否被读取过」拆分指标，便于区分「只写不读的无效卸载」。

固定 TTL，不续期。NixlConnector 双向模式下 decode 侧保留的块受 `decoder_kv_blocks_ttl` 约束，默认 480 秒，到点释放、不因访问续期（`base_scheduler.py:183-186` 源码核实）。官方博客的调参建议是按会话轮次间隔配置：TTL 短于轮间隔等于没保留，长太多则占住 decode 显存。

路由亲和 TTL。vLLM router 的 kv_aware 策略可以给会话亲和配 TTL（文档示例 `--kv-aware-session-affinity-ttl-secs 1800`，默认关闭），约束的是「请求粘在哪个实例」，不是 KV 条目本身。这一层见 [agent_serving/05](../../agent_serving/05_gateway-routing.md)，不展开。

两个补充事实：FS 次层的索引淘汰不删文件，文件按内容哈希命名、跨进程共享，前提是块哈希链的种子确定（`NONE_HASH` 用固定默认种子，`kv_cache_utils.py:106`，文档口径）；部分外部加载失败时「只重建缺失块、重算兜底」的 selective recovery 目前是 RFC（#65172），在 Q4 Roadmap 待落地。Agent 负载下「逐出还是保留」为什么从偶发变成常态，问题面在 [agent_serving/01](../../agent_serving/01_agent-workload-serving.md)；可丢弃数据的需求语义（块丢了可重算、命中率是 SLO、丢可以不一致不行）在 [3FS 论文拆解第八节](../../../03_ai_cluster_infra/07_storage_3fs/01_deepseek_3fs_paper.md)。

## 六、边界与口径

- 本文结论绑定元信息所列 commit；vLLM 主线移动快，引用前对 commit。
- `block_size` 网传「默认 16」是旧口径，当前默认 64（`vllm/config/cache.py:184`），且用户未显式指定时 attention 后端可按平台偏好覆盖（`platforms/interface.py:800`）。
- 各官方博客的测试条件互不相同（模型、卡型、命中率场景），本文全部单独标注，未做跨实验横比；数字会随版本变化，复核时以对应 PR 与 dashboard 为准。
- 闭源推理栈（MindIE Motor 等）不在本文范围；昇腾侧的机密推理与金融集群实践属另一条线，公开材料有限，本文不做转述。
- 引擎内前缀缓存（APC 哈希链、抢占语义、KV events）见 [框架支持现状篇](../../kv_cache/06_kv_reuse/04_framework-kv-reuse-support.md)与 `agent_serving` 系列；LMCache 的 blend 机制与前缀缓存的互斥问题见 [框架支持现状篇第三节](../../kv_cache/06_kv_reuse/04_framework-kv-reuse-support.md)与 [CacheBlend 专篇](../../kv_cache/02_systems/01_lmcache/14_cache_blend.md)；分层卸载的学术路线（DirectKV、eLLM、Strata）见 [内存分层专题](../../kv_cache/04_memory_tiering/01_memory-tiering-overview.md)。

## 参考与链接

- [OffloadingConnector 设计博客（2026-01-08）](https://vllm.ai/blog/2026-01-08-kv-offloading-connector)
- [Mooncake Store 集成博客（2026-05-06）](https://vllm.ai/blog/2026-05-06-mooncake-store)
- [双向 KV 传输博客（2026-10-12）](https://vllm.ai/blog/2026-10-12-bidirectional-kvxfer-multiturn-agentic-workload)
- [分层 KV 卸载博客（2026-09-10）](https://vllm.ai/blog/2026-09-10-tiered-kv-offloading)
- [KV Offloading 使用文档](https://docs.vllm.ai/en/stable/features/kv_offloading_usage)（文档口径，含 FSOffloadingSpec）
- [vLLM Q4 2026 Roadmap](https://github.com/vllm-project/vllm/issues/61024)（agent hints、cache-tier TTL、selective recovery）
- [GDS kv offloading RFC #54777](https://github.com/vllm-project/vllm/issues/54777)
- 本仓相关：[框架支持现状篇](../../kv_cache/06_kv_reuse/04_framework-kv-reuse-support.md) · [agent_serving/01](../../agent_serving/01_agent-workload-serving.md) · [agent_serving/05](../../agent_serving/05_gateway-routing.md) · [3FS 论文拆解](../../../03_ai_cluster_infra/07_storage_3fs/01_deepseek_3fs_paper.md) · [USRBIO 源码深拆](../../../03_ai_cluster_infra/07_storage_3fs/02_usrbio_io_ring.md)

## 源文件索引

| 文件 | 关键内容 | 引用点 |
| --- | --- | --- |
| `vllm/distributed/kv_transfer/kv_connector/v1/base.py` | KVConnectorBase_V1 基类、两侧方法划分、角色枚举 | `:140-145`、`:182`、`:386`、`:403`、`:417`、`:439`、`:569`、`:622` |
| `vllm/distributed/kv_transfer/kv_connector/factory.py` | 惰性注册、外部注入、Nixl 三变体改写、18 名注册表 | `:27-40`、`:115-117`、`:135-139`、`:185-286` |
| `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py` | 双向开关、块 TTL、重算阈值三参数 | `:169-173`、`:178-181`、`:183-186` |
| `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py` | TransferEngine RDMA 注册 | `:802-805` |
| `vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/connector.py` | Store 共享池与 P2P 之辨、哈希去重 | `:1-5` |
| `vllm/distributed/kv_transfer/kv_connector/v1/hf3fs/hf3fs_connector.py` | 3FS 存取连接器、异步线程、元数据服务 | `:3-5`、目录级 |
| `vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py` | 首中加载、广播保存 | `:142-148` |
| `vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py` | 连接器包装、spec 创建 | `:56`、`:92` |
| `vllm/v1/kv_offload/factory.py` | spec 注册表（CPU/Tiering）、默认 spec | `:31`、`:62-69` |
| `vllm/v1/kv_offload/cpu/spec.py` | CPU 规格、淘汰策略默认 lru | `:50`、`:177` |
| `vllm/v1/kv_offload/tiering/spec.py` | 分层规格（继承 CPU） | `:33`、`:90` |
| `vllm/v1/kv_offload/fs/worker.py` | FS 次层线程池 worker（基线形态） | `:52`、`:229` |
| `vllm/v1/core/kv_cache_utils.py` | NONE_HASH 固定种子（跨进程哈希前提） | `:106` |
| `vllm/config/cache.py` | block_size 默认 64 与平台覆盖 | `:184` |
| `vllm/config/kv_transfer.py` | 外部连接器注入字段 | `:110` |
| `vllm/platforms/interface.py` | 未显式指定时后端覆盖 block_size | `:800` |
| `examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py` | 双向 KV 多轮示例代理 | 文件头 docstring |

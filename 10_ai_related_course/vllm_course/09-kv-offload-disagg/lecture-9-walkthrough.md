# 第 9 讲图解教程：KV 分载与 PD 分离（学生版）

> **元信息**：面向学生的自学与复习教材。素材为本讲课件全部 23 页的逐页截图（[assets/ppt/](assets/ppt/)），内容以 [README 讲义](README.md) 与 vLLM 基线 `2f5d8a2b1`（v0.34.1rc0-84）核对，课件行号核对日期 2026-11-25。行号文件缩写：`scheduler.py` = `vllm/v1/core/sched/scheduler.py`；KV 分载语境下的 `base.py` / `factory.py` 在 `vllm/v1/kv_offload/` 下（`cpu/`、`tiering/`、`policies/` 同层）；`manager.py` / `worker.py` 在 `vllm/v1/simple_kv_offload/` 下。
>
> **怎么用**：复习时先盖住讲解、自己回忆这一页在讲什么，再看截图与讲解对照；每页末尾的「掌握要点」是自测清单；第 19–22 页对应 [hands-on-exercise.md](hands-on-exercise.md) 的三个实验。

---

## 开场（第 1–2 页）

### 第 1 页：封面——KV 分载与 PD 分离

![第 1 页](assets/ppt/slide-01.jpg)

封面右侧的显存水位图自下而上读：`GPU KV blocks` 是容量压力的起点，虚线之上依次是 CPU pinned/hugepage、磁盘/对象/P2P 二级层、另一台机器的 PD/NIXL——分载介质按这个顺序向外扩。左侧一句话给出全讲主轴：GPU → CPU → Disk / Remote，决策权随介质一起外移（Scheduler → connector），本地分载与跨实例传输共用同一套 Connector 接入面。基线信息：nano-vllm `b9dd55a`（含 fork 的 `kv_swap`）与 vLLM `2f5d8a2b1`（v0.34.1rc0-84，2026-11-25 核对），配三个世代标注：V0 GPU↔CPU、三件套异步分层、HEAD connector 可插拔。

**掌握要点**：能按「GPU → CPU → 磁盘/远端」复述分载介质序列，并说出「决策权随介质外移」这条主轴。

### 第 2 页：核心问题与议程

![第 2 页](assets/ppt/slide-02.jpg)

核心问题一句话：显存装不下的 KV，分载到 CPU、磁盘、另一台机器分别怎么做？判断尺度是三问——决策者在哪里、搬运怎样异步化、淘汰与观测如何进入生产。五段议程带时间与页码：nano 回顾（10 min，第 3–4 页）、三代对照（15 min，第 5–6 页）、现状走读（55 min，第 7–18 页）、实验（30 min，第 19–22 页）、答疑与收尾（10 min，第 23 页）。右侧四项「离开课堂时应能」就是本讲的退出能力：复述三代对照表、证明两条路径是平行实现、从日志与 metrics 确认分载生效、写出 PD 分离最小配置并解释角色。底部边界同样要记住：LMCache / NIXL / Mooncake 内部不展开，租约只讲语义，tiering 二级层实现自读。

**掌握要点**：能复述核心问题的三问判断尺度、四项退出能力与三条内容边界。

---

## 第一部分：nano 回顾（第 3–4 页）

### 第 3 页：fork kv_swap——三队列长在调度器里

![第 3 页](assets/ppt/slide-03.jpg)

三队列图（waiting → running → swapped）配三个维度的事实：决策与调度耦合，`Scheduler.schedule()` 内显式决定换出与换入；搬运在 `block_manager.py:142-180`，GPU↔CPU pinned 整请求搬运；换出约束 `can_swap_out` 要求全部块 `ref_count == 1`（`:135-140`），且 CPU 块不参与前缀缓存——换出期间不作为可命中前缀。课程既有实测（RTX 3090 / Qwen3-0.6B）：SWAP ≈ RECOMPUTE，该结论只对应此模型与硬件，收益随模型规模和搬运成本变化。

课件上的设问与答案：换到算力更强、互联更快的硬件或更长前缀后，这个近似等式还成立吗？——不一定。等式成立的前提是「搬运耗时 ≈ 重算耗时」，换硬件后两个量都变，需要分别实测 KV 搬运的有效带宽与前缀重算的耗时再看比值；本讲实验 1 补的就是这个测量（第 20 页）。

**掌握要点**：能画出三队列与 `swap_in`/`swap_out` 的位置，说出 `ref_count==1` 约束和「CPU 块不参与前缀缓存」两条 fork 事实。

### 第 4 页：你的实现约在 V0

![第 4 页](assets/ppt/slide-04.jpg)

定位表三行读下来：fork ≈ V0——`Scheduler.schedule()` 内决策（waiting/running/swapped）、GPU↔CPU pinned 同步整请求搬运、双池管理、CPU 块不参与前缀命中；v0.11–v0.2x——`OffloadingManager` 移到调度器进程的分载模块，worker 异步拷贝（旧文称 `OffloadingHandler`），Manager 内 LRU 后补 ARC；HEAD——connector 侧 manager，主 Scheduler 只询问与 recompute，每方向 CUDA stream，CPU + 二级层经 CPU 中转，CachePolicy 可插拔、前缀命中带 source、专用 metrics。底部两代差距总结：差距一是决策权，从主调度器迁到 connector、接入可替换，主调度循环不再感知 CPU；差距二是生产能力，异步 DMA、多级后端、可插拔淘汰、背压、命中来源与指标共同进入实现。

**掌握要点**：能把 fork 定位到 V0，并说出与 HEAD 的两代差距分别落在决策权与生产能力上。

---

## 第二部分：三代演进对照（第 5–6 页）

### 第 5 页：三代演进对照表（本讲锚点）

![第 5 页](assets/ppt/slide-05.jpg)

全讲锚点表，三行三列。V0 CacheEngine swap（已删除）：主 Scheduler 的 SWAPPED 队列显式 `swap_in`/`swap_out` ｜ `CacheEngine.swap_in/out` 整请求搬运 ｜ GPU/CPU 双池 LRU。v0.11–v0.2x 三件套（旧文口径）：`OffloadingManager` 位于调度器进程 ｜ `OffloadingHandler` worker 进程异步拷贝 ｜ Manager 内 LRU 后补 ARC。HEAD Connector 时代：`OffloadingConnectorScheduler` 或 `SimpleCPUOffloadScheduler` 驱动 manager，主 Scheduler 只剩 recompute 抢占（`scheduler.py:1829-1876`）与询问（`:1159-1163`）｜ `OffloadingWorker.submit_store`/`submit_load`（`base.py:741-770`），CPU 每方向独立 CUDA stream，二级层一律经 CPU 中转 ｜ CachePolicy `lru`/`arc`、二级层背压、外部策略可由模块路径注册。底部演进主轴要背下来：主 Scheduler 显式 swap → Manager 独立决策 → Connector 侧可插拔决策。

**掌握要点**：默写三行三列与底部演进主轴，并能指出每一代决策权往外搬了一步。

### 第 6 页：措辞修正——Handler 去哪了

![第 6 页](assets/ppt/slide-06.jpg)

左旧右新对照：课程旧文三个抽象并列（`OffloadingSpec` / `OffloadingManager` / `OffloadingHandler`），HEAD 的公开抽象是 `OffloadingSpec` `:787`、`OffloadingManager` `:329`、`OffloadingWorker` `:741`——Handler 一行被划掉。词没有消失，变的是抽象层级：`SingleDirectionOffloadingHandler` 位于 `cpu/gpu_worker.py:314`，`StoreTriggerHandler` 也属于内部实现；读旧文时把「Manager / Handler 协作」映射为「Manager 决策 / Worker 搬运」。红框迁移口径要当戒尺用：不要继续在 HEAD 类层次里寻找顶层 `OffloadingHandler`，从 `OffloadingWorker` 开始读搬运链。

**掌握要点**：能报出三个公开抽象与各自行号，并纠正「HEAD 还有顶层 OffloadingHandler」的旧说法。

---

## 第三部分：现状走读（第 7–18 页）

### 第 7 页：环节① 配置入口

![第 7 页](assets/ppt/slide-07.jpg)

两条入口殊途同归到 `KVTransferConfig`。入口 A 由容量参数自动翻译：`--kv-offloading-size <GB>` + `--kv-offloading-backend native|lmcache`（`config/cache.py:406-408`），经 `vllm/config/vllm.py:1250-1280` 变成 connector——native → `OffloadingConnector`（env `VLLM_USE_SIMPLE_KV_OFFLOAD=1` 则 → `SimpleCPUOffloadConnector`），lmcache → `LMCacheMPConnector`。入口 B 直接声明完整 JSON：`--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both"}'`，`KVTransferConfig` 在 `config/kv_transfer.py:85-148`，`kv_role` 取 `kv_producer`/`kv_consumer`/`kv_both`，额外参数进 `kv_connector_extra_config`。红框易混点必须划住：`vllm/config/offload.py` 管的是模型权重 offload（UVA/Prefetch），与 KV 分载无关。

**掌握要点**：能写出两条入口各自的参数形态，并说出为什么 `offload.py` 不在这条链上。

### 第 8 页：环节② 两条并行实现

![第 8 页](assets/ppt/slide-08.jpg)

关系图一个基座挂两条路径：`KVConnectorBase_V1`（`v1/base.py:182`）之下，路径 A `OffloadingConnector` 走 `vllm/v1/kv_offload/`——`OffloadingSpecFactory.create_spec`（`factory.py:54`）内置 Spec 仅 `CPUOffloadingSpec` / `TieringOffloadingSpec` 两个，Manager 侧接口 lookup / prepare_load / prepare_store，Worker 侧接口 `submit_load` / `submit_store` / `get_finished`；路径 B `SimpleCPUOffloadConnector` 走 `vllm/v1/simple_kv_offload/`——`SimpleCPUOffloadScheduler`（`manager.py:143`）与 `SimpleCPUOffloadWorker`（`worker.py:33`）各自独立，另有 hugepage 宿主缓冲、显式 `num_cpu_blocks`、`disk_backend` + `cuMemcpyBatchAsync` 批量 DMA。共同接入点一行值得背：`get_num_new_matched_tokens` → `build_connector_meta` → `start_load_kv` / `wait_for_save` → `get_finished`，两条路径都在 connector 自带的 scheduler 侧做分载决策，主 Scheduler 只发出前缀查询。红框结论是本页考点：平行实现、零代码共享——simple 不是 `kv_offload` 的「简化子集」，它另有自己的 hugepage、显式块数与磁盘后端。

**掌握要点**：能画出基座加两条路径的关系图，并用「类层次与 manager/worker 各自独立」证明平行实现。

### 第 9 页：路径 A 决策者——OffloadingManager

![第 9 页](assets/ppt/slide-09.jpg)

`base.py:329-546` 共 14 个方法，课堂先读四组核心接口：查询——`lookup` 按块键查命中、返回 `LookupResult`；换入——`prepare_load` → `complete_load`，先准备接收再确认完成；换出——`prepare_store` → `complete_store`，容量不足时不能假装已存；生命周期——`on_new_request` / `on_schedule_end` / `reset_cache` / `get_stats` 等，逐步回调而非一次同步做完。右侧 `LookupResult` 四态（`:155-161`）是调度侧判读词典：`MISS` 没有可用命中、`HIT` 已有可加载命中、`HIT_PENDING` 异步查询尚未完成、`RETRY` 按返回键集合重试。CPU 层落点：`CPUOffloadingManager`（`cpu/manager.py:55`）负责 CPU 主层决策，容量不足返回 `keys_to_retry`（`:270` 附近）；逐出不写死在 Manager 里，而是委托 CachePolicy。底部一句解释接口为什么拆这么细：等待二级层查询或 DMA 时，调度器仍可推进其他请求，完成状态由后续回调确认。

**掌握要点**：能默写 LookupResult 四态及各自调度侧判读，并说出「接口拆细是为了决策异步化」的理由。

### 第 10 页：路径 A 搬运者——OffloadingWorker

![第 10 页](assets/ppt/slide-10.jpg)

搬运图从左到右三段：GPU KV blocks（计算侧不直接访问磁盘/对象/P2P）→ `CPUOffloadingWorker`（`cpu/gpu_worker.py:811`）→ Tiering 二级层（fs / obj / p2p / kvcr，`tiering/factory.py` 注册，慢层写满触发背压）。worker 内两个 `SingleDirectionOffloadingHandler`（`:314`）各占一条 CUDA stream——store 方向 1、load 方向 2，以指针三元组构造 DMA 描述符；对外接口是 `OffloadingWorker.submit_store` / `submit_load` / `get_finished`（`base.py:741-784`）。二级层与 GPU 之间没有直达 DMA 路径，一律经 CPU 中转（`tiering/base.py:146`）；慢层写满时的丢弃或节流由 `EMABackpressureDetector`（`tiering/backpressure.py:189`）参与。红框孤儿警示要记住：顶层 `kv_offload/fs/` 的 `FSOffloadingWorker` 未接入生产装配、仅测试引用——生产文件系统路径走 tiering 二级层，不要从这个目录反推线上链路。

**掌握要点**：能画出 GPU → CPU worker → 二级层的搬运图，说出双 stream 分向与「二级层必经 CPU 中转」，并避开 `fs/` 孤儿目录的误读。

### 第 11 页：淘汰策略可插拔

![第 11 页](assets/ppt/slide-11.jpg)

分工一句话：Manager 管容量与状态，CachePolicy 管逐出。`CachePolicy` ABC（`cpu/policies/base.py:48`）五个方法——`get` / `insert` / `remove` / `on_request_finished` / `evict`，通过统一接口把命中、插入、请求结束与逐出委托给策略对象。内置两个：LRU（`policies/lru.py:26`，按请求粒度维护最近使用顺序，最接近 fork 的 free/used + `ref_count` 思路）；ARC（`policies/arc.py:28`，T1/T2 + ghost，算法本讲不展开，源码活跃维护 #69110）。外部策略入口：`cache_policy_module_path`（`policies/factory.py:12`）从模块路径加载自定义 CachePolicy。底部结论是本页的立场句：架构变化的重点不是多了 ARC，而是淘汰决策从固定实现变成可替换边界。

**掌握要点**：能背出 CachePolicy 的五个方法与两个内置策略的入口行号，并复述「可替换边界」这句定位。

### 第 12 页：环节③ 调度集成

![第 12 页](assets/ppt/slide-12.jpg)

三层决策流自上而下。主 Scheduler：每请求询问 `get_num_new_matched_tokens`（`scheduler.py:1159-1163`），主循环只拿到可匹配长度与后续元数据，不直接管理 CPU 块。Connector scheduler 侧 Manager：执行 `lookup` / `prepare_load` / `prepare_store`，决定命中、换入、换出或重试，`build_connector_meta` 把决定交给 worker；StoreTrigger 分 `ON_COMPUTE`（算完即存）与 `ON_HANDOFF`（按接触发）。Connector worker 侧：`start_load_kv` / `wait_for_save` → `get_finished`，异步搬运完成后上报；抢占善后走 `handle_preemptions`（`worker.py:408` / simple `:411`）。底部三个格子是三条铁律：`offload_prompt_only` 默认 True（`base.py:827`，只 offload prefill 块）；主 Scheduler 抢占仍 recompute（`scheduler.py:1829-1876`）；完成证据在 `get_finished`——不是主 Scheduler 的 swapped 队列。

**掌握要点**：能沿「询问 → manager 决策 → worker 搬运上报」复述三层流，并说出三条铁律各自的行号依据。

### 第 13 页：请求旅程局部放大

![第 13 页](assets/ppt/slide-13.jpg)

同一次显存压力、两种走法的五步对照。fork 行：① 压力出现（GPU 空闲块不足）② 调度内决策（Scheduler 选择请求放入 swapped）③ 整请求换出（GPU→CPU pinned，同步搬运）④ 需要时换入（CPU→GPU，等待 DMA 完成）⑤ 恢复 decode（CPU 块全程不参与前缀缓存）。HEAD 行：① 前缀询问（`get_num_new_matched_tokens`）② Manager 决策（`lookup`/`prepare`，可等待或重试）③ Worker 搬运（本地异步 DMA；跨实例由 connector 传 KV）④ 完成上报（`get_finished`；抢占由 `handle_preemptions` 善后）⑤ 继续调度（命中来源 host / disk / p2p；无命中仍可 recompute）。读图检查一句话：先找决策者，再找搬运完成证据——不要把「有 CPU / 远端介质」当成「分载已生效」。

**掌握要点**：能并排默写两条五步链，并说出「完成证据」在两条链里分别是什么。

### 第 14 页：环节④ KV Connector 全家福

![第 14 页](assets/ppt/slide-14.jpg)

注册表在 `kv_connector/factory.py:183-286`，v0 连接器目录已不存在，阅读入口都在 `v1/`。15 个注册名分两列认：LMCacheConnectorV1（单进程连接）/ LMCacheMPConnector（多进程连接）、NixlConnector（NIXL RDMA，Pull / Push）、MooncakeConnector（点对点传输，租约心跳）与 MooncakeStoreConnector（分布式共享 KV 池）、MultiConnector（有序组合多个连接器）、OffloadingConnector（本讲路径 A，分层后端）、SimpleCPUOffloadConnector（本讲路径 B，独立实现）、FlexKV（外部 FlexKV 后端）、HF3FS（存储路径）、HiSparse（稀疏 KV）、MoRIIO（ROCm 平台）、UMBP（传输路径）、DecodeBench（Decode 侧基准/实验）、Example×2（教学示例，读接口而非生产选型）。接口行要记：worker 侧 4 抽象 `start_load_kv` / `wait_for_layer_load` / `save_kv_layer` / `wait_for_save`，scheduler 侧 3 抽象（`v1/base.py:182`；`:386` / `:569`）。定位句：offloading 是 connector 家族的一员，不是独立子系统。

**掌握要点**：能报出全家福规模与接口抽象（worker 4 + scheduler 3），并把本讲两条路径放回家族坐标系。

### 第 15 页：环节⑤ disagg prefill

![第 15 页](assets/ppt/slide-15.jpg)

角色配对图：P 实例（Prefill，`kv_producer`，可独立配置 TP/PP，优化 TTFT 与资源配比）→ 经 NixlConnector 传 KV → D 实例（Decode，`kv_consumer`，可独立配置 TP/PP，优化 ITL 与尾延迟）；请求级协作走 `do_remote_prefill`。右侧官方动机声明要原样记住：不提升吞吐，收益目标是角色解耦与延迟资源配置。文档配置示例（`disagg_prefill.md:24-50`）：`{"kv_connector":"NixlConnector","kv_role":"kv_both","kv_connector_extra_config":{"backends":["UCX","GDS"]}}`；请求协作由 `kv_transfer_params` 携带 `do_remote_prefill`，decode 端复用 prefill 端 token ids，避免二次分词。一个精巧细节是 NIXL 租约语义：初始 30 s，心跳在 2/3 租约处续期；P 端块在 D 端 RDMA 读取期间保持有效，防 stale-read。红框出处修正：XpYd 不在 `disagg_prefill.md`，正确出处是 `mooncake_store_connector_usage.md:93`；`kv_both` 只是文档示例的角色值，概念配对仍按 producer / consumer 理解。

**掌握要点**：能写出 PD 最小配置、复述「不提升吞吐」的动机声明与租约的 30 s / 2/3 语义，并报出 XpYd 的正确出处。

### 第 16 页：环节⑥ 观测口径

![第 16 页](assets/ppt/slide-16.jpg)

两条路径有两套 metrics，先确认实现再读数。路径 A：metrics 家族 `vllm:kv_offload_*`，命中来源读 `prompt_tokens_cached_by_source`，source 标签 host / disk / p2p（device 合计守恒），CPU 容量看 `usage_perc` / `allocation_size` 等 gauge。路径 B：metrics 家族 `vllm:simple_kv_offload_*`，按 simple 自身指标核对、不要套用路径 A 名称，同表记录实际暴露的标签与计数，同时留 hugepage / `num_cpu_blocks` 配置证据。启动日志确认的目标行：`Creating offloading spec with name: ...`（`factory.py:57`）。页面下方的空栏（实际日志原文、host/disk/p2p 计数、device 合计、gauge 读数）留给自己的实验记录。「两套并存」是平行实现的直接代价——观测也要分路径。

注意（README 已核对口径）：命中计数有两个虚高场景已在新版修正——P2P no-op store 与 partial-tail CPU hit，对应 #69132 / #69048；引用 host / disk 计数下结论前先确认版本。

**掌握要点**：能按路径报出 metrics 家族名与命中来源标签，并说出「先确认实现、再读数」的观测顺序与两个计数修正编号。

### 第 17 页：三代差距量化

![第 17 页](assets/ppt/slide-17.jpg)

六个维度量出 fork 与 HEAD 的两代差距，也是课后作业 3 的正式对照框架：决策位置（`Scheduler.schedule()` 内 vs connector 侧 manager，主 Scheduler 只询问与 recompute）；CPU 块元数据（不参与前缀哈希 vs 可被 lookup 命中，来源标记 `source=host`）；淘汰策略（GPU/CPU 双池 LRU vs CachePolicy 可插拔 `lru`/`arc` 加外部模块注册）；搬运方式（同步、整请求、GPU↔CPU pinned vs 每方向 CUDA stream，异步完成并上报）；介质层级（单 CPU 层 vs CPU 主层 + fs/obj/p2p/kvcr 二级层经 CPU 中转）；观测能力（无专用 metrics 家族 vs `kv_offload_*` / `simple_kv_offload_*` 加命中来源与容量 gauge）。底部作业提示要照做：每一行都附 fork 代码锚点、HEAD 代码锚点和一条运行证据；只写概念对照不构成完整报告。

**掌握要点**：能默写六个维度，并给每行配上「fork 锚点 + HEAD 锚点 + 运行证据」三件套。

### 第 18 页：V0 / 旧教程 vs HEAD

![第 18 页](assets/ppt/slide-18.jpg)

七条旧说法逐条改口，与 [README §四](README.md) 同款，每条带检查入口：① 「swap 决策在 Scheduler 的 SWAPPED 队列」→ 决策在 connector 侧 manager，主 Scheduler 只剩 recompute（`scheduler.py:1829-1876`）；② 「Spec / Manager / Handler 三件套」→ Spec 仍在，Handler 抽象由 Worker 取代，Handler 降级为内部实现名；③ 「`vllm/config/offload.py` 是 KV offload 配置」→ 它管模型权重，KV 入口在 `cache.py:406` + `kv_transfer.py:88`；④ 「`simple_kv_offload` 是简化版」→ 平行实现、零代码共享，metrics 分别为 `simple_kv_offload_*` 与 `kv_offload_*`；⑤ 「XpYd 见 disagg 文档」→ 正确出处 `mooncake_store_connector_usage.md:93`；⑥ 「CPU 块不参与前缀缓存」→ 这是 fork 行为，HEAD 可命中并标 `source=host` / `disk`，计数修正见 #69132 / #69048；⑦ 「顶层 `kv_offload/fs/` 是生产 FS 路径」→ 孤儿代码、仅测试引用，生产走 tiering 的 `FileSystemTierManager`。页眉那句提醒了七条的关系：决策位置、类名、配置入口、双路径、命中语义与文档出处必须一起更新。

**掌握要点**：七条都能配对「旧说法 → HEAD 事实 → 检查入口」，这是识别过时教程的操作化清单。

---

## 第四部分：实验与收尾（第 19–23 页）

### 第 19 页：本讲实验

![第 19 页](assets/ppt/slide-19.jpg)

三组实验递进：先证明 CPU 分载生效，再对照双路径，最后可选复现 PD。实验 1 CPU offload 生效（核心，单卡）——长 prompt 探针，native offload 与 recompute-only 服务对照，必交 spec 生效日志、host 命中来源、对照服务证据；实验 2 双路径对照（核心，单卡）——默认 native 与 `VLLM_USE_SIMPLE_KV_OFFLOAD=1`，保持模型和负载一致，必交两路径配置、metrics 名、hugepage / 磁盘特性对照；实验 3 NixlConnector PD（可选，双机或双实例）——按 disagg 文档配 P/D，无双机则逐参数纸面推演，必交 PD 配置、`kv_role` 日志、KV 传输计数或纸面说明。统一记录格式三行要先建好：模型 / 硬件 / 启动参数；connector / `kv_role` 与实际 metrics 家族；日志原文 / 指标读数 / 报错原文——全部自己填，课件不预填。

**掌握要点**：三个实验各自的必交产出能复述，动手前先把统一记录模板建好。

### 第 20 页：实验 1 详解——CPU offload 生效观察

![第 20 页](assets/ppt/slide-20.jpg)

同一长 prompt 做探针，三步各有完成判据：① 启动——课程命令中加入 `--kv-offloading-size 8`，backend 用 native，判据是找到日志 `Creating offloading spec with name: CPUOffloadingSpec`；② 探针——按 [hands-on-exercise.md](hands-on-exercise.md) 发送长 prompt，复用同一前缀发起后续请求，判据是 `prompt_tokens_cached_by_source` 出现可解释的 host 计数；③ 对照——启动 recompute-only 服务重复同一负载，不预填时延或吞吐，判据是对照服务无 host 命中、差异能由配置与日志解释。重算对照服务的关键在受控：只改变分载能力，其余模型与负载条件保持一致，这样差异才能归因到 offload。

课件思考题与答案：小模型上 SWAP ≈ RECOMPUTE，换到算力与互联带宽不同的硬件后，要补哪些测量才能重新判断？——分别实测 KV 搬运的有效带宽与前缀重算的耗时，看两者比值是否仍接近 1；比值随模型规模变化（KV 量与每 token 计算量之比都变了），结论不能跨硬件沿用。第 3 页实测行带的限定语就是为此写的。

**掌握要点**：三步的完成判据能默写，并能解释为什么对照服务必须「只改变分载能力」。

### 第 21 页：实验 2 详解——双路径对照

![第 21 页](assets/ppt/slide-21.jpg)

实验只切实现开关：默认路径 A 用 `--kv-offloading-size 8 --kv-offloading-backend native`，切路径 B 加 `VLLM_USE_SIMPLE_KV_OFFLOAD=1` 并保持相同容量与负载参数；模型、prompt、分载容量和硬件一致，性能读数留空，先验证路径身份。核对表三行：connector / metrics——`OffloadingConnector` + `vllm:kv_offload_*` vs `SimpleCPUOffloadConnector` + `vllm:simple_kv_offload_*`；独有能力证据——路径 A 是 CPU / Tiering Spec、CachePolicy、二级层背压，路径 B 是 hugepage、显式 `num_cpu_blocks`、`disk_backend` writev/readv（`disk_backend.py:49`、`cuda_mem_ops.py:199` / `:239`）；课堂实际记录两栏自己填。

课件讨论题与答案思路：两条路径各自承担维护成本与特性收益，vLLM 为什么保留两者？——因为二者是零代码共享的平行实现，特性集不同：路径 A 以分层后端（CPU/Tiering）、可插拔淘汰与背压覆盖生产分层场景，路径 B 以 hugepage、显式块数、磁盘后端与批量 DMA 承载另一组特性；两套 metrics 并存说明观测也按路径分工。判断方向看特性是否回流合并，而不是给两条路径排「谁更简化」的座次。

**掌握要点**：能写出两组切换命令，并按核对表逐项列出两条路径的独有能力证据与 metrics 名。

### 第 22 页：实验 3 详解——可选 PD 最小复现

![第 22 页](assets/ppt/slide-22.jpg)

P/D 两实例图：P 实例（Prefill，NixlConnector，记录实际 `kv_role`）→ KV transfer（`do_remote_prefill`）→ D 实例（Decode，复用 prefill 端 token ids）；文档示例 `kv_role=kv_both`、`backends=[UCX,GDS]`，启动命令以文档为准。任务两行选其一：双机 / 双实例——按 `disagg_prefill.md:24-50` 配 NixlConnector，端口、角色和后端逐项记录，判据是 P/D 角色日志可对应、请求级 remote prefill 有证据；无双机替代——纸面画出 P → connector → D，逐参数解释文档示例命令与 `kv_transfer_params`，判据是能说明每项配置属于哪一端、何时生效、如何排错。三项产出缺一不可：配置、角色日志、KV 传输计数。底部边界：本实验不展开 NIXL 协议内部，租约只用于解释 P 端块为何在 D 端读取期间保持有效。

**掌握要点**：能报出三项必交证据，并对文档示例命令做逐参数归属（哪一端、何时生效、如何排错）。

### 第 23 页：结课与预告

![第 23 页](assets/ppt/slide-23.jpg)

四项能力检查对应第 2 页的退出能力，逐条自测：01 复述三代对照表——决策者、搬运者、淘汰策略，以及 Handler 词降级；02 证明双路径是平行实现——从类层次、manager / worker、特性与两套 metrics 给证据；03 确认分载真正生效——启动日志、命中来源和 recompute-only 对照三件一起交；04 写 PD 最小配置——解释 `kv_role` 配对、`do_remote_prefill`，并正确标注 XpYd 出处。课后作业：题 3（计考核）——fork swap 与 HEAD offloading 的正式对照分析，另交 PD 分离方案，见 [homework.md](homework.md)。下一讲第 10 讲「生产运维与生态」：metrics / 压测 / production-stack / 控制面，从引擎内部走向生产部署，观察引擎到控制面的行业演进——本讲的 offload 指标与 PD 配置都会在运维面再次出现；下节材料是第 10 讲 syllabus 阅读清单。

**掌握要点**：四项能力检查能逐条自测；作业 3 的对照框架（第 17 页六行加三件套锚点）能不看讲义复述。

---

## 相关文件

- [README 讲义](README.md) — 本讲的完整源码走读（与课件互为详略）
- [ppt-outline.md](ppt-outline.md) — 课件大纲
- 课件「第 9 讲：KV 分载与 PD 分离——从 fork swap 到 Connector.pptx」在本目录；逐页截图在 [assets/ppt/](assets/ppt/)
- [hands-on-exercise.md](hands-on-exercise.md) · [homework.md](homework.md) — 实验与作业
- [syllabus.md](syllabus.md) — 本讲阅读清单与教学目标

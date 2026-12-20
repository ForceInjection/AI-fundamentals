# 第 3 讲图解教程：KV cache 管理——PagedAttention 的生与死（学生版）

> **元信息**：面向学生的自学与复习教材。素材为本讲课件全部 23 页的逐页截图（[assets/ppt/](assets/ppt/)，2026-12-03 自课件「第 3 讲：KV cache 管理——PagedAttention 的生与死.pptx」导出），内容以 [ppt-outline.md](ppt-outline.md)（课件大纲）与 [README 讲义](README.md)（内容权威来源，已按源码核对）为底写成。基线：nano-vllm `b9dd55a` + vLLM `2f5d8a2b1`（v0.34.1rc0-84），讲义核对日期 2026-11-24，成稿复核 2026-12-03。行号文件缩写：kv_cache_manager.py / kv_cache_coordinator.py / block_pool.py / single_type_kv_cache_manager.py / kv_cache_planning.py / kv_cache_utils.py / kv_cache_config_builder.py 同在 `vllm/v1/core/` 下；kv_cache_interface.py = `vllm/v1/kv_cache_interface.py`；core.py = `vllm/v1/engine/core.py`；gpu_worker.py = `vllm/v1/worker/gpu_worker.py`；request.py = `vllm/v1/request.py`；config/cache.py = `vllm/config/cache.py`；nano 侧写全路径（如 `nanovllm/engine/block_manager.py`）；flash_attn.py / flashinfer.py / triton_attn.py 在 `vllm/v1/attention/backends/` 下；paged_attn.py = `vllm/v1/attention/ops/paged_attn.py`；gemma2.py / qwen3_next.py 在 `vllm/model_executor/models/` 下；attention.py = `vllm/model_executor/layers/attention/attention.py`。
>
> **怎么用**：正文按课件分页组织，复习时先自己回忆这一页讲什么，再对照截图与讲解；每页末尾的「掌握要点」是自测清单。正文里所有 file:line 都是回源码复核的锚点，行号以基线 `2f5d8a2b1` 为准；大纲与讲义行号不一致处已用「注意」标明。

---

## 开场（第 1–2 页）

### 第 1 页：封面

![第 1 页](assets/ppt/slide-01.jpg)

封面标题「KV cache 管理：PagedAttention 的生与死」，副标题 vLLM 十讲 · 第 3 讲，页脚基线 nano-vllm `b9dd55a` + vLLM `2f5d8a2b1`。构图为墓碑式：「PagedAttention kernel（2023–2026）」立一块墓碑，背景里 `block_table` 与 BlockPool 仍在运行。这张图把全讲立场画完了：退役的是那个自研 CUDA kernel，分页思想本身还活着，而且升级成了引擎主干。页脚基线标定了全讲行号的核对版本。

**掌握要点**：能说出墓碑构图两侧各指什么（死去的 kernel 与活着的 `block_table`/BlockPool），并报出本讲基线 commit。

### 第 2 页：本讲核心问题与议程

![第 2 页](assets/ppt/slide-02.jpg)

核心问题一句：nano 用一个 `BlockManager` 管所有 KV，生产版为什么长成四层？「PagedAttention」这个名字为什么正从代码里消失？四段议程：nano 回顾（10 min，第 3–4 页）→ 演进：一层变四层（15 min，第 5–9 页）→ 现状走读（45 min，第 10–17 页）→ PagedAttention 生死（15 min，第 18–21 页）+ 实验（第 22 页）。讲义的知识链值得抄进笔记：请求 → `KVCacheManager.allocate_slots` → Coordinator（按组数三选一）→ SingleTypeKVCacheManager（按注意力类型）→ BlockPool → 命中查找按 `(hash, group)` 联合键 → 分页思想活在 `block_table` 里，kernel 本体已退役。这条链就是后面二十页的地图。

**掌握要点**：能复述两个核心问题、四段议程的页码范围，并默写讲义的知识链。

---

## 第一部分：nano 回顾（第 3–4 页）

### 第 3 页：nano 回顾：三个「单一」

![第 3 页](assets/ppt/slide-03.jpg)

先修课第 4 课的 BlockManager 全景图在此复用。三个「单一」：一个管理器，`BlockManager`（`nanovllm/engine/block_manager.py:26-37`）同时管块元数据、free/used 集合和哈希映射；一种注意力类型，所有层同构（GQA），一套分配逻辑；一个哈希键维度，`hash → block_id`（`hash_to_block_id`）。本讲的叙事骨架就是这三个「单一」各被打破一次：一个管理器拆成四层，一种类型拆成按注意力分类的管理器，一个键维度加上 group。复习时先把这三条写在页边，后面每次「打破」都回来对号。

**掌握要点**：能说出三个「单一」各自的内容，并预告它们在本讲分别被什么打破。

### 第 4 页：nano 的哈希链与你的 fork

![第 4 页](assets/ppt/slide-04.jpg)

链式哈希三件套按调用顺序记：`can_allocate`（`nanovllm/engine/block_manager.py:62-77`）逐块算链式哈希查命中，`token_ids` 全等校验防碰撞；`allocate`（`:79-96`）命中后挂表；`hash_blocks`（`:114-124`）在 postprocess 开头把新块哈希写回。`Block` 三字段（`:8-24`）：`ref_count` / `hash` / `token_ids`。fork 里的三处增量也要能定位：CPU 池（`:34-37`）、`can_swap_out` 要求全部块 `ref_count == 1`（`:135-140`）、`swap_in` 后重建哈希链（`:161-180`）。`swap_in` 重建哈希链这个细节，第 9 讲对照 vLLM offloading 时还会回来；「哈希在 postprocess 写回」这个时机，第 14 页对照 HEAD 的前移。

**掌握要点**：能按顺序说出链式哈希三件套的函数与行号，并指出 nano 哈希写回发生在 postprocess、`swap_in` 会重建哈希链这两处时机。

---

## 第二部分：演进——一层变四层（第 5–9 页）

### 第 5 页：演进总览

![第 5 页](assets/ppt/slide-05.jpg)

一张左右对照图：左边 nano 单层（橙色），右边 vLLM 四层（蓝色，四段深浅）——门面 KVCacheManager、协调 Coordinator（三选一）、类型 SingleType 系、池 BlockPool 唯一。底部的初始化链先把顺序背下来：`_initialize_kv_caches`（core.py:289，讲义口径 `:289-419`）→ worker profile 显存（gpu_worker.py:740）→ `get_kv_cache_configs`（kv_cache_planning.py:1476）→ `KVCacheManager.__init__`（kv_cache_manager.py:131）。页面的立场句是「四层不是过度设计，是两个动力逼出来的」，两个动力下一页展开。

**掌握要点**：能默写四层名字与初始化链的四步顺序。

### 第 6 页：四层结构图（本讲锚点）

![第 6 页](assets/ppt/slide-06.jpg)

全讲锚点页，四层堆叠图每层带类名与行号。门面 `KVCacheManager`（kv_cache_manager.py:131）：调度器唯一入口，`allocate_slots`（`:391-639`）与 `get_computed_blocks`（`:278-341`）都在这里。协调层：工厂三分支（kv_cache_coordinator.py:828-878）。类型层：`SingleTypeKVCacheManager` 系，按注意力类型各实现一个 `find_longest_cache_hit`（基类 `:742`，Full `:873`、SlidingWindow `:1149`、Mamba `:1956`），讲义口径共八类：Full / SlidingWindow / DFlashSlidingWindow / Circular / ChunkedLocal / RSWA / Mamba / CrossAttention（HiSparse 的辅助管理器在 `v1/hisparse/`，特性内）。池层：`BlockPool`（block_pool.py:107-173）全引擎唯一（HiSparse 的辅助池 `v1/hisparse/block_pool.py` 为特性内例外）。这张图与第 2 讲 schedule() 地图是姊妹篇，后续每页高亮其中一层。

**掌握要点**：能默写四层的类名、一句话职责与代表性行号，并说出调度器唯一入口在哪一层。注意一处口径：大纲总览图标「SingleType×7」，讲义列了八类（含 CrossAttention），以讲义为准。

### 第 7 页：为什么分层

![第 7 页](assets/ppt/slide-07.jpg)

两个动力左右分栏。动力一是混合注意力：同一模型里 sliding window 与 full 交替（Gemma-2，gemma2.py:156 逐层二选一），GDN 线性注意力与 full 混合（qwen3_next.py:526-533，GDN 走 MambaSpec，gdn_attn.py:93）——每类命中算法完全不同，所以要有「类型」层。动力二是显存只有一个池：所有组 overlay 同一块 allocation（kv_cache_interface.py:638-641），所以「池」必须全局唯一。层的申报来自模型侧：每层 attention 声明自己的 manager（attention.py:738）。nano 只有一种类型，所以类型层和池层合并成了一个类；类型一多，就必须拆。

**掌握要点**：能分别说出两个动力各把哪一层逼出来，并指出层的申报来自模型侧哪一处代码。

### 第 8 页：容量换算与 auto-fit

![第 8 页](assets/ppt/slide-08.jpg)

`--gpu-memory-utilization` 打进来的是这一页，不是调度器。容量公式一行：`num_blocks = available_memory // bytes_per_block`（kv_cache_planning.py:675，公式主体在 `get_kv_cache_configs`，`:1476` 起）；多卡时跨 rank 取 min（`:1577-1588`）。`_auto_fit_max_model_len` 用二分搜索最大可容纳长度（`:1283` 起）。平台可替换点在 `KVCacheConfigBuilder`（kv_cache_config_builder.py:19，大纲标 `:19-105`）。容量账本的完整推导（每 token 多少字节、并发上限）在 KV Cache 八讲第 8 讲，每 token 公式在第 1 讲，本讲不展开。

**掌握要点**：能写出 `num_blocks` 公式与两个追加细节（跨 rank 取 min、auto-fit 二分）的行号，并说出容量账本的完整推导在哪门课。

### 第 9 页：Coordinator 三选一

![第 9 页](assets/ppt/slide-09.jpg)

工厂函数 `get_kv_cache_coordinator`（kv_cache_coordinator.py:828-878）按两个条件三选一：`enable_caching=False` → `NoPrefixCache`（`:843`）；组数 == 1 → `UnitaryKVCacheCoordinator`（`:856`）；组数 > 1 → `HybridKVCacheCoordinator`（`:870`）。常见误区在辨析框里：「HMA」是生态叫法（混合内存注意力），HEAD 里的类名是 `HybridKVCacheCoordinator`，拿「HMA」当类名去 grep 找不到东西；旧文 `03_hybrid_kv_cache_manager_deep_dive.md`（HMA 口径）作演进素材读，类名以本讲为准。自测一条（homework 自测题 3）：45 层全 full attention 走 Unitary，其中 10 层换成 sliding window 就走 Hybrid。

**掌握要点**：能背出三选一的条件与三个行号，并纠正「HMA 是类名」的说法。

---

## 第三部分：现状走读（第 10–17 页）

### 第 10 页：`allocate_slots` 全链

![第 10 页](assets/ppt/slide-10.jpg)

第 2 讲「`allocate_slots` 返回 None 触发抢占」的内部在这里打开。三层下探：scheduler 的两个调用点（`:897`/`:1487`）→ `KVCacheManager.allocate_slots`（kv_cache_manager.py:391-639）→ coordinator → BlockPool。函数分三阶段（`:478-486` docstring）：①释放滑窗外冗余块并查余量；②前缀命中块 touch 加外部块；③新 token 分配。两处 None 判定是本页重点：准入门 `full_sequence_must_fit` 在 `:560-563`，常规路径在 `:595-599`。

> **注意**：大纲第 10 页把常规路径标为 `:607-614`，讲义为 `:595-599`，按讲义为准；基线源码上 `return None` 实际落在 `:614`，两个区间指的是同一段余量判定逻辑。

**掌握要点**：能画出三层下探路径，说出三阶段与两处 None 判定的行号，并接回第 2 讲的抢占触发。

### 第 11 页：BlockPool：唯一池与一条 LRU 链

![第 11 页](assets/ppt/slide-11.jpg)

`BlockPool.__init__`（block_pool.py:107-173）做三件事：预分配全部块对象（`:147`）；`free_block_queue` 双向链表（`:153`，头部就是 LRU 逐出序）；哈希表 `cached_block_hash_to_block`（`:156`，自实现的 `BlockHashToBlockMap`，`:38-102`）。分配入口 `get_new_blocks`（`:681`）从队首弹出 N 块；弹出的块若带哈希，就调用 `_maybe_evict_cached_block` 清掉前缀缓存里的记录（函数定义在 `:765`，讲义口径；`get_new_blocks` 内的调用点大纲标 `:712-713`）。本页的关键句：分配和逐出是同一个动作的两面——弹队首时，如果它有哈希，前缀缓存里就少了它。

**掌握要点**：能说出初始化三件事与行号，并解释「逐出发生在重新分配时」对应哪段代码。

### 第 12 页：touch 与 free 的双语义

![第 12 页](assets/ppt/slide-12.jpg)

两个函数一对语义。`touch`（block_pool.py:788-810）：命中块 `ref_cnt` 0→1，同时从 free 队列摘除。`free_blocks`（`:812-850`）：`ref_cnt` 归 0 后按块有无哈希走两个方向——无哈希块 prepend 队首（LIFO 复用，利好 GPU 局部性），有哈希块 append 队尾（FIFO，即 LRU）。讲义把后半句简写为「归 0 进队尾」，指的是有哈希块这一支；两个方向的完整语义回 `free_blocks` 源码可核。一条链两种入队方向，是两条淘汰策略的合流；nano 的 free/used 集合没有这个区分。

**掌握要点**：能分别说出 `touch` 与 `free_blocks` 的行为，以及两种入队方向各自优化什么。

### 第 13 页：升级一：哈希键加 group

![第 13 页](assets/ppt/slide-13.jpg)

对照图：nano `hash → block`（橙）对 HEAD `(hash, group_id) → block`（蓝）。联合键的类型是 `BlockHashWithGroupId`（kv_cache_utils.py:50），实现上是哈希字节串后拼 group 后缀（block_pool.py:262）。链式哈希本体没变：`hash_block_tokens`（kv_cache_utils.py:747-774）仍是父哈希加本块 token 再加 `extra_keys`，默认 sha256。语义变化一句话：同一段 token 在滑窗组和 full 组是独立缓存、独立逐出的。

> **注意**：讲义把 sha256 默认值标在 config/cache.py:268，基线源码上该默认值（`prefix_caching_hash_algo = "sha256"`）实测落在 `:273`，回源码复核以 `:273` 为准。

**掌握要点**：能解释键为什么要加 group 维度（两组命中算法不同、独立缓存独立逐出），并说出联合键的两处实现锚点。

### 第 14 页：升级二：哈希前移

![第 14 页](assets/ppt/slide-14.jpg)

时序对照：nano 在 postprocess 时写回哈希（`hash_blocks`，`nanovllm/engine/block_manager.py:114-124`）；HEAD 在请求构造时就算好全前缀哈希——`Request.__init__` 存 `block_hashes` 并立即 `update_block_hashes()`（request.py:243-248），append token 时增量延长（`:305`），schedule 阶段只查表。连锁效应在第 2 讲出现过：`cache_aware_admission_window`（第 2 讲第 19 页）之所以能在准入阶段就知道谁命中了缓存，前提就是哈希早就绪。prefix caching 默认开（config/cache.py:271），本页起的 prefix caching 内容在课件里是绿色系。

**掌握要点**：能对照两个哈希时机（postprocess 写回 vs 构造时算好），并说出前移是 cache-aware 准入的前置条件。

### 第 15 页：升级三：partial block

![第 15 页](assets/ppt/slide-15.jpg)

nano 教程金句「只缓存整块」在 HEAD 上已不严格：`cache_partial_block`（block_pool.py:459）允许缓存不完整块，partial→full 提升（`:291-300`）在块写满时把缓存条目升级为整块。目标场景是 Mamba/线性注意力状态与细粒度命中。文档滞后一处：`prefix_caching.md` Note 1 的「only cache full blocks」已过期，读官方文档要带核对日期。这条升级与课后附加题直接相关。

**掌握要点**：能说出 partial block 缓存的函数锚点与目标场景，并指出哪句教程金句因此过期。

### 第 16 页：混合协调：多组不动点

![第 16 页](assets/ppt/slide-16.jpg)

Hybrid 的前缀命中是迭代不动点算法（kv_cache_coordinator.py:704-810，讲义口径）：每组要么接受当前候选命中长度，要么缩短；有缩短就全组重查，直到收敛。full attention 组排最前且只查一次（`:750-757`），从左到右首 miss 即停，给其他组一个上界。分桶由 `prefix_lookup_groups` 完成（大纲锚点 `:665-694`，位于 Hybrid 构造区；函数本体在 kv_cache_interface.py:812），full attention 组排最前。模型例子：Gemma-2、gpt-oss、Jamba、Llama4。

> **注意**：大纲把不动点流程标为 `:686-808`（从 `find_longest_cache_hit` 函数定义起算），讲义为 `:704-810`（算法本体），按讲义为准。另一处文档滞后：「仅支持恰好 2 组」（hybrid_kv_cache_manager.md:225）已失效——HEAD 支持任意组数、部分哈希命中与 sparse retention。

**掌握要点**：能复述不动点算法的收敛规则、full 组为什么排最前且只查一次，并指出「仅 2 组」是过期说法。

### 第 17 页：反直觉：局部注意力晋升全量

![第 17 页](assets/ppt/slide-17.jpg)

容量侧有一个和直觉相反的分支（kv_cache_planning.py:727-789）：当局部注意力（swa/chunked-local）可共享 block table 时，直接晋升为 FullAttentionManager 配置（`:783`），理由是「反正省不下内存，干脆全量分配」，顺带省掉双组协调的复杂度。这是文档没写的现代演进，判断「省不省得下」的账本逻辑属于 KV 八讲第 6-7 讲。本页的方法论一句：优化不永远加分支，有时是删分支，前提是算过账。

**掌握要点**：能说出晋升的触发条件（可共享 block table）与锚点行号，并解释为什么省不下内存。

---

## 第四部分：PagedAttention 生死（第 18–21 页）

### 第 18 页：PagedAttention 之生（2023）

![第 18 页](assets/ppt/slide-18.jpg)

生（2023，讲义口径 2023-06）：SOSP 2023 论文（arXiv:2309.06180）用 OS 虚拟内存类比讲分页 KV，配套自研 CUDA kernel `attention_kernels.cu`，解决内外碎片，利用率从 20-40% 提到 90%+。机制细节在先修课与 KV 八讲已学透，本讲只问一个问题：它现在在哪。下一页用三步证据链回答。

**掌握要点**：能说出 PagedAttention 诞生的年份、论文编号与它当年解决的问题。

### 第 19 页：退役证据链（三步，每步可 grep 验证）

![第 19 页](assets/ppt/slide-19.jpg)

三张证据卡，每步都能在基线 `2f5d8a2b1` 上亲手验证。第一步，`csrc/attention/` 下已经没有 `attention_kernels.cu`，官方文档自述「no longer exists」（docs/design/paged_attention.md:8-9）。第二步，paged_attn.py 只剩 53 行布局辅助（`split_kv_cache` / `write_to_paged_cache`），唯一使用方是 ROCm 后端。第三步，分页读取交给各后端原生 API：FlashAttention 吃 `block_table` 参数（flash_attn.py:1387、`:1583`），FlashInfer 走原生 `paged_kv_*` 接口（flashinfer.py:454-456），Triton 同（triton_attn.py:700-724）。残留的 `paged_attention` 命名只在 ROCm/AITER/B12x 平台路径。

```bash
ls csrc/attention/                                # 第 1 步：无 attention_kernels.cu
wc -l vllm/v1/attention/ops/paged_attn.py         # 第 2 步：53 行
grep -n "block_table" vllm/v1/attention/backends/flash_attn.py | head   # 第 3 步
```

**掌握要点**：能独立执行三步验证并复述每步结论，这是课后作业题 2 的直接素材。

### 第 20 页：思想永生

![第 20 页](assets/ppt/slide-20.jpg)

一张图三个落点：BlockPool（块分配/逐出）、`block_table`（per-request 页表）、prefix caching（按块共享），全部仍在，而且升级为四层主干。本页立场句：「kernel 退役 ≠ 分页退役」。调度器仍在分配 `block_id`、维护页表、按块共享，它们不再依赖某个特定 kernel。简历措辞框值得记住：写「分页 KV 管理」比「精通 PagedAttention kernel」经得起核对。

**掌握要点**：能说出分页思想的三个永生落点，并解释 kernel 的删除为什么不影响它们。

### 第 21 页：旧文档 vs HEAD

![第 21 页](assets/ppt/slide-21.jpg)

六行对照表（README 同款），每条都能回源码复核：`KVCacheGroupId` / `KVCacheGroupSpec` 已不存在，统一为 `KVCacheGroup`（kv_cache_interface.py:682）；「只缓存整块」滞后于 `cache_partial_block`；「Hybrid 仅支持恰好 2 组」失效；「哈希在 postprocess 写回」已被构造时算好取代；request→blocks 映射在各 `SingleTypeKVCacheManager` 的 `req_to_blocks`，BlockPool 只管池与哈希；容量换算从 `kv_cache_utils` 单文件拆到 kv_cache_planning.py 加平台可替换的 `KVCacheConfigBuilder`。三篇设计文档里 `paged_attention.md` 最诚实（文档自述为历史），另两篇滞后在「能力边界」。

**掌握要点**：六条对照都能配对「旧说法 → HEAD 事实 → 复核锚点」，这是识别旧教程的通用工具。

---

## 第五部分：实验与收尾（第 22–23 页）

### 第 22 页：本讲实验

![第 22 页](assets/ppt/slide-22.jpg)

三行实验卡对应 [hands-on-exercise.md](hands-on-exercise.md)。实验 1（GPU）用 `code/prefix_cache_probe.py` 观察同前缀命中：先发预热请求让公共前缀入缓存，再计时发请求看 TTFT 下降，并用 `--no-enable-prefix-caching` 重启对照（注意否定形式没有 `--no-prefix-caching`）。实验 2（GPU 大显存，显存不足可按讲义用 CPU 后端）看混合模型分组日志：对照单组与多组启动日志的组数、每组类型与 `# GPU blocks`。实验 3（可选）`--kv-cache-dtype fp8` 对照。产出三项：冷热两轮 TTFT 对照表、分组日志标注（组数/GPU blocks）、dtype 对照数字。

**掌握要点**：能说出三个实验各自的操作、注意点（CLI 否定式、CPU 后端替代）与提交物。

### 第 23 页：结课与预告

![第 23 页](assets/ppt/slide-23.jpg)

退出能力三条：画四层结构、复述退役证据链、独立验证任何一条「旧说法」。作业两题见 [homework.md](homework.md)，答案要点如下。题 1（group 键为什么必须）：滑窗组与 full 组共享同一段 prompt 时，若无 group 维度，两组会共用同一命中记录，而 `find_longest_cache_hit` 在 SlidingWindowManager（`single_type_kv_cache_manager.py:1149`）与 FullAttentionManager（`:873`）里行为不同，命中长度与逐出判定会互相污染；overlay 的正确性靠「一个 block ID 同一时刻只属于一个组」（kv_cache_interface.py:638-641 注释）；fork 里 `swap_in` 重建哈希链（`nanovllm/engine/block_manager.py:161-180`）要改成按组拼后缀的联合键。题 2（退役证据链独立复验）：按第 19 页三步在基线上亲手执行，记录命令与输出摘要。预告：块在显存里排好了，attention kernel 怎么读它——第 4 讲：注意力后端矩阵；下节材料为第 4 讲 syllabus 阅读清单。

**掌握要点**：不看讲义能画四层结构、复述证据链三步，并回答题 1 的三个小问。

---

## 相关文件

- [README 讲义](README.md) — 本讲的完整源码走读（内容权威来源，与本文互为详略）
- 课件「第 3 讲：KV cache 管理——PagedAttention 的生与死.pptx」在本目录；逐页截图在 [assets/ppt/](assets/ppt/)
- [ppt-outline.md](ppt-outline.md) — 课件大纲
- [hands-on-exercise.md](hands-on-exercise.md) · [homework.md](homework.md) — 实验与作业
- [syllabus.md](syllabus.md) — 本讲阅读清单

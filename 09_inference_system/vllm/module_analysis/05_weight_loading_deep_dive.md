# 权重加载慢在哪：vLLM 加载路径全链拆解

> 写作日期 2026-12-11。源码按 vLLM HEAD `2f5d8a2b14`（2026-11-25，"Security: Bound synchronous media body fetches"）逐行核对，文中未注明出处的行号均指该版本。性能数字除注明「厂商口径」外均为源码/文档口径，本文未复现。

一个 70B 模型的权重大约 140 GB。tp=8 部署时，8 个进程各自把这份 140 GB 从磁盘读一遍，这不是夸张，是 vLLM 源码注释里的原话：「The page cache is per node and every rank reads every file」（`weight_utils.py:994-996`）。物理盘没有真的读八遍，page cache 按节点兜底；但「谁发起读、读完放哪、什么时候搬进显存」这条链路的每个取舍，决定了日志里那行 `Loading weights took` 后面的数字是四十秒还是四秒。

这篇把默认路径逐帧慢放，再看 `--load-format` 分发出来的备选出口，最后接回[GPU 访问 SSD 研究地图](../../../03_ai_cluster_ops/06_gpudirect_async/04_gpu-ssd-research-map.md)的老问题：为什么 GPU 直读盘在 vLLM 里是可选项，而不是默认。

![vLLM 权重加载全链：上带为默认路径六步（HF snapshot → 自然排序 → mmap 流式 → GPU 上建模型 → 裸 copy_ → 量化 repack），下带为六个备选出口（tensorizer/runai_streamer/fastsafetensors/instanttensor/ipc·peer_cache/modelexpress），红字标注 TP 读放大](assets/wlp-01-path.png)

## 〇、全景：16 个 `load_format`，8 个 loader

此版本没有 `LoadFormat` enum，分发是一组 `Literal` 别名加一张字典：16 个合法值（`auto/hf/dummy/fastsafetensors/instanttensor/ipc_cache/mistral/modelexpress/npcache/peer_cache/pt/runai_streamer/runai_streamer_sharded/safetensors/sharded_state/tensorizer`，`__init__.py:39-56`），映射到 8 个 loader 类（`:57-74`）。`auto/hf/fastsafetensors/instanttensor/mistral/npcache/pt/safetensors` 八个值全部走 `DefaultModelLoader`；`ipc_cache` 与 `peer_cache` 走权重缓存守护进程的两个 loader；`runai_streamer_sharded` 复用 `ShardedStateLoader`。自定义 loader 可以经 `register_model_loader` 注册覆盖（`:77-128`）。

`auto` 的「自动探测」只有一个探测项：仓库里有没有 Mistral 官方的 `consolidated*.safetensors`（`default_loader.py:173-185`），有就走 mistral 分支，没有就是标准 hf 路径（safetensors 优先、bin 兜底，`config/load.py:33-35` 官方口径）。

## 一、默认路径逐帧

**帧 1：文件发现与排序。** 按 `allow_patterns` glob 权重文件（`default_loader.py:231-263`）；glob 不到且模型有 `model.safetensors.index.json` 时，读索引的 `weight_map` 取文件集合（`weight_utils.py:553-577`），并拒绝索引列出仓库目录之外的路径。Mistral 那类「分片 + 合并版并存」的仓库做去重（`:580-585`）。排序是自然排序而非字符串排序，`model-00001-of-00005` 的数字按值比较（`_natural_sort_key`，`:116-122`），迭代入口统一 `sorted(files, key=_natural_sort_key)`（`:1080`）。

**帧 2：mmap 流式迭代。** 默认 lazy 策略用 `safe_open(st_file, framework="pt")` 逐 key `get_tensor` 并 yield（`:1193-1198`），`config/load.py:71-76` 的官方描述是「Weights are memory-mapped (lazy) loading」。`eager` 策略才整文件读入（`:1156-1158`）。safetensors 的 mmap 在库的 Rust 层，vLLM 侧拿到的效果是：tensor 数据按需缺页，顺序读时由 page cache 批量补。

**帧 3：模型建在 GPU 上。** `base_loader.py:140-147` 在目标设备上下文里直接 `create_model`，层内 `create_weights` 用 `torch.empty` 分配未初始化显存。默认路径不用 meta device 做占位，meta 只出现在旁路里（权重缓存 loader、reload 子系统、在线量化的标记）。dtype 也不用事后转换：参数出生即目标 dtype（`set_default_torch_dtype` 包住创建，`:140`），checkpoint 到参数的类型转换由每次 `copy_` 隐式完成。

**帧 4：裸拷贝。** 权重搬运的终点是 `copy_weight_`，主体一行 `dst.copy_(src)`（`vllm/model_executor/utils.py:117`）。没有 pinned 中转，没有 `non_blocking`，没有 GPU 侧预取。集成显卡上还有个反面教材写在 docstring 里（`:94-99`）：从 safetensors mmap 直接做 host-to-device 拷贝，页错误会发生在驱动拷贝内部，比先在 CPU 侧触一遍页慢数倍。mmap 流式不等于无条件最优。

**帧 5：量化收尾。** 全部加载完后统一跑 `process_weights_after_loading`（`base_loader.py:179`；`model_loader/utils.py:148-220`），量化方法在这一步 repack/requantize。前后各一轮 `gc.collect()` 与缓存清空（`base_loader.py:162-163`、`:187-188`）。

**计时口径在这里分岔**：`Loading weights took %.2f seconds`（`default_loader.py:570-573`）只覆盖帧 2-4 的迭代与拷贝；`Model loading took %s GiB memory and %.6f seconds`（`model_runner.py:459-462`）覆盖整个 `load_model` 含帧 5。两套数字不可混用。

## 二、读放大与它的四块补丁

**放大本身**：TP 的每个 rank 读全部文件的全部 tensor，没有按 rank 的预过滤；代码原话「every rank reads every file」的上半句「The page cache is per node」就是补丁声明，同节点第二个 rank 开始命中 page cache，物理盘只读一遍。逻辑读放大 8 倍是真实存在的（文件句柄、解析、CPU 拷贝都 ×8），磁盘读不是。

**补丁一：shuffle**。`--shuffle-safetensors-files` 用 rank 作种子打乱各 rank 的文件读取顺序（`weight_utils.py:125-132`），专治「所有 rank 同时读第 1 个文件」的羊群效应与共享存储争用（`config/load.py:123-126`）。

**补丁二：EP 权重过滤**。MoE 模型的专家参数通常占总权重的 85-90%（`ep_weight_filter.py:4-8`），`should_skip_weight` 能在读盘前跳过非本 rank 专家。但 `enable_ep_weight_filter` 默认 `False`（`config/parallel.py:310`），要用得显式开。

**补丁三：整份 sharded checkpoint**。`sharded_state` 格式是 vLLM 自己 `save_sharded_state` 存的每 rank 一份切片（`sharded_state_loader.py:31-35`），文件名带 `{rank}/{tp_rank}/{pp_rank}` 占位符（`:38-39`），每 rank 只读自己的 shard。`runai_streamer_sharded` 也路由到这个 loader（`:258-259`）。

**补丁四：page cache 的进与出**。`safetensors_load_strategy="prefetch"` 会用后台线程把文件按 16 MB 块读进 page cache（`weight_utils.py:966-980`、`:1057`；默认 8 线程，`config/load.py:11-12`），且只在 NFS/Lustre 等网络文件系统上自动启用（本地盘判定的依据是读 `/proc/mounts`，`:933-963`、`:1098-1128`），条件是 checkpoint 总大小不超过可用内存的 90%。加载完还有反向操作：`drop_checkpoint_cache` 用 `posix_fadvise(POSIX_FADV_DONTNEED)` 把这些页从 page cache 逐出并打印释放量（`:865-923`）。预取与驱逐是一对，方向相反。

另外一条被忽视的约束：默认迭代器单线程，多线程要显式 `--model-loader-extra-config '{"enable_multithread_load": true}'`（`default_loader.py:120`），且多线程用 `load_file` 整文件读入（`weight_utils.py:1201-1232`），与 lazy 策略互斥（`default_loader.py:140-148`）。

## 三、备选出口：四条加速插件线

**tensorizer**：CoreWeave 的序列化格式，来源支持本地/S3/HTTP(S)（`tensorizer.py:74`），支持密钥解密（`:165`、`:372-379`）。TP 时按 rank 展开成 `model-{rank}.tensors` 多份文件（`tensorizer_loader.py:103-105`），每 rank 读自己的序列化切片。

**`runai_streamer`**：Run:ai Model Streamer，来源 `s3://`、`gs://`、`az://` 与本地（`runai_streamer_loader.py:124-126`），`concurrency` 控制 OS 读线程数（S3 场景即客户端实例数，文档 ：75-77），分块预取在 runai 库内。一个版本兼容细节：0.17.0 之前的库复用内部缓冲，vLLM 用 `inspect.signature` 探测后决定是否 clone（`weight_utils.py:1249-1256`），「流式零拷贝有版本前提」。

**fastsafetensors**：vLLM 里离 GDS 最近的路径（`--load-format fastsafetensors`），IBM 的 fastsafetensors 库借 GPU Direct Storage 把权重直读进显存。但有个反直觉默认：**TP>1 时强制 `nogds=True`**，源码注释原话（`weight_utils.py:1299-1302`）：GDS 初始化 cuFileDriver 会「为所有可见 GPU 建 DMA 子系统，在每个设备上创建多余的 CUDA 上下文」。运行时 GDS 失败会回退 nogds（`:1317-1321`），队列深度由 `VLLM_FASTSAFETENSORS_QUEUE_SIZE` 控制（`envs.py:130`，默认 0 即库默认）。

**instanttensor**：scitix 的加载加速库（`--load-format instanttensor`），分布式加载 + 流水预取 + 直 IO，「支持 GDS when available」（`docs/models/extensions/instanttensor.md:3-5`；调用点 `weight_utils.py:1355-1440`）。它还有个大 embedding 特例：DeepSeek-V4.1/HY4 Flash/Qwen4 Exp 的 embedding 表在 TP 分片前超出显存，被正则匹配留在 CPU（`:1347-1352`、`:1389-1390`）。文档里的对比数字是厂商口径：Qwen3-30B-A3B 单卡 H200 从 57.4s（1.1 GB/s）到 1.77s（35 GB/s），DeepSeek-R1 八卡 H200 从 160s 到 15.3s（4.3→45 GB/s），本文未复现。

## 四、非磁盘的加载：重启与热更新的两条路

磁盘之外还有一族加载机制，对应 RL 与快速重启两个场景。

**`weight_cache` 守护进程**（`--load-format ipc_cache/peer_cache`）：每个 GPU 一个常驻进程，持有该 rank 量化后、TP 切分完的权重，vLLM 引擎经 Unix domain socket 做零拷贝共享映射。「restarting engine maps the weights via zero-copy sharing instead of reloading them from disk」，官方口径是重启从分钟级降到秒级（`docs/features/preload.md:1-15`）。`IpcModelLoader` 的特殊之处是模型在 meta device 上初始化、参数直接替换成守护进程的成品张量，连 `process_weights_after_loading` 都跳过（`ipc_loader.py:69-70`），默认路径的帧 3-5 在这条路上整个不存在。

**reload 子系统**（`reload/`，13 个文件）：sleep/wake 唤醒与 RL 权重更新时的原地热重载，逐层把新权重装进既有参数、不触发 CUDA graph 重编译（`docs/training/weight_updates/layerwise.md:3-5`；入口 `base_loader.py:76-102`）。在线量化路径是它的一部分：权重边加载边量化（`base_loader.py:174-177`）。配套的 `weight_checksum.py` 对参数算 sha256，供 RL 更新前后做基线对比（`gpu_worker.py:442-444`）。它是更新校验，不是加载时的文件完整性检查。

**ModelExpress**（`--load-format modelexpress`）：NVIDIA ai-dynamo 体系的 RL 权重传输引擎，训练侧经 Refit API 发布不可变权重版本，引擎按版本拉取全量 checkpoint 或重放 S3 上的 delta（`docs/training/weight_updates/engines/modelexpress.md:1-10`）。vLLM 侧只是薄壳（`modelexpress_loader.py:18`），带 `on_sleep/on_wake_up` 钩子（`:61-89`），服务于「RL 训练中反复换权重」的循环。

## 五、接回 GPU 访问 SSD 地图

把默认路径放到[四路径对照](../../../02_gpu_programming/02_cuda/22_gpu_storage_access.md)的框架里：mmap 进 page cache、`copy_` 从页缓存直读，就是标准 CPU staging，每字节 PCIe 两次，只是被 page cache 和顺序读摊薄到可接受。22 号选型表里「大块顺序读选 GDS」的伏笔，在 vLLM 里的兑现就是 `fastsafetensors` 与 `instanttensor` 两个出口；而 TP>1 默认 `nogds` 的那个 quirk 说明，GDS 的多进程成本（每卡一份 CUDA 上下文）在 TP 场景下压过了直读收益。

与[研究地图](../../../03_ai_cluster_ops/06_gpudirect_async/04_gpu-ssd-research-map.md)机制线的区别也在这：加载是一次性的顺序大块传输，serving 是持续的随机小块访问，前者要的是带宽与并行度，后者才需要 BaM 式的数据依赖发起。同一个 SSD 上两种负载形状，走两条不同的优化路线。

## 适用边界

1. 所有源码结论锚定 HEAD `2f5d8a2b14`（2026-11-25）；vLLM 迭代快，`--load-format` 分发结构（Literal + dict）本身就在近期重构过，引用前按锚点复核。
2. InstantTensor 的对比数字为厂商口径，本文未复现；fastsafetensors/instanttensor 均需额外安装依赖，GDS 生效还需要 `nvidia-fs.ko` 环境（见[四路径对照](../../../02_gpu_programming/02_cuda/22_gpu_storage_access.md)第三节的 compat 回落约束）。
3. 「默认路径慢」只在冷 page cache 的首次加载成立；同节点重跑时 page cache 命中，磁盘不再是瓶颈。本文未实测加载耗时，vLLM 仓库也没有官方加载基准（`benchmarks/` 无专用脚本）。
4. `enable_ep_weight_filter`、`enable_multithread_load`、`safetensors_load_strategy` 等默认值随版本变动，文中默认值以上述 HEAD 为准。

## 源文件索引

| 文件                                                                           | 内容         | 关键行                                                                                                                                                                                 |
|--------------------------------------------------------------------------------|--------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `vllm/model_executor/model_loader/__init__.py`                                 | 16 值分发    | `:39-56` Literal、`:57-74` 字典、`:77-128` 自定义注册                                                                                                                                  |
| `vllm/model_executor/model_loader/default_loader.py`                           | 默认 loader  | auto 探测 `:173-185`、文件发现 `:231-263`、多线程开关 `:120`、互斥检查 `:140-148`                                                                                                      |
| `vllm/model_executor/model_loader/weight_utils.py`                             | 权重工具全集 | 自然排序 `:116-122`、HF 下载 `:487-495`、读放大原话 `:994-996`、预取 `:966-980`、fadvise `:865-923`、lazy 迭代 `:1193`、多线程 `:1201`、fastsafetensors `:1299`、instanttensor `:1355` |
| `vllm/model_executor/model_loader/base_loader.py`                              | 加载骨架     | GPU 建模 `:140-147`、量化收尾 `:179`、reload 入口 `:76-102`                                                                                                                            |
| `vllm/model_executor/utils.py`                                                 | 拷贝与 meta  | `copy_weight_` `:117`、mmap 页错误注释 `:94-99`、meta 建模 `:444-447`                                                                                                                  |
| `vllm/config/load.py`                                                          | 加载配置     | lazy 描述 `:71-76`、prefetch 默认 `:11-12`、shuffle `:123-126`                                                                                                                         |
| `vllm/model_executor/model_loader/weight_cache/`、`reload/`                    | 非磁盘加载   | `ipc_loader` `:66-72`、preload 文档、layerwise 文档                                                                                                                                    |
| `tensorizer_loader.py` / `runai_streamer_loader.py` / `modelexpress_loader.py` | 三条插件线   | 见文内行号                                                                                                                                                                             |

## 参考资料

- [GPU 访问 SSD 的四种方式](../../../02_gpu_programming/02_cuda/22_gpu_storage_access.md)：本文默认路径在其框架里的位置是 CPU staging，GDS 出口的机制背景。
- [GPU 访问 SSD 研究地图](../../../03_ai_cluster_ops/06_gpudirect_async/04_gpu-ssd-research-map.md)：机制线与应用线的谱系，本文的 serving 侧对照。
- [GPUDirect Storage 与 cuFile](../../../03_ai_cluster_ops/06_gpudirect_async/02_gpudirect-storage-cufile.md)、[GDS 基础](../../../01_hardware_architecture/gpudirect/03_gds_basics.md)：fastsafetensors/instanttensor 依赖的 GDS 机制与部署前提。
- [FlashAttention 深度解析](11_flashattention_deep_dive.md)：同目录姊妹篇，加载完成之后的计算侧。
- 上游文档：preload（`docs/features/preload.md`）、layerwise weight updates（`docs/training/weight_updates/layerwise.md`）、ModelExpress（`docs/training/weight_updates/engines/modelexpress.md`）、InstantTensor（`docs/models/extensions/instanttensor.md`）。

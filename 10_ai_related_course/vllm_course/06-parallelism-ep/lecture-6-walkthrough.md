# 第 6 讲图文教材：并行——从 TP 到 EP

> **元信息**：面向学生的自学与复习教材。素材为本讲课件全部 23 页的逐页截图（[assets/ppt/](assets/ppt/)），内容以 [README 讲义](README.md) 与 vLLM 基线 `2f5d8a2b1`（v0.34.1rc0-84）核对。课件文件「第 6 讲：并行——从 TP 到 EP.pptx」在本目录（文件名含空格，请直接从目录打开）。
>
> **怎么用**：复习时先盖住讲解、自己回忆这一页在讲什么，再看截图与讲解对照；每页末尾的「掌握要点」是自测清单；文末有配套交互页的动手自测环节。

---

## 开场（第 1–2 页）

### 第 1 页：封面——本讲的问题声明

![第 1 页](assets/ppt/slide-01.jpg)

封面页建立了全讲的坐标系。核心问题一句话：**一台机器装不下 MoE 的专家，把专家切到多台机器上，怎么切才算切对？** 右侧对比卡：nano 只有 1 根 TP 轴，vLLM 有 6 根并行轴（TP / PP / PCP / DP / DCP / EP）。左下角提前放出三个公式——本讲结束时你要能默写它们并说清各自的适用范围。

**掌握要点**：说出六根轴的名字与各自切的维度（权重 / 层 / prefill 序列 / 副本 / decode KV / 专家）。

### 第 2 页：核心问题与议程

![第 2 页](assets/ppt/slide-02.jpg)

五个环节各回答一个问题：nano 回顾（TP 之外还缺什么）→ 轴全景（六轴与三个公式）→ 现状走读（九组、TP 链、EP 通信与部署）→ 实验（配置报错与 init 日志互证）→ 答疑。右侧三项**退出能力**是本讲的复习自测清单：写公式不混 DP/EP；按 dense/MoE 选 TP、DP、EP；读 group 日志识别八条旧说法。

**掌握要点**：能用「TP 之外哪些能力还不存在」这条线索复述本讲为什么这样安排。

---

## 第一部分：nano 回顾（第 3 页）

### 第 3 页：nano 的并行——rank0 广播方法调用

![第 3 页](assets/ppt/slide-03.jpg)

nano 的全部并行逻辑三步：rank0 的 `ModelRunner` 在 `world_size > 1` 时创建共享内存并广播方法名与参数（`__init__ :42-49`、`write_shm`/`call :77-90`）；SharedMemory 只传方法名、序列化参数与 Event 通知；rank1…N-1 在 `loop()` 里阻塞等 Event、从 SHM 反序列化、执行同名方法（`:62-67`）。

这套模型**能解释** TP 进程与方法广播，**解释不了** PP / DP / EP / 专家。本讲要补的就是：通信从「广播一次方法调用」变成「每层按并行轴执行 allreduce、all2all 或点对点」。

**掌握要点**：能画出 nano 的三步广播流程，并说出它缺哪些并行维度。

---

## 第二部分：轴全景与三个公式（第 4–7 页）

### 第 4 页：六根轴分别切什么

![第 4 页](assets/ppt/slide-04.jpg)

六张卡片逐轴对应：TP 张量并行切权重矩阵（allreduce / all_gather）；PP 流水并行切模型层（stage 间点对点）；**PCP** 切 prefill 序列 chunk（新轴，序列侧）；DP 数据并行复制 attention（独立 batch / KV）；**DCP** 切 decode KV（新轴，KV 侧）；EP 专家并行：完整的专家展开到卡上（dispatch / combine）。

本页最重要的区分：**「配置轴」与「独立进程数」**。TP / PP / PCP 决定单个 DP replica 内的 `world_size`；DP 在其外复制。EP 是 MoE 专家层的组织开关，不再额外乘一份进程数；DCP 复用 TP 内的卡。

**掌握要点**：给任一轴，能说出它切的维度、是否计入 world_size、属于配置轴还是复制维度。

### 第 5 页：三个公式

![第 5 页](assets/ppt/slide-05.jpg)

三个公式各回答一件事：

1. `world_size = TP × PP × PCP`（`parallel.py:1182-1186`）——单个 DP replica 的进程数；DP 在 `world_size_across_dp` 单独乘（`:823`）
2. EP 组大小 = `DP × PCP × TP`（`parallel_state.py:2400-2437`）——由 rank 布局导出，不是独立配置项；PP 不参与
3. `EP_SIZE = TP × DP`（`expert_parallel_deployment.md:49-55`）——部署文档自动计算，无需手填

底部红框是高频错误：把公式写成 `world_size = TP × PP × DP × EP`——DP 是外层复制、EP 是专家层组织方式，都不进这个乘积。

**掌握要点**：默写三个公式 + 说出每个的出处行号；能指出错误写法错在哪两个变量。

### 第 6 页：同一批 rank，DP 管 attention 副本，EP 管专家展开

![第 6 页](assets/ppt/slide-06.jpg)

4 卡示例（TP=2、DP=2、PCP=1、PP=1）的两种切法：**切法 A** 中 TP 组是 [0,1] 与 [2,3]，DP 组是 [0,2] 与 [1,3]——DP 给每个 replica 独立 batch 与 KV cache，同组 rank 必须同时 forward，否则集合同步会等待；**切法 B** 中 EP 组是全部 4 个 rank——专家在 DP×TP 展开后的组内分布。

结论行值得背：**DP 与 EP 共享同一批 rank，却回答不同问题；PP 不进入 EP 组**。

**掌握要点**：给定卡数与 TP/DP 配置，能写出 TP 组、DP 组、EP 组的具体 ranks。

### 第 7 页：executor 缺省逻辑

![第 7 页](assets/ppt/slide-07.jpg)

读配置按三步顺序：① 先算 `world_size`；② 再看本机 GPU 数与 nnodes；③ 最后检查外部 placement group。核心结论：默认 **mp 尽量单机**；`world_size` 超过本机 GPU 数且未设 nnodes 时**直接报错**——不会自动替你启动多机 Ray；显式 `nnodes > 1` 只允许 mp / uni / external_launcher。

这是实验 1 组合 A 的考点来源：文档里出现「默认 Ray」时，回到 `parallel.py:1272-1321` 的缺省逻辑复核，不照抄旧结论。

**掌握要点**：能预测「单机 4 卡 + TP=8」这类组合的报错方向。

---

## 第三部分：现状走读（第 8–18 页）

### 第 8 页：环节① 配置校验

![第 8 页](assets/ppt/slide-08.jpg)

`_validate_parallel_config`（`parallel.py:681-770`）把非法组合挡在启动前，三个校验点：**all2all=auto** 按平台解析（GB200/B300 优先 `flashinfer_nvlink_one_sided`，记录最终解析值而不是把 auto 当后端名）；**EPLB 前置**（必须开 EP，且 TP×PCP×DP>1）；**DCP 整除**（PCP=1 时 TP 必须能被 DCP 整除）。

报错读法四步链路要会走：CLI 组合 → ParallelConfig 字段 → `_validate_parallel_config` → 具体不变量 / 前置条件 → 修正组合。

**掌握要点**：能定位任意一个并行配置报错命中哪个校验点。

### 第 9 页：环节② 九种 group

![第 9 页](assets/ppt/slide-09.jpg)

`initialize_model_parallel`（`parallel_state.py:2131-2460`）一次建齐九种通信组：WORLD 全局域、ExternalDP 外部部署、TP allreduce/all_gather、DCP decode KV、PCP prefill 序列、PP stage 间 send/recv、DP 对齐 gloo sync、EP（仅 MoE）all2all、EPLB 独立同 ranks 组（`:2440-2460`，隔离重平衡通信）。

**读日志的三个判定**要记住：① 看 ranks 而不只看组名——同名组在不同配置下大小不同；② EP 仅在 `model_config.is_moe` 时创建，dense 模型看不到 EP 组是正常结果；③ EPLB 另建同 ranks 组，避免重平衡通信与前向集合通信互相等待死锁。

**掌握要点**：给出任一 init 日志，能把行映射到九组并说出 ranks。

### 第 10 页：EP 组 rank 布局（重点页）

![第 10 页](assets/ppt/slide-10.jpg)

8 卡示例（TP=2、DP=4、PCP=1、PP=1）：先排 TP——每个 DP replica 内 2 个 TP shard，得到 TP 组 [0,1] [2,3] [4,5] [6,7]；DP attention 组是 [0,2,4,6] 与 [1,3,5,7]（同一张量分片跨 DP 对齐）；然后 **EP 组 [0…7] 覆盖全部 8 卡**（组大小 = DP×PCP×TP = 8，PP 不参与）。

底部红字是本页要防的误读：不要把「每 2 卡的 TP 小组」误读成 EP 组；若 PP>1，各 PP stage 分别建立自己的 EP 组。

**掌握要点**：拿 TP=2/DP=4 这类配置，能亲手排出 TP / DP / EP 三种组的 ranks——这是实验 2 的核心技能。

### 第 11 页：环节③ TP 通信链

![第 11 页](assets/ppt/slide-11.jpg)

TP 的经典分工不变：ColumnParallelLinear 列切权重、输出按列分片（`gather_output=True` 时才 all_gather，`:639`）；RowParallelLinear 行切权重、输入已分片、输出 reduce 后 all_reduce（`:1888`）。变的是 **all_reduce 后端优先级链**（`cuda_communicator.py:389-455`）：symm-mem NCCL → quick AR → flashinfer PCIe IPC → flashinfer NVLink → aiter（ROCm）→ vLLM custom AR → pynccl 兜底。

两条边界：custom allreduce 系只对 TP 组启用（`:59-65`），DP / EP 不会误用；TP>1 可开启 DBO all-reduce-overlap，通信与计算走双流（`:762-772`）。

**掌握要点**：说出每一层「怎么切、何时通信」，并复述优先级链的顺序与兜底项。

### 第 12 页：环节④ 专家放置

![第 12 页](assets/ppt/slide-12.jpg)

本页判定公式：`use_ep = (DP × PCP × TP > 1) and enable_expert_parallel`（`:1260-1264`）。左右对照：未开 EP 时专家内部做 TP（GPU0 持 E0 左半 + E1 左半…）；开 EP 后**专家层 `tp_size` 置 1**（`:1292-1296`），整个专家放卡（GPU0 持完整 E0/E1，GPU1 持完整 E2/E3）。

红字要划重点：「专家层 tp_size=1」只描述专家权重不再做张量切分，**不代表整个模型的全局 TP 配置被改成 1**。

**掌握要点**：能说出 TP 切专家（切每个专家的宽度）与 EP 放专家（不切宽度，每个专家保持完整，整个分配到一张卡）的区别，以及「专家层 tp_size=1」的确切含义。另注意专家放置的口径：默认 `linear` 连续分段；`round_robin` 需显式 `--expert-placement-strategy round_robin`，且仅 grouped-expert 模型 + deepep_ll/nixl_ep 后端时保留，其余情况回退 `linear`（`expert_map_manager.py:116-149`）。

### 第 13 页：环节⑤ dispatch / combine

![第 13 页](assets/ppt/slide-13.jpg)

MoE forward 的通信主线四步：各 DP rank 的 token + expert 选择结果（本地 hidden states）→ dispatch 按目标 EP rank 打包发送 → EP ranks 上完整专家本地计算（输出留在返回路径）→ combine 把结果送回原 token 位置并恢复布局。

同一抽象有两类实现位置：prepare/finalize 实现族在 `fused_moe/prepare_finalize/`（deepep_ht/ll/v2、flashinfer_nvlink、moonep、mori、nixl_ep、passthrough、batched…）；通信实体是 EP 组上的 all2all manager（`all2all.py:57/257/316`）。

边界：本讲只跟 token 的通信路径，top-k 路由数学与专家负载模型不展开。

**掌握要点**：画出 token 的四步旅程，并说出抽象接口（`FusedMoEPrepareAndFinalize`）与实现族的位置。

### 第 14 页：环节⑤ all2all 后端族

![第 14 页](assets/ppt/slide-14.jpg)

后端按节点数、阶段与硬件选择：`deepep_high_throughput`（多节点 prefill，吞吐优先）、`deepep_low_latency`（多节点 decode + CUDA graph，延迟优先）、`flashinfer_nvlink_one_sided/two_sided`（MNNVL/NVLink 域）、mori（ROCm/AMD）、passthrough（FlashInfer megakernel 接管）、`allgather_reducescatter`（通用拼装兜底）。

红框反直觉是本页核心，也是常考题：**纯 TP-EP（DP/PCP/SP 都为 1）不产生 all2all**——token 本就在 TP 组冗余，输出靠 TP allreduce 汇总；观察 all2all 的典型实验要让 DP>1。

**掌握要点**：给定节点数与阶段（prefill/decode），能选出后端并说出理由；能解释为什么纯 TP-EP 看不到 all2all。

### 第 15 页：环节⑤ 部署台阶图

![第 15 页](assets/ppt/slide-15.jpg)

部署四级台阶，每次只增加一种并行能力：01 单卡（dense/小模型先确认可运行）→ 02 单机 TP（`--tensor-parallel-size 8`，TP 组内 allreduce）→ 03 单机 EP（`-t 1 -dp 8 --enable-expert-parallel`，attention DP、专家 EP=8）→ 04 两机 Wide-EP（16 卡 decode LL：`--all2all-backend deepep_low_latency --data-parallel-size 16 --data-parallel-size-local 8`，Node2 追加 `--data-parallel-start-rank 8 --headless`）。

绿框性能口径要念全再引用：DeepSeek @ 2.2k tok/s/H200 with Wide-EP（2025-12-17）对应 2 机形态——不是本课实测，也不代表任意模型与负载。EPLB 配置见部署文档 `:210-332`；prefill HT / decode LL + NIXL KV transfer 的 PD 分离形态留到第 9 讲。

**掌握要点**：能从单卡到 2 机逐级写出部署命令，并说出每一级新增的是哪种并行。

### 第 16 页：环节⑤ DP attention 与 DCP / PCP

![第 16 页](assets/ppt/slide-16.jpg)

三根新轴各对应一类模型压力：**DP attention 不是独立实现**（DP replica 复制 attention、MoE 层 EP 打通；前向由 `dispatch_cg_and_sync_dp` 对齐，默认每 16 步 gloo CPU allreduce，空闲 rank 跑 `_dummy_run`）；**DCP 按 head 交错切 KV**（上限 = tp_size / kv-head 数，只减少 KV 重复不额外加卡；DeepSeek-R1 H=1 时 TP=8→DCP 可到 8，Qwen3-235B H=4 时上限 2）；**PCP 给 prefill 分 chunk**（可选 partial Q + full KV 或 ring-attention；它进 `world_size`，与 DCP 的 decode KV 语义不能混写）。

**掌握要点**：给一类模型压力（长序列 / MLA / decode KV 大），能对应到正确的轴并说出上限或代价。

### 第 17 页：环节⑥ 文档核对

![第 17 页](assets/ppt/slide-17.jpg)

文档与代码互核的结论表：`arch_overview.md` 进程计数表**漏 PCP**（以 `parallel.py:1182` 为准）；`fused_moe_modular_kernel.md`、`moe_kernel_features.md`/`dbo.md` 与代码一致；`docs/serving/` 四篇部署文档 CLI 示例一致（是 CLI 不是 YAML）。

底行方法论要记住：部署文档贴近用户命令、设计文档贴近结构解释——**两者都不能取代当前源码中的字段与行号**。

**掌握要点**：能复述「文档示例 → config 字段 → 实现落点」的三步核对法，以及两者不一致时的处理方式（记录版本差异，不靠记忆补全）。

### 第 18 页：八条旧说法 vs HEAD

![第 18 页](assets/ppt/slide-18.jpg)

八行失效对照表（与 [README §四](README.md)同款），每条带复核锚点：FusedMoE 类的 forward 已不存在（`fused_moe/layer.py:95`，FusedMoEFactory→MoERunner）；world*size 公式不含 DP/EP（`parallel.py:1182`）；纯 TP-EP 无 all2all（`fused_moe/config.py:1088`）；naive/pplx 已删并回退 `allgather_reducescatter`（`parallel.py:136-142`）；多机默认 Ray 失效（`parallel.py:1284-1296`）；deepep 目录不存在（看 `all2all.py` 与 `prepare_finalize/deepdep*\*`）；DP attention 非独立实现（`data_parallel_deployment.md:5-16`）；arch_overview 进程表漏 PCP。

**掌握要点**：八条都能配对「旧说法 → HEAD 事实 → 复核锚点」，这是课后作业题 2 的直接素材。

---

## 第四部分：实验与收尾（第 19–23 页）

### 第 19 页：实验 1 素材预告

![第 19 页](assets/ppt/slide-19.jpg)

实验 1 不需要 GPU：错误组合本身就是配置校验的可观察输出。观察链路：CLI 组合 → ParallelConfig → `_validate_parallel_config` → 报错原文 → 不变量解释。三个必试组合与预期报错方向：① 单机 4 卡 + `--tensor-parallel-size 8`（world_size 超本机卡数且未设 nnodes）；② `--tensor-parallel-size 4 --decode-context-parallel-size 3`（DCP=3 不能整除 TP=4）；③ 只开 `--enable-eplb`（缺 EP 前置条件）。

课堂记录位三栏：实际报错首行、触发字段、修正后组合——**自己跑、自己记，不预填**。

**掌握要点**：三个组合的报错方向能预判，实验时核对真实报错与预判的差异。

### 第 20 页：本讲实验总览

![第 20 页](assets/ppt/slide-20.jpg)

三组实验矩阵：实验 1 配置组合校验（纯 CPU）——运行三组非法组合逐个修正，产出三组报错解读；实验 2 init 日志走读（单卡，双卡可选）——标出九种 group 并对照 TP=2，产出 group 分配表 + 日志证据；实验 3 DP attention 观察（可选双卡）——解析 DP 配置、观察对齐与 dummy run，产出配置决策说明 + 观察记录。

统一记录格式：启动命令、模型/卡数、日志原文或截图、结论与代码锚点。课件不预填实验日志——你的产出就是证据链。

**掌握要点**：三个实验各要交什么，动手前先列好记录模板。

### 第 21 页：实验 1 详解

![第 21 页](assets/ppt/slide-21.jpg)

实验纪律：每次只改一个配置；报错必须回到具体不变量；保留原始报错原文，不用「配置不对」四个字代替分析。三组：A（4 卡机器 TP=8、不设 nnodes）、B（TP=4、DCP=3、PCP=1）、C（`--enable-eplb` 未开 EP）。

复核抓手：A 看 backend 缺省与资源检查、B 看 DCP 整除、C 看 EPLB 的 EP 与组大小前置——每条结论附 `parallel.py` 行号（`:723-770` / `:1272-1321`）。思考题答案：EPLB 要求 TP×PCP×DP>1，因为只有 1 个可放置 rank 时没有跨 rank 重平衡的对象，单卡无重平衡意义。

**掌握要点**：三个组合各自命中的校验点与不变量，能写出「报错首行 → 触发字段 → 修正组合」的完整记录。

### 第 22 页：实验 2 详解

![第 22 页](assets/ppt/slide-22.jpg)

实验 2 的方法：把 init 日志逐行映射到 group，而不是只统计日志里出现了几个进程。单卡 dense 起步（有双卡时对照 TP=2）。右侧九组表格逐行填：日志行 + ranks / 缺席原因——dense 模型 EP 行的预期答案是「缺席」（正常结果，不是故障）。

思考题：dense 模型 `_EP=None`（`parallel_state.py:2610`）时 EP_SIZE 公式还成立吗？答：公式属于 MoE 语境，dense 没有专家轴，不能拿它解释不存在的 EP 组。

**掌握要点**：能交出一张九组 × （日志行 / ranks）的完整分配表，EP 行写明缺席原因。

### 第 23 页：结课与预告

![第 23 页](assets/ppt/slide-23.jpg)

三项能力自检（对应第 2 页的退出能力）：写三个公式并说明作用域（world_size 不含 DP/EP；EP 组含 DP×PCP×TP；PP 不参与）；按模型形态选部署组合（给定 dense/MoE、卡数与节点数，写 TP/DP/EP 配置与命令）；用日志和源码复核结论（读九组 ranks、识别八条旧说法并给出代码锚点）。

课后作业两题（3 份部署决策报告 + 失效说法考古）见 [homework.md](homework.md)，配置结论必须附命令与日志证据。下一讲投机解码：draft 与目标模型怎样分工、多步 decode 如何与 FULL CUDA Graph 衔接；第 8 讲量化、第 9 讲 KV 分载与 PD 分离。

---

## 配套交互页动手自测（parallelism-explorer.html）

配套交互页 [assets/parallelism-explorer.html](assets/parallelism-explorer.html) 用浏览器直接打开（无需服务器）。它把本讲六种部署形态做成可切换的活图——**PPT 与讲义给你结论，交互页让你逐卡验证结论**。下面五个动手自测对应本讲的五个核心知识点。

### 自测 1：EP 组的完整专家与 all2all（对应第 12–14 页）

切到「单机 8 卡 → DP8 + EP8」，点 **GPU 3**。右侧应显示：独有专家 E12–E15 全局只有这一份，其余 7 张卡路由到这四个专家的 token 都要经 all2all 送到这张卡。画布下方是 EP 组的 all2all 总线（8 根竖线接每卡）。自问：为什么这条总线只在 MoE 层有流量？（attention 各 rank 独立，不走 EP。）

### 自测 2：PCP8 的 KV 复制与 DCP 的解法（对应第 16 页）

切到「单机 8 卡 → PCP8」，切换「权重 / KV Cache」视图对比：权重视图下每卡整份 attention；KV 视图下每卡持**全量**上下文 KV（复制状态）。再切到「双机 16 卡 → PCP8×DCP8 ⊕ DP8」看组合形态：持久 KV 按 token 轮转 ÷8。自问：为什么 PCP8 单独用时 KV 必须复制？（每卡要为自己 1/8 的 query 看全量上下文。）

### 自测 3：错位条图（对应第 16 页 PCP/DCP 的语义差）

在 P/D 页点 prefill 卡（GPU 0–7）：条图上行（PCP query 的 V 形归属）与下行（DCP KV 轮转归属）各自高亮的位置**对不上**——这就是每层要 all-gather 的原因。点 decode 卡（GPU 8–15）：条图不再高亮，并显示说明行（条图只描述 prefill 节点）。

### 自测 4：NIXL 的目标 rank（对应 P/D 页节点间通信）

P/D 页分别点 GPU 8 和 GPU 12：八条红色扇入虚线会改指你选中的 decode rank，标签「图示 GPU N」同步更新。语义：NIXL 把 prefill 的 8 个 KV 分片迁到按路由选中的 decode rank，并重排为完整 KV。

### 自测 5：三个公式（对应第 5 页）

点顶栏「三个容易记错的公式」打开浮窗（Esc / 点遮罩 / × 关闭）：world_size 不含 DP/EP；EP 组 = DP×PCP×TP；EP_SIZE = TP×DP 自动算。浮窗底部附源码行号锚点，可回到仓库复核。

### 使用约定（先读再玩）

- 顶部可切换：部署（单机 8 卡 / 双机 16 卡）× 方案（每部署 3 种）× 视图（权重 / KV Cache / 全部）
- **弧线 / 总线 = 逻辑通信组示意**，不代表物理拓扑或唯一链路（a2a 总线表示组内所有人 ↔ 所有人）
- 专家数（32 个）、放置（默认 linear 连续）与 KV 块数是教学示意；round-robin 需显式 `--expert-placement-strategy round_robin` 且有保留条件
- 部署命令为**关键 flags 片段**，非完整部署命令；性能数字均为厂商口径（vLLM 博客 2026-10-23）
- 支持 URL 深链：`?d=部署&s=方案&view=视图&pick=卡号`，例如 `?d=2&s=dp16ep16&view=kv&pick=10`

### 六方案 × 讲义环节速查

| 方案            | 一句话                                                                     | 讲义环节            |
| --------------- | -------------------------------------------------------------------------- | ------------------- |
| TP8             | 张量并行基线，每层两次 all-reduce                                          | 环节③               |
| DP8 + EP8       | attention 复制 + 专家完整放卡走 EP8，单机 NVLink 域内 all2all              | 环节④⑤              |
| PCP8            | prefill 按 chunk 切 query，KV 全卡复制需 DCP 组合                          | 环节⑥               |
| TP8 × PP2       | 双机稠密基线，PP 边界 rank 对 rank 传激活                                  | 环节②               |
| DP16 + EP16     | Wide-EP，EP16 组跨双机，机内 NVLink + 跨机 RDMA/IB                         | 环节⑤（台阶 04）    |
| PCP8×DCP8 ⊕ DP8 | P/D 双机：prefill 切 query 与持久 KV，NIXL 迁 KV，decode 独立 KV + host 池 | 环节⑥ / 第 9 讲衔接 |

---

## 相关文件

- [README 讲义](README.md) — 本讲的完整源码走读（与课件互为详略）
- [assets/parallelism-explorer.html](assets/parallelism-explorer.html) — 配套交互页（用法见上文）
- 课件「第 6 讲：并行——从 TP 到 EP.pptx」在本目录；逐页截图在 [assets/ppt/](assets/ppt/)
- [hands-on-exercise.md](hands-on-exercise.md) · [homework.md](homework.md) — 实验与作业

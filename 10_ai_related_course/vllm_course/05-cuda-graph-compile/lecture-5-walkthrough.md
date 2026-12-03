# 第 5 讲图解教程：CUDA Graph 与编译（学生版）

> **元信息**：面向学生的自学与复习教材。素材为本讲课件全部 23 页的逐页截图（[assets/ppt/](assets/ppt/)），内容以 [README 讲义](README.md) 与 vLLM 基线 `2f5d8a2b1`（v0.34.1rc0-84，2026-11-25 核对）核对，nano 基线 `b9dd55a`。课件文件「第 5 讲：CUDA Graph 与编译——decode 为什么离不开图.pptx」在本目录（文件名含空格，请直接从目录打开）。行号文件缩写：compilation.py = `config/compilation.py`，vllm.py = `config/vllm.py`；piecewise_backend.py、breakable_cudagraph.py 在 `vllm/compilation/` 下，dp_utils.py 在 `vllm/v1/worker/gpu/` 下；model_runner.py、gpu_worker.py、cudagraph_utils.py、speculator.py 沿用课件短名，回源码复核用「文件 + 符号」定位，不要背行号。
>
> **怎么用**：复习时先盖住讲解、自己回忆这一页在讲什么，再看截图与讲解对照；每页末尾的「掌握要点」是自测清单；第 20–22 页对应 [hands-on-exercise.md](hands-on-exercise.md) 的三个实验，第 23 页对应 [homework.md](homework.md) 的两道作业。

---

## 开场（第 1–2 页）

### 第 1 页：封面——本讲的问题声明

![第 1 页](assets/ppt/slide-01.jpg)

封面页把全讲钉在两个问题上：**decode 为什么离不开图，piecewise 又解决了整图的什么死穴？** 左侧伪代码给出最小对比——eager 是 `kernel 1 → launch 1`、`kernel 2 → launch 2` 的逐次发射，graph 是 `capture once → replay [kernel 1 … kernel N]` 的一次回放；TPOT 加速比一栏留白，数字由实验 1 课堂实测填入，课件不预填。基线信息在页脚：nano-vllm `b9dd55a` + vLLM `2f5d8a2b1`（v0.34.1rc0-84，2026-11-25 核对）。

**掌握要点**：能用「逐次发射 vs 一次回放」说出 eager 与图在 launch 次数上的差别，并说出加速比数字的来源是实验 1 实测。

### 第 2 页：核心问题与议程

![第 2 页](assets/ppt/slide-02.jpg)

五段议程各回答一个问题：nano 回顾（整段 decode 录像与三个硬编码折中）、机制回顾（图省什么、为什么新数据必须先 copy 进 buffer）、现状走读（capture、静态 buffer、尺寸网格、dispatch、piecewise、FULL、四档与调试，55 分钟）、实验（三态 TPOT 对照、capture 日志解析、旗标二分）、答疑与结课。顶部蓝条是全讲的叙事主线：**从「省 launch」出发，追到「地址固定」的代价，再看 vLLM 如何切分、降级与逐尺寸捕图**。底部一行是本讲的退出能力，也是复习自测清单：解释三态差异、读懂图数量 / 耗时 / GiB、用四级旗标把问题定位到 compile、图或 Inductor。

**掌握要点**：能复述五段议程各自回答的问题，并把三项退出能力当作课后自测清单。

---

## 第一部分：nano 回顾（第 3–4 页）

### 第 3 页：nano 把整段 decode 前向录一次，之后只换输入并回放

![第 3 页](assets/ppt/slide-03.jpg)

nano 的图是「录一遍、回放 N 次」：启动期 `capture_cudagraph()`（`nanovllm/engine/model_runner.py:239-274`）在非 eager 时为各 batch size 录下整段 decode 前向；运行期 `run_model`（`:212-229`）把每步变化的 `slot_mapping` / `context_lens` / `block_tables` 写进固定输入缓冲，再 `graph.replay()`。`run_model` 的 eager 分支有三个硬编码条件——prefill、`enforce_eager`、batch > 512，任一成立就走逐步执行（判断在 `:214`）。底部结论句同时埋下伏笔：图消的是 CPU 逐 kernel launch，但每步变化的 KV 元数据仍要先写进图引用的缓冲。

**掌握要点**：能默画 nano 的 capture / replay 两段流程并配上行号，说出三个走 eager 的硬编码条件。

### 第 4 页：nano 的三个硬编码折中，在生产环境撞到哪堵墙

![第 4 页](assets/ppt/slide-04.jpg)

三个折中逐行对上「生产问题 → HEAD 解法」：prefill 不进图 → prefill 也有大量 token-wise kernel，完全不进图会留下 launch 开销 → `FULL_AND_PIECEWISE` 让 decode 可整图、其余按段捕图；batch > 512 直接 eager → 固定上限无法适配不同平台、模型与显存条件 → 平台生成两族尺寸网格，运行时选最小能容纳的图，无图再 eager；capture 尺寸集手工有限 → 真实 batch 连续、粗粒度档位带来不可控 padding → decode 请求族 (n, q) + prefill token 族，尺寸与上限由配置管理。「更深一层」是全讲题眼：**attention 依赖每步变化的变长元数据，对固定地址的整图不友好**，piecewise 因而把 attention 摘出图外，让其余 token-wise 段仍能享受图与编译。副标题同样要点一下：V2 的解法不是简单放大 nano 的尺寸表，而是把图模式、网格和 attention 边界重新拆开。

**掌握要点**：能把三个折中逐行对应到 HEAD 解法，并说出 attention 进不了整图的根本原因。

---

## 第二部分：机制 30 秒版（第 5–6 页）

### 第 5 页：CUDA Graph 的收益是少发 launch，代价从「地址固定」开始

![第 5 页](assets/ppt/slide-05.jpg)

五句语义各带一个落点：① 一张图（1+ 个 kernel 装进一张图，replay 一次 launch 播放全部）对应「小 batch、短 kernel 时 host launch 更显著」；② 同一片内存（replay 读写 capture 时引用的固定地址）对应「新数据先 `copy_in`、输出从持久 buffer 切片」；③ 只捕 CUDA（CPU 工作不在图里，不会因 replay 自动消失）对应「dispatch、DP 对齐仍由 runner 每步处理」；④ 小 batch 敏感（kernel 越短，launch 越容易占主导）对应「decode 是 replay 主场」；⑤ 融合也减 launch（官方融合材料的 2 launches → 1，`fusions.md:292`）对应「compile 与 capture 可叠加，但作用不同」。语义出处是 `debug_vllm_compile.md:346-360`，launch 占主导的定性口径在 `cuda_graphs_multimodal.md:54`。底部蓝框是后面所有页的钥匙：**图 = 固定计算路径 + 固定张量地址**——静态 buffer、尺寸落桶、attention 图外、workspace 锁定，都是同一约束的派生解法。

**掌握要点**：能复述五句语义并各配一个工程落点，从「地址固定」推出静态 buffer、尺寸落桶、attention 图外、workspace 锁定四个派生解法。

### 第 6 页：三态对照——eager、-O2、-O0 的配置含义不同

![第 6 页](assets/ppt/slide-06.jpg)

先纠一个常见误区：三态不是三次「开关图」。`--enforce-eager` 在配置层硬置 compile / graph 双 NONE，并额外关闭 JIT kernel warmup；`-O0` 同样不编译、不捕图、融合 pass 全关——两者数字接近有机制解释，但配置含义不同，实验记录仍应分开（依据 `vllm.py:1878-1896` / `:1937-1942`）。左图三根虚线柱是作图占位，等高不代表实测相同，课件未提供任何 TPOT 数字；三列标签（全关 / FULL + PIECEWISE / 不编译不捕图）要能各自对应。第 1 讲实验 3 存下的 eager 数据可作历史对照，本讲仍要重新起三次服务，保证模型、负载与探针一致。

**掌握要点**：能说出 -O0 与 `--enforce-eager` 各自关掉什么、为什么数字接近但配置含义与实验记录要分开。

---

## 第三部分：现状走读（第 7–19 页）

### 第 7 页：环节① capture 流程——先 compile，再 capture，完成后锁定 workspace

![第 7 页](assets/ppt/slide-07.jpg)

启动期四步时序：compile warmup（`gpu_worker.py:1072-1094`）→ `capture_model`（`gpu_worker.py:1159-1162` → `model_runner.py:1172-1252`）→ 记录日志「Graph capturing finished in X secs, took Y GiB」（`model_runner.py:1246-1251`，官方注通常 5~20 秒）→ `lock_workspace()`（`:1241`），防止 workspace resize 让图内指针失效。两条路径不要混为一谈：`_dummy_run`（`:914-1013`）服务 profiling / warmup / 验证采样；capture 由闭包工厂（`cudagraph_utils.py:743-857`）自己构造 dummy 输入，并引用固定 `input_buffers`。常见误区就是底部红字那句：旧说法「dummy run 触发 capture」应改为 **capture_model 进入管理器，由闭包工厂准备 capture 专用输入**。

**掌握要点**：能默写启动期四步时序与各自锚点，并纠正「dummy run 触发 capture」的旧说法。

### 第 8 页：输入静态化——真实输入拷进固定 buffer，输出按形状切片

![第 8 页](assets/ppt/slide-08.jpg)

replay 不换计算路径：每步真实输入（token ids、positions、KV metadata、当前 batch / padding）先 `copy_in` 进固定 `input_buffers`（capture 工厂切片构造，`cudagraph_utils.py:759-771`），图内 kernel 只引用这些地址，每步变化的只是 buffer 里的内容；输出从按最宽图预分配的持久 buffer（`store_capture_output`，`:707-741`）按当前形状切片。一次 replay 的读图顺序建议默写：dispatch 选图 → padding → 静态 buffer 切片 / `copy_in` → `graph.replay()` → 持久输出切片。底部红框与上一页呼应：capture 后 workspace 若 resize，图内保存的指针可能失效，所以 `capture_model` 末尾调用 `lock_workspace()`。

**掌握要点**：能默写一次 replay 的五步读图顺序，并说出输入与输出各自「固定的是什么、每步变的是什么」。

### 第 9 页：环节② capture 尺寸是 decode 与 prefill 两族网格

![第 9 页](assets/ppt/slide-09.jpg)

capture 尺寸分两族（`config/compilation.py`）：decode 请求族用（请求数 n，query_len q）二维组合描述，≤6 全捕、之后按 `0.65·n^(2/3)` 取 2 的幂（锚点 `compilation.py:120-126`），上限 `max_num_seqs`（README 另给配置锚点 `cuda.py:644-655`）；prefill token 族覆盖单步 token 数，1,2,4 → 每 8 到 64 → 倍增 4 档 → 每 256/512，共 54 个尺寸（`:87-98`），上限 8192 token。下方网格是结构示意而非实际枚举日志（页脚注明）：decode 族沿 n 取 2 幂稀疏化，prefill 族小区间加密、大区间放宽。常见误区是照抄旧教程「1,2,4，…，512 共 25 档」——这套口径已废，旧字段 deprecated（`compilation.py:804-815`）。

**掌握要点**：能分别说出两族网格的尺寸含义、生成规则与上限，并指出「25 档」旧口径已废。

### 第 10 页：环节③ 每步的中央裁判 dispatch

![第 10 页](assets/ppt/slide-10.jpg)

每步 `execute_model` 开头，`dispatch_cg_and_sync_dp`（`dp_utils.py:232-369`，调用点 `model_runner.py:1939-1949`）当裁判：先判断本步是否强制 eager（profile / 跳过编译，`:295-301`）；否则落桶选「最小能容纳的图」（`cudagraph_utils.py:561-605`），DP>1 时跨 rank 对齐、支持 DBO 拆分（`:318-369`）。两条出口：强制 eager 或无可用图 → `CUDAGraphMode.NONE` 直接 eager；落桶成功 → runner 补 padding、静态 buffer 切片 / `copy_in` 后 replay（`model_runner.py:1502` / `:1682`）。三个边界里最容易错的是第 ③ 条：FULL 需要 request padding，PIECEWISE 不需要（`cudagraph_utils.py:367-375`）；底部对句可当口诀——启动期决定「有哪些图」，每步 dispatch 决定「本批用哪张图，还是不用图」。

**掌握要点**：能默写 dispatch 的判定顺序与两条出口，并说出 FULL 与 PIECEWISE 在 request padding 上的差别。

### 第 11 页：环节④ piecewise——attention 在图外，其余段分别编译、捕图

![第 11 页](assets/ppt/slide-11.jpg)

模型 forward 横条被切成五段：token-wise 段（图内小图）与 attention 段（图外 eager）交替出现。attention 被包成 custom op `vllm::unified_attention_with_output` 列入 `splitting_ops`（`compilation.py:978-1003`，约 20 个 op，涵盖所有读变长 KV 状态的算子），Dynamo 仍看到完整模型，切分后这些算子留在图外 eager 执行。同一套切分有两个用途，别混成一个东西：**piecewise 编译**让每个子图单独过 Inductor 产 kernel（`piecewise_backend.py:86`），优化子图 kernel 与融合；**piecewise 图**把每个 token-wise 段捕成小图并 replay，减少逐 kernel launch。另一个变体 breakable CUDA graph 不走 compile：运行时遇到 attention 就结束 capture、eager 跑完再续捕（`breakable_cudagraph.py`，`VLLM_USE_BREAKABLE_CUDAGRAPH=1`，部分平台默认启用）。

**掌握要点**：能画出「图内小图 / 图外 eager」交替的横条，并辨析 piecewise 编译与 piecewise 图的同源异用。

### 第 12 页：FULL 模式与降级链

![第 12 页](assets/ppt/slide-12.jpg)

FULL（attention 也在图内）能否可用，由 attention 后端的 `AttentionCGSupport` 四级声明决定，能力从强到弱：ALWAYS → UNIFORM_BATCH → UNIFORM_SINGLE_TOKEN_DECODE → NEVER；`resolve_cudagraph_mode_and_sizes`（`compilation.py:1580-1729`）按能力与配置统一降级：FULL → `FULL_AND_PIECEWISE` / `FULL_DECODE_ONLY` → PIECEWISE → NONE。表格两行的边界记清：FULL 需后端支持 ALWAYS / UNIFORM_BATCH 等条件；`FULL_AND_PIECEWISE` 是默认 -O2 的目标模式，仍可能按能力降级。draft 是特例：只支持 `FULL_DECODE_ONLY`，且多步 decode 循环融合进一张 FULL 图，不是逐步各捕一张（`speculator.py:38-52`）。这一页就是第 4 讲支持矩阵长出「图支持」一列的地方。

**掌握要点**：能默写四级能力声明与统一降级链，并说出 draft 特例的两条边界。

### 第 13 页：环节⑤ torch.compile 四档——默认是 -O2

![第 13 页](assets/ppt/slide-13.jpg)

四档同时配置编译、图模式与融合（`config/vllm.py:303-386`）：O0 不编译不捕图、所有融合 pass 关；O1 是 Dynamo + Inductor 编译加 PIECEWISE 图，条件开启 norm / act 量化融合、flashinfer autotune 开；O2（默认）在 O1 之上加 `FULL_AND_PIECEWISE`（decode 整图、其余分段）与 TP 场景的 allreduce + rmsnorm（融合上限按代际分档，`compilation.py:223-253`）、rope + KV cache 等融合；O3 当前与 O2 逐字段相同（`vllm.py:343-384`）。compile 与 capture 分开算尺寸的理由：Inductor 对通用 shape 编一份即可，图必须逐尺寸 capture（`compilation.py:554-567` docstring）；融合 pass 落在 `compilation/passes/fusion/`。红框是高频错误：`--enforce-eager` 在 `__post_init__` 硬置双 NONE 并关 JIT warmup，显式 `-O` 也翻不回来（`vllm.py:1878-1896`）；`gpu_worker.py:1159-1162` 只是下游 capture 闸门，看到它容易误得出「enforce-eager 只关 capture」。

**掌握要点**：能默写四档各自的编译 / 图 / 融合配置，并解释为什么 `--enforce-eager` 不是「只关图」。

### 第 14 页：环节⑥ 调试——二分旗标表

![第 14 页](assets/ppt/slide-14.jpg)

二分表从粗到细四级（`debug_vllm_compile.md:8-15`）：`--enforce-eager`（compile + 图 + JIT warmup 全关，最大粒度基线）→ `-cc.mode=0`（只关 compile）→ `-cc.cudagraph_mode=NONE`（只关 CUDA Graph）→ `-cc.backend=eager`（只关 Inductor）。使用纪律是每次只改一个开关，记录问题是否消失、日志如何变化——问题在哪一级消失，就优先查那一级对应的路径（编译路径与融合 / capture、buffer、落桶与 replay / Inductor 产码）。再深入一层：`TORCH_TRACE=<目录>` 加 tlparse 导出编译 HTML（报 bug 附上）、`TORCH_LOGS=output_code` 看 Inductor 产物、graph break 按 Dynamo 报告处理、缓存问题清理 `~/.cache/vllm` 与 `/tmp/torchinductor_$(whoami)`。底部红字是排障入口的防坑清单：`vllm compile` 子命令、`VLLM_COMPILE_DEBUG`、`--cudagraph-mode` 三个都不存在，不要拿旧 CLI 当排障入口。

**掌握要点**：能默写四级旗标各关什么、问题消失时优先查什么，并说出三个不存在的 CLI 与环境变量。

### 第 15 页：V0 / 旧教程 vs HEAD（上）

![第 15 页](assets/ppt/slide-15.jpg)

前四条对照，每条都要能配对「旧说法 → HEAD 事实 → 复核锚点」：默认 PIECEWISE 图 → 默认 -O2 = `FULL_AND_PIECEWISE`（decode 整图，其余分段，`vllm.py:359`）；capture 在 initialize 的 dummy run 里触发 → `capture_model` 闭包工厂自造 dummy 输入、`_dummy_run` 只服务 profiling / warmup（`cudagraph_utils.py:743-857`）；capture 尺寸 1,2,4，…，512 共 25 档 → 两族平台网格、prefill token 族 54 尺寸、SM100 上限 8192（`compilation.py:87-126` / `:804-815`）；「FA3 后端不支持图所以要 piecewise」→ 后端声明 `AttentionCGSupport` 四级、管理器据此自动降级（`compilation.py:1580-1729`）。页脚方法论适用全部八条：涉及默认行为和配置时旧教程最容易失效，每条都用当前函数或配置字段重新核对。

**掌握要点**：能为前四条旧说法各配「HEAD 事实 + 复核锚点」。

### 第 16 页：V0 / 旧教程 vs HEAD（下）

![第 16 页](assets/ppt/slide-16.jpg)

后四条对照：draft 逐步各捕一张图 → 多步 decode 循环融合进一张 FULL 图、draft 只支持 `FULL_DECODE_ONLY`（`speculator.py:38-52`）；`--cudagraph-mode` / `vllm compile` / `VLLM_COMPILE_DEBUG` → 三个都不存在，等价入口是 `-cc.cudagraph_mode=NONE`、`TORCH_TRACE` + tlparse（`debug_vllm_compile.md`）；「enforce-eager 只关 capture，compile 看 -O」→ `__post_init__` 无条件置双 NONE、JIT warmup 一并关、显式 `-O` 翻不回来（`vllm.py:1878-1896`）；文档里的 `CudagraphDispatcher` 类 → 不存在，dispatch 在 `CudaGraphManager.dispatch`，key 是显式参数 + 查找表（`cudagraph_utils.py:561-605`）。底部绿字是版本迁移的经验：八条里多数不是机制变了，而是默认值、CLI 与组件位置变了——迁移时先核对这类「表层事实」。这两页的八条是课后作业题 2 的直接素材。

**掌握要点**：能完成后四条配对，并复述「表层事实先核对」的版本迁移经验。

### 第 17 页：与第 4 讲的互锁

![第 17 页](assets/ppt/slide-17.jpg)

两讲拼成一条三段链：第 4 讲后端选择（arch × cc 优先级列表、`validate_configuration`）得到 attention 后端 → 本讲图能力降级（`AttentionCGSupport`、`resolve_cudagraph_mode_and_sizes`）得到 FULL / PIECEWISE / NONE → 运行期每步落桶（`dispatch_cg_and_sync_dp`：实际 batch → 最小可用图 → padding / `copy_in` / replay）。页中的阅读表把两讲合成四列：后端注册名（第 4 讲矩阵）、架构 / 特性是否通过（第 4 讲 validate）、`AttentionCGSupport`（本讲新增一列）、本步实际图模式（本讲 dispatch 日志 / 配置）。副标题提醒这些判断分布在不同环节，不要归到同一个函数里；底部两句边界值得划线：后端「能被选中」不等于「支持 FULL」，支持 FULL 也不等于「本批一定 replay」。

**掌握要点**：能沿三段链复述一个 attention 后端从被选中到本步 replay 的完整路径，并说出两句「不等于」。

### 第 18 页：数字与口径

![第 18 页](assets/ppt/slide-18.jpg)

本讲可引用的量化口径各带出处与使用边界：capture 启动耗时通常 5–20 秒（`model_runner.py:1246` 附近源码注释，不是任何模型的保证值）；Inductor 优化收益文档断言语境约 2 ms / 步（`debug_vllm_compile.md:269`，特定语境不外推为普遍收益）；融合减 launch 的 2 launches → 1（`fusions.md:292`，说明融合与捕图可叠加）；小 batch 下 host 侧 launch 更显著（`cuda_graphs_multimodal.md:54`，定性口径，不自行换算百分比）。红框纪律同样要背：launch 占比 X%、decode 必快 N 倍、三态 TPOT 分别是多少这类数字仓库内没有统一口径，需要引用时外查 PyTorch 官方文档 / vLLM 博客，或用本讲实验实测并记录模型、硬件与负载。本讲数字分三类——官方源码注释、官方设计文档、课堂实测，三类证据不能互相替代。

**掌握要点**：能说出四条可引用口径的出处与使用边界，并解释为什么「launch 占比 X%」不能从本讲材料得出。

### 第 19 页：与第 7 讲的接口

![第 19 页](assets/ppt/slide-19.jpg)

图融合的结论在本讲先立住：主模型按既有 FULL / PIECEWISE 规则捕图，`CudaGraphManager` 管理对应图与共享 pool；draft 有独立 manager，draft step 1 → step 2 → … → step k 的多步循环融合进一张 FULL 图，一次 capture、后续按图 replay。两条 HEAD 事实与证据要能配对：图模式上 draft 只支持 `FULL_DECODE_ONLY`、不支持 PIECEWISE（`speculator.py:38-43`）；capture 粒度上是多步循环整体融合（`speculator.py:36-52` / `:118-139`，`model_runner_v2.md` §9）。spec decode 的语义（draft 如何提 token、目标模型如何验证）留到第 7 讲，本讲记住「循环被融合成图」这个工程动作即可。

**掌握要点**：能说出 draft 的图模式限制与 capture 粒度，并配上 speculator.py 的行号证据。

---

## 第四部分：实验与收尾（第 20–23 页）

### 第 20 页：本讲实验总览

![第 20 页](assets/ppt/slide-20.jpg)

三组实验各有一条产出：实验 1（核心）三次起服务 `--enforce-eager` / 默认 -O2 / `-O0`，用同一 `mixed_load_probe.py` 探针记录 TPOT 与启动时长，产出三态数字柱状图与差异解释；实验 2 用 `capture_log_parser.py` 解析 serve 日志，输出两族图数量、capture 耗时与显存 GiB，改 `--max-num-seqs` 再起对照 decode 网格，产出解析截图与网格公式核对；实验 3（可选）按 `enforce-eager` → `-cc.mode=0` → `-cc.cudagraph_mode=NONE` → `-cc.backend=eager` 逐项记录二分过程。页脚纪律适用于三组全部：所有性能数字、图数量、耗时、显存与截图均为课堂提交位，课件未预填任何实测结果——空白自己跑、自己填。探针的准备步骤（从第 2 讲复制）见 [hands-on-exercise.md](hands-on-exercise.md)。

**掌握要点**：能说出三组实验各自的输入、操作与提交物，动手前先列好记录模板。

### 第 21 页：实验 1 详解——同一探针跑三态，也记录启动代价

![第 21 页](assets/ppt/slide-21.jpg)

控制变量：同一模型、硬件、负载、采样与服务参数，只改优化配置，分别等服务进入可测状态——A 轮 `--enforce-eager`、B 轮默认（-O2）、C 轮 `-O0`，三轮都跑 `mixed_load_probe.py`，记录 TPOT 均值、启动时长与关键日志；第 1 讲历史 eager TPOT 可作对照，差异来源（模型 / 负载 / 采样）要写清。思考题：如果 -O0 与 `--enforce-eager` 的 TPOT 几乎一样，能否据此说两个配置完全等价？答案：不能——两者都让 compile / graph 落到 NONE，性能可能接近，但 `enforce-eager` 还额外关闭 JIT kernel warmup；`-O0` 未显式给 mode 时同样落 NONE（`vllm.py:1937-1942`），`enforce-eager` 的 JIT 开关见 `vllm.py:1896`，这是启动期差异，不影响稳态 TPOT。

**掌握要点**：能完成三态对照记录表，并用「两层全关但 enforce-eager 多关 JIT warmup」回答等价性问题。

### 第 22 页：实验 2 详解——capture 日志还原成账本

![第 22 页](assets/ppt/slide-22.jpg)

实验链路一行读完：serve 日志 → `capture_log_parser.py` → 两族图数量 / capture 耗时 / GiB → 改 `max_num_seqs` → 再解析并对照网格。记录表基线与改后各一列：`max_num_seqs`、decode / prefill 图数量、capture 耗时、capture 显存；改 `--max-num-seqs` 后 decode 族图数量应随上限变化，对照第 9 页的网格公式核对。思考题：为什么 prefill 族有 54 个尺寸，而 decode 族通常少得多？答案的抓手有两条：decode 请求族已用 (n, q) 二维覆盖请求与 query_len；decode 又是 replay 主场，网格在覆盖范围与 capture 成本之间折中。

**掌握要点**：能跑通解析脚本并交出基线 / 改后两列的对照表，说清 decode 族尺寸更少的两条理由。

### 第 23 页：结课与预告

![第 23 页](assets/ppt/slide-23.jpg)

结课验收三项能力：三态对照并解释（区分 eager、-O2、-O0，从 launch、compile、图和 JIT warmup 解释差异）；读懂 capture 日志（把两族图数量、耗时与 GiB 对应到尺寸网格、`max_num_seqs` 和启动成本）；用二分表定位问题（从全关到只关 Inductor，每次改一个变量，保存 `TORCH_TRACE` / `output_code` 证据）。课后作业两题见 [homework.md](homework.md)：题 1 概念对照表——对 nano 三项折中各写 V2 解法、机制落点、解掉了什么、又引入什么新代价；题 2 排障决策树——为三个故障场景各写一条二分定位路径；实验数字必须附配置与日志证据。右侧预告栏把视角推向下一讲：图与编译解决「每步算得更快」，第 6 讲「并行：从 TP 到 EP」回答模型如何切到多卡、batch 装谁装多少之上的调度世界如何与并行扩展衔接；下节材料是第 6 讲 syllabus 阅读清单。

**掌握要点**：三项结课能力不看讲义能复述，两道作业的产出形式（对照表、决策树）说得出来。

---

## 相关文件

- [README 讲义](README.md) — 本讲的完整源码走读（与课件互为详略）
- [ppt-outline.md](ppt-outline.md) — 课件大纲
- 课件「第 5 讲：CUDA Graph 与编译——decode 为什么离不开图.pptx」在本目录；逐页截图在 [assets/ppt/](assets/ppt/)
- [hands-on-exercise.md](hands-on-exercise.md) · [homework.md](homework.md) — 实验与作业
- [code/](code/) — 本讲实验代码（含 capture_log_parser.py）

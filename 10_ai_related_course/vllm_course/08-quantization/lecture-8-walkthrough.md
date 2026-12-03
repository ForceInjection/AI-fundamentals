# 第 8 讲图解教程：量化——从 checkpoint 识别到 kernel 路由（学生版）

> **元信息**：面向学生的自学与复习教材。素材为本讲课件全部 22 页的逐页截图（[assets/ppt/](assets/ppt/)），内容以 [README 讲义](README.md) 与 vLLM 基线 `2f5d8a2b1`（v0.34.1rc0-84，2026-11-25 核对）核对。文中的 file:line 是回源码复核的锚点；`__init__.py` 在两个位置出现——`quantization/__init__.py` 指 `vllm/quantization/__init__.py`，`kernels/linear/__init__.py` 指 `vllm/model_executor/kernels/linear/__init__.py`，其余缩写与讲义一致。
>
> **怎么用**：复习时先盖住讲解、自己回忆这一页在讲什么，再看截图与讲解对照；每页末尾的「掌握要点」是自测清单；第 19–21 页对应 [hands-on-exercise.md](hands-on-exercise.md) 的三个实验，第 22 页对应 [homework.md](homework.md) 的两道作业。

---

## 开场（第 1–2 页）

### 第 1 页：封面——两条线索与一条主链

![第 1 页](assets/ppt/slide-01.jpg)

封面把全讲钉在两个问题上：FP8 与 BF16 的加载路径差在哪？同一个 GPTQ checkpoint，为何有时走 Marlin、有时不走？右侧对比卡给出起点与终点：nano 是 BF16 直通（权重怎么存就怎么加载），vLLM 是四步链——格式识别 → 方法分发 → kernel 路由 → 后处理与执行。底部主链 `checkpoint → method → kernel → apply` 配了一句限定：认对格式只是起点，最终 kernel 由平台、运行模式与层形状共同决定。第二个问题的答案在第 11 页，复习时可以先带着它往下读。

**掌握要点**：能默写主链四段（checkpoint → method → kernel → apply），并说出「认对格式」之后还有哪些因素会改变最终路径。

### 第 2 页：核心问题与议程

![第 2 页](assets/ppt/slide-02.jpg)

本讲沿两条线索走：格式怎样被认领，kernel 怎样被选中。议程六行各有页码：nano 回顾（5 min·第 3 页）→ 三大变化（15 min·第 4–6 页）→ 现状走读（45 min·第 7–14 页）→ 速查与案例（15 min·第 15–18 页）→ 实验（30 min·第 19–21 页）→ 答疑（10 min·第 22 页）。右侧三项**退出能力**是复习自测清单：从启动日志读加载分发链、解释 Marlin 为什么被跳过、为负载选方法并写配置。

**掌握要点**：能复述六段议程各自回答的问题，并把三项退出能力当作课后自测清单。

---

## 第一部分：nano 回顾（第 3 页）

### 第 3 页：nano 的 BF16 直通

![第 3 页](assets/ppt/slide-03.jpg)

nano 的教学版路径一条直线：BF16 checkpoint → 原样加载 → BF16 GEMM → BF16 KV cache——没有 `quantization_config`、没有 kernel 路由、也没有 KV 量化。生产版要补三个新问题：格式怎么认（HF config、别名与显式参数谁优先）？kernel 怎么选（平台、注册表顺序与层约束如何合取）？运行中能量化吗（BF16 加载时量化与 requant 如何接入）？底部结论句值得记：生产版不是给 BF16 乘一个 scale，而是新增一条可配置、可回退、可观测的加载与执行链——把量化理解成「乘个 scale」是本讲要破的第一个误区。

**掌握要点**：能说出 nano 缺的三套机制，以及它们分别对应本讲哪三个问题。

---

## 第二部分：三大结构变化（第 4–6 页）

### 第 4 页：变化一——旧四文件收敛为两类 Config，bnb 与 GGUF 出树

![第 4 页](assets/ppt/slide-04.jpg)

对照表三行：`gptq.py` / `gptq_marlin.py` 不存在了，GPTQ 系收敛进 `auto_gptq.py`（`gptq` / `auto_gptq` / `gptq_marlin` 三个名字共用一个 Config）；AWQ 系同理进 `auto_awq.py`（别名合流，checkpoint 可被规范名认领）；仓库内置的 bitsandbytes / GGUF 出树为 OOT 插件（`vllm-bnb-plugin` / `vllm-gguf-plugin`）。注册边界两处行号：`quantization/__init__.py:65-101` 的 `register_quantization_config()`，别名映射在 `__init__.py:175-177`；`fbgemm_fp8` 与 `torchao` 已标 deprecated。红字是迁移旧教程时的操作顺序：先换文件定位，再讨论 kernel；不要把三个别名当成三套独立算法。

**掌握要点**：给任一旧文件名（如 `gptq_marlin.py`），能说出它在 HEAD 的落点，并解释「三名一 Config」的含义。

### 第 5 页：变化二——kernel 选择独立成注册表

![第 5 页](assets/ppt/slide-05.jpg)

kernel 选择从「quant 方法文件内的 if-else」迁到 `vllm/model_executor/kernels/linear/`。W4A16 的 CUDA 候选顺序（`_POSSIBLE_KERNELS`，`kernels/linear/__init__.py:565-589`）六格：CutlassW4A8 → Machete → **Marlin** → Conch → Exllama → TritonW4A16。选择算法是逐个试探（`choose_mp_linear_kernel:1006-1080`）：`for kernel in priority_list: if is_supported() and can_implement(): choose; break`；`--linear-backend` 可全局或按量化类型强制，`VLLM_DISABLED_KERNELS` 可禁用。绿字结论要记牢：这套「候选列表 + 支持谓词 + 首个可用者」与第 4 讲注意力后端同构，因此「支持 Marlin」不等于「最终选择 Marlin」——排在它前面的 CutlassW4A8、Machete 任何一环命中，Marlin 就轮不到。

**掌握要点**：能默写 W4A16 六格候选顺序与试探算法，并解释为什么「支持」不等于「选中」。

### 第 6 页：变化三——online 成为独立子系统

![第 6 页](assets/ppt/slide-06.jpg)

online 量化现在有独立目录 `quantization/online/` 与 `config/quantization.py:60-77` 的 shorthand。主链三段：BF16 checkpoint（无量化字段）→ online shorthand（`fp8_per_tensor` / `nvfp4_per_token` / `int4_per_group_32` 等）→ 加载时转换，合成运行所需 method。另一条入口是 requantization：已量化 checkpoint + online 配置 → `set_requantization_source()` → 重新量化（入口 `online/requantization.py:74`）。红框是旧命令失效警告：`--quantization fp8` 不能再用于无 checkpoint 的在线量化——`Fp8Config:105-108` 直接报错并指引改用 shorthand。常见误区就是拿着老教程的 `--quantization fp8` 起服务，看到报错以为是环境问题。

**掌握要点**：能说出 shorthand 与 requant 两条入口的差别，以及 `--quantization fp8` 被拒后的正确写法。

---

## 第三部分：现状走读（第 7–14 页）

### 第 7 页：环节① 方法全集——合法名只是第一层过滤

![第 7 页](assets/ppt/slide-07.jpg)

`--quantization` 合法值全集在 `QuantizationMethods`（`quantization/__init__.py:15-58`），表里分五类：W4A16 主路径（gptq 系、awq 系）、FP8/W4A8（fp8、w4afp8、`deepseek_v4_fp8`）、通用压缩格式（compressed-tensors、mxfp4 系）、厂商与平台方法（modelopt 五件、humming、inc/quark/torchao）、online 与 OOT（online + 10 个 shorthand、bnb/GGUF 插件）。方法总数比旧教程说的多得多，常用的集中在 fp8、compressed-tensors、GPTQ/AWQ、modelopt 与 online。底部四段过滤链是本页的核心：方法名合法 → Config 可解析 → 当前层可分发 → kernel 可实现——任一环节失败，都不能把「写在枚举里」理解成「本机可运行」。

**掌握要点**：能说出五类各两个代表方法，并复述「合法名 → 可运行」之间的四段过滤。

### 第 8 页：环节② 分发链总图（锚点页）

![第 8 页](assets/ppt/slide-08.jpg)

全讲锚点：五步把 HF config 变成执行路径。① 认格式（HF `quantization_config`、`_verify_quantization`、overrides 优先级，`config/model.py:1468-1625`）→ ② 解析 Config（`get_quantization_config`、`from_config`，别名 → Config 类，`quantization/__init__.py:94-176`）→ ③ 按层分发（`resolve_quant_method`、`get_quant_method`，Linear/MoE/Attn 三种，`base_config.py:311-436`）→ ④ 选 kernel（`create_weights`、`weight_loader`、`process_weights_after_loading`，注册表 + scale/layout）→ ⑤ 执行（`apply`，量化 GEMM 与 KV 写入）。下方「读日志的两问」要当工具用：被认领成哪个 method——证据是规范名、override、`ignored_layers`，不能只看 checkpoint 文件夹名；实际选了哪个 kernel——证据是启动日志中的 kernel 选择行，不能只看方法名里是否含 marlin。后面每页都挂回这张图定位。

**掌握要点**：能默画五步链并在每步写出对应函数与行号，再配上一问一证据。

### 第 9 页：环节③ overrides 优先级与方法名改写

![第 9 页](assets/ppt/slide-09.jpg)

探测顺序按优先级表（`config/model.py:1490-1515`）保持先后：inkling2 > gptq 系 > awq 系 > … > mxfp4 > `deepseek_v4_fp8` > humming。以 AWQ 为例理解「认领」：HF `quant_method = "awq"` 会被 `auto_awq.py:265` 认领，运行侧方法名改写为 `auto_awq`——改的是运行侧的名字，checkpoint 文件不动。旧名字是别名，新名字是带探测的规范名，所以方法名被改写不是 bug。两种输入情形的处置：未显式指定 quantization，按 overrides 与 Config 认领规范名，记录最终 method；显式指定与探测不一致，`model.py:1573-1623` 直接报错——保留报错原文，核对 HF config 与 CLI 两边。

**掌握要点**：能复述优先级表的相对顺序，并用 AWQ 例子解释方法名为何被改写、显式指定冲突时会发生什么。

### 第 10 页：环节④ FP8 一页贯全程

![第 10 页](assets/ppt/slide-10.jpg)

FP8 是所有 quant method 的通用骨架样本：`Fp8Config.from_config`（`fp8.py:157`，读 `activation_scheme` / `weight_block_size` / `ignored_layers`）→ `get_quant_method`（`:178-217`）按层类型三分——LinearBase 给 `Fp8LinearMethod`，RoutedExperts 给 `Fp8MoEMethod`，Attention 给 `Fp8KVCacheMethod`（KV 量化入口）；`ignored_layers` 命中的层保持未量化。加载期四步落定 kernel 与 scale：① `create_weights` 内 `init_fp8_linear_kernel:355` 按 W8A8 / block 两张候选表选 kernel；② `weight_loader` 接收 TP 权重与 scale 分片；③ `process_weights_after_loading` 做 scale requant（`:397`）与 marlin 转置（`:376-381`）；④ `apply`（`fp8.py:420-463`）进入实际量化计算。绿字是读日志的方法：把「层类型 → method → kernel → 后处理」连成一条证据链，而不是找到一个 FP8 字样就收工。

**掌握要点**：能默写 fp8 的三分表与加载期四步（含行号），并说出这套骨架对其他 quant method 的适用性。

### 第 11 页：kernel 路由——回答开场悬念

![第 11 页](assets/ppt/slide-11.jpg)

开场悬念在此收束：能否走 Marlin，是优先级与多处条件的共同结果。候选顺序在上（CutlassW4A8 → Machete → Marlin → Conch → Exllama → TritonW4A16），四个检查点在下：运行模式与平台（`auto_awq.py:314-321`——非 batch-invariant、CUDA、`check_marlin_supported`，失败则不进 Marlin 分支）；层形状与对齐（`marlin_utils.py:305`，tile 不对齐可尝试 padding，失败在 `auto_awq.py:324-331` 回退 Triton AWQ）；MoE 支持（`auto_awq.py:344-357`，失败回退 `moe_wna16`）；人工强制/禁用（`--linear-backend`、`VLLM_DISABLED_KERNELS`）。所以「同一个 checkpoint」并不保证同一个 kernel——启动模式或层约束一变，路由就会变。红字补充一个改名：旧名 `cutlass_scaled_fp8_mm` 已不存在，现为 `ops.cutlass_scaled_mm`（`scaled_mm/cutlass.py:323`）。

**掌握要点**：能用「注册表顺序 + 三个条件的合取」解释同一个 GPTQ checkpoint 有时走 Marlin 有时不走，并说出每条失败路径的回退去处。

### 第 12 页：环节⑤ KV cache 量化——scale 的完整世界

![第 12 页](assets/ppt/slide-12.jpg)

第 3 讲的 `--kv-cache-dtype` 在这里展开成完整的 scale 加载与处理。合法 dtype 核心项（`config/cache.py:44-70`）：auto / float16 / bfloat16 / fp8（= e4m3）/ fp8_e4m3 / fp8_e5m2，另有平台特有项。scale 走四步：① 找 scale——`KVCacheScaleParameter`（`kv_cache.py:21`，哨兵初值 -1.0）；② 改名字——`base_config.py:231-264` 的 8 条正则，如 `kv_scale→attn.k_scale`；③ 定最终值——k/v 缺一时互相补，fnuz 平台 ×2（`kv_cache.py:78-162`）；④ 写 cache——per-token-head scale 由 kernel 写入时动态计算。三种 scale 来源要能分清：checkpoint 自带的、加载后处理得到的、运行时按 token/head 产生的。与第 4 讲后端的交互先挂两个锚点：FA3 + fp8 时 Q/K/V 同进 fp8 域（SM90 FA4 走相应反量化路径，`flash_attn.py:1233-1240`）；batch-invariant 与 prefix caching 的互斥留到第 16 页展开。

**掌握要点**：能复述 scale 四步及各自行号，并区分三种 scale 来源。

### 第 13 页：环节⑥ LLM Compressor 衔接——recipe 不进推理服务

![第 13 页](assets/ppt/slide-13.jpg)

关系一句话：recipe 只存在于离线侧。三段流程：离线用 LLM Compressor 的 `oneshot(model, recipe)` 产出 compressed-tensors checkpoint（`quant_method` + `config_groups`，权重、scale 与 HF config）；vLLM 在线只读产出的 config、不读 recipe，映射 scheme 后选 kernel。加载侧的 scheme 映射核心是 `_get_scheme_from_parts`（`compressed_tensors.py:923-1080`），四行映射要记：NVFP4 → W4A4Fp4；fp8 W8A8 → W8A8Fp8（算力不足可降级 W8A16Fp8）；wNa16 pack → WNA16（W4A16 主路径）；int8 → W8A8Int8，映射结果与 schemes 目录一一对应。常见误区是想把 recipe 传给 vLLM 或在推理侧改 recipe——vLLM 只认 checkpoint 里的 `quantization_config`。

**掌握要点**：能画出「离线 oneshot → compressed-tensors checkpoint → vLLM 读 config」三段流程，并默写四行 scheme 映射。

### 第 14 页：online 量化——两个「动态」要分清

![第 14 页](assets/ppt/slide-14.jpg)

online 三种入口填进一张表：`--quantization fp8_per_tensor`（BF16 checkpoint、无需 HF 量化字段 → 加载时量化权重并合成运行 method）；`nvfp4_per_token` / `int4_per_group_32`（按 shorthand 选目标格式与粒度，参数由 `config/quantization.py:60-77` 解析）；online + 已量化 checkpoint（requant 场景，`set_requantization_source` 记录来源再重新量化，入口 `online/requantization.py:74`；`resolve_quant_method` 在 `base_config.py:338-357` 先处理 online 合成）。最容易混的两个词要拆开：**online 是模型加载阶段处理权重**；**动态激活量化是前向计算阶段处理 activation**——后者一直都有，是另一回事。红框再压一遍第 6 页的结论：无 checkpoint 时写 `--quantization fp8`，`Fp8Config:105-108` 拒绝，改用对应 shorthand。

**掌握要点**：能说出 online 与动态激活量化分别发生在哪个阶段、处理什么对象，并给无 checkpoint 场景写出正确的 CLI 写法。

---

## 第四部分：速查表与 Marlin 案例（第 15–18 页）

### 第 15 页：方法速查表——查表工具

![第 15 页](assets/ppt/slide-15.jpg)

这张表当查表工具用，不必背全表：先查 W/A（W = 权重位宽，A = 激活位宽）与配置来源，再用当前硬件和启动日志验证可选性；cap 是计算能力要求。重点先熟悉六行：fp8（W8/A8，per-tensor 或 128×128 block，cap 75+，ROCM fnuz 需归一）、compressed-tensors（按 scheme 映射）、gptq 系（三名一 Config，batch-invariant 禁 Marlin）、awq 系（Marlin 条件失败回退 Triton）、modelopt_fp4 / modelopt_mxfp8（NVFP4 / MXFP8，cap 100+）、fp8_per_tensor 等 shorthand（无 checkpoint 场景，也可 requant）。表下那句限制要记住：查表结论只到「候选」，实际加载结果以当前 HEAD 的支持检查与 kernel 日志为准。

**掌握要点**：给任一方法名，能查出行上的 W/A、cap 要求与配置来源，并说出「候选」与「实际选中」的距离在哪。

### 第 16 页：KV 量化与后端交互——三方合议

![第 16 页](assets/ppt/slide-16.jpg)

KV 量化是否生效，是第 3 讲、第 4 讲与本讲的三方合议：dtype 提供目标格式（`--kv-cache-dtype fp8`，容量、page 与 cache 布局），scale 提供数值路径（k/v scale、`q_scale`、`prob_scale` 及加载与运行时形态），attention backend 决定能否执行以及怎样反量化（FA3/FA4/其他后端）。三行组合各配代码锚点：FA3 + fp8 → Q/K/V 同进 fp8 域，SM90 FA4 走相应反量化路径（`flash_attn.py:1233-1240`）；batch-invariant + prefix caching → 互斥检查可自动关闭 prefix caching（`attention.py:407-431`）；turboquant KV → Lloyd-Max 的 KV 专用后端，在本讲体系里它只是众多 quant method 的平行项。排查顺序照绿字走：先确认 dtype 与 scale，再确认后端支持，最后检查运行模式是否改变缓存策略。

**掌握要点**：能把一次「KV fp8 没生效」的排查拆成三方合议的顺序，并给每方说出代码锚点。

### 第 17 页：Marlin 部分漂移案例——CUDA 仍准，Python 已变

![第 17 页](assets/ppt/slide-17.jpg)

旧深读文 `01_marlin-deep-dive.md`（基线 43d691ec6b，全文在 `02_gpu_programming/06_quant_gemm/`）不必整篇作废，按层核对：CUDA 层可继续复用——`csrc/quantization/marlin/` 全部 CUDA 文件、`marlin_utils.py` 中 permute 的复现对象、kernel 本体与布局分析仍是阅读底稿，核对对象是 device kernel 与数据重排；Python 层必须更新——封装收敛到 `auto_gptq` / `auto_awq`，kernel 入口迁至 `kernels/linear/mixed_precision/marlin.py:29`，并新增 FP8/MXFP4/NVFP4 的 Marlin 变体，核对对象是 Config、注册表与回退路径。本页教的是「部分漂移」的核对方法：把旧材料按 CUDA / Python / 配置文档分层，哪层变了只改哪层，保留仍可复用的证据。

**掌握要点**：能给旧 Marlin 材料的任一结论判定它属于哪一层、是否仍准，并说出两层的核对对象分别是什么。

### 第 18 页：八条旧口径 vs HEAD

![第 18 页](assets/ppt/slide-18.jpg)

八行失效对照表（与 [README §五](README.md)同款），先校准定位再复用旧教程中的算法或 CUDA 原理：① `gptq.py` / `awq_marlin.py` 等文件不存在，收敛进 `auto_gptq.py` / `auto_awq.py`，别名共用 Config；② Marlin 路由不是 `capability >= 80` 的 if，是注册表顺序 + `is_supported` / `can_implement`（`:1006-1080`）；③ `cutlass_scaled_fp8_mm` 改名 `ops.cutlass_scaled_mm`，入口抽象成 `init_fp8_linear_kernel`；④ `--quantization fp8` 不能在线量化 BF16，无 checkpoint 时 `fp8.py:105-108` 报错，online 归 shorthand；⑤ bitsandbytes / GGUF 是 OOT 插件，经 `register_quantization_config` 注册；⑥ Marlin 不做 INT8/FP8 激活量化——已移除，Marlin 恒 16-bit 激活，W4A8 归 humming；⑦ KV 不只认 `kv_scale` 单标量，per-head scale、`q_scale`、`prob_scale` 等完整形态；⑧ DeepSeek FP8 config 不在 `deepseekv2.py`，当前在 `vllm/models/deepseek_v41/quant_config.py:62`。

**掌握要点**：八条都能配对「旧说法 → HEAD 事实 → 复核锚点」，这是课后作业题 2（迁移说明）的直接素材。

---

## 第五部分：实验与收尾（第 19–22 页）

### 第 19 页：三组实验总览

![第 19 页](assets/ppt/slide-19.jpg)

三组实验各有分工：实验 1 LLM Compressor FP8——课前压缩、课上加载 BF16/FP8 对照，产出压缩产物、加载结果、每层 method 与 kernel 日志；实验 2 kernel 选择观察——同一 GPTQ checkpoint 切换 batch-invariant 与强制后端，产出各轮 kernel 日志行、配置差异与回退解释；实验 3 KV FP8（可选）——其他参数不变切换 `--kv-cache-dtype fp8`，产出显存/吞吐对照与 scale、后端支持证据。显存、吞吐、日志与报错原文全部自己填写，课件只给对照结构和记录位——统一记录格式三行：模型 / checkpoint / 启动参数，认领 method 与实际 kernel，显存 / 吞吐 / 日志或报错原文。

**掌握要点**：三个实验各要交什么能复述，动手前先按统一记录格式列好模板。

### 第 20 页：实验 2 详解——kernel 选择观察

![第 20 页](assets/ppt/slide-20.jpg)

纯日志实验：固定 checkpoint、模型、硬件、权重文件与其他服务参数，只改两类变量——batch-invariant 开/关，以及追加 `--linear-backend <合法后端名>` 做强制对照。三轮记录：A 默认模式；B batch-invariant（记录 Marlin 是否被排除）；C 强制后端（记录成功或报错原文）。观察目标是辨认 Marlin 与 dequant + matmul 等路径差异，若结果与预期不同，回到注册表顺序和支持条件解释（锚点 `auto_awq.py:314-331`）。页面底部的思考题及答案：**为什么 batch-invariant 要放弃 Marlin？**——batch-invariant 要求同 batch 形状下结果逐位一致，而 Marlin 不是 batch 不变 kernel，逐位一致性要求把它排除，这正是 `auto_awq.py:314-321` 禁用条件的由来。

**掌握要点**：能写出三轮实验的变量与预期 kernel 差异，并独立回答「batch-invariant 为何放弃 Marlin」。

### 第 21 页：实验 1 详解——LLM Compressor FP8 闭环

![第 21 页](assets/ppt/slide-21.jpg)

对象 Qwen3-4B，命令与 recipe 按课程 fp8.md 最小示例（见 [hands-on-exercise.md](hands-on-exercise.md)）课前执行，避免课堂等待压缩。课前产物一条链：LLM Compressor oneshot + FP8 recipe → compressed-tensors checkpoint，把实际命令、recipe 与产物路径记下来。课上两轮对照各填三格：A BF16 基线与 B FP8 压缩产物的显存（GiB）、每层 method / 代表层、实际 kernel 日志。两问的答案必须来自启动日志：每层 method 是什么？kernel 选了哪个？另补一个吞吐读数（tokens/s）。精度提示照页面原话执行：本实验只比较显存与吞吐，不据此宣称精度无损；精度评估方法见 `kv_cache/08_methodology`。

**掌握要点**：能说出课前与课上各自的产出，并解释为什么两问的答案必须来自启动日志而不是方法名。

### 第 22 页：结课——能力检查与预告

![第 22 页](assets/ppt/slide-22.jpg)

离开课堂前的三项能力检查（对应第 2 页的退出能力）：读加载分发链日志——说出 checkpoint 被认领成哪个方法、哪些层被忽略、scale 与布局怎样后处理；解释 kernel 路由——用注册表顺序、平台、运行模式与层形状说明 Marlin 或回退路径；为负载选量化方案——区分 checkpoint 方法、online shorthand、KV dtype 与 OOT 插件。课后作业两题见 [homework.md](homework.md)：题 1 完成 kernel 路由报告，题 2 写旧教程迁移说明，结论附配置、日志原文与代码锚点。预告第 9 讲「KV 分载与 PD 分离」：回收第 2 讲的抢占 swap 伏笔，把你 fork 的 `kv_swap` 与 vLLM 三代 offloading 对照——单引擎主要机制到此收束，下一步是把 KV 移出本地显存并拆开 prefill 与 decode；下节材料是第 9 讲 syllabus 阅读清单。

**掌握要点**：三项能力检查能不看讲义复述，并能说出第 9 讲回收的是哪个伏笔。

---

## 配套动手自测（对应 hands-on-exercise.md）

第 8 讲没有交互页，动手环节落在日志与实验上。五个自测覆盖三项退出能力：

1. **读分发链**（能力一）：起一个 compressed-tensors checkpoint，从启动日志里找出「认领的 method、选中的 kernel、`# GPU blocks`」三类行，对照第 8 页五步图逐行标注环节号。
2. **解释路由**（能力二）：给同一个 GPTQ checkpoint 分别在默认与 batch-invariant 模式下起服务，记录两次 kernel 选择行，用第 11 页的四个检查点解释差异（预期：batch-invariant 排除 Marlin，`auto_awq.py:314-321`）。
3. **判 shorthand**（能力三）：对一个无量化字段的 BF16 checkpoint 分别尝试 `--quantization fp8` 与 `--quantization fp8_per_tensor`，前者应看到 `Fp8Config:105-108` 的报错指引——按指引改用 shorthand 即为正确操作（对照第 6/14 页）。
4. **查速查表**（能力一/三）：任选三个方法，从第 15 页表查 W/A、cap 与配置来源，再用日志验证本机是否真的可用。
5. **核旧说法**（作业题 2 素材）：从第 18 页八条中任选三条，打开对应文件与行号确认 HEAD 事实，写成迁移说明片段。

**使用约定**：所有行号按基线 `2f5d8a2b1` 核对（2026-11-25）；换基线后行号会漂移，按「文件 + 符号」重新定位，不背数字。

---

## 相关文件

- [README 讲义](README.md) — 本讲的完整源码走读（与课件互为详略）
- [ppt-outline.md](ppt-outline.md) — 课件大纲
- 课件「第 8 讲：量化——从 checkpoint 识别到 kernel 路由.pptx」在本目录；逐页截图在 [assets/ppt/](assets/ppt/)
- [hands-on-exercise.md](hands-on-exercise.md) · [homework.md](homework.md) — 实验与作业
- [syllabus.md](syllabus.md) — 本讲阅读清单（第 9 讲清单同理另见该讲目录）

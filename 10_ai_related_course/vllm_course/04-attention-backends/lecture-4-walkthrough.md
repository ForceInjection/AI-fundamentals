# 第 4 讲图解教程：注意力后端——从 if-else 到后端矩阵（学生版）

> **元信息**：面向学生的自学与复习教材。素材为本讲课件全部 22 页的逐页截图（[assets/ppt/](assets/ppt/)），内容以 [README 讲义](README.md) 与 vLLM 基线 `2f5d8a2b1`（v0.34.1rc0-84）核对，课件行号核对日期 2026-11-25。课件文件「第 4 讲：注意力后端——从 if-else 到后端矩阵.pptx」在本目录（文件名含空格，请直接从目录打开）。行号文件缩写：cuda.py = `vllm/platforms/cuda.py`；backend.py = `vllm/v1/attention/backend.py`；registry.py = `vllm/v1/attention/backends/registry.py`；selector.py = `vllm/v1/attention/selector.py`；config/attention.py = `vllm/config/attention.py`；attention.py = `vllm/model_executor/layers/attention/attention.py`；model_runner.py = `vllm/v1/worker/gpu/model_runner.py`；attn_utils.py = `vllm/v1/worker/gpu/attn_utils.py`；flash_attn.py / flashinfer.py / triton_attn.py / triton_mla.py / gdn_attn.py 在 `vllm/v1/attention/backends/` 下（mla/ 系在其 `mla/` 子目录）；mamba/gdn/base.py = `vllm/model_executor/layers/mamba/gdn/base.py`；nano 的 `nanovllm/layers/attention.py` 在 nano-vllm 仓库内。
>
> **怎么用**：复习时先盖住讲解、自己回忆这一页在讲什么，再看截图与讲解对照；每页末尾的「掌握要点」是自测清单；第 18–20 页对应 [hands-on-exercise.md](hands-on-exercise.md) 的实验，课后复核动作见第 21 页。

---

## 开场（第 1–2 页）

### 第 1 页：封面——本讲的问题声明

![第 1 页](assets/ppt/slide-01.jpg)

封面把全讲的落差钉在一张对比卡上：nano 的后端选择是 `context.is_prefill` 的一处 if（prefill / decode 二分支），HEAD 是 33 个后端 py 文件、MLA 子目录 25 个的五层决策树（priority list + `supports_*` → first valid）。中间那句「矩阵怎么长出来」就是本讲要回答的事。左下角两问是全讲主线：同一个模型换一代 GPU，kernel 为什么变？强制指定时，引擎又凭什么拒绝你？

**掌握要点**：能说出 nano 与 HEAD 在「后端选择」上的规模差异，并复述封面两问。

### 第 2 页：同一模型换硬件，后端为什么变；强切时，引擎凭什么拒绝

![第 2 页](assets/ppt/slide-02.jpg)

浅蓝框是本讲的目标声明，值得整句记住：目标不是背后端名，而是能手推「候选顺序 → 逐项校验 → 首个通过者」，并读懂拒绝理由。六段议程各回答一个问题：nano 回顾（10 min · 3–4）一处 if-else 如何固定 FlashAttention；演进（15 min · 5–7）为什么从短路链变成优先级列表 + 统一谓词；五层决策树（40 min · 8–14）显式指定、平台入口、优先级、资格校验、兜底；支持矩阵（15 min · 15–17）如何查表，MLA 互斥与 Mamba/GDN 独立树；实验（30 min · 18–20）；答疑与备页（10 min · 21–22）。底部退出能力是课后自测总纲：手推两个模型在两种硬件上的选择结果，并用源码行号解释每一次通过或拒绝。

**掌握要点**：能复述目标句与六段议程，并把退出能力当作复习验收标准。

---

## 第一部分：nano 回顾（第 3–4 页）

### 第 3 页：nano 的一处 if-else 只区分 prefill 与 decode，kernel 没有第二选项

![第 3 页](assets/ppt/slide-03.jpg)

nano 的全部「后端选择」落在 `nanovllm/layers/attention.py` 三个锚点：`store_kvcache`（`:10-30`，Triton kernel 按 `slot_mapping` 写入，`slot == -1` 跳过）；prefill 分支（`:64-70`）调 `flash_attn_varlen_func`，变长 batch 一次计算；decode 分支（`:71-75`）调 `flash_attn_with_kvcache`，增量读取已有 KV cache。底部红字是本页最常见误读：这里的「分支」是计算阶段，不是后端选择——两条路都固定调用 FlashAttention。

**掌握要点**：报出三个锚点行号，并解释为什么 nano 谈不上「后端选择」。

### 第 4 页：模型、硬件、特性同时分叉，候选组合开始相乘

![第 4 页](assets/ppt/slide-04.jpg)

生产版要回答的不再是「prefill 还是 decode」，而是「这个架构在这台机器上，哪个实现具备全部资格」。三栏各带一条提示：模型架构（GQA / MLA·DSA / Mamba·GDN）——架构先决定候选集合，不是先比性能；硬件平台（NVIDIA SM80–SM120 / ROCm·CPU·XPU / compute capability）——同一个后端名也有代际与平台边界；特性组合（sliding window·稀疏 / batch invariance·non-causal / KV connector·PCP·DCP）——每项特性都可能否决一个候选。底部结论句解释了 if-else 为什么撑不住：架构 × 平台 × 特性相乘出候选列表与资格矩阵，继续堆 if-else，新增一个维度就要改一遍选择控制流。

**掌握要点**：三个维度各举两个例子，并说出「相乘」为什么让 if-else 失效。

---

## 第二部分：演进（第 5–7 页）

### 第 5 页：旧式 if-else 命中即返回：分支顺序同时承担优先级与兼容判断

![第 5 页](assets/ppt/slide-05.jpg)

左侧代码是结构示意（副标题已注明不对应 HEAD 的 CUDA 实现）：每个 elif 把平台、能力、特性判断揉在一起，命中即返回。右侧三条维护成本要能配对复述：顺序就是隐式策略——默认偏好藏在控制流里难以单独审阅；新增实现要改选择器——注册、兼容声明和分支插入无法独立演进；回归范围随组合扩大——每个新维度都可能影响既有分支的命中条件。页面下方三问建议先自答再看答案：新后端插在哪里——旧形态里没有独立答案，插入位置即优先级；插错顺序会改变谁的默认路径——抢走原本排在其前面候选的默认命中；新增一个特性要复制到多少分支——每个可能命中该特性的分支都得改一遍。蓝框给出出路：把「候选顺序」变成数据、把「能否使用」变成统一谓词之后，新增后端不再需要改选择逻辑。

**掌握要点**：三问能自答，三条维护成本能与旧形态一一对应。

### 第 6 页：新选择器：生成优先级列表，逐项过谓词，取第一个通过者

![第 6 页](assets/ppt/slide-06.jpg)

三步框各带行号：① 生成列表——arch × compute capability 决定候选集合与默认顺序（cuda.py:82-179）；② 统一校验——每个候选逐项回答 `supports_*`，通过或记录拒绝理由（backend.py:296-389）；③ 首个通过——priority 最小且校验通过，全拒则抛出完整理由（cuda.py:495-527）。中部给了非 MLA·SM100 因果场景的列表节选：[FLASHINFER, FLASH_ATTN, TRITON_ATTN, …] → validate → first valid。新增后端的主要工作收窄为两件：注册到 registry、在类上覆盖必要的 `supports_*` 与能力声明，候选插入顺序是数据配置。右下红字是本讲的软件工程结论：控制流变数据。

**掌握要点**：默写三步各自的功能与行号，并说清「控制流变数据」具体变了什么。

### 第 7 页：注册表把「后端名字」解析成类：成员名、默认值、覆盖表分工不同

![第 7 页](assets/ppt/slide-07.jpg)

registry.py 的四步解析链：成员名（`FLASH_ATTN` 这类命令行注册名，enum 声明在 `:34`）→ 成员值（默认 qualname 的完整默认映射，`:44-179`）→ 运行时覆盖 `_ATTN_OVERRIDES`（同名替换解析目标，`:357`）→ `get_class` 经 `resolve_obj_by_qualname` 用 importlib 动态导入（`:233-244`）。扩展入口 `register_backend`（`:361-433`）支持装饰器与显式注册，字符串名可动态创建 enum 成员；注册负责「找得到类」，能力声明负责「能不能通过校验」，两者不要混为一谈。易错框是复习重点：`TRITON_FLASH_ATTN` / `TRITON_FLASHINFER` 这类 composite 后端由工厂合成，源码里搜不到 `class` 不代表后端不存在。底部把两个问题分开：查后端 existence 看注册表，查 eligibility 看 `validate_configuration`。

**掌握要点**：能走完「成员名 → 成员值 → 覆盖表 → qualname 导入」四步，并说出 composite 后端的易错点。

---

## 第三部分：决策树五层（第 8–14 页）

### 第 8 页：五层决策树：先定入口与候选，再做统一过滤，最后处理兜底

![第 8 页](assets/ppt/slide-08.jpg)

全讲锚点页，五层各带锚点：① 显式 `--attention-backend`（config/attention.py:273-285，auto → None，非法名称由 enum 元类报 Unknown）；② 平台入口（CUDA cuda.py:462，ROCm `:770` · CPU `:148` · XPU `:179`）；③ arch × 算力优先级列表（cuda.py:82-179，MLA 与非 MLA 分支，列表顺序表达默认偏好）；④ `validate_configuration` 统一过滤（backend.py:296-389，架构、dtype、block、稀疏、滑窗、组合特性，保留每项拒绝理由）；⑤ 取首个通过者，全拒则兜底（cuda.py:495-527，`ValueError: No valid attention backend found` 附每个后端的拒绝理由）。右侧读图三问自问自答：谁有资格——架构与平台先缩小集合；谁先尝试——优先级列表给出顺序；谁最终通过——统一谓词逐项裁决。浅蓝框记牢：第④层是灵魂，强切不是绕过校验，而是缩短候选列表。

**掌握要点**：白纸默写五层及各层锚点行号，再回本页核对。

### 第 9 页：显式参数决定「点名谁」，平台入口决定「去哪套规则里选」

![第 9 页](assets/ppt/slide-09.jpg)

层①：`--attention-backend FLASH_ATTN` 经 `AttentionBackendEnum[name.upper()]` 解析（config/attention.py:273-285），auto 解析为 None 交还自动选择，Python 侧可走 `AttentionConfig.backend`；名字不存在时元类报 Unknown 并列出合法选项（registry.py:18-31）。蓝字划出误区：显式指定只改变候选入口，不会豁免架构与特性校验。层②：四个平台各有 `get_attn_backend_cls` 入口——CUDA cuda.py:462、ROCm rocm.py:770、CPU cpu.py:148、XPU xpu.py:179，每个平台拥有自己的优先级与能力边界。底部红框是本讲第一个过期说法：`VLLM_ATTENTION_BACKEND` 环境变量已删除（PR #32812），强切后端用 `--attention-backend`。

**掌握要点**：能复述显式指定的解析链、auto 的语义，以及环境变量说法为何过期。

### 第 10 页：优先级列表只回答「先试谁」，不保证第一个候选最终可用

![第 10 页](assets/ppt/slide-10.jpg)

`_get_backend_priorities`（cuda.py:82-179，带缓存）按模型架构与 compute capability 生成候选序列，五行速查（表内均为节选）：MLA·SM100 fp8 KV → `FLASHINFER_MLA_SPARSE → FLASHMLA_SPARSE`（`:94-153`）；MLA·SM90 → `FLASH_ATTN_MLA → FLASHMLA → FLASHINFER_MLA → TRITON_MLA → …`（`:94-153`）；MLA·dense → `FLASHINFER_MLA → … → TRITON_MLA`（`:120-131`）；非 MLA·SM100 因果 → `FLASHINFER → FLASH_ATTN → TRITON_ATTN → …`、非 MLA·其余 → `FLASH_ATTN → FLASHINFER → …`（`:154-179`）。列表还会动态变形：cc==9 且图文混合批在头部插入 `TRITON_FLASH_ATTN`（composite），Blackwell 可见 `TRITON_FLASHINFER`。底部对句是本页考点：列表顺序 = 默认偏好，`validate_configuration` = 资格裁决，二者必须分开读。

**掌握要点**：给定「MLA 与否 × 代际 × KV dtype」，能写出候选序列片段并指出它来自哪段行号。

### 第 11 页：层④是一张资格清单：每个候选后端都要逐项回答

![第 11 页](assets/ppt/slide-11.jpg)

`validate_configuration`（backend.py:296-389）的十二项清单，带行号的九项要能报出：head size（`:320`）、dtype（`:322`）、KV dtype（`:324`）、block size（`:326`）、MLA 匹配（`:332-336`）、稀疏匹配（`:339-343`）、compute capability（`:346`）、sliding window（`:350-351`）、PCP/DCP 组合项（`:376-388`）；non-causal、batch invariance、KV connector 同属组合校验（未标行号项）。红色重点框是全讲最重要的互斥规则：只有 `use_mla == cls.is_mla()` 才通过——基类 `is_mla()` 为 False，标准后端不会接 MLA，MLA 后端也不会接普通 GQA；每次拒绝都保留理由。

**掌握要点**：至少报出六项校验及其行号，并说出 MLA 互斥的严格相等语义。

### 第 12 页：层⑤只做两件事：选首个通过者；全拒时保留完整证据

![第 12 页](assets/ppt/slide-12.jpg)

候选循环三行（cuda.py:495-527）：按 priority 从小到大取候选并调用 `validate_configuration`；首个通过立即返回该后端类，后续候选无需再试；候选全部被拒则汇总每个后端的理由抛出 ValueError，而不是静默退回任意实现。异常结构（占位符非实测日志）如下：

```
ValueError: No valid attention backend found
<candidate_1>: <reason>
<candidate_2>: <reason>
...
```

排错读法：先读每条 reason 对应的校验项，再决定改模型配置、硬件路径还是后端名。另一种提醒别漏：`--block-size` 挤掉高优先后端时 CUDA 选择器给 warning（cuda.py:529-548），看到 warning 要核对实际选中了谁，不要只看启动是否成功。

**掌握要点**：能默写全拒时的异常结构，并说出 warning 场景的正确核对动作。

### 第 13 页：同一份代码，模型与硬件不同，最终后端可以完全不同

![第 13 页](assets/ppt/slide-13.jpg)

走查方法固定三步：先判架构分支，再读算力优先级，最后用稀疏、KV dtype 等条件过滤。左卡 Qwen3（dense GQA）：非 MLA 进标准列表；SM90 上 `FLASH_ATTN` 优先且通过（SM90 默认 FA3，FA 版本是 `FLASH_ATTN` 内部选项，不是另一个后端名）；SM100 上 FLASHINFER 优先——硬件代际改变列表顺序。右卡 DeepSeek V3.2（MLA + DSA）：sparse 标记拒掉全部 dense MLA（backend.py:339-343 稀疏匹配）；SM90 → `FLASH_ATTN_MLA_SPARSE`（该稀疏后端仅 cc==9 可用）；SM100 bf16 → `FLASHMLA_SPARSE`；fp8 KV → `FLASHINFER_MLA_SPARSE`。底部两个补充入口说明主决策树并不包办模型内部所有 attention 选择：V3.2 的 indexer 由模型直连（mla/indexer.py:220），MLA prefill 另有独立选择器（mla/prefill/selector.py:46）。

**掌握要点**：合上本页独立复走两个例子（第 21 页课后复核要求），并说清两个补充入口各管什么。

### 第 14 页：选择在初始化完成，元数据每步构建，forward 再取上下文执行

![第 14 页](assets/ppt/slide-14.jpg)

执行期五步链把第 3 讲的 `block_table` 接到 attention 实现：① `prepare_attn`（model_runner.py:2080，ModelRunner 准备各层 attention 输入）→ ② 构建 `CommonAttentionMetadata`（attn_utils.py:464，构建在 `:540-563`）→ ③ `set_forward_context`（model_runner.py:2188，把元数据放进执行上下文）→ ④ `Attention.forward`（attention.py:537-655，经 torch 自定义算子获取 forward context）→ ⑤ `impl.forward`（flash_attn.py:1284，执行已选实现并读取 `block_table`，`:1387`）。时间轴分工是本页骨架：模型层 `__init__` 一次（`get_attn_backend` 选择并实例化）；每个推理 step 构建 `CommonAttentionMetadata`；每次 forward 取 context 调用 `impl.forward`。底部闭环句：BlockPool / `block_table` 负责「块在哪里」，本讲的 `impl.forward` 负责「如何读取并计算」。

**掌握要点**：默写五步链的行号，并区分「init 一次 / 每步 / 每次 forward」三个时间尺度。

---

## 第四部分：支持矩阵（第 15–17 页）

### 第 15 页：后端 × 特性矩阵：先查架构集合，再查代际与特性边界

![第 15 页](assets/ppt/slide-15.jpg)

矩阵当查表工具用，每格附当前源码锚点，不要求脱离源码背诵：`FLASH_ATTN` 支持 GQA（cc ≥ 8.0，flash_attn.py:551-552）与滑窗（flash_attn.py:483-484）；FLASHINFER 支持 GQA（SM80–12.1，flashinfer.py:835-842）与滑窗（flashinfer.py:761-762）；`TRITON_ATTN` 支持任意 cc（triton_attn.py:405-406）与滑窗（triton_attn.py:363-364）；三者的 MLA 列都改走各自 MLA 专用后端（backend.py:332-336 互斥）。FLASHMLA 是 MLA 专用、非 MLA 被拒、滑窗不支持——MLA 系里仅 `TRITON_MLA` 支持滑窗（triton_mla.py:182-184）；`GDN_ATTN` 在独立注册表（registry.py:260-354），Mamba 列支持（gdn_attn.py:103-104，`is_ssm=True`）。底部查表顺序三步：① GQA / MLA / Mamba 分集合 → ② cc 与 dtype 查边界 → ③ 滑窗、稀疏等组合项复核。

**掌握要点**：任给「后端 × 特性」一格，能说出支持性与源码锚点，并按三步顺序查表。

### 第 16 页：MLA 与标准后端互斥；Mamba/GDN 则走另一张注册表

![第 16 页](assets/ppt/slide-16.jpg)

本页把矩阵收敛成两个结构性结论。结论①：`use_mla == cls.is_mla()` 才通过——GQA 不会选到 FLASHMLA，MLA 也不会走标准 GQA 后端。结论②：Mamba/GDN 有独立的第二张注册表 `MambaAttentionBackendEnum`（registry.py:260-354），经 `get_mamba_attn_backend` 按 `mamba_type` 直取（selector.py:236-255）；GDN 来源是模型层返回（mamba/gdn/base.py:49-51），`GDN_ATTN` 声明 `is_ssm=True`（gdn_attn.py:103-104）。两棵树并排的图解释了 Qwen3-Next 等混合模型：标准注意力层走主决策树（平台入口 → arch × cc 优先级列表 → `validate_configuration` → 首个通过者），Mamba/GDN 层走独立选择链——「模型用了什么后端」可能要按层回答，混合模型不是只能有一个答案。

**掌握要点**：能给混合模型按层报出两棵树各自的答案与入口。

### 第 17 页：V0 / 旧教程 vs HEAD：六条高频说法需要重新核对

![第 17 页](assets/ppt/slide-17.jpg)

六行对照每条都要能配对「旧说法 → HEAD 事实 → 复核锚点」：环境变量 `VLLM_ATTENTION_BACKEND` 已删除（PR #32812），现行 `--attention-backend` / `-ac.backend`；「FA3/FA4 后端」实为 `FLASH_ATTN` 内部 `flash_attn_version` 选项，不是后端名；`get_attn_backend` 位于 `vllm/v1/attention/selector.py`（selector.py:111），utils 主要装 metadata 工具；MLA 不靠 `VLLM_MLA_BACKEND` 选，prefill/decode 分离（mla/prefill/selector.py:46 管预填）；`AttentionMetadata` 更名 `CommonAttentionMetadata` 并叠加各后端 builder 产物（backend.py:409-410）；`attention_backends.md` 由 gen 脚本从 `validate_configuration` 自动生成，与 HEAD 强绑定。绿框给出定位：课程当前核对范围内它是唯一「零滞后」设计文档；其他手写说明先标「可能过期」，再找源码证据。

**掌握要点**：六条都能说出 HEAD 事实与复核锚点，并说出唯一零滞后文档是哪份。

---

## 第五部分：实验与收尾（第 18–22 页）

### 第 18 页：三组实验：强切看结果，非法值看报错，纸面复算看决策树

![第 18 页](assets/ppt/slide-18.jpg)

三个实验的提交位课件全部留白，数值、报错截图与复算照片要自己跑出来再填。实验 1 `--attention-backend` 强切对照：同一模型、硬件与负载先 auto 再选一个合法后端，记录两组吞吐；另测非法名称与架构不匹配两类报错并截图（理由列表截图单独留位）。实验 2 决策树复算：按模型架构、MLA、cc、优先级列表和逐项校验手推首个通过者，再与 init engine 启动日志核对实际后端；不一致时定位到第几层第几项校验，并拍下复算过程纸面照。实验 3（可选）Gemma-2 sliding window 观察：确认滑窗来自模型 config（models/gemma2.py:156），记录自动选择后端与校验证据——CUDA 上 `FLASH_ATTN` / FLASHINFER 均支持滑窗。

**掌握要点**：三个实验各自的提交物能列出清单，动手前先建记录模板。

### 第 19 页：实验 2：把「猜后端」改写成可复核的六步推导

![第 19 页](assets/ppt/slide-19.jpg)

六步模板：① 模型架构 → ② MLA? → ③ cc 代际 → ④ 抄优先级列表 → ⑤ 逐项校验 → ⑥ 首个通过；Mamba/GDN 层另走独立树，混合模型按层分别记录。两道练习可先在纸面推完再对照日志：Gemma-2（GQA·非 MLA·滑窗来自模型 config）落在 SM80，走「非 MLA·其余」分支，列表 `FLASH_ATTN → FLASHINFER → …`，关键校验是滑窗（backend.py:350-351），`FLASH_ATTN` 支持滑窗（flash_attn.py:483-484），手推答案 `FLASH_ATTN`；Qwen3-Next（混合注意力模型）标准层 GQA 落在 SM100 因果分支，列表 `FLASHINFER → FLASH_ATTN → …`，FLASHINFER 支持 SM80–12.1（flashinfer.py:835-842），标准层手推 `FLASHINFER`，Mamba/GDN 层按 `mamba_type` 直取独立树（`GDN_ATTN`）。纸面推导给的是路径，最终以 init engine 日志为准，必要时用 `--attention-backend` 合法值交叉验证。

**掌握要点**：六步能默写，两道练习能独立走完推导再与日志核对差异。

### 第 20 页：三类常见坑：架构强切、名字写错、特性联动被忽略

![第 20 页](assets/ppt/slide-20.jpg)

排错纪律先立住：保留完整报错，对照决策树定位，不要只看「启动失败」或「启动成功」的表面结果。三坑各配「会看到什么 → 根因与下一步 → 证据」：给 MLA 模型强切 FLASHINFER，看到后端 not valid 附拒绝理由列表——标准后端与 MLA 互斥，改选对应 MLA 后端或回 auto（backend.py:332-336）；composite 后端名写错或按 class 名搜索，看到 Unknown attention backend 附合法名称——先核对 enum 注册名，工厂生成的 composite 搜不到 class 也正常（registry.py:18-31）；batch invariance + FLASHINFER，prefix caching 被自动关闭而启动仍可能成功——把特性联动纳入实验记录，不要只记录最终后端名（attention.py:407-431）。底部排错阅读顺序四步：后端名是否合法 → 架构是否匹配 → 逐项 reason → 特性联动 warning；报错信息是文档的一部分，理由列表通常比「No valid」本身更有用。

**掌握要点**：三坑的「现象 / 根因 / 证据锚点」能配对复述，排错按四步顺序走。

### 第 21 页：离开课堂前，应能手推选择、读懂拒绝、识别过期说法

![第 21 页](assets/ppt/slide-21.jpg)

三项能力检查对应全讲主线：手推五层决策树——给定模型、硬件和 KV dtype，写出候选顺序、关键校验与首个通过者；读懂拒绝理由列表——区分 Unknown、MLA 互斥、稀疏不匹配、block size 与特性组合限制；辨认可疑的 V0 说法——环境变量、FA3/FA4 后端名、`get_attn_backend` 位置、`AttentionMetadata` 名称。课后复核动作具体：不看第 13 页，独立复算 Qwen3 与 DeepSeek V3.2；完成实验 2，并把每个结论标到源码行号。预告回答「attention 前后夹着的两件事」：第 5 讲讲 CUDA Graph 捕获与 torch.compile——为什么 decode 离不开图，piecewise 又解决了它的什么死穴，下讲回到 Worker；下节材料是第 5 讲 syllabus 阅读清单。

**掌握要点**：三项能力各能举出一个自测动作，并能说出第 5 讲要解决的两个问题。

### 第 22 页：后端名速查：先认注册表与架构组，再回源码查能力（备页）

![第 22 页](assets/ppt/slide-22.jpg)

答疑备页，用法是先定位「名字属于哪一组」，再回源码查能力——它不替代 `validate_configuration`，也不展开量化 attention。标准通用五个：`FLASH_ATTN`（GQA 主力，FA 版本在内部选择）、FLASHINFER（按 cc 与特性过滤）、`TRITON_ATTN`（Triton 通用路径，支持滑窗）、FLEX_ATTENTION（FlexAttention 路径）、TURBOQUANT（量化相关条目，本讲不展开），后两者查注册默认值与校验。MLA 常用四个：`FLASHINFER_MLA`（与标准 GQA 互斥）、FLASHMLA（不支持滑窗）、`TRITON_MLA`（MLA 中支持 sliding window，triton_mla.py:182-184）、`FLASH_ATTN_MLA`（SPARSE 系另按稀疏标记选）。Mamba 族五个：MAMBA1 / MAMBA2 / `GDN_ATTN`（gdn_attn.py:103-104）/ LINEAR / SHORT_CONV（后两者按 `mamba_type` 直取），均在独立注册表。平台件（ROCm 系 / CPU / B12X / `HPC_ATTN`）按平台各自优先级与能力边界选择（ROCm `:770` · CPU `:148`）。最后一行是防坑条目：`NO_ATTENTION` 注册指向的类不存在（registry.py:157），不要当作可用后端；CUTLASS_MLA、SPARSE 系及 composite 条目见 registry.py:44-179。

**掌握要点**：任给一个后端名能报出所属组与选择入口，并说出 `NO_ATTENTION` 为什么不能用。

---

## 配套动手自测（对应 hands-on-exercise.md）

本讲没有交互页，动手环节落在仓库与实验上。五个自测覆盖第 2 页的退出能力：

1. **默画决策树**（能力①）：白纸默写五层及各层锚点行号，对照第 8 页。
2. **手推两例**（能力①）：不看第 13 页，独立复走 Qwen3 与 DeepSeek V3.2 在 SM90 / SM100 上的选择结果，再对照第 13、19 页。
3. **查矩阵**（能力①）：任选「后端 × 特性」三格，说出支持性与源码锚点，对照第 15 页。
4. **读拒绝列表**（能力②）：构造一次非法强切（给 MLA 模型指定 `FLASHINFER`），把报错里的每条 reason 映射到第 11 页的校验项，对照第 12、20 页。
5. **辨旧说法**（能力③）：从第 17 页六行中任取三条，复述 HEAD 事实与复核锚点。

**使用约定**：所有行号按基线 `2f5d8a2b1` 核对（2026-11-25）；换基线后行号会漂移，按「文件 + 符号」重新定位而不是背数字。

---

## 相关文件

- [README 讲义](README.md) — 本讲的完整源码走读（与课件互为详略）
- 课件「第 4 讲：注意力后端——从 if-else 到后端矩阵.pptx」在本目录；逐页截图在 [assets/ppt/](assets/ppt/)
- [ppt-outline.md](ppt-outline.md) — 课件大纲
- [hands-on-exercise.md](hands-on-exercise.md) · [homework.md](homework.md) — 实验与作业
- [syllabus.md](syllabus.md) — 本讲阅读清单

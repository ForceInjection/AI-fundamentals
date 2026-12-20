# 第 7 讲图解教程：投机解码（学生版）

> **元信息**：面向学生的自学与复习教材。素材为本讲课件全部 22 页的逐页截图（[assets/ppt/](assets/ppt/)），内容以 [README 讲义](README.md) 与 vLLM 基线 `2f5d8a2b1`（v0.34.1rc0-84）核对，课件行号核对日期 2026-11-25。课件文件「第7讲_投机解码.pptx」在本目录。行号文件缩写：config/speculative.py = `vllm/config/speculative.py`；spec_decode/ 下各 speculator.py = `vllm/v1/worker/gpu/spec_decode/` 的方法子目录（ngram / suffix / eagle / standalone_ar / mtp / autoregressive / target_dependent_ar）；scheduler.py = `vllm/v1/core/scheduler.py`；core.py = `vllm/v1/engine/core.py`；model_runner.py 与 input_batch.py 同在 `vllm/v1/worker/gpu/` 下；metrics.py = `vllm/v1/spec_decode/metrics.py`（旧 spec_decode 目录仅存此文件）。
>
> **怎么用**：复习时先盖住讲解、自己回忆这一页在讲什么，再看截图与讲解对照；每页末尾的「掌握要点」是自测清单；第 20–21 页对应 [hands-on-exercise.md](hands-on-exercise.md) 的三个实验。

---

## 开场（第 1–2 页）

### 第 1 页：封面——本讲的问题声明

![第 1 页](assets/ppt/slide-01.jpg)

封面页把全讲钉在一句话上：**一次生成多个 token 还不出错，收益的上限由什么决定，代价藏在哪里？** 右侧对比卡给出两种生成方式：串行一次一格（t1 → t2 → t3 → t4），投机一次出多个候选再检查（t1 → [d2 d3 d4]，target 一次展开 1+K，✓✓✗ → 回滚）。中部的收益公式 `加速 ≈ (1 + a) / (1 + c)` 贯穿全讲：a 是每步接受的 draft 数，c 是草稿相对成本；「课堂实测加速比」留空，由实验 1 填写。

**掌握要点**：说出公式里 a 与 c 各指什么，并解释右侧「✓✓✗ → 回滚」那一步发生了什么。

### 第 2 页：核心问题与议程

![第 2 页](assets/ppt/slide-02.jpg)

全讲围绕同一个公式展开：**a 怎么变大，c 怎么变小**；选型影响接受率，草稿与验证路径决定成本，指标口径决定结论是否可比。五段议程：nano 回顾（为什么教学实现没有投机解码，10 min · 03）→ 演进（Proposer 到哪去了、Medusa 还在吗，15 min · 04–06）→ 现状走读（五法、流水、调度与指标，45 min · 07–18）→ 实验（ngram 开关与三口径互证，25 min · 19–21）→ 答疑（负载选型与口径对账，10 min · 22）。右侧三项退出能力是复习自测清单：按负载选方法并写配置；画对 target / draft 的流水；分清三种 acceptance 口径。

**掌握要点**：能复述五段议程各自回答的问题，并用三项退出能力给自己出题。

---

## 第一部分：nano 回顾（第 3 页）

### 第 3 页：nano 回顾——缺的恰好是三套基础设施

![第 3 页](assets/ppt/slide-03.jpg)

nano 的世界是一条 while 循环：`tokens → model.forward() → sample 1 token → append → tokens → …`，每 step 一次前向、一个 token。它没有投机解码不是疏忽，而是三套基础设施都没引入：**草稿来源**（谁提出 K 个候选）、**KV 预留**（lookahead 写入预算在哪）、**验证回滚**（拒绝后如何恢复状态）。讲义补了一句量级判断：任何一套都足以让约 1,400 行的教学实现翻倍。生产动机在页面下方：decode 常受显存读取限制，每步都要读全部权重与 KV，算力大量闲置；投机解码用这些闲置算力换「一次 target 前向验证多个候选」。底部公式行要背：`加速 ≈ (1+a)/(1+c)`，上限看 a，成本藏在 draft 前向与 KV 预留。

**掌握要点**：说出三套基础设施分别解决什么问题，以及 decode 阶段为什么存在「闲置算力」可换。

---

## 第二部分：演进（第 4–6 页）

### 第 4 页：Proposer → Speculator

![第 4 页](assets/ppt/slide-04.jpg)

V1 时代的 proposer 体系（`vllm/v1/spec_decode/` 下的 `NgramProposer` / `EagleProposer`）在 HEAD 已整体改名 Speculator 并迁到 `vllm/v1/worker/gpu/spec_decode/`（`NgramGPUSpeculator` 等）；旧目录只剩 `metrics.py`。类层级按「是否依赖 target 隐状态、是否自回归多步」分支：`BaseSpeculator` 定义统一 `propose` 接口（speculator.py:74，抽象签名 speculator.py:100-128），ngram / suffix 等无模型方法直接挂在这层；要模型的路经 `DraftModelSpeculator`（speculator.py:165）→ `AutoRegressiveSpeculator`（autoregressive/speculator.py:24，多步 draft 循环与图融合在此）→ 分出 `TargetDependentARSpeculator`（target_dependent_ar/speculator.py:23，EAGLE / MTP 吃 target 隐状态）与 standalone 等自回归草稿路径。底部结论：GPU MODE Lecture 22 讲的 V1 机制仍可用于理解原理，但引用当前代码时类名与路径要按本讲校准。

**掌握要点**：能画出这棵类层级树，并说出每层分支的判据；引用代码时能写出 HEAD 的路径与类名。

### 第 5 页：Medusa 移除（演进案例）

![第 5 页](assets/ppt/slide-05.jpg)

左边是旧教程与仓库旧文 `15_speculative_decoding_landscape.md` 里「vLLM 六法含 Medusa」的多头草稿路线；右边是当前 HEAD 的事实：method 合法值没有 medusa（config/speculative.py:113-123），类与文档均已移除，这条路线由 EAGLE3 / MTP 承接。旧材料的正确读法三条：保留「多头草稿」的问题定义与设计动机；不再照抄类名、配置和部署命令；以 `SpeculativeMethod` 合法值与当前实现为准，选 EAGLE / EAGLE3 / MTP 等在职路径。外面看到的「六法含 Medusa」说法就此作废。

**掌握要点**：遇到「六法含 Medusa」能给出移除结论、承接路线与复核锚点（config/speculative.py:113-123）。

### 第 6 页：方法全集——比「六种」更大

![第 6 页](assets/ppt/slide-06.jpg)

本讲五个主讲入口（ngram / suffix / EAGLE·EAGLE3 / draft_model / MTP）只是选型起点，method 合法值还包含 dflash / dspark / dfly 等实验方法。三条别名与自动检测规则要记：约 40 个 MTP 模型专属别名（如 `deepseek_mtp`）使用时会告警并归一为 `mtp`（config/speculative.py:1495-1499）；未显式写 method 时按 draft checkpoint 的 `model_type` 与名称自动检测（speculator_config.py:492）；`lilicorr` 属实验分支，尚未接入 config 注册。绿色框是本页最容易误读的地方：adaptive verification（按置信度裁剪）、dynamic SD（按 batch 调 K）、fly（有损窗口）是三个横切机制，与草稿来源是正交维度，不要当成新的草稿模型。

**掌握要点**：区分「五个主讲入口」与「方法全集」，说出三个横切机制为什么不改变方法身份。

---

## 第三部分：现状走读（第 7–18 页）

### 第 7 页：环节① 配置解析

![第 7 页](assets/ppt/slide-07.jpg)

一个 JSON 同时决定草稿来源、K、验证器与动态策略：`--speculative-config '{"method":"ngram","num_speculative_tokens":5}'`；无 method 时可按 checkpoint 自动检测。字段表五行对应讲义的行号锚点：model / subfolder（draft 权重与 checkpoint 子目录，config/speculative.py:447；MTP 可省略 model，draft=target）；num_speculative_tokens（每轮 draft 数 K，K 同时影响接受机会与成本）；rejection_sample_method（默认 standard，可选 standard / synthetic / block / fly，config/speculative.py:604）；draft_sample_method（默认 greedy，greedy 时 draft_logits 可为 None，config/speculative.py:685）；enable_adaptive_verification 与动态 SD（置信度裁剪 / 按 batch 调 K，config/speculative.py:627 与 :564，属横切优化，不改变方法身份）。红色易错框是高频笔误：`"method":"draft"` 不是合法值，完整小模型草稿应写 `"method":"draft_model"`。

**掌握要点**：默写五个关键字段与默认值，并说出 `"method":"draft"` 错在哪。

### 第 8 页：环节② 无模型双雄——ngram 与 suffix

![第 8 页](assets/ppt/slide-08.jpg)

两者都不需要额外模型或训练，差别在匹配范围与适合的重复模式。ngram 用 GPU Triton kernel 扫本请求的全部 token 历史，两个 kernel 找重复片段并给出后续 token（ngram/speculator.py:151 / 213）；`ngram_gpu` 只是别名，不代表另一套实现（旧教程「ngram 是 Python/CPU 实现」已失效）。suffix 在此之上加变长后缀匹配与跨请求 corpus：已完成请求的输出进入 GPU 语料、按频率选择续写，树深 24（suffix/speculator.py:501 / 683）；corpus 默认 1M token，置 0 时退回只匹配本请求。选型口诀在页面底部：先问「重复在哪里」，只在当前上下文先试 ngram，会跨请求反复出现优先 suffix。

**掌握要点**：给定负载能判断重复发生在请求内还是跨请求，并说出 corpus 置 0 的效果。

### 第 9 页：环节② 两个「要模型」的方法——EAGLE 与 draft_model

![第 9 页](assets/ppt/slide-09.jpg)

两条数据流先分清：EAGLE 消费 target 末层隐状态，经草稿头产出 K 个 draft；draft_model 用独立小 LM 自建 KV，自回归跑 K 步产出 K 个 draft。维度表四行：草稿来源（独立 EAGLE 权重 vs 现成完整小语言模型）；训练介入（需要 vs 不需要额外训练）；实现（继承 `TargetDependentARSpeculator`，eagle/speculator.py:12 vs standalone_ar/speculator.py:32）；典型场景（通用低延迟、愿意准备专用权重 vs 已有同系列小模型、追求零训练接入）。最小配置形态可直接抄：EAGLE 用 `{"method":"eagle","model":"<eagle 权重>","num_speculative_tokens":2}`；小模型用 `{"method":"draft_model","model":"Qwen/Qwen3-0.6B","num_speculative_tokens":5}`。

**掌握要点**：用「是否需要训练、是否消费 target 隐状态」两问区分 EAGLE 与 draft_model，并写出两者的最小配置。

### 第 10 页：环节② MTP——模型自带草稿层

![第 10 页](assets/ppt/slide-10.jpg)

MTP 不需要另找草稿来源：target checkpoint 里就带着 MTP 层与量化配置，`MTPSpeculator` 的 `default_model` 直接取 target 自身，继承量化配置，加载 checkpoint 中的 MTP 层，消费 target 表示、走 TargetDependentAR 路径（mtp/speculator.py:12-40；量化继承见 mtp/config.py:41-57）。配置表一行是本页考点：`num_speculative_tokens` 缺省时从 checkpoint 的 `n_predict` 读取，复核位置在 speculator_config.py:338-351。适配模型是 DeepSeek / Qwen3-Next / GLM-MoE / Kimi 等已发布 MTP checkpoint 的模型；配置示例 `{"method":"mtp","num_speculative_tokens":1}`，model 可省略。

**掌握要点**：说出 MTP 省略 model 时 draft 是谁、量化从哪继承、K 缺省从哪读。

### 第 11 页：五法选型速查表

![第 11 页](assets/ppt/slide-11.jpg)

决策顺序：先查草稿来源与训练成本，再把负载重复性映射到方法。五行大表与讲义同款：ngram（否 / 否 / 提取式重复任务零成本兜底）、suffix（否 / 否 / 代码编辑与 agentic 跨请求复用）、EAGLE·EAGLE3（是·EAGLE 权重 / 是 / 通用低延迟首选）、draft_model（是·完整小 LM / 否 / 已有现成小模型）、MTP（否·target 自带 / 需官方 MTP checkpoint / DeepSeek、Qwen3-Next、GLM-MoE、Kimi）。页眉那句约束要记住：配置片段里的 K 是起点不是最优值，最终用同一探针实测接受率、TPOT 与高并发表现。底部绿色通用键行五行——num_speculative_tokens / rejection_sample_method / draft_sample_method / enable_adaptive_verification / 动态 SD——对所有方法通用。

**掌握要点**：对任意负载先报「需额外模型吗、需训练吗」两问，再从表中取配置片段作为起点而非结论。

### 第 12 页：环节③ 验证循环（本讲锚点页）

![第 12 页](assets/ppt/slide-12.jpg)

一步 = target 前向 1 次（1+K）+ 采样验证 + draft K 步，挂在 `EngineCore.step`（core.py:701-731）上。四框流水按时间读：上一step留下的 `req_states.draft_tokens` 加 1 个 bonus token → ① target 前向 1 次，query 展开为 1+K（input_batch.py:475 的 `combine_sampled_and_draft_tokens`），得到 target 分布 → ② 采样即验证，`RejectionSampler`（rejection_sampler.py:152）在采样路径里完成接受 / 拒绝 / bonus，没有独立 verify 调用 → ③ `speculator.propose` 驱动 draft 前向 K 步、写回 draft_tokens（model_runner.py:2436-2473），新 draft_tokens 进入 step N+1 的 1+K 展开。验证分两态：greedy（默认）时 draft_logits 可为 None，退化为 target-argmax 与 draft id 匹配；probabilistic 按 target / draft 概率比决定接受，核心 kernel 在 rejection_sampler_utils.py:1128。红色错讲框要防：先 draft K 个、再单独 verify 一步是旧讲法，HEAD 是跨 step 流水，rejection 已接在 sampler 路径（model_runner.py:1788-1800；构造 :563）。

**掌握要点**：默画四框流水并标出 input_batch.py:475、rejection_sampler.py:152、rejection_sampler_utils.py:1128、model_runner.py:2436-2473 四处锚点；能解释「采样即验证」为什么意味着没有独立 verify 调用。

### 第 13 页：变体验证器与图融合

![第 13 页](assets/ppt/slide-13.jpg)

`rejection_sample_method` 与 CUDA Graph 是两个不同旋钮；换验证器调的主要是 c 侧成本（验证开销），图融合细节承接第 5 讲。验证器表四行各带读数注意：standard 是生产默认口径，greedy 时可退化为 argmax 匹配；synthetic 用合成接受率隔离并测量验证开销，读数不代表真实 acceptance；block 是按块处理的验证变体，启用前先核对当前配置约束；fly 是有损窗口策略，结果不能当无损等价。图融合结论一行：draft 图只支持 `FULL_DECODE_ONLY`，draft step 1 → … → draft step K 整体融进一张 FULL CUDA Graph（speculator.py:36-52）；PIECEWISE 不支持 draft，本讲只引用多步融合结论，不重新展开 capture 与静态 buffer。

**掌握要点**：说出四种 rejection_sample_method 的用途与读数注意，并复述 draft 多步为什么只能融进一张 FULL 图。

### 第 14 页：环节④ 调度交互

![第 14 页](assets/ppt/slide-14.jpg)

第 2 讲埋的占位符与 draft_slots 在这里变成 KV 预算与回滚，主线一行：调度预算 → draft_slots + lookahead KV → propose → 接受 / 拒绝 → 提交或回滚。机制表四行带代码锚点：draft_slots 为 draft KV 写入预留，基类 0、draft_model 1、EAGLE 按 lookahead（scheduler.py:728）；lookahead 预留按 `1 + K + lookahead` 预留块，避免候选写入越界（scheduler.py:385）；异步占位 / 回滚用 `num_output_placeholders` 先占位，拒绝后回滚并处理 stale（scheduler.py:2454-2462）；can_skip_drafts 在高并发时发「仅 target」步，跳过 draft 前向成本（scheduler.py:348）。绿色框是动态 SD：`num_speculative_tokens_per_batch_size` 按 batch size 查表调 K，查表发生在调度路径（scheduler.py:1352-1360）；小 batch 可多投机，大 batch 可降低甚至跳过草稿。

**掌握要点**：说出 draft_slots 三种取值与 lookahead 预留公式，以及 can_skip_drafts、动态 SD 各自在什么条件下生效。

### 第 15 页：环节⑤ 观测指标——三口径

![第 15 页](assets/ppt/slide-15.jpg)

日志、Prometheus、per-request 都能读，但统计口径不同；先记录口径，再记录数值，acceptance length 与 acceptance rate 也要分开。入口表三行：周期日志打印 `SpecDecoding metrics: Mean acceptance length: %.2f`，另有 per-position acceptance rate（metrics.py:64 / 87 / 96，均值计算在 metrics.py:130）；Prometheus 暴露 `vllm:spec_decode_num_accepted_tokens_total` 等原始计数器，docstring 自带 PromQL（metrics.py:195 起）；per-request 用 `--per-request-spec-decode-metrics summary`，响应挂 `metrics.speculative_decoding`（observability.py:52）。红色口径框是本页核心：日志均值含 bonus token（= 1 + accepted / drafts），per-request 直方图不含，Prom 暴露原始计数；三个数字不能直接并排比较，先换算到同一口径。

**掌握要点**：三个入口各配对一句「锚点行号 + 口径差异」，并能解释为什么不能直接比。

### 第 16 页：bench 口径

![第 16 页](assets/ppt/slide-16.jpg)

`vllm bench spec` 子命令不存在，正确姿势是两条路并用：跑负载时用 `--dataset-name spec_bench`（datasets/datasets.py:2349），serve.py 自动抓取 `/metrics` 的 `vllm:spec_decode*` 写进结果（benchmarks/serve.py:1227-1236）。结果进入 benchmark 输出的链路四步要会走：spec_bench 请求 → 服务累计 spec_decode 计数器 → `fetch_spec_decode_metrics()` → 结果 JSON，输出里出现 `spec_decode_acceptance_rate` 等字段。读结果时的约束：仍需记录是否含 bonus、统计时间窗和负载，不能只看一个汇总值；做开关对照时，模型、数据、采样、并发与服务参数保持一致，只改变投机配置。

**掌握要点**：复述四步链路，说出对照实验要固定哪些变量、只改哪一个。

### 第 17 页：acceptance 口径对照卡

![第 17 页](assets/ppt/slide-17.jpg)

答疑与实验共用的对账卡，同一个 acceptance 先问「含不含 bonus、原始值还是汇总值」。三行卡：日志均值含 bonus，`Mean acceptance length = 1 + accepted / drafts`，是每个已验证序列的平均前进长度；per-request 直方图不含 bonus，是单请求接受 draft 的分布，用来看请求间差异，不与日志均值直接比；Prom 计数器是 accepted、drafts 等原始累计值，按 PromQL 和时间窗自行换算目标口径。换算行一行记住：含 bonus 的 acceptance length 减 1，得平均每步接受的 draft 数（同分母、同时间窗）。底部对账条件是红线：同一服务进程、同一统计区间、同一分母；重启服务后累计计数器不可直接相减。

**掌握要点**：三行卡的「含不含 bonus、原始还是汇总」能脱口而出，换算公式与对账三条件能默写。

### 第 18 页：V0 / 旧教程 vs HEAD

![第 18 页](assets/ppt/slide-18.jpg)

六条旧说法失效，覆盖方法、目录、时序、实现与命令，每条带复核锚点：① 六法含 Medusa / draft → Medusa 移除、合法名是 `draft_model`、还有多种实验方法（speculative.py:113-123）；② Proposer 在 `vllm/v1/spec_decode/` → 迁到 worker/gpu/spec_decode/ 并改名 Speculator，旧目录只剩 metrics（speculator.py:74）；③ draft K 个后独立 verify 一步 → 采样路径内验证，一步含 target 1+K 前向与 draft K 步（model_runner.py:1788-1800）；④ ngram 是 Python/CPU 实现 → GPU Triton kernel，`ngram_gpu` 只是别名（ngram/speculator.py:151）；⑤ `--speculative-model` 选草稿 → 旧旗标已废弃，用 `--speculative-config` JSON（config/speculative.py）；⑥ vllm bench 有 spec 子命令 → 没有，用 spec_bench 数据集并抓 Prometheus 指标（serve.py:1227-1236）。页眉方法论：先核对当前合法值与调用路径，再复用旧教程的机制解释。

**掌握要点**：六条都能配对「旧说法 → HEAD 事实 → 复核锚点」，这是课后作业口径对账题的直接素材。

---

## 第四部分：实验与收尾（第 19–22 页）

### 第 19 页：选型实战

![第 19 页](assets/ppt/slide-19.jpg)

给定负载先问三件事：① 有现成草稿来源吗（MTP / EAGLE / 小模型 / 无）；② 重复模式在哪里（本请求 / 跨请求 / 需语义预测）；③ 并发与成本约束如何（K、跳过草稿、验证开销）。三问之后查速查表拿候选，课堂负载表给三个演练：代码补全助手选 suffix，编辑历史与相关请求可形成跨请求语料，必须再测真实 corpus 命中与 accept length；DeepSeek MTP 部署选 mtp，target checkpoint 自带 MTP 层无需另选草稿模型，必须再测 K 与高 QPS 下的净收益；通用客服在 ngram 兜底与 EAGLE 之间选，重复性弱时 ngram 收益有限、专用 EAGLE 更通用，必须再测负载重复率与草稿成本。高并发时还要把 can_skip_drafts 与动态 K 纳入考量。底部纪律一行值得抄进笔记：每组提交「负载特征 → 候选方法 → 配置片段 → 对照探针 → 接受率与 TPOT」；没有实测时只能写「候选」，不能写「已提速」。

**掌握要点**：用三问走一遍任意负载得出候选方法，并能说清「候选」与「已提速」的边界为什么不能越。

### 第 20 页：本讲实验总览

![第 20 页](assets/ppt/slide-20.jpg)

三组实验按「先开关对照、再对账口径、最后观察动态 K」推进；TPOT、acceptance、日志与计数器读数全部实测填写，课件不预填实测结果。实验 1 ngram 开关对照：默认服务 vs `method=ngram`、K=5，用同一探针，交开 / 关 TPOT、启动配置、日志 acceptance length。实验 2 三口径读数：读日志、Prom、per-request 并统一时间窗，交三项原始读数、含 bonus 说明与对账过程。实验 3 动态 SD（可选）：配置按 batch size 调 K 并改变并发，交动态 K 观察日志与高并发 TPOT 变化。统一记录格式五项：模型 / 服务参数 / 探针、原始日志或计数器、统计时间窗、结论、是否含 bonus。

**掌握要点**：三个实验各要交什么能复述，动手前先列好统一记录模板。

### 第 21 页：实验 1 详解

![第 21 页](assets/ppt/slide-21.jpg)

实验纪律：同一探针跑 ngram 开 / 关，既看 TPOT 也看 acceptance；零额外模型，模型、硬件、负载、采样与服务参数保持一致，只改变 speculative-config。第二轮在原有启动命令上追加 `--speculative-config '{"method":"ngram","num_speculative_tokens":5}'`。记录表两行：A 默认关闭（TPOT ___ ms/token，无投机读数）；B ngram K=5（TPOT ___ ms/token，日志 accept length 含 bonus ___ tokens/step）；汇总行三项：TPOT 变化 ___%、acceptance 换算为不含 bonus ___、负载类型 ___。

思考题（课件原题）：为什么提取式负载的 ngram 接受率通常更高，而开放闲聊较低？答：提取式负载（代码补全、模板化文本）的新内容大量重复本请求或历史请求中出现过的片段，ngram 能从 token 历史里命中相同片段并给出正确后续，候选命中率高，a 大；开放闲聊每步生成高度自由，历史里几乎找不到可复用的连续片段，候选命中率低，a 小而草稿成本 c 照付，`加速 ≈ (1+a)/(1+c)` 自然上不去。

**掌握要点**：两轮实验的变量控制与记录项能复述；思考题能用「历史可复用性 → 候选命中 → a 与 c」的链条作答。

### 第 22 页：结课与预告

![第 22 页](assets/ppt/slide-22.jpg)

结课验收三项能力：01 按负载选择草稿来源，在无模型、小模型、EAGLE 与 MTP 间选型并写出合法 JSON 配置；02 画对一步的流水——target 展开 1+K、采样即验证、draft K 步供下一步使用、拒绝时回滚；03 用同一口径解释实测，读日志、Prom、per-request，并辨认 Medusa 与独立 verify 等旧说法。课后作业两题：题 1 完成选型报告（计考核），题 2 做口径对账，见 [homework.md](homework.md)；所有性能结论附配置与原始读数。预告第 8 讲量化：模型本身太大时如何压缩权重与 KV，LLM Compressor、FP8 与 Marlin 各落在哪条路径；衔接点已给出——量化也可用于 draft 小模型，MTP 会继承 target 的量化配置。下节材料：第 8 讲 syllabus 阅读清单。

**掌握要点**：三项能力自检与两个作业要求能不看讲义复述；能说出本讲与第 8 讲的两个衔接点。

---

## 配套动手自测（对应 hands-on-exercise.md）

第 7 讲没有交互页，动手环节落在实验与口径对账上。五个自测覆盖三项退出能力：

1. **选方法写配置**（能力 01）：给「代码编辑助手 / 已发布 MTP checkpoint 的模型 / 有现成小模型」三种负载各写一行 JSON，对照第 11 页速查表核对方法名与字段拼写（防 `"method":"draft"` 类笔误）。
2. **画流水**（能力 02）：白纸默画第 12 页四框流水，标出 input_batch.py:475、rejection_sampler.py:152、model_runner.py:2436-2473，并回答「为什么没有独立 verify 调用」。
3. **口径换算**（能力 03）：设日志 `Mean acceptance length` 为 3.2，算平均每步接受的 draft 数（3.2 − 1 = 2.2，同分母同时间窗），并说出 per-request 直方图为什么不能与 3.2 直接比，对照第 15 / 17 页。
4. **识旧说法**（能力 03）：对「六法含 Medusa」「先 draft 后 verify」「vllm bench spec」三条旧说法各给出 HEAD 事实与复核锚点，对照第 18 页。
5. **跑实验 1**（对照第 20–21 页）：同一探针跑 ngram 开 / 关各一轮，填出 TPOT、acceptance length 与负载类型三项，并用思考题的链条解释结果。

**使用约定**：所有行号按基线 `2f5d8a2b1` 核对（2026-11-25）；换基线后行号会漂移，按「文件 + 符号」重新定位而不是背数字。

---

## 相关文件

- [README 讲义](README.md) — 本讲的完整源码走读（与课件互为详略）
- [ppt-outline.md](ppt-outline.md) — 课件大纲
- [hands-on-exercise.md](hands-on-exercise.md) · [homework.md](homework.md) — 实验与作业
- [syllabus.md](syllabus.md) — 本讲阅读清单
- 课件「第7讲_投机解码.pptx」在本目录；逐页截图在 [assets/ppt/](assets/ppt/)

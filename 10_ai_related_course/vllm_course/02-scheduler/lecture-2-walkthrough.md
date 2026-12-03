# 第 2 讲图解教程：调度器——从 FIFO 到策略化（学生版）

> **元信息**：面向学生的自学与复习教材。素材为本讲课件全部 24 页的逐页截图（[assets/ppt/](assets/ppt/)），内容以 [README 讲义](README.md) 与 vLLM 基线 `2f5d8a2b1`（v0.34.1rc0-84）核对，课件行号核对日期 2026-11-25。课件文件「第 2 讲：调度器——从 FIFO 到策略化.pptx」在本目录（文件名含空格，请直接从目录打开）。行号文件缩写：正文里的 scheduler.py 指 `vllm/v1/core/sched/scheduler.py`；nano 侧写全路径（如 `nanovllm/engine/scheduler.py`）；request_queue.py / async_scheduler.py / output.py 同在 `vllm/v1/core/sched/` 下；core.py = `vllm/v1/engine/core.py`；config/scheduler.py = `vllm/config/scheduler.py`；config/vllm.py = `vllm/config/vllm.py`。
>
> **怎么用**：复习时先盖住讲解、自己回忆这一页在讲什么，再看截图与讲解对照；每页末尾的「掌握要点」是自测清单；第 22 页对应 [hands-on-exercise.md](hands-on-exercise.md) 的三个实验。

---

## 开场（第 1–2 页）

### 第 1 页：封面——调度器：从 FIFO 到策略化

![第 1 页](assets/ppt/slide-01.jpg)

封面把全讲压成一句核心问题：长短请求混着来，同一步的 batch 怎么拼，才不互相拖累？左下的对照卡给出两套调度器的起点差异：nano 是 waiting / running / swapped 三队列、互斥调度、首条才可分块；vLLM V1 是单一 running 列表加等待分流、无阶段、双预算、混合批。中间那句「如何消灭停摆」就是本讲的叙事线。页脚的基线信息（nano-vllm `b9dd55a` + vLLM `2f5d8a2b1`）标定了全讲行号的核对版本。

**掌握要点**：能说出 nano 与 V1 在「队列结构 / 阶段划分 / 分块范围」上的三点差异。

### 第 2 页：本讲核心问题与议程

![第 2 页](assets/ppt/slide-02.jpg)

四段议程各带页码与时长：nano 回顾（第 3–5 页）定位要消灭的对象，演进（第 6–9 页）看 V0 的折中与 V1 的删除，现状走读（第 10–21 页）按六个环节读源码，实验（第 22 页）用混合负载 TTFT 验证。右侧四项「完成本讲后，你应能」就是退出能力清单：解释「无阶段」调度模型、说清双预算与扣减点、调三个调度旋钮并说出预期影响、辨认 V0 教程的六类失效。

**掌握要点**：能复述四段议程各自回答的问题，并把四项退出能力当作课后自测清单。

---

## 第一部分：nano 回顾（第 3–5 页）

### 第 3 页：nano 互斥调度——本轮有 prefill，就直接 return

![第 3 页](assets/ppt/slide-03.jpg)

nano 调度器有三个锚点。`Scheduler.__init__`（`nanovllm/engine/scheduler.py:10-25`）维护 waiting / running / swapped 三队列，swapped 这条是先修课 fork 里亲手加的；prefill 分支（`nanovllm/engine/scheduler.py:40-62`）排出 prefill 后立即 return，本轮不再执行 swap-in 与 decode；decode 分支（`nanovllm/engine/scheduler.py:80-94`）每条 seq 前进一步，由 `BlockManager.can_append`（`nanovllm/engine/block_manager.py:107-108`）询问能否追加。

互斥的直观解释：一步要么读题（prefill）要么写答案（decode）。它是教学形态的合理简化，代价在下一页展开。

**掌握要点**：能画出 nano 三队列，并说出「本轮有 prefill 就 return」牺牲了什么。

### 第 4 页：你亲手写过的 break——只允许首条 seq 分块

![第 4 页](assets/ppt/slide-04.jpg)

`if remaining < num_tokens and scheduled_seqs: break`（`nanovllm/engine/scheduler.py:52-53`）是先修课的练习题。两个条件连起来读：新请求需要切块（remaining < num_tokens）且 batch 已有其他 seq（scheduled_seqs 非空）时，停止继续排入。这行代码真正保护的对象是已在 batch 里的请求：新 seq 只有在 batch 为空时才允许被切成 prefill chunk。

页面底部的思考题是通往 V1 的桥：**如果允许任意 seq 分块，调度器要删掉什么，又要补上什么？** 答案在第 12 页底部给出了：删掉「本轮有 prefill 就 return」的互斥分支和这条 break，补上每步的预算约束（双预算）与跨步的连续计数（`num_computed_tokens`），被切的请求留在队列里下一步接着排。

**掌握要点**：能逐项说出 break 的两个条件各判断什么，并回答「删掉什么、补上什么」。

### 第 5 页：互斥调度的代价——长 prefill 期间，decode 在本步停摆

![第 5 页](assets/ppt/slide-05.jpg)

时序图把互斥的代价画成两条时间线：长请求 L 的 prefill 占住 step 1–3，期间已有请求的 decode 完全空窗（TPOT 尖刺），waiting 里请求的 TTFT 同时延后；短请求 S 的 prefill 又把下一条的准入继续往后推。nano 的首 seq 分块缓解不了 waiting 里的短请求，它们仍要排队等长请求完整 prefill。

页面上的两处限定要留意：色块是教学示意，不构成实测结论；nano / V1 的短请求 TTFT 均值留空，由实验 1 的同负载数据填（第 14、22 页同口径，课件不预设性能倍数）。页脚给出两个测量指标的定义：TTFT 是首 token 延迟，TPOT 是相邻输出 token 间隔。

**掌握要点**：能解释「TTFT 换整批 TPOT」的含义，并说出为什么首 seq 分块保护不了 waiting 里的请求。

---

## 第二部分：演进（第 6–9 页）

### 第 6 页：V0 解决吞吐，却留下阶段、排序与抢占三组复杂度

![第 6 页](assets/ppt/slide-06.jpg)

V0 用三样东西换吞吐，每样都带进新的复杂度：prefill / decode 两条路径分开调度，两个队列两套逻辑；`Policy` 类每步对 waiting / running 重排优先级，可插拔但难测；`--preemption-mode` 在 recompute（重算）与 swap（换出）间二选一，抢占分支翻倍。右侧一句点透阶段化的问题：batch 被阶段概念主导，要混合两类工作必须重写调度表达，而不只是调大 batch。

副标题是本页立场：回头看 V0 不是背旧 API，而是看清 V1 删除了哪些模式。底栏点名三个已删除对象——`Policy`、`preemption_mode` 与 `vllm/core/` 目录，第 21 页集中对账。

**掌握要点**：能说出 V0 三组复杂度各是什么、分别被 V1 的什么设计取代。

### 第 7 页：V1 无阶段——请求不再贴 prefill / decode 阶段标签

![第 7 页](assets/ppt/slide-07.jpg)

本讲最重要的一段代码是 `schedule()` 开头的设计声明注释（scheduler.py:702-711）：调度器里没有 decoding phase 也没有 prefill phase，每个请求只有两个计数器——`num_computed_tokens`（已计算到哪里）与 `num_tokens_with_spec`（含 speculative tokens 的总量）。设计声明落到执行规则，就是页面中间那句：每一步 = 在预算内，给任意请求排任意一段 token。

由此同一个 batch 可以混合长 prompt 的 prefill chunk 与其他请求的 decode，「本轮是什么阶段」不再提前决定。背下这四行注释，后面六环节的所有设计都顺着它展开。

**掌握要点**：能默写两个计数器的名字与含义，并解释「无阶段」如何让混合批成立。

### 第 8 页：从 V0 到 V1——能力增加，同时删除一组旧抽象

![第 8 页](assets/ppt/slide-08.jpg)

左右两栏对照读。保留 / 新增三项：单一 running 列表（新请求经 waiting 准入，已在运行请求统一继续排）；抢占保留 recompute（KV 不够时释放 victim 并清零已计算位置）；async scheduling 默认自动开启（调度与模型执行 overlap，不兼容时显式报错）。删除三项：`Policy` 类（由 enum + 队列数据结构 + 两处 if 取代）；`preemption_mode` 与 swap 分支（当前调度器只走重算，offloading 留第 9 讲）；`vllm/core/` 旧路径（不要再用旧目录定位当前调度实现）。

记忆方法在副标题里：先记「一个列表、两类预算、一种重算」，再看等待分流与异步输出。

**掌握要点**：能配对「三项保留 / 新增」与「三项删除」，并说出每项删除的取代物。

### 第 9 页：Sarathi-Serve——把长 prefill 切片，与 decode 编入同一步

![第 9 页](assets/ppt/slide-09.jpg)

学术源头是 Sarathi-Serve（Agrawal et al., OSDI 2024，arXiv:2403.02310）的两个机制：chunked prefill 把长 prompt 按 token 预算切成多个计算块，长请求不必一次算完；stall-free scheduling 把 decode 与 prefill chunk 放入同一步，减少已有请求的生成停顿。示意图里一个混合批 = 长请求 L 的一个 prefill chunk + 请求 A/B/C 各 1 个 decode token，同一步执行，总 token 数受预算约束。

工程落点在底栏：`enable_chunked_prefill` 默认 True（config/scheduler.py:160-166）。论文提供思想来源，具体行为仍以当前 scheduler.py 为准——读论文与读代码的分工就在这里。

**掌握要点**：能说出 chunked prefill 与 stall-free 各解决什么，以及 vLLM 用哪个配置项承接。

---

## 第三部分：现状走读（第 10–21 页）

### 第 10 页：schedule() 行号地图——running → waiting → SchedulerOutput

![第 10 页](assets/ppt/slide-10.jpg)

全讲锚点页。`schedule()` 是约 1,116 行的单一函数（scheduler.py:700-1815），四段位置先背下来：701-775 初始化与局部状态；776-1037 先处理 running；1038-1669 再从 waiting 准入；1670-1815 收尾断言、构造输出。右侧伪代码把 1,116 行压成 6 行：预算就位 → running 循环（load_kv / clip / allocate）→ waiting 循环（allocate / admit）→ 返回 `SchedulerOutput`。

底部蓝框是「无阶段」在代码形态上的证据：没有 `_schedule_prefills()` / `_schedule_decode()` 这类子函数把阶段拆开，prefill chunk 与 decode 写进同一个 `num_scheduled_tokens` dict；`prefill_scheduled |= request.is_prefill_chunk` 就是混合批的直接证据。「无阶段」在代码形态上就是「没有分支」。

**掌握要点**：能背出四段行号区间，并说出「没有阶段子函数」这一形态如何印证无阶段设计。

### 第 11 页：双预算——两个局部变量，扣减点都在循环内

![第 11 页](assets/ppt/slide-11.jpg)

每步规模由两个局部变量约束（scheduler.py:728-734）：`token_budget` = `self.max_num_scheduled_tokens`，本步可排 token 总量；`input_budget` = `self.scheduler_config.max_num_batched_tokens`，本步输入 token 上限（spec decode 的 draft 槽位也从这里扣）。V1 没有 budget 类，旧教程「token budget 是一个对象」的说法失效（第 21 页第 6 条）。

扣减点都在循环内。running 侧循环条件在 `:775-776`，每排入一个请求同步扣减（`:989`）；waiting 侧预算通常耗尽即停止，唯一的例外是不占 running 槽位的异步 KV load（`:1073-1096`），扣减点 `:1619`。收尾断言（`:1671-1675`）兜底检查调度结果没有越过预算约束。默认值一行：`max_num_batched_tokens` 按硬件解析为 2048 / 8192 / 16384（arg_utils.py:3000-3033），`max_num_scheduled_tokens` 默认等于前者。

**掌握要点**：能说出两个预算各自约束什么、两个扣减点的行号，以及预算耗尽后 waiting 侧的唯一例外。

### 第 12 页：chunked prefill 切块——num_new_tokens 先被 min 截断

![第 12 页](assets/ppt/slide-12.jpg)

切块的核心一行：`num_new_tokens = min(num_new_tokens, token_budget, input_budget - draft_slots)`，running 内 `:824-842` 与 waiting 内 `:1346-1390` 两处生效。继续运行中的请求同样受剩余预算约束，本步装不下就取一段；新准入请求也先截断，长 prompt 不必等一个能容纳全量的步骤。下方三格图是同一条长请求 L 跨三个 step 的 chunk 1 / 2 / 3：被切的请求留在 running，下一步从计数器位置继续。

底栏一行是对第 4 页思考题的正式回答：从 nano 的「仅首条可分块」到 V1 的「任意请求都可分块」，删除 break，补上双预算与连续计数。

**掌握要点**：能写出 min 截断的三个操作数，并解释被切请求如何跨步续排。

### 第 13 页：long_prefill_token_threshold——限制单请求单步 prefill 量

![第 13 页](assets/ppt/slide-13.jpg)

这是最容易被误读的旋钮，顶栏蓝框给出正确定位：它是「单请求、单步」的 prefill 上限（scheduler.py:829-830），不是本步总预算，也不是拒绝长请求的阈值；生效条件是 chunked prefill 开启且请求数大于 1（`:757-774`，注释原话「nobody to starve」——只有一个请求时没有需要保护的别人，切块只会白白拖长它自己）。`_adaptive` 变体以 `input_budget // 请求总数` 做动态下限：请求越多，单个请求分到的输入预算越少，可借此观察公平性与延迟的变化。

左侧表格是实验 2 的三档设置（不是实验结果）：512 观察较小单步切片、2048 观察较大单步切片、100000 观察接近不受该阈值限制的行为。底栏是实验纪律：保持负载、硬件与其他配置一致，记录短请求 TTFT、长请求完成时间与抢占日志，不报孤立的「最优值」。

**掌握要点**：能纠正「超过阈值的长请求被拒绝」这类误读，并说出该旋钮的两个生效条件。

### 第 14 页：同负载时序对照——nano 留空窗，V1 把 decode 穿插进去（核心图）

![第 14 页](assets/ppt/slide-14.jpg)

本讲的物理验证页，对照条件先看副标题：同负载、同硬件、同采样配置；色块为教学示意，宽度不代表实测时长。上半 nano 行：step 1–2 长请求 L prefill、step 3–4 短请求 S prefill、step 5–6 才恢复 decode，已有请求的 decode 在 prefill 步骤停摆；下半 V1 行：每一步都是 L chunk + decode 的混合批，长请求跨步继续，已有请求持续获得 decode 槽位。

两条记录位留空（nano ____ ms / V1 ____ ms），由实验 1 填。读图纪律在右侧：读图时回答机制，不提前宣布数值；替换实测数据时要同时报告负载参数、样本数与波动。与第 5 页一样，本页是机制示意而非实测结论。

**掌握要点**：能对照两条时间线说出「空窗」与「穿插」的机制差异，并说明数据空位由哪个实验填。

### 第 15 页：抢占——allocate_slots 返回 None，触发重算式抢占

![第 15 页](assets/ppt/slide-15.jpg)

触发链三步：`allocate_slots()` 拿不到 KV 块返回 None（触发决策在 scheduler.py:896-975）→ 选择 victim 并调用 `_preempt_request`（`:1829-1876`）→ 释放 victim 的 KV，本步重新尝试分配。victim 状态被改写三处，都有行号锚点：释放 KV（`:1849`，回收本请求占用）、`num_computed_tokens = 0`（`:1854`，之后重新计算）、`num_preemptions += 1`（记录抢占次数，供日志与指标观察）。`allocate_slots` 内部的 KV 块分配细节留第 3 讲。

右侧红字清理旧说法：`--preemption-mode` 已删除，没有 swap 分支可选，KV offloading 留到第 9 讲。底部红框是本页结论：抢占不是暂停后继续，已算进度被清零，重新准入后按新请求全量重发。

**掌握要点**：能按顺序复述抢占触发链，并说出 victim 状态被改写的三处行号。

### 第 16 页：victim 选择与去向——被抢占者回到 waiting 队首

![第 16 页](assets/ppt/slide-16.jpg)

victim 选择看策略：FCFS 取 `self.running[-1]`，最新的请求先牺牲；PRIORITY 按 `(priority, arrival_time)` 选最大者。四件事连起来才是完整流程：① 选谁（`:915-921`）；② 回滚本步已算入的预算（scheduler.py:930-960，victim 若已计入本步，撤销相应计数与安排）；③ 连环抢占（`:967-969`，一次释放仍不能满足分配时，继续选择并抢占 victim，直到本步可继续或无法继续）；④ 去向——从 running 中移除，`waiting.prepend_request(request)`（`:1874`）插回等待队首而非队尾。

底部浅红框补上「插队」的准确含义：指回到等待队首；重新获得资源仍要经过 waiting 的准入与预算检查（`:1606-1613`，按新请求全量重发）。FCFS 下「最年轻先死、死了排最前」这对组合的公平性含义，课后作业会再遇到。

**掌握要点**：能按 ①→④ 复述抢占全流程，并纠正「被抢占者回队尾」的旧说法。

### 第 17 页：策略——枚举、队列结构与两处分支共同实现

![第 17 页](assets/ppt/slide-17.jpg)

V0 的 `Policy` 类没有对应物；优先级主要体现在等待准入与 victim 选择，不再由类每步重排 running。策略的实现拆成三样：`SchedulingPolicy` 枚举（FCFS / PRIORITY，request_queue.py:13-17）；`create_request_queue`（request_queue.py:200-207），FCFS 用 deque，PRIORITY 用按 `(priority, arrival_time, request_id)` 排序的堆；scheduler.py 里的两处分支——victim 选择（`:915-921`，FCFS 取 `running[-1]`，PRIORITY 按优先级与到达时间）与等待队列归并（`:2881-2893`，决定下一条等待请求从哪个队列、按什么顺序取出）。

CLI 入口是 `--scheduling-policy`，默认 `fcfs`。底部边界要划清：PRIORITY 下 running 内不做每步全量重排，不要把「有优先级」理解成「所有请求持续重新排序」。

**掌握要点**：能说出策略的三样实现（枚举 / 队列结构 / 两处 if）与各自行号，并说出 PRIORITY 不做的事。

### 第 18 页：四类等待状态——先分流，再由归并函数取下一条

![第 18 页](assets/ppt/slide-18.jpg)

「一条 waiting 队列」是简化说法。请求暂不能进入本步 running 时，经 `_enqueue_waiting_request`（scheduler.py:2824）按原因分流到四条队列：waiting（普通等待，按策略参与准入）、kv_holding_waiting（保留 KV 相关状态的等待分流）、async_kv_waiting（等待异步 KV load 完成）、deferred_waiting（本步延后的请求）。归并由 `_next_waiting_queue`（`:2881-2893`）完成，结合策略决定下一次先看哪里——这正是第 17 页说的「策略的两处 if」之一。

读图重点值得抄进笔记：「等待」是多个具体状态，不是一个无边界的池子；分流记录等待原因，归并决定取出顺序；四条队列出入口是当前实现的定位点，不应简化回 V0 的单一等待队列。

**掌握要点**：能列出四类等待状态各自的入队原因，并说出入口与归并函数的行号。

### 第 19 页：cache-aware admission——前缀命中可提前准入，也会改变公平性

![第 19 页](assets/ppt/slide-19.jpg)

配置在 config/scheduler.py:247-268，实现在 scheduler.py:2841，与第 3 讲 prefix caching 衔接。示意例子值得亲手推一遍：同一等待窗口内，A 先到达且前缀未命中，B 后到达但命中，C 后到达未命中；cache-aware admission window 让命中者在窗口内提前被考虑，可能的准入顺序变成 B → A → C，不再是单纯到达顺序。

同一件事从两个目标看会得到不同评价：缓存效率上，优先利用可复用前缀，减少重复 prefill 计算；调度公平性上，后到但命中的请求可能先走，先到达者的等待被拉长。prefix cache 不只省算力，还反过来影响调度公平性——nano 没有这个概念，先修课里前缀缓存只进算力账。实验 3 要在日志里找的正是它。

**掌握要点**：给定命中 / 未命中序列能推出准入顺序变化，并说出这个机制同时影响哪两个目标。

### 第 20 页：async scheduling——输出尚未返回，就用占位结果提前准备下一步

![第 20 页](assets/ppt/slide-20.jpg)

上下两条流水线是本页全部内容。同步串行：schedule t → execute t 并返回输出 → schedule t+1 → execute t+1，每步调度都要等上一步的真实输出；async overlap：schedule t+1 与 execute t 时间重叠，靠占位输出在采样结果未知时继续调度。右侧两句要点：两段时间重叠减少等待，不是省掉输出。

源码定位三行要背下来：`AsyncScheduler`（async_scheduler.py:10）只覆写 `_update_after_schedule`（`:18-62`），预填输出占位；overlap 真身在 EngineCore 的 `step_with_batch_queue`（core.py:746 起），默认深度 2；`config/vllm.py:1755-1794` 里 `async_scheduling=None` 自动解析为 True，不兼容场景显式报错。代价一行：被抢占后在途输出可能 stale，计数器是 `num_stale_output_tokens`（scheduler.py:1857-1868）。第 1 讲 busy loop 里「CPU 等 GPU 的间隔」，在这里被流水线填上。

**掌握要点**：能画出同步串行与 async overlap 两条流水线，并说出占位输出、承载机制与 stale 代价各自的代码位置。

### 第 21 页：文档对账——V0 教程的六类失效说法

![第 21 页](assets/ppt/slide-21.jpg)

六行对照表是识别旧教程的工具，每条都能回源码复核：两队列组织调度 → 单一 running 列表 + 四类等待分流（scheduler.py:250，无阶段注释 `:702-711`）；Policy 每步重排 → enum + 队列结构 + 两处 if；recompute / swap 可选（`--preemption-mode`）→ 当前调度器只有 recompute；抢占后去队尾 → `waiting.prepend_request` 插队首（`:1874`）；async 要显式打开 → 默认自动 True（config/vllm.py:1791），不兼容时报错；budget 是独立对象 → `schedule()` 内两个局部变量（`:729-730`）。

迁移原则在副标题：先找当前数据结构与函数，再判断旧教程是否还能指导改代码。底栏整句值得记：旧教程可以解释历史动机，但不能替代 `2f5d8a2b1` 上的源码核对。

**掌握要点**：六条失效说法都能配对「旧说法 → HEAD 事实 → 复核锚点」，这是课后自测与作业的直接素材。

---

## 第四部分：实验与收尾（第 22–23 页）

### 第 22 页：三组实验——混合负载、阈值扫描、日志定位

![第 22 页](assets/ppt/slide-22.jpg)

三组实验对应 [hands-on-exercise.md](hands-on-exercise.md)。实验 1 用 `mixed_load_probe.py` 制造长短交错负载，nano / V1 分别运行，固定硬件、负载序列与采样配置，记录短请求 TTFT 均值、P95 与长请求完成情况——表里的空位是课堂填写位，课件未提供实测结果，不得把示意当成测量数据。实验 2 依次设 threshold 512 / 2048 / 100000，其他条件不变。实验 3 零成本，在 DEBUG 日志里找出并标注：① chunked prefill ② 抢占 ③ cache-aware 准入 ④ async 配置解析。

实验 2 的思考题：**切片变小后，哪个指标改善，哪个指标可能付出代价？** 答：切片变小，单步里能排进更多 decode 槽位，短请求 TTFT / TPOT 改善；代价落在长请求一侧，它的 prefill 被拉到更多步才完成，长请求完成时间变晚，每步调度开销也随之增加。提交物三项：两组 TTFT 表、三档扫描结果与思考题、日志标注表（时间戳、请求 ID、对应源码位置）。

**掌握要点**：能复述三组实验各自的操作、记录项与提交物，并回答切片变小后的指标得失。

### 第 23 页：结课验收——能解释模型、调整旋钮，也能识别旧教程

![第 23 页](assets/ppt/slide-23.jpg)

离开课堂前的自测四件事，对应第 2 页的退出能力：用两个计数器解释「无阶段」模型；说清双预算、扣减点与切块连续性；调整 scheduling policy / threshold / async 并写出预期影响；识别第 21 页六类 V0 失效说法。课后作业两题见 [homework.md](homework.md)：源码对照题把 nano 改成任意 seq 可分块，列出需要补齐的状态与预算（第 4 页思考题的完整版）；决策备题为 Agent 长短混合负载选调度参数，写清依据、风险与观测指标。

收束句与预告各记一句：调度器每一步都在分配有限的 token 与 KV 资源，先后顺序只是决策的一部分；下一讲进入 `allocate_slots`，拆解 KV cache 的分配、复用与回收（offloading 留第 9 讲）。

**掌握要点**：四件自测事与两题作业能不看讲义复述，并说出下一讲要打开的函数。

---

## 附录（第 24 页）

### 第 24 页（备页）：nano 概念对照速查

![第 24 页](assets/ppt/slide-24.jpg)

答疑备页，按「旧机制 → 当前对应物 → 不能沿用之处」三栏读：nano 的 waiting → waiting + 三类分流队列，先问等待原因，再看 `_next_waiting_queue` 如何归并；swapped / swap → 当前调度器已删除，不要说换出仍可抢占，KV offloading 留第 9 讲；prefill 后 return → 无阶段混合批，prefill chunk 与 decode 可编入同一步 batch；首 seq 分块 break → 所有请求均可分块，由双预算和 min 截断控制、跨步继续；两层抢占决策 → 只有 recompute，清零 `num_computed_tokens`、回 waiting 队首。

底栏是通用方法论：新旧资料冲突时，先记录版本与 commit，再回到当前 scheduler.py 验证。

**掌握要点**：五行对照都能说出「旧机制 → 当前对应物 → 不能沿用之处」三点。

---

## 相关文件

- [README 讲义](README.md) — 本讲的完整源码走读（与课件互为详略）
- 课件「第 2 讲：调度器——从 FIFO 到策略化.pptx」在本目录；逐页截图在 [assets/ppt/](assets/ppt/)
- [ppt-outline.md](ppt-outline.md) — 课件大纲
- [hands-on-exercise.md](hands-on-exercise.md) · [homework.md](homework.md) — 实验与作业

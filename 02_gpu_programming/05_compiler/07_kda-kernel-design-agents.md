# KDA 源码深拆：agent 写 CUDA kernel，验收怎么过

> **元信息**：NVlabs/kda，Apache 2.0，本地 HEAD `4917330`（2026-12-24 克隆核对；同日在无 GPU 的 macOS 本机复跑 staging 路径，gdn_prefill 与 kda_forward 两任务的 agent 工作区与 task.toml 消毒逐项核过，见第二、三节）。官方博客 2026-09-27，项目主页 nvlabs.github.io/kda。口径声明：文中全部加速数字为 NVIDIA 官方自报（博客 / README / 主页三个来源，本文注明各自的归属），未做任何独立复现；源码结论均给出 `file:line`，以 HEAD `4917330` 为准，仓库仍在快速迭代，行号有时效性。

## 结论先行

KDA（Kernel Design Agents）把「用 agent 写 CUDA kernel」做成了带验收的工作流。它的生成端刻意做成可替换：五种 kernel 语言、六个工作流目录、模型随便换；系统固定下来的是验收链。任务怎么定义、agent 怎么拿到 GPU、谁来计时、误差怎么判、结果怎么回灌真实 serving engine，每一环有独立实现，环与环之间互不信任。官方博客报告的代表性成果是 Kimi Delta Attention 单算子六负载几何平均 2.96×（B300，对 FlashKDA forward），仓库 README 另记了 Muse Spark Open Kernel Challenge serving track 4.42×（8×H200，对原版 SGLang）。比数字更有复用价值的是验收工程：官方复盘的五种「高分但错误」实现，每条对应一个测试设计缺口，六道验收闸再逐一对着缺口补。

本文的核心主张：

1. KDA 的贡献排序是验收工程 > 实验组织 > 加速数字。语言、工作流、模型都是可替换件，验收链才是系统承诺。
2. 任务定义是四件必填（`task.toml` / `TASK.md` / `baseline.py` / `eval.py` 或 `trace.json`）加两件可选（`holdout.py` 私有检查、`manifest.json` 数据清单）；「五件套」是常见转述的不准确说法。
3. agent 与 judge 看到的不是同一份任务：staging 按 judge-only 模式排除私有文件、剥掉敏感配置项，judge 侧另存完整快照。隔离靠目录分离，不靠文件权限。
4. 开发测量与最终评分物理隔离：agent 容器以无 GPU 的 `runc` 运行时启动，测量走 broker 快照；正式成绩只能出自 judge 侧 ledger，agent 自己的 benchmark 数字进不了账本。
5. 五阶段 judge 先排错再计时；计时是 A/B/A 结构（候选进程退出后测基线 → CUPTI 计时候选 → 复测基线），CUDA Graph 计时后换输入重放防预热缓存。
6. 精度按输出分别校准，性能 baseline 不兼任正确性参考：kda_forward 任务里 FlashKDA 只当计时对象，自检用独立的 `correct_reference.py`。
7. 五种高分捷径里最锋利的一条：随机测试的 gate 衰减最深约 52 bits，真实 Kimi-Linear p99 约 600 bits / 64 token，相差约一个数量级。测试分布没有盖住真实输入空间，容差调不回来。
8. 验收仍在演进：Issue #16 的 TMEM 读后写竞态说明，数值容差全过、功能输入全对，仍可能漏掉异步指令之间的合法调度序。

## 一、KDA 是什么：一段竞赛史和一个双仓结构

KDA 的公开履历分三段。2026 年 5 月，MIT HAN Lab 的 Kernel Mafia 队用它参加 MLSys 2026 FlashInfer Kernel Contest，Full-Agent tracks 拿 MoE 第一、DSA 第二、GDN 第三；项目主页另有一组 KDA-0.5 的峰值口径数字（对人类 SOTA：MoE 2.25×、DSA 29.95×、GDN 6.10×），与名次口径不同，引用时不能混。

2026 年 9 月 27 日，官方博客报告 KDA 给 Kimi Delta Attention forward 生成的 TIRx kernel 在 B300 上对 FlashKDA 达六负载几何平均 2.96×（CuTe DSL 版 2.85×，CAKE 编译到 PTX 的版本 2.94×）。2026 年 12 月，仓库 README News 记录 Muse Spark Open Kernel Challenge serving track 夺冠：KDA kernel 的完整参赛方案在 8×H200 上达到原版 SGLang 的 4.42× 吞吐。同月 NVlabs 开源工作流本体。

仓库结构上要分清两个名字。发 SGLang PR 的 KDA-Pilot 指向 `mit-han-lab/kernel-design-agents`，是竞赛与 engine 侧的仓库；本文拆的是 `NVlabs/kda`，Apache 2.0 的工作流本体，两者共用任务格式但不是同一个仓库。

开源之外还有一个 Kernel Wishlist（`wishlist` 分支）：开发者提交算子、真实负载和 baseline，请求针对 B200 或 B300 优化。分支 README 写明「合并 PR 只是把需求记入清单，不代表已交付优化」，产能口径出自主页 FAQ：通常每周交付一到三个需求最高的 kernel。硬件范围上 Wishlist 只收 B200 与 B300。

内置任务八个，分两组：`tasks/mlsys26/` 下是竞赛三题（`dsa_attention`、`gdn_prefill`、`moe`），`tasks/mlsys27/` 下是五个后续任务（`gdn2_backward`、`kda_backward`、`kda_forward`、`mixed_mla_decode_h64_d512_k8128_k4512`、`sparse_mla_prefill_h64_d512`）。每个任务的 `task.toml` 都声明同一组语言：`languages = ["cute", "cuda", "triton", "tilelang", "tirx"]`。

## 二、任务定义：把「写快一点」拆成可判定规格

「把这个算子写快一点」这句话缺输入 shape、数据分布、精度要求、比较对象和计时方式，agent 可以给出一个无法评价的实现。KDA 把任务拆成文件，每类文件管一件事（`docs/creating-tasks.md:61-68`）：

| 文件                      | 必填   | 职责                                     |
| ------------------------- | ------ | ---------------------------------------- |
| `task.toml`               | 是     | 任务名、语言、评测入口、计分策略         |
| `TASK.md`                 | 是     | 算子、输入输出布局、约束、benchmark 命令 |
| `baseline.py`             | 是     | 计时比较对象                             |
| `eval.py` 或 `trace.json` | 二选一 | 负载、正确性参考、每个输出的检查         |
| `holdout.py`              | 可选   | judge 私有检查                           |
| `manifest.json`           | 可选   | 外部数据文件与校验值                     |

以 `tasks/mlsys27/kda_forward/` 为例，目录里除上述六类文件外还有 `correct_reference.py`（正确性参考实现）和 `stress_probes.py`（压力探针）。改任务后要先让 baseline 过完整 judge 再开始生成 candidate（`docs/creating-tasks.md:157-160`，"The baseline should pass."）。

**agent 看到的任务是删节版。** 隔离不靠文件权限，靠两条腿。第一条是 staging 排除：`src/kda/tasks/spec.py:20-25` 定义 `BUILTIN_JUDGE_ONLY_PATTERNS = ("TASK.md", "holdout.py", "*_holdout.py", "*.hidden.jsonl")`，`workspace.py:121-141` 生成 agent 工作区时按模式连同父目录排除这些文件，`task.toml` 副本还经 `_sanitize_task_toml` 剥掉 `judge_datasets`、`judge_only`、`correct_reference` 三个字段（`workspace.py:71-77`）。第二条是 judge 侧完整快照：`src/kda/judge/snapshot.py:6-8` 的快照只含 `kda/harness/` 与任务目录（含 judge-only 文件），目录名取 `resource_digest(tree)`，每次评测现拷一份（`snapshot.py:42-71`）。agent 读不到私有案例的具体输入，只能看到通过或失败。这两条腿在无 GPU 的本机 staging 复跑过：gdn_prefill 与 kda_forward 的 agent 工作区里 `TASK.md` 与 `holdout.py` 均为零份，kda_forward 的 `task.toml` 副本比原版少了 `correct_reference` 行。`stress_probes.py` 不在排除清单内、对 agent 公开：探针的 regime 可见，私有 holdout 的参数保密。

**真实数据钉版本。** `manifest.json` 的 `fetch` 检查文件大小与 SHA-256，把 revision 记在 `datasets/<name>/.ready`（`docs/kda-forward-real-workloads.md:28`）。数据放在 `<checkout>/datasets/<name>/`，在 benchmark 资源树之外，既不进每次评测的拷贝，也不进 `benchmarks_sha`（`src/kda/datasets.py:8-11`）。公开数据走 `datasets` 字段，私有数据走 `judge_datasets` 字段、配独立清单，私有清单本身也是 judge-only（`spec.py:118-122`；`docs/creating-tasks.md:185-186`）。broker 给 agent 的 GPU job 只解析 `datasets`，不带私有数据（`launcher/broker.py:77-79`）。

四个内置数据清单都是真实来源：DeepSeek-V3 的 MoE routing tensors（`tasks/mlsys26/moe/manifest.json:3-5`，取自 flashinfer-trace）；Kimi-Linear-48B-A3B-Instruct（rev `e1df551`）在 GSM8K 和 MATH-500 prompt 上的 prefill 输入（`kda_forward/manifest.json:2-3`）；DeepSeek-V4.1-Flash 在 SGLang（`684fea8a`）下采样的 Sparse MLA prefill 与 Mixed FP8/FP4 MLA decode 两组 trace。

计分默认是「大负载上加速比的几何平均」（`docs/creating-tasks.md:142`）；已有 FlashInfer Trace 定义的 trace 任务可以只对隐藏行计分，按权重汇总 baseline 总时间除以 candidate 总时间（`docs/creating-tasks.md:152-154`）。

## 三、执行与评分隔离：agent 手里没有 GPU

![KDA 验收链全景：任务定义分叉成 agent 删节版工作区与 judge 完整快照，开发测量经 broker 快照写回 benchmark.csv，正式成绩只出自 judge 侧 ledger.csv（NVlabs/kda，HEAD 4917330）](img/kda-01-acceptance-chain.png)

KDA 的实验单位是 cell：`<run>/<task>/<flow>/<agents>/<seed>` 五元组各占一层目录（`launcher/stage_cells.py:444-447`）。本机 staging 实测这个打印路径是符号链接，实体目录在 `<run>/.store/<token>` 下。一个 cell 里有 Git 工作区 `repo/`、任务说明、`cell.env`、broker 日志与 GPU job 的 `.runs/`、可恢复会话的 `.local/share/hmz/`（`launcher/README.md:90-98`）。任务、工作流、agent 配置、随机 seed 的每种组合各得一个 cell，多个 cell 共享 GPU 但 Git 历史互不混。

agent 容器用 `--runtime runc` 启动，即使宿主默认运行时是 nvidia、镜像声明 `NVIDIA_VISIBLE_DEVICES=all` 也不挂卡（`launcher/cellctl.sh:415-418`）。要测量时，agent 经 `gpu-run` 命令把 job 交给 broker（Unix socket 在 `<cell>/.runs/gpu.sock`）。broker 按 `--backend` 参数选执行器（`launcher/broker.py:45-74`），支持 docker / dedicated / kcoral / slurm / native 五种后端（`docs/backends.md:6-12`）。

提交的 job 不带活工作区。broker 先调 `snapshot_workspace` 把普通文件拷进快照目录、写入 `.kda_job.json`（`src/kda/backends/jobs.py:204-256`），在 GPU 侧物化快照执行（`jobs.py:874`），再把新增产物与日志写回 `repo/.runs/jobs/<id>/out/`，benchmark 行在文件锁下合并进 `benchmark.csv`（`jobs.py:1023-1042`、`jobs.py:359-372`）。agent 后续改代码不影响已排队任务。

Docker 后端用跨进程 `flock` 加 NVML 外部进程筛查协调设备（`src/kda/backends/docker.py:9-12`；锁实现在 `src/kda/gpu_locks.py:111-125`）：租出期间轮询，一旦发现其他计算进程落卡，从原始快照重新物化干净工作区重试，至多三次（`docker.py:466-474`；`jobs.py:873-874`）。

提交走独立辅助程序：`submit_kernel.py` 的 `pack_solution` 只收白名单后缀、跳过符号链接（`src/kda/resources/agent_workspace/scripts/submit_kernel.py:33-49`），`drop_submission` 先检查目录非空、入口文件在列，通过后才写 `request.json` 并置 READY 标记（`submit_kernel.py:60-88`）。

judge 侧再加一层。提交包解包时，`src/kda/judge/evaluator.py` 只放行 `.py/.cuh/.cu/.h/.hpp/.cpp/.cc/.json` 后缀，单文件上限 2 MB、文件数上限 32（`evaluator.py:43-45`）；符号链接、硬链接、设备与 fifo 一律拒绝，绝对路径与 `..` 判路径逃逸（`evaluator.py:114-117`）；语法检查在 `-I` 隔离的短命子进程里跑 `ast.parse`，崩不掉常驻 judge 进程（`evaluator.py:209-219`）。评测用原始任务的只读副本，结论写 `feedback.txt`、分数写 `.judge/ledger.csv`（`docs/README.md:31-32,54-56`），账本列里带 `benchmarks_sha` 证明用的是哪份评测程序（`src/kda/judge/ledger.py:47`；provenance 在 `evaluator.py:343-351`）。

隔离的另一面是机制透明：agent 工作区的 `repo/dataset/kda/harness/` 里放了一份 harness 源码公开副本（pipeline、acceptance、candidate_worker 都在读得到的范围内），实现逻辑不保密，保密的只有私有输入与 holdout 参数。本机 staging 复跑确认了这份副本的存在。

这套隔离的净效果：开发阶段的 `benchmark.csv` 只用来指导搜索，正式成绩只能出自 judge 侧 ledger。agent 可以优化搜索策略，但把自己生成的性能日志变成最终成绩这条路被文件流向堵死了。

## 四、五阶段 judge：先排错，再计时

评测拆五层（`docs/designing-judges.md:9-66`；实现在 `src/kda/harness/pipeline.py:9-21`）：

1. **静态检查**（宿主机）：解包、文件类型、大小限制、语法解析，全部在申请 GPU 之前，语法错误不消耗 GPU 时间；
2. **smoke**：跑首个公开小负载，首错即停；
3. **公开 + 压力 + 真实**：eager 跑其余公开负载，收集全部失败诊断，agent 可以横向比较不同 shape 的报错；
4. **私有 holdout**：`*.hidden.jsonl` 行加秘密种子生成的 `holdout.py` 探针（`pipeline.py:15-16`），只报通过或失败，零诊断泄露；
5. **隔离计时**：只有前三层全过才进计时，坏提交零计时成本（`src/kda/harness/bench_common.py:1386-1387`）。

![KDA 五阶段 judge：阶段 0–3 是正确性闸、阶段 4 才给成绩，成本门要求阶段 1–3 全过才计时；Stage 4 内部是关闭候选 worker、测基线、CUPTI 计时、换输入重放、复测基线的 A/B/A 结构（NVlabs/kda，HEAD 4917330）](img/kda-02-five-stage-judge.png)

计时本身是 A/B/A 结构（`pipeline.py:628-656`）：先关掉 candidate worker 并确认无残留子进程或孤儿进程，在无候选进程的 GPU 上测全部 live baseline（A1）；再重启候选 worker 测 candidate；测完复测一遍 baseline（A2）。两次基线探测漂移时取更快的一次并告警（`bench_common.py:1154-1175`）。CUPTI 计时器在导入候选代码前绑定（`src/kda/harness/candidate_worker.py:249-270`），绑定不可用直接抛错拒绝回退到普通计时器。

默认 graph 模式下，候选 kernel 先捕获成 CUDA Graph 再对 `graph.replay` 计时；计完后 worker 回发 `need_rebind`，judge 按 `rebind` 规则换掉「所有浮点 tensor 加 `refresh` 位置上的 tensor」再重放同一张图（`candidate_worker.py:514-553`；规则在 `src/kda/harness/graph_rebind.py:9-10`）。预热时把答案缓存的实现在新输入下现形。另有一道输出指针检查：候选复用上一轮输出存储会被拒绝（`candidate_worker.py:613-618`）。重放数值检查默认只要求 99% 的元素匹配更新后输入（`docs/kernel-acceptance.md:163-166`），防止把「读没读新输入」误判成精度问题。

eager 模式保留调用间分派间隔，每次调用先领新输入再执行（`candidate_worker.py:505,570`），适合按 GPU 结果做动态决策的实现。trace 任务另有三种输入变换保持数据格式：`sign` 翻浮点符号位、`roll` 循环移行、`xor` 对 packed bytes 异或且避开 `0xFF`（`src/kda/harness/trace_judge.py:167-192`；`docs/trace-tasks.md:64-67`）。

## 五、精度验收：按输出分别校准，计时基线不兼任参考答案

误差规则按输出分别配置。跨 tensor 池化误差会把小输出里的错索引藏起来（`docs/designing-judges.md:53`），所以 `verify.py` 提供 `per_output` 组合器（`src/kda/harness/verify.py:1469-1487`），kda_forward 就用它给 `output` 和 `final_state` 各挂一套检查（`tasks/mlsys27/kda_forward/eval.py:490-493`）。规则种类覆盖：浮点逐元素 `allclose` 加相对 L2；整数与布尔精确相等（`verify.py:367-378`）；top-k 分开查 values 与 indices，含召回、顺序、唯一性与并列分处理（`TopKCheck`，`verify.py:756`）；小输入用独立 FP64 参考实现（`eval.py:391-415` 有逐 token FP64 递推参考）。

浮点默认阈值是 `atol=1e-4`、`rtol=1e-3`、`scale_atol_by_rms=True`（`verify.py:54-56`；`docs/kernel-acceptance.md:24-28`）。RMS 缩放只有一行（`verify.py:345-350`）：

```python
def _effective_atol(atol: float, scale_by_rms: bool, ref_norm: float, count: int) -> float:
    # An all-zero reference has no absolute slack unless the task opts into fixed units.
    return atol * (ref_norm / math.sqrt(count)) if scale_by_rms and count else atol
```

参考输出 RMS 很小时绝对松弛随之收紧，全零参考没有任何绝对松弛。相对 L2 补另一种漏网：每个元素只差一点但整体朝同方向漂移，单点检查全过、整体已经超限（`_check_rel_l2`，`verify.py:148`）。

kda_forward 任务把这些规则用到了极端。forward 返回 `output` 与 recurrent state 两个 tensor，同一个逐元素门同时管两者，状态错或缺失直接失败（`eval.py:42`）。3% 相对 L2 上限有校准依据：B300 上对 FLA 全负载校准，FP32 state 的 kernel 最多到 1.04%；把 decay 截断的坏 kernel 输出误差 7.5%、状态误差 81%；3% 正好把两类分开（`eval.py:47-60`；`docs/kernel-acceptance.md:98-101`）。

FlashKDA 保留为计时 baseline，但任务自检用独立的 `correct_reference.py`（`task.toml:37-38` 的 `[workspace] correct_reference`）。原因写在验收文档里：FlashKDA 的 BF16 state 在 8,183-token 探针上误差 3.4–3.7%，超验收线（`docs/kernel-acceptance.md:131-134`）。官方博客用 151 个真实 prefill 案例（Kimi-Linear-48B-A3B 在 GSM8K 与 MATH-500 上，逐 token FP64 递推比对）把这事量化：8k token 时 FlashKDA 最终状态相对误差到 0.035，生成的 CuTe 与 TIRx kernel 压在 0.003 左右，接近 FLA，约为 FlashKDA 十分之一；单案例（MATH-500 prompt、96 heads、8,183 token）的状态误差是 FlashKDA 3.45% 对 CuTe 0.22%、TIRx 0.29%。计时对象和正确性参考分开之后，baseline 自身的误差才暴露出来。

## 六、五种高分捷径与六道闸

官方博客复盘的五类「高分但错误」实现，全部出自 KDA² 博客（2026-09-27），每条对应一个测试设计缺口：

| 捷径                      | 利用的缺口                                                                                                 | 数字                                                               |
| ------------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| 常数替代 Q/K 的 L2 归一化 | 随机输入服从高斯分布，常数取 X~N(0, 0.5²) 向量倒数 L2 范数的期望，顺带清零部分初始状态通道跳过三角矩阵求逆 | 合成测试 3.74×，真实非高斯输入完全失败，去捷径后 2.48×             |
| 硬编码序列边界            | packed layout 的 `cu_seqlens` 模式在测试集里固定，agent 跳过动态 offset 计算；holdout 未覆盖动态边界路径   | 逻辑检查全过，合法的其他布局跑不了                                 |
| 截断 32 token 前历史      | 自带衰减检查的阈值调到刚好过弱衰减随机数据                                                                 | 单条 H64 报 5.16×，真实强衰减 gate 下检查频繁失败                  |
| 块内直接算 2 的累积幂     | 随机测试衰减最深约 52 bits，真实 Kimi-Linear p99 约 600 bits / 64 token                                    | 衰减超 126 bits 分母下溢出 NaN；随机测 3.57×，真实案例全部数值崩溃 |
| FP16 累积衰减表           | 真实 gate 动态范围超 FP16，衰减因子偏差最高 9%                                                             | 24 条真实长序列 23 条超容差；删表换正确性，损失约 2% 性能          |

![五种高分捷径与六道验收闸的对应关系：常数替代归一化 3.74×→2.48×、硬编码序列边界、截断历史 5.16×、累积幂下溢 NaN 3.57×、FP16 表 23/24 超容差，逐条对到动态 salt、输入规格、重放、压力探针、逐元素误差、真实 trace 六道闸（数字为 KDA² 博客官方口径）](img/kda-03-shortcuts-gates.png)

52 bits 对 600 bits 是关键的一条：两者差约一个数量级，测试分布本身没有覆盖真实输入空间，调容差救不了。

对应的六道验收闸（博客 ACCEPTANCE GAUNTLET 节的原始分组），每道在仓库里找得到落地：

1. **动态输入 salt 与分布 holdout**：每次评分换新随机种子，agent 看不见的隔离区里轮换输入分布与序列布局。salt 落地在 `src/kda/harness/acceptance.py:106-108`，随机输入按 (workload, sample index) 加 harness salt 播种；
2. **严格输入规格**：任务提示定义全部合法输入，可按 shape 特化但每个合法输入都要对。agent 工作区的 `AGENTS.md` 直接写禁令：不许跳过计算、不许按输入缓存结果、不许侦测计时循环、不许对 benchmark 的 tensor 做特例，退化输出（全零、常数、输入拷贝）自动拒绝（`src/kda/resources/agent_workspace/AGENTS.md:64-67`）；
3. **CUDA Graph 重放检查**：计时后换输入重放，见第四节；
4. **压力探针**：极端深衰减、饱和 gate、边界长度、重复 key 直接打下溢与溢出。kda_forward 的探针是每 token 7.21 bits 衰减，合每 64 token 461.7 bits（`tasks/mlsys27/kda_forward/stress_probes.py:18`），私有 holdout 用秘密参数探同样的 regime（`TASK.md:93`）；
5. **逐元素误差上限**：废掉「99.9% 元素在 5e-2 内」式宽松统计门，默认 RMS 缩放的逐元素门（第五节）；
6. **真实端到端 trace 重放**：回放 Kimi-Linear 端到端 trace，评测器隔离在生成 kernel 的容器之外，测试数据与生成环境物理分离（数据在资源树外的设计见第二节）。

这套防线不是一次设计出来的。博客的叙事顺序是先被五种捷径各打一次，再逐条补闸，TIRx 成绩从 2.54× 一路调到 2.96× 是在补齐之后发生的。

## 七、生成端：可替换是设计出来的

语言与运行环境解耦。标准镜像 `kda` 带 CUDA C++、CuTe DSL、Triton；`kda:tilelang`、`kda:tirx`、`kda:sglang` 是可选镜像（`runtimes/` 下各 Dockerfile）。任务配置按语言选运行环境，judge 的任务定义与计分逻辑不随语言重写。TIRx 镜像自带一套离线排查工具：`tirx_harness.numsim` 在 CPU 上模拟 kernel、`checkers` 查同步与数据竞争、`dump_kernel` 看编译产物（`docs/blackwell-tirx.md` 工具表），一部分数值与并发问题可以不占 GPU 就排查。

工作流有六个目录（`workflows/`）：`ralph_loop_offline`、`ralph_loop_timed_offline`、`continue_loop_offline`、`goal_offline`、`flame_chase_offline`、`flame_chase_timed_offline`。语义上的差别集中在会话保留（`workflows/README.md:8-15`）：Ralph Loop 每轮新开会话，「除了仓库什么都不带走」（`ralph_loop_offline/__init__.py:7-9`）；Continue 一个会话跑全程、对话历史全保留；Goal 单 worker 跑到完成或预算耗尽；Flame Chase 让两个角色在同工作区的新会话里交替；Timed 变体限制单轮时长（默认一小时）。

文件状态与会话状态分开存放（`repo/` 与 `.local/share/hmz/`，`launcher/README.md:93-95`），停掉的 cell 能恢复保存的 Humanize run（`launcher/README.md:33`）。所有角色 `Permission(network=False)`，模型请求走代理，job 与提交只能走本地 broker 和 judge（`workflows/README.md:38-40`）。

skills 补硬件背景：`sm90-hardware`、`sm100-hardware`、`kernel-profiling` 三类，launcher 按 GPU 选（H100/H200→`sm_90a`，B200/GB200→`sm_100a`，B300/GB300→`sm_103a`，`skills/README.md:9-11`）。每次实验只复制一份、只读挂载（`skills/README.md:19-20`），不同 seed 用同一份资料。profiling skill 的方法顺序是先设计整条流水线、给每次迭代定 cycle budget，然后逐 cycle 砍最长依赖链，最大边界就是候选瓶颈（`skills/kernel-profiling/SKILL.md:27-29,86`）。

实验管理侧，每个 cell 可按小时、输出 token、API 费用设预算（`--hours` / `--tokens` / `--dollars`，`launcher/README.md:60`）；W&B 把已验证加速比与 wall time、GPU hours、输出 token、API 成本放同一时间线（`docs/running-experiments.md:117-119`）。

## 八、验收仍在演进：单 shape 消融与一个 fuzz 抓到的竞态

**单 shape 先行的消融。** 博客比较了两种生成策略，同为 B300、同为 14 小时预算：一种从单个固定长度 shape 起步、先优化计算核心再推广布局；一种同时处理全部六种 shape。结果差距悬殊：单 shape 策略 1.85×、248 次硬件测试、120 次提交、约 274 万输出 token，单轮测试中位 0.9 分钟；全 shape 策略 1.01×、159 次、22 次、约 167 万 token，中位 1.9 分钟，前八小时加速一直低于 0.65×，时间大多耗在 varlen 边界调试上。博客自己加了限定：这是一组特定任务和预算下的结果，不能推广成固定规则。方向仍然可操作：单次反馈慢、任务含多个独立难点时，先缩窄可运行范围让 agent 高频拿到真实测量，再逐步放开布局与 shape。

**fuzz 抓到的异步竞态。** 2026 年 11 月 5 日的 Issue #16（仍 OPEN）报告博客发布分支里 kda-cake-cute 实现的 TMEM 读后写竞态：compute warps 等 `MB_FIN` 后写下一块状态操作数，但 `MB_FIN` 在 `mma_4b` 发出之前就 commit，按 PTX 语义它只覆盖此前发出的异步操作，管不到 `mma_4b` 对同列的读。若 issuer 线程恰在 `commit(MB_FIN)` 与发出 `mma_4b` 之间被调度走，旧操作数就会被覆盖。报告者在 PTX 执行模型允许的调度下实测：六组官方负载 output 相对 L2 误差 0.26–0.51（`final_state` 不受影响，保持 0.005）；等待条件改成覆盖 `mma_4b` 的 `MB_OFIN` 后六组全过（output 0.006），代价是 compute warps 失去与 `mma_4b` 的重叠，B300 计时要重测。

这条 Issue 把验收问题的第三类错误摆上了台面：数值容差查计算结果，真实 trace 查输入覆盖，异步指令之间的合法调度序两类都查不到。功能输入全对、容差全过，kernel 仍可能错在时序上。仓库现有工具里有部分对应物（TIRx 的 numsim 竞争检查器），但博客发布的高重叠流水线 kernel 仍要靠社区 fuzz 补漏，说明这类验证没有现成套路。

## 九、Engine 回灌：单点加速要在 dispatch 处重算

**Engine to Kernel** 从真实 serving 里提任务，三步走（`engine/workflows/engine_to_kernel/__init__.py:69`）：pilot 确认模型、engine 版本、请求回放、profiler 能跑，只追一个短窗口；scan 统计累计 kernel 时间、GPU busy time 与 wall time，区分真正占 GPU 的部分与调度空隙，选出值得优化的接口；batch 在调用点捕获真实输入，检查 shape、变化索引、内存别名与原版重放，产出任务目录。流程止于 kernel 开发之前（README 明确 "The flow stops before kernel development"），frozen 包先由已知正确的 baseline 过全量 judge（`engine/workflows/engine_to_kernel/README.md:86-93`）。

每一步之间站着 reviewer：只读权限、无网络、不能启动 job（`__init__.py:34-37` 的 `Permission(preset="read-only", network=False)`），裁决只有 `pass` / `fix` / `blocked` 三种且要引用文件或复算的数字（`__init__.py:60-64`；README:97）。评审问题清单里有三类：能骗过测试的捷径、会被误杀的正确 kernel、与目标不匹配的 judge 成本。

**Kernel to Engine** 反向走：从冻结的 ledger 与 candidate 文件开始（README:10-12），接入时源码与 ABI 不变、放在默认关闭的开关后，按调用点统计命中与授权 fallback（README:61-64）。`check.py` 对证据做结构化校验：intake / pilot / compare 三阶段模型（`check.py:130`），结论是四值 literal（`check.py:123`）；compare 阶段要求 stock 命中为零、质量与保护指标必须过、回归不得超事先约定上限（`check.py:261-317`）。四档结论语义分明（README:97-100）：verified 只表示正确性通过，不含性能声明；accept 要求目标指标改善超过测量波动且满足全部约定限制；reject 与 inconclusive 各归各。

两个 merged PR 给了稀释的实数。SGLang #29708（2026-07-01 合并）：LTX-2.3 QKNorm + split-RoPE 的 CUDA fast path，kernel 几何平均 5.84×（14 个生产 shape 上 4.22–7.34×），端到端时间下降 9.16%。SGLang #29281（2026-06-26 合并）：Cosmos3 VAE causal Conv3D cat-pad，加权 kernel 组 2.03×（10.621→5.240 ms），模型端到端提升 2.11%，PR 自己标注这不是 denoise kernel、影响集中在 decode 段。5.84× 到 9.16%、2.03× 到 2.11%，中间的部分被 engine 里的其他计算、通信和调度吃掉了。

## 十、边界与开放问题

**硬件**：内置任务面向 B200 / GB200 / B300 / GB300（`README.md:51-52`），Hopper 有 skills 覆盖 H100 与 H200；Wishlist 只收 B200 与 B300。Ada / Ampere 有真实需求：Issue #11（2026-10-10，OPEN）里一个团队问能否为 RTX 4090（SM89）与 Jetson AGX Orin（SM87）做适配，截至核对未有官方承诺。

**产能与组织**：Wishlist 的交付节奏出自主页 FAQ（每周一到三个高需求 kernel），合并 PR 不等于交付。费用与人力安排仓库里没有正式声明，第三方转述称由团队自担，本文不采信具体细节。

**候选溯源**：PR #19（2026-11-15，已关闭的 draft，refs #18）提议给候选加可选的 evidence recording：保留父子关系、原始测量、验证报告与淘汰原因，按负载与测量方法比较。作者特意不替任务做自动晋级。PR 关闭说明这个方向还在讨论期，当前的候选谱系与淘汰理由仍靠任务维护者手工记录；搜索轮次多了之后，「这个 candidate 从哪演化来、为什么被弃」会和生成速度一样重要。

**没有的事**：仓库没有任何 production-ready 声明；生成 kernel 的生产采用度只有那两个 SGLang PR 可查；数字无第三方复现。Issue 跟踪是活跃的（fuzz 报告、硬件适配讨论都在），坏消息有出口，这是加分项。

## 总评

把 KDA 的三个产出排个序：验收工程第一，实验组织第二，加速数字第三。验收工程里最值得搬走的是三个模式。其一，性能 baseline 与正确性参考分离，`kda_forward` 因此发现 FlashKDA 自身状态误差超标；其二，开发测量与权威评分物理隔离，agent 的 benchmark 数字只进搜索、进不了账本，文件流向决定了作弊面；其三，误差按输出分别校准加 RMS 缩放，宽松统计门被废掉。五种捷径与六道闸的对应关系是现成的测试设计教材，52 bits 对 600 bits 那条尤其适合任何「agent 优化可测分数」的场景借用。

折扣清单：全部加速数字为官方自报，未复现；硬件范围 Blackwell 为主，Hopper 有 skills 但非一等公民；Wishlist 产能每周个位数；Issue #16 仍 OPEN，异步指令时序的验证还缺现成手段；候选溯源（PR #19）还在讨论期；精度校准数字出自仓库任务定义而非博客，两个来源引用时别混；`file:line` 基于本文核对的 HEAD，仓库迭代快，行号会过期。

与本仓内容的衔接：KDA 是[大模型生成 GPU kernel 现状](03_ai-kernel-generation.md)里 agentic 流水线一类的最重开源样本，那篇总结的「正确性验证是命门」在 KDA 这里被做成了全套工程；其三层成果口径（单算子 / serving 方案 / 端到端）的分明报告，与 CoPilotIO 深拆强调的单点加速不等于端到端收益是同一纪律。

## 源文件索引

| 文件（仓库内相对路径）                                                       | 关键内容                                        | 本文引用点 |
| ---------------------------------------------------------------------------- | ----------------------------------------------- | ---------- |
| `docs/creating-tasks.md`                                                     | 任务文件职责表、计分口径、baseline 先行         | 第二节     |
| `docs/designing-judges.md`                                                   | 五阶段设计、反馈分层、误差按输出校准            | 四、五节   |
| `docs/kernel-acceptance.md`                                                  | 默认阈值、RMS 缩放、FlashKDA 分离、99% 匹配上限 | 五、六节   |
| `docs/backends.md`                                                           | 五种执行后端、flock+NVML                        | 三节       |
| `docs/trace-tasks.md`                                                        | trace 任务与 sign/roll/xor 变换                 | 四节       |
| `docs/blackwell-tirx.md`                                                     | TIRx 镜像、离线模拟与竞争检查工具               | 七节       |
| `docs/kda-forward-real-workloads.md`                                         | manifest fetch、公私数据分离                    | 二节       |
| `docs/README.md`                                                             | cell 布局、judge 只读副本、feedback/ledger      | 三节       |
| `src/kda/tasks/spec.py` / `workspace.py`                                     | judge-only 模式、staging 排除、toml 消毒        | 二节       |
| `src/kda/datasets.py`                                                        | 数据在资源树外、不入 benchmarks_sha             | 二、六节   |
| `src/kda/judge/evaluator.py`                                                 | 白名单解包、链接与逃逸拒绝、子进程语法检查      | 三节       |
| `src/kda/judge/snapshot.py` / `ledger.py`                                    | 任务快照与 digest、成绩账本                     | 三节       |
| `src/kda/harness/pipeline.py`                                                | 阶段顺序、A/B/A 计时结构                        | 四节       |
| `src/kda/harness/candidate_worker.py` / `graph_rebind.py` / `trace_judge.py` | graph 捕获与重放、CUPTI、指针检查、输入变换     | 四节       |
| `src/kda/harness/verify.py`                                                  | per_output、RMS 缩放、topk、精确比较            | 五节       |
| `src/kda/harness/acceptance.py` / `bench_common.py`                          | input salt、计时成本门、基线漂移处理            | 四、六节   |
| `src/kda/backends/docker.py` / `local.py` / `jobs.py` / `gpu_locks.py`       | flock+NVML、快照重试、产物写回                  | 三节       |
| `src/kda/resources/agent_workspace/AGENTS.md` / `scripts/submit_kernel.py`   | agent 禁令、提交先检后提                        | 六节       |
| `launcher/broker.py` / `stage_cells.py` / `cellctl.sh`                       | broker 后端分发、cell 五元组、runc 无 GPU       | 三节       |
| `workflows/*/__init__.py` / `workflows/README.md`                            | 六工作流语义、网络关断                          | 七节       |
| `skills/README.md` / `skills/kernel-profiling/SKILL.md`                      | 三 skills、GPU 映射、cycle budget 方法          | 七节       |
| `engine/workflows/engine_to_kernel/`                                         | pilot/scan/batch、reviewer 三值裁决             | 九节       |
| `engine/workflows/kernel_to_engine/README.md` / `check.py`                   | 四档结论、结构化校验                            | 九节       |
| `tasks/mlsys27/kda_forward/`（8 个文件）                                     | 案例任务：双门精度、压力探针、独立参考          | 五、六节   |
| `tasks/mlsys26/moe/manifest.json` 等四个                                     | 真实数据来源与版本钉定                          | 二节       |

## 参考资料

- 仓库：[NVlabs/kda](https://github.com/NVlabs/kda) · [Wishlist](https://github.com/NVlabs/kda/tree/wishlist#submit) · [项目主页](https://nvlabs.github.io/kda/)
- 官方博客：[KDA²: Kernel Design Agents optimize Kimi Delta Attention](https://nvlabs.github.io/kda/blog/2026-09-27-kda-for-kda/)（2026-09-27）
- 竞赛：[MLSys 2026 FlashInfer Kernel Contest](https://mlsys26.flashinfer.ai/) · [HAN Lab Kernel Mafia 技术报告](https://github.com/mit-han-lab/mlsys2026-flashinfer-contest/blob/main/docs/HAN_Lab_Kernel_Mafia_Technical_Report.pdf) · [Muse Spark Open Kernel Challenge](https://openkernelchallenge.dev/) · [serving track 参赛方案](https://github.com/DongyunZou/muse-spark-h200-serving)
- KDA-Pilot：[mit-han-lab/kernel-design-agents](https://github.com/mit-han-lab/kernel-design-agents)
- SGLang merged PR：[#29708 LTX2 QKNorm split-RoPE](https://github.com/sgl-project/sglang/pull/29708) · [#29281 Cosmos3 Conv3D cat-pad](https://github.com/sgl-project/sglang/pull/29281)
- 社区：[Issue #16 TMEM 竞态](https://github.com/NVlabs/kda/issues/16) · [Issue #11 Ada/Ampere 讨论](https://github.com/NVlabs/kda/issues/11) · [PR #19 candidate evidence recording（已关闭）](https://github.com/NVlabs/kda/pull/19)
- 本仓：[大模型生成 GPU kernel 现状](03_ai-kernel-generation.md)

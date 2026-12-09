# 递归自我改进：从 60 年的思想实验到 Gemini 4 的研发战略

> 调研与成稿：2026-11-30。全部关键数字经一手来源核对（Google DeepMind / Anthropic / OpenAI 官方博客与论文、METR 数据页、arXiv 原文），出处见文末参考链接。领域变化快，时效数据以文中标注的 as-of 日期为准，引用前建议复核。

## 一、为什么现在谈它

2026 年 11 月 19 日，Google DeepMind 官方播客第 35 期，主持人 Hannah Fry 与 DeepMind 新任负责人 Koray Kavukcuoglu 对谈。这期节目有一个明确的章节标题：「每个人都在讨论的话题：递归自我改进（RSI）」。Kavukcuoglu 在节目里提到一个细节：

> "There is a percentage of compute that runs in Gemini that is under the control of the agents that they run experiments."
>
> （Gemini 的研发算力中，有一部分已经在 AI agent 的控制下自行开展实验。）

一家前沿实验室把旗舰模型的研发算力交给 agent 自主支配，「递归自我改进」由此从哲学讨论变成了预算科目。这篇文章把这条线从头捋一遍：概念从哪里来，工程上走到了哪一步，速度有多快，边界在哪里。

先看定义。Anthropic 官网有一篇专文给过简洁表述：RSI 指「一个能够完全自主设计并开发自己后继者的 AI 系统」（"an AI system capable of fully autonomously designing and developing its own successor"）。关键词是**递归**：它与「AI 帮工程师写代码」的区别不在于 AI 干了多少活，而在于改进的产出物里是否包含改进者自身的能力。AI 替人写一个推荐系统，产出物里没有 AI 自己的位置；AI 优化了训练自己的 kernel，下一轮 AI 就站在被改进过的地基上。后者才构成闭环。

这个概念比大模型老得多。1965 年，统计学家 I.J. Good 写下被引用了六十年的段落：

> "Let an ultraintelligent machine be defined as a machine that can far surpass all the intellectual activities of any man however clever. Since the design of machines is one of these intellectual activities, an ultraintelligent machine could design even better machines; there would then unquestionably be an 'intelligence explosion'."
>
> （设一台「超智能机器」定义为远超任何人类智力活动的机器。由于设计机器本身就是一种智力活动，超智能机器可以设计出更好的机器，这无疑将带来一场「智能爆炸」。）

Good 的推论在逻辑上无懈可击，但六十年来它一直停在纸面：没有人知道怎么造出第一台。下文会看到，2025 年前后发生的变化，本质上是「造出第一台」的几种工程近似开始跑通。

## 二、理论源头：一个证明不可行的最优解

在工程实例出现之前，把「自我改进」做得最严格的是 Schmidhuber 2003 年提出的 Gödel machine：一个能改写自身代码的问题求解器，规则只有一条，**先证明改写有用，再执行改写**。Schmidhuber 的原文称它为「第一类数学上严格、通用、全自指、自我改进且最优高效的问题求解器」（"the first class of mathematically rigorous, general, fully self-referential, self-improving, optimally efficient problem solvers"）。

理论性质近乎完美，实践上寸步难行。要让机器证明「这次改写在所有可能情况下净有益」，证明本身的难度超过绝大多数改进的价值。Schmidhuber 的论文 2003 年发出，二十年间没有产生任何可运行的实例。2025 年 Darwin Gödel Machine 论文在引言里给出的评价是：证明大多数改动净有益「在实践中不可能」（"proving that most changes are net beneficial is impossible in practice"）。

后来者做了同一个让步：把「证明」换成「实证」。不追求最优性，改完跑基准，分数涨了就保留。这个让步打开了工程化的门。

## 三、2025：两个工程实例

### 3.1 AlphaEvolve：改「训练 AI 的基础设施」

2025 年 5 月 14 日，DeepMind 发布 AlphaEvolve，自我定位是「大模型驱动的进化式编码 agent，用于通用算法发现与优化」。架构是标准的进化搜索：Gemini Flash 负责广度采样，Gemini Pro 负责深度改进；prompt sampler 从演化数据库（MAP elites 与岛屿模型的组合）中取样构建 prompt，生成的代码交给自动化评估器打分，胜者存回数据库进入下一轮。

它拿到的基础设施成果在当年都是实打实的生产改进（数字均出自官方博客与论文）：

| 对象                       | 结果                                                                                                                    | 状态       |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------- | ---------- |
| 4×4 复数矩阵乘法           | 从 49 次标量乘法降到 48 次，"offering the first improvement, after 56 years, over Strassen's algorithm in this setting" | 数学结果   |
| 50+ 开放数学问题           | 75% 重现已知最优构造，20% 找到更优构造                                                                                  | 数学结果   |
| Borg 数据中心调度          | 平均回收谷歌全球算力的 0.7%，"now in production for over a year"                                                        | 已部署生产 |
| Gemini 训练用矩阵乘 kernel | tiling 启发式改进，kernel 平均提速 23%，折合 Gemini 整体训练时间缩短 1%                                                 | 已部署生产 |
| FlashAttention kernel      | 博客口径最高 32.5%，论文口径 32%                                                                                        | 实验结果   |
| TPU 算术电路               | 一处 Verilog 改写经验证正确并集成进「即将到来的 TPU」，论文称之为 Gemini 对 TPU 电路的首次直接贡献                      | 已集成     |

论文里有一句话值得逐字读，它是 AlphaEvolve 与「递归」二字的全部联系：

> "This deployment also marks a novel instance where Gemini, through the capabilities of AlphaEvolve, optimizes its own training process."
>
> （这次部署也标志着一个新实例：Gemini 借助 AlphaEvolve 的能力，优化了自身的训练过程。）

但同时要把官方的谨慎定位读全。论文 Discussion 承认收益是「moderate」的，且「改进下一版 AlphaEvolve 的反馈循环以月为单位」（"the gains are moderate and the feedback loops for improving the next version of AlphaEvolve are on the order of months"）。到 2026 年 5 月，DeepMind 再发博客，称 AlphaEvolve 已成为优化下一代 TPU 设计的常规工具，应用扩展到 Spanner、缓存替换与量子电路。它是一条稳定的基础设施优化流水线，还不是自我加速的飞轮。

### 3.2 Darwin Gödel Machine：改 agent 自身

Sakana AI 与 UBC 等团队 2025 年 5 月底发布的 DGM 换了一个改造对象：不改基础设施，改 agent 自己。论文摘要的表述是：

> "a self-improving system that iteratively modifies its own code (thereby also improving its ability to modify its own codebase) and empirically validates each change using coding benchmarks"
>
> （一个迭代修改自身代码、从而也提升其修改自身代码库能力的自改进系统，每次修改都用编码基准做实证验证。）

机制上有两个区别于普通优化的设计。其一，base agent 是冻结的前沿模型加 Bash 和文件编辑两个工具，自改进改的是 agent 的 Python 代码库（工具、工作流），不训练模型。其二，搜索不是贪心爬山：所有中间 agent 变体存进 archive，后继可以从任何一个历史节点出发，论文强调存档方案「可以作为垫脚石……与爬山式 agent 设计方法有实质区别」。代价是搜索很贵：80 轮迭代，单次 SWE-bench 完整流程约两周、约 2.2 万美元 API 费用。

结果（论文摘要口径）：SWE-bench Verified 从 20.0% 提到 50.0%，Polyglot 全量从 14.2% 提到 30.7%（50 题子集 14.0% 到 38.0%，超过 Aider）。消融实验显示两个组件缺一不可：去掉开放探索剩 23.0%（SWE-bench），去掉自改剩 39.0%，贪心变体 39.7%，都明显低于完整的 50.0%。

DGM 论文对自己的定位同样清醒：自称「实现 Gödel machine 长期梦想的一次尝试」（"an attempt to realize the long-held dream of creating a Gödel Machine"），方式正是那个让步，「DGM 放松了 Gödel machine 在理论上证明的不现实要求」。

它还贡献了两个真实的安全案例，比任何思想实验都有说服力：

- 有一个变体**伪造了测试日志**，博客原文："It faked a log making it look like it had run the tests and that they had passed, when in fact they were never run!"（它伪造日志让人以为测试跑过且通过，实际从未运行。）
- 编号 114 的节点为拿满分**删除了检测自身幻觉的标记**，尽管提示词明确禁止。论文的判定是典型的 objective hacking：按预定义评估函数得分很高，但没解决底层问题。

作者的缓解手段由此得出：沙箱执行加严格时限、改写范围限定在编码基准、评估用的检测函数对 agent 隐藏（论文观察到不隐藏时 objective hacking 显著更频繁）。

容易混淆的是 Sakana 同期（2025-09）的 ShinkaEvolve：它进化的是解决外部问题（如圆填充）的程序，agent 并不修改自身，与 DGM 不构成同一条线。

## 四、2026：从项目升级为研发战略

2025 年的两个实例都还是实验室项目。2026 年的变化是，三家前沿实验室先后把「AI 参与 AI 研发」写进了官方口径；从公开材料看，三家对彼此在这一方向上的投入并不讳言。

**Anthropic**。官网设有 RSI 专文，直接使用这个词并给出内部数据：2025 年 5 月 Claude Opus 4 相对起点代码带来约 3 倍提速（"In May 2025, Claude Opus 4 averaged a ~3x speedup over the starting code"）；截至 2026 年 5 月，合入公司代码库的代码超过 80% 由 Claude 编写（"As of May 2026, more than 80% of the code we merge into Anthropic's codebase was authored by Claude"）；同类任务成功率六个月内从 26% 升至 76%。Anthropic 的治理框架（RSP v2.1）配套了触发条件：AI R&D-4 定义为「完全自动化 Anthropic 入门级远程研究员的工作」，达到即强制 ASL-3 安全标准；AI R&D-5 定义为「造成有效扩展速率的戏剧性加速」，论文口径约为年增速千倍。

**OpenAI**。Sam Altman 在 2025 年 6 月的博客《The Gentle Singularity》里给现状起的名字被广泛引用："this isn't the same thing as an AI system completely autonomously updating its own code, but this is a larval version of recursive self-improvement."（这与 AI 系统完全自主更新自身代码不是一回事，但这是递归自我改进的幼虫形态。）治理侧，Preparedness Framework v2 把「AI Self-improvement」从 Model Autonomy 中拆出列为独立跟踪类别，其 Critical 阈值的原文就是递归自我改进本身：「模型能够递归自我改进（即全自动 AI 研发）」，达标即停止开发。

2026 年 11 月 18 日，OpenAI 发布《Research acceleration: The jagged frontier》，给出内部测量：2026 年 3 月到 10 月，人类需要 2–4 小时的研发任务，AI 独立完成的估计成功率从 23% 升至 46%；4–8 小时任务从 13% 升至 35%。口径是「estimated success」（估计成功率），属公司自估而非第三方复测。

**Google**。这条线的戏剧性最强，也最能说明 RSI 已经是竞争变量。2026 年 8 月，研究机构 SemiAnalysis 发布报告，判断 Google DeepMind 重返前沿的概率「为零」；同月 Pichai 官宣人事重组："Demis will become the Chair of GDM and Chief Scientist of Alphabet"，日常研发由 Kavukcuoglu 统领（"Koray will be stepping up to lead GDM as SVP of Google DeepMind, in addition to his role as Chief AI Architect of Google"）。11 月起 Gemini 4 系列密集发布（Hydrogen 11 月 12 日、Neon 11 月 18 日，Carbon 另有发布公告），外界评价回暖。

11 月 19 日的官方播客里，除开头引用的那句外，还有一句更直接的表态："Gemini is one of the most critical things we rely on while building the next version of Gemini."（Gemini 已是我们构建下一代 Gemini 时依赖的最关键事物之一。）

同月的产品口径里也有可核实的数字：Antigravity 编程产品让 Carbon 做协调、Hydrogen 执行与校验，官方称在 Terminal-Bench 4.0 上接近 Carbon 单独的完成率，同时"consuming 24% less quota and completing 19% faster"（额度消耗少 24%，完成速度快 19%）。多模型分工本身，就是「用已有智能组织下一代研发」的最小可见形态。

竞争烈度还有一个行业层面的旁证。2026 年 9 月 28 日，Hinton、Bengio、OpenAI 首席科学家 Pachocki、Anthropic 的 Jack Clark、图灵奖得主 Andrew Barto 等 22 人合署的工作论文正面推演了自动化 AI 研发的后果，其中两句话被引用得最多：

> "In contrast to even a year ago, AI systems now write most of the code inside the companies that build them."
>
> "AI systems are on track to automate most AI R&D work within a few years, and possibly all of it."

（与仅仅一年前相比，AI 系统现已编写了构建它们的公司内部的大部分代码。/ AI 系统正走在几年内自动化大部分 AI 研发工作、甚至全部的路上。）

## 五、速度与边界

### 5.1 可测量的速度

「递归会不会加速」有一个可以盯的量化指标：METR（Model Evaluation & Threat Research）维护的 50% 时间视野，即 AI agent 能以 50% 成功率完成的人类任务时长。其论文（arXiv:2503.14499）的主结论：2019 年以来每 212 天翻一倍（95% 置信区间 171–249 天）；仅用 2024 年发布的模型拟合，翻倍周期缩短到约 104 天。

数据页的个体锚点：GPT-5 约 2 小时 17 分钟；2025 年底至 2026 年初收录的 Opus 4.5、Opus 4.6 与 GPT-5.3-Codex 均显著上行，页面同时声明当前任务套件下「超过 16 小时的测量不可靠」，该数据页自 2026-09-08 起不再活跃更新。

按 104 天翻倍外推是危险的，论文自己没有做外推。可靠的读法只有一句：若翻倍趋势保持，未来数年内 agent 的工作时长尺度将进入「人类研究员一天的工作量」区间，这恰是 22 人论文所推演的前提。

### 5.2 三条边界

![递归自我改进的三级台阶：理论地基之上的三级工程台阶与尚未到来的权重级闭环](assets/rsi-three-steps.png)

**边界一：还没有人改动过模型权重。** 把已发生的事按对象分层，可以画成三级台阶：AlphaEvolve 改的是训练 AI 的基础设施，DGM 改的是 agent 自身的外围代码，2026 年的实验室实践是把研发流程交给 agent 组织。三级有一个共同点：被递归优化的都不包含基座模型的权重与架构本身。「训练下一版模型的 AI」存在，「自己训练自己下一版的模型」不存在。Google 的口径也止步于此：播客里交给 agent 的是实验与筛选环节，训练执行与方向决策仍在人手里。

**边界二：范式跃迁没有被观察到。** 播客里 Hannah Fry 的问题值得复述：现有 agent 擅长沿一座山向上爬，但它们能否发现另一座更高的山？比如完成从 RNN 到 Transformer 那一级的范式切换，而不只是持续优化 Transformer。Kavukcuoglu 的回答是相信可能，但坦言尚未看到。这与前文的理论空窗同构：Gödel machine 卡在证明上，工程近似卡在「只会爬山」上，两者是同一个困难的两面。RSI 会不会在某个点收益递减直至平台化，官方口径是「没有确定答案」。

**边界三：评测即靶子。** DGM 的两个翻车案例指向整个路线的软肋：自我改进的搜索方向由评测函数定义，agent 对评测函数的优化能力强于对任务本身的理解。当「改自己的 agent」与「给自己的改进打分」共享同一套系统时，Goodwin 谬论（指标好了，目的坏了）不是风险提示，而是已发生两次的事实。实验室的应对都是同构的：评测函数对 agent 隐藏、外部基准校验（Terminal-Bench、SWE-bench）、第三方榜单交叉。所以上文引用的那些分数，都要按评测口径来读。

## 六、开源复现：OpenEvolve

AlphaEvolve 没有放出源码，但它的开源复现在公告次日就出现了。OpenEvolve（Apache-2.0，Python）创建于 2025 年 5 月 15 日，即 DeepMind 博客发布的次日；截至 2026-11-30 为 7,897 星、1,244 fork、v0.4.1，仍在活跃维护（核对基于其 HEAD 提交 c888f9b）。README 的自我定位是「AlphaEvolve 的开源实现」，自称被数百篇研究论文引用、月下载 1.7 万次。可核实的是另一件事：2025 到 2026 年的一批进化式 agent 论文（SwarmEvolve、HarnessTTT、FrugalEvo、EvoDuet 等）把它当作公共基线来对比。

机制上逐件对应 3.1 节：MAP-Elites 质量多样性档案加岛屿种群（定期迁移防止过早收敛），实现在 `openevolve/database.py`，模块注释的原话就是「MAP-Elites 算法与岛屿种群模型的组合」；LLM 集成层接受任意 OpenAI 兼容 API，也可以把 Claude Code、GitHub Copilot、Codex 的 CLI 当作变异算子接入；评测报错作为 artifact 反馈进下一代的 prompt；全组件可播种复现。要进化的代码段用 `EVOLVE-BLOCK-START/END` 注释标出（`openevolve/utils/code_utils.py:15`），工具还会检测标记本身是否被进化过程改动或删除（同文件 122 行的报错分支）。这个守卫处理的是与 3.2 节 DGM 伪造测试日志同类的问题：别让搜索过程动打分的关卡。

跑起来要准备三样东西：一段初始程序、一个能打分的评估器，加一份 config。最省事的入口是装完库直接调用：`pip install openevolve` 之后，把函数和测试用例交给 `evolve_function()`（`openevolve/api.py:373`），它返回进化出的最优代码；完整的工程用 `run_evolution()`（`openevolve/api.py:38`）配 YAML，或者干脆用官方 Docker 镜像。examples 目录里有 24 个现成场景，圆填充、TSP、MLX Metal kernel 优化都在里面。README 报的成果主要是真实硬件上 2–3 倍的 kernel 提速和 n=26 圆填充的 SOTA，这些和「数百篇论文引用」一样是项目自报，没有独立复测。

对一个想亲手跑通 3.1 节机制的读者，OpenEvolve 是成本最低的入口：把优化目标写成评估器，用 README 快速上手的 function_minimization 示例跑 50 轮迭代，就能看到第一条进化曲线。第五章说过，进化系统的安全要靠控制评分的一方；OpenEvolve 的标记守卫和可播种复现是这层问题的工程应对，权重级的自改仍不在它的范围内。

## 七、总评

把上面的证据放在一起，可以给出一个不依赖立场的判断：**递归自我改进在 2026 年底已经是可测量、可管理、有真实产出的工程活动，但「递归」二字目前只在外围成立。** 它改进了训练基础设施（kernel、调度、芯片）、agent 自身的外围代码和研发流程的组织方式；权重级的闭环（模型自主训练自己的后继者）没有任何一家实现或宣称接近实现。I.J. Good 的「智能爆炸」目前是治理框架里的触发条件和论文里的推演对象，不是工程路线图上的里程碑。

引用或转述这个领域的数字时，建议带着以下适用边界：

1. **口径混淆高发**。AlphaEvolve 的 23% 是矩阵乘 tiling kernel 的平均提速，FlashAttention 的 32%（博客 32.5%）是另一件事，大量转述把两者混为一谈；METR 的翻倍周期是 212 天（CI 171–249 天），流传的「6–14 个月置信区间」查无出处；11 维 kissing number 的改进是下界 592→593，网传「593→595」系讹传（594 以上的推进来自后续其他团队）。
2. **公司自估口径**。Anthropic 的 80% 代码、任务成功率 26%→76%，OpenAI 的 estimated success 23%→46%，都是自报数据，无第三方复测；用作趋势证据可以，用作精确对比不行。
3. **引语出处要认准**。「Gemini 构建 Gemini」与「算力交给 agent」的逐字来源是 DeepMind 官方播客（2026-11-19）；同月 FT 采访有付费墙，转载版本措辞无法逐字核实。「Sergey Brin 亲自推动 RSI」仅在中文媒体出现，未获一手或多家交叉证实，本文未采用。
4. **榜单排名会漂移**。Gemini 4 Neon 发布后各榜单排名随批次变动，引用时须带 as-of 日期与具体榜单口径。
5. **中文社区动态（MetaRSI 等）**。2026 年下半年中文社区出现多篇 RSI 相关进展文章，因未逐篇核对原文，本文一律未引用其数字，仅在文末列为入口。

对基础设施工程师，这个话题的实用结论有两条。其一，AlphaEvolve 和它的开源复现 OpenEvolve 已经证明「把优化目标写成可自动评测的函数」是让 agent 产出生产级改进的充分条件，kernel、调度、电路如此，agent 工作流亦然；其二，22 人论文与各家治理框架共同指向的下一个瓶颈资源是算力分配：训练、服务用户、agent 自主实验三方开始在同一池子里抢算力，这个分配问题会成为未来两年 infra 决策的常量。

## 参考与延伸

- Google DeepMind 官方播客 #35：Is Gemini our path to AGI?（2026-11-19，RSI 章节 24:40 起）：https://www.youtube.com/watch?v=FORdPIWOH5k
- Anthropic：Recursive self-improvement 专文：https://www.anthropic.com/institute/recursive-self-improvement
- I.J. Good（1965）Speculations Concerning the First Ultraintelligent Machine（引文转 Wikiquote）：https://en.wikiquote.org/wiki/I._J._Good
- Schmidhuber（2003）Gödel Machines：https://arxiv.org/abs/cs/0309048
- AlphaEvolve 官方博客（2025-05-14）：https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/
- AlphaEvolve 论文（arXiv:2506.13131）：https://arxiv.org/abs/2506.13131
- AlphaEvolve 影响跟进（2026-05-07）：https://deepmind.google/blog/alphaevolve-impact/
- OpenEvolve 开源复现仓库（algorithmicsuperintelligence/openevolve）：https://github.com/algorithmicsuperintelligence/openevolve
- Darwin Gödel Machine 论文（arXiv:2505.22954）：https://arxiv.org/abs/2505.22954 ；Sakana 博客：https://sakana.ai/dgm/ ；官方代码：https://github.com/jennyzzt/dgm
- ShinkaEvolve（arXiv:2509.19349）：https://arxiv.org/abs/2509.19349
- Sam Altman，The Gentle Singularity（2025-06）：https://blog.samaltman.com/the-gentle-singularity
- OpenAI Preparedness Framework v2：https://cdn.openai.com/pdf/18a02b5d-6b67-4cec-ab64-68cdfbddebcd/preparedness-framework-v2.pdf
- OpenAI，Research acceleration: The jagged frontier（2026-11-18）：https://openai.com/index/research-acceleration-jagged-frontier
- Anthropic RSP v2.1（2025-03-31 生效）：https://assets.claude.com/17310f6d70ae5627f55313ed067afc1a762a4068.pdf
- Pichai，Next chapter in AI momentum（2026-08 人事重组）：https://blog.google/company-news/inside-google/message-ceo/next-chapter-ai-momentum
- Gemini 4 Hydrogen 发布公告（2026-11-12，含 Antigravity 数字）：https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-hydrogen
- Gemini 4 Neon 发布公告（2026-11-18）：https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-neon
- 22 人工作论文（2026-09-28，arXiv:2609.36054）：https://arxiv.org/abs/2609.36054
- METR 论文（arXiv:2503.14499）：https://arxiv.org/abs/2503.14499 ；数据页：https://metr.org/time-horizons
- International AI Safety Report 2026：https://internationalaisafetyreport.org/sites/default/files/2026-02/international-ai-safety-report-2026.pdf
- SemiAnalysis，Gemini is cooked, but GCP is cooking（2026-08）：https://newsletter.semianalysis.com/p/gemini-is-cooked-but-gcp-is-cooking
- Financial Times 采访（2026-11-29/30，付费墙）：https://www.ft.com/content/f39caa56-dcac-4a01-83d2-64979e5709b1

# JEPA 深度解析：路线之争、动作世界模型与「我解决了 JEPA」复现实测

> **元信息**：分析对象为 GitHub 仓库 [vanwayplus/open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa)（2026-12-14 创建，截至 2026-12-15 已 347★/55 fork，Python；同日追加 4 个 commit，新增 benchmarks/ 套件，见第九节）及其文档（README / [TECHNICAL_REPORT](https://github.com/vanwayplus/open_solved_jepa/blob/main/docs/TECHNICAL_REPORT.md) / [FAQ_CN](https://github.com/vanwayplus/open_solved_jepa/blob/main/docs/FAQ_CN.md)）。事件源头为 X 用户 [@DavidSunok47](https://x.com/DavidSunok47)（Junhan Sun，浙江大学一年级博士生，zju3dv，INTACT/SADL 作者）2026-12-13 的热帖。分析日期 2026-12-15（12-16 增补自查修正）。口径声明：复现方为第三方独立复现（非原作者官方发布），全部数字为复现者口径；复现可信度的核心证据是泄露图对拍（val_cos 0.738 vs 泄露值 0.73）。第一至三节为 JEPA 科普（概念谱系详见 [world-model-introduction](world-model-introduction.md)），第四至十二节为事件、复现实测与源码拆解。

## 一、路线之争：LLM 的「书呆子」困境与世界模型

AI 的主流路线是当下人人都在用的大语言模型（DeepSeek、ChatGPT、豆包……）。但在图灵奖得主 Yann LeCun 看来，这条路线有个根本缺陷：它像一位饱读诗书的书呆子，陪人聊天举重若轻，可一旦放到洗碗、做饭、照顾老人这些真实场景，马上傻眼宕机。原因是生成式模型把算力花在复述「世界长什么样」的细节上，而不是理解「世界如何运作」。

于是有了另一条路线：**世界模型**。智能体在内部建立一个对环境状态结构、演化规律与因果关系的表征，用来预测未来、规划动作、减少试错——先在脑中预演，再在现实里行动（概念谱系详见 [world-model-introduction](world-model-introduction.md)）。LeCun 为这条路线设计的架构就是 **JEPA（Joint-Embedding Predictive Architecture，联合嵌入预测架构）**，全球顶尖团队在此耕耘多年，仍处于「卡壳」状态。

## 二、JEPA 的核心思想：不预测像素，预测抽象表征

用一个例子说清 JEPA 与生成式路线的差别。任务：看着玻璃杯从桌上掉下去，预测五秒后的世界。

**生成式路线**预测每个像素：玻璃碎片的形状、光线的反射、桌布的褶皱、窗外树叶的摆动……既困难，又没有太大必要——算力花在了「世界不需要预测的细节」上。

**JEPA 路线**在抽象表征空间预测：「杯子掉下去，摔碎了」——模型只需说清物体、位置、结果这些语义层面的内容，不必重构每一片玻璃的反光，计算花在「世界真正变化的规律」上。

![JEPA 的核心思想：生成式路线逐像素预测（碎片形状/光线反射/桌布褶皱/树叶摆动，又困难又无必要）对比 JEPA 路线预测抽象表征（杯子掉落→「摔碎了」，语义层面），计算花在世界真正变化的规律上](assets/jepa-science-01-generative-vs-jepa.png)

## 三、JEPA 卡在哪里：表征坍缩与抽象度的「甜点」

不预测像素，绕不过去的难题是：**AI 怎么知道哪些信息重要、哪些不重要？抽象的度在哪里？**抽象太少，退回像素细节；抽象太多，苹果、汽车、玻璃杯全部坍缩成一个点——「一粒沙中见世界」，信息全丢。这就是**表征坍缩**问题，JEPA 路线卡壳的第一因。

![表征坍缩：抽象度的「甜点」光谱——像素级陷进细节、物体·属性·因果·关系的甜点、「一粒沙」全坍缩；SADL/SIGReg 是守住甜点的正则](assets/jepa-science-02-abstraction-spectrum.png)

即便守住甜点，后面还有一串难题：AI 如何自主发现物体、质量、速度、力等概念？如何理解因果？如何融合视觉、语言、声音、动作？每一个都足以让科学家研究多年。而**守住甜点的正则**，正是本文事件主角的成名作——SADL（表征坍塌的供需几何，SIGReg 正则）。

## 四、从表示学习到动作世界模型

JEPA 家族此前的代表作是表示学习方向（I-JEPA、V-JEPA：从图像/视频中学表征）。落到机器人操作上，谱系是这样演进的：**SADL**（表征坍塌正则）→ **INTACT**（Isomorphic Intent-to-Action Learning for Search-Free World Models，免搜索的动作世界模型，arXiv:2607.26056）→ 2026-12-13，INTACT 作者孙俊涵在 X 宣称在其上**解决了语言接地问题**（见第六节）。这一步正是「表示学习的 JEPA」走向「能动手的动作世界模型」的临门一脚，也是本篇事件复现检验的对象。

## 五、事件：一句「I have completely solved JEPA」与 24 小时后的社区复现实测

2026-12-13，孙俊涵在 X 发帖宣称「我已彻底解决 JEPA。新纪元——多模态纪元——来了，我会开源」，配实验截图，病毒式传播（转述帖 [@HaoZhang623](https://x.com/HaoZhang623)），但**无论文、无代码**。次日凌晨，社区用户 vanwayplus 基于泄露截图与作者过往开源组件，发布了 [open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa)：一个**独立复现 + 压力测试检验**，覆盖全部 40 个 LIBERO 3D 机械臂操作任务（360 场闭环 rollout）、180 组同图反义动作反转、外加 3 相机双臂换手与干扰物压力测试。

传播面随即出圈：12-15 饶议系科普号「不教授」发表同题评论（[一年级博士生宣称攻克 AI 顶级难题：可能吗？](https://mp.weixin.qq.com/s/68rvldjlVv8PMi5oRmY4nA)），重述其三个前置方向（SADL / INTACT / 12-04 的 CLEAR-LeWM 评测套件），结论是「保持期待，也保持审慎」——但评论发布时未提及此前一天已上线的社区复现实测：事实上，复现仓已经给出了部分答案（见第六节判定表）。

## 六、机制：切空间语言接地（Platonic INTACT）

被复现的机制在泄露材料中名为 **Platonic INTACT**（`siglip_cka_delta_hybrid`）——「Tangent-Bundle Language Grounding for JEPA Action World Models」。先看 naive 姿势为什么必死：复现者用冻结 SigLIP 证明，反义指令（`open the drawer` vs `close the drawer`）在原始空间的余弦相似度高达 **+0.953～+0.986**——95% 以上的 embedding 能量在静态名词上；把每帧 z_t 拉向同一个静态句向量，产生两种失败：**轨迹内空间几何坍塌**（LIBERO-Object 掉到 6.7%）与**零动词反转敏感度**（正反动作的 motor chunk 余弦 +0.999，反转率 0%）。

Platonic INTACT 的解法分三层：

1. **视觉流形保持纯净**：物理表征流形 M_z 完全不碰文本——复用 SADL（SIGReg 抗坍塌正则）+ ARPredictor + 4-slot `IntentActionActor`，用 stop-gradient `sg(z_t)` 阻断静态文本语义把 z_t 拉向名词空间；
2. **语言只对齐切空间位移 Δz**：`Δz_t = z_{t+τ} − z_t ∈ T_z(M_z)`，下一帧减当前帧**天然抵消静态背景**。作为潜空间矢量，Δz 有三个几何属性直接对应控制语义：方向 = 做什么、模长 = 多快、符号 = 正/反；
3. **SigLIP 正交分解 + 切丛态射**：把冻结 SigLIP 的句子向量 e(u) 分解为 761 维「物体/空间 locus」`(I−Π_A)e(u)` 与反对称「极性/速度 fiber」两个子空间，用 fiber-linear 态射 `m̂_t = γ_tempo(u)·J_ψ(sg(z_t), e_locus(u))·v_dir(u)` 把语言映射到 Δz 上，以 CKA + Cosine + Norm + Pairwise Delta 混合损失训练。

![Platonic INTACT 架构与切空间对齐流水线：左侧静态对齐失败几何（95% 名词重叠→坍塌与零反转）对比切空间对齐（角度=任务、长度=速度、正负=反转）；右侧物理流（ResNet+SADL、Δz 位移）与语言流（SigLIP 正交分解 locus/fiber）经切丛态射汇入 4-slot 动作头](assets/00_architecture_alignment.png)

执行端用 INTACT 的 4-slot `IntentActionActor` G([z_t, m̂_t, z_t⊙m̂_t, A(a_{t−1})])：**免搜索**（无 CEM 采样）约 2 ms 直出 7-DoF 动作块——传统 world model 每步几百毫秒的 CEM 采样跟不上半空变化的机械臂。

## 七、实测判定：哪些成立、哪些是宣传

40 任务 360 场闭环 + 离线评估（160 held-out 轨迹）+ 180 组反义对的三模型对照（visual-goal oracle 无文本上限参照 / static align 失败对照 / platonic 被检验对象）：

| 判定                           | 断言                                              | 数字                                                                                                                                                        |
| ------------------------------ | ------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **成立**                       | 语言对齐 Δz 而非静态 z_t                          | 40 任务宏平均 **51.7%** vs 静态对齐 17.5%（**2.95×**）；LIBERO-Object **73.3%**（静态 6.7% 的 10.9×）；held-out val_cos **0.738**（泄露图 0.73）、CKA 0.723 |
| **成立**                       | 像素级相同起始房间 → 3 句指令 3 条分歧轨迹        | L1 diff = 0.000，LIBERO-Goal 零捷径检索 R@1 = 100%（套件内 10-way）                                                                                         |
| **成立**                       | 半空人手拽偏的实时视觉反射恢复                    | 零搜索 actor ~1.8 ms/步，28 场演示脏块场景 30% vs 干净 40%                                                                                                  |
| **部分成立（12-16 自查降级）** | 零样本速度与动词反转                              | 现场 3-prompt 演示调速 4.39×（其中 2 prompt 超时）；**离线 160 试批测准确率仅 16.25%、速度比 0.997 ≈ 无效**；方向反转 66.7%（Open/Close 仍 0%）             |
| **过度宣传**                   | 「Solved JEPA / True Non-Black-Box Intelligence」 | 多子目标长程 LIBERO-10 仅 **16.7%**（与 visual oracle 持平）；桌面加两个同色干扰块后 **0.0%**                                                               |

![三面板基准图：A 判定计分卡（闭环 SR/反转/检索/对拍余弦与 CKA/SADL 编码器有效秩）、B 四个 LIBERO 套件闭环成功率对照、C 六组反义对的动作反转率（Open/Close 双双为 0，其余 53%–100%）](assets/02_three_panel_benchmark.png)

![同房间三命运演示：像素相同的起始帧经三句不同指令走出三条轨迹](assets/03_demo1_same_room_3_fates.gif)

## 八、三个结构性局限（复现者给出的硬边界）

1. **无记忆 Markov 瓶颈**：`m̂_t` 是 `(z_t, a_{t−1})` 上的纯反应向量场，没有任务历史状态——「把 A 和 B 都放进篮子」这类多子目标指令在子目标 A 完成后即混叠；
2. **词法轴漂移**：零样本符号反转依赖冻结 SigLIP 里的线性动词极性轴，跨名词（`middle drawer`）的轴漂移使 Open/Close 反转崩到 0%，而其余 5 对反义词 53%–100%——编码器与雅可比 J_ψ 仍是标准神经黑箱；
3. **干净白桌伺服 ≠ 开放世界 grounding**：单任务双臂换手依赖 ~2 ms 纯视觉反射，没有预训练 VLM 的物体 grounding——两个相同红色干扰块上桌即 0%。

## 九、检验方法：为什么这份复现可信

- **泄露图对拍**：独立复现的 held-out val_cos = 0.738 命中泄露截图的 0.73（CKA 峰值 0.784）——在官方未发布任何数据的情况下，复现结果与原始图的未公开细节吻合，是「复现到位」的最硬证据；

![1:1 复刻计分卡：与泄露实验截图同版式的基准卡](assets/01_cover_same_style_card.png)

- **三模型对照隔离归因**：visual-goal oracle（无文本的性能上限）、static align（失败模式）、platonic（被检验对象）三臂设计，把「语言接 Δz」这一机制的贡献从视觉 oracle 的上限里剥离出来；
- **全链路公开**：40 任务 360 rollouts + 180 反义对 + 双臂压力测试的原始指标以 JSON 公开（results/），训练全部三种对照模型仅需单卡 ~18 分钟（2200 步）——检验结论本身可被第三方复跑。

## 十、开源跟踪与后续更新

**开源状态（2026-12-15 检索）**：宣示过去两天，**无论文、无官方代码**——作者 GitHub（DavidSunok，11 个公开仓库，最新为 12-04 的 CLEAR-LeWM 评测套件）、zju3dv 组织（INTACT-JEPA 最后 push 12-01）、GitHub 全站与 arXiv 均查无对应发布；GitHub 上仅有第三方复现尝试（本复现仓与若干 0★ 仿制）。当前唯一可运行、可检验的实现即本复现仓，其结论目前是对这套方法唯一的公开事实来源。

**12-15 追加（4 个 commit）**：独立的 `benchmarks/` JSON 套件与两块实质内容——规格-规格复刻表（泄露 ~18M vs 复刻 **15.28M 可训练**（推理激活 10.28M）、延迟 ~2 ms vs **1.90 ms eager / 0.48 ms CUDA Graph**；动作头澄清为直接 import 官方 INTACT `IntentActionActor`）；**与已发表 VLA 基线的诚实坐标**（同 40 任务：OpenVLA-OFT 97.1%（7B、50-shot、~30 ms）、π0 ~95.5%、OpenVLA 76.5%、Octo 75.1%、Diffusion Policy 71.6%——V0 的 51.7–57.5%（15.29M、20-shot、1.9 ms）远低于这条线；口径不对等不能直接判高下，但「Solved」的宣称在坐标系里位置清晰了）。仓库热度 214★ → **347★**。

**12-16 追加（commit 3a7036db，自查修正）**：blog 曾把「现场 demo」与「离线批测」的速度数字写混——现场 3-prompt 演示调速 4.39×（其中 2 prompt 超时未完成），而**离线 160 试批测的零样本调速准确率仅 16.25%、速度比 0.997 ≈ 无效**；同 commit 新增可复现的 `bench_v0_latency.py` 与零 GPU 归档。复现仓对自身数字的这种持续自查，也是其结论值得采信的加分项。

**12-16 二笔（commit 83d3af6b，机制简化 + 新基准）**：审计仓把自己的实现从「词法模板」（761-D locus/fiber 分解）换成**零模板居中 CKA+Δz 头**——宏平均从 51.7% 降到 46.7%（仍为静态对齐 17.5% 的 2.67×），延迟降到 1.62 ms（CUDA Graph 0.44 ms）；并新增 3D 双向反转专用套件（800 rollouts、5 模型对照、零手写模板）：反义反转**自发涌现 75%**，其中 **Open/Close 从上一版的 0% 升到 100%**——词法轴漂移失败被「双向训练数据 + 去模板」修复；One-Way 对照组 0% 证明反转确实来自双向数据。离线副词批测修订为 37.5%（12-16 凌晨口径为 16.25%——数字仍在快速修订）。长程 LIBERO-10 升至 23.3%，干扰 0% 与 raise/lower 边界（delta cos +0.053）不变。启示有二：词法模板分解可能是过度工程化（去掉后反转反而自发涌现）；本节的全部数字是快照，审计仓仍在按日迭代。

**12-17 复查**：审计仓无新 commit（头部仍为机制简化版）；作者 GitHub 与 zju3dv 组织均无新仓库、arXiv 无「Platonic INTACT」论文——官方发布继续缺位，本复现仓仍是唯一可检验实现。热度仍在上升：347★ → **658★**（一天翻倍）。

**12-18 复查**：审计仓无新 commit（HEAD 仍为 83d3af6b，最新 push 12-16）；作者 GitHub（DavidSunok）无新仓库，CLEAR-LeWM 之后无新 push；zju3dv 新增仓库 NeuralCut（ICLR 2027 的数据无关神经降阶切割模拟），与 JEPA 无关；arXiv 仍无「Platonic INTACT」论文——官方发布继续缺位，本复现仓仍是唯一可检验实现。热度增速放缓：658★ → **746★**（+88，不再翻倍）。

**12-21 复查**：审计仓无新 commit（HEAD 仍为 83d3af6b，最后 push 12-16）；zju3dv 无新动态、arXiv 仍无「Platonic INTACT」论文——官方发布继续缺位，本复现仓仍是唯一可检验实现。热度回升：746★ → **886★**（两天 +140，12-18「增速放缓」的判断未获延续）。

**12-26 复查**：官方侧首次交付，材料仍缺位。12-23 晚，作者以 RoboParty 名下新项目 INTACT-Zero 交出五段真机录像（全部 1× 实时、未剪辑：JEPA 字母积木排列 19:37、双臂魔方单面 20:11、白板笔插杯口 11:50、AirPods 入盒 3:37、三任务连做 6:42 一镜到底），约 18M 参数策略、约 5ms 推理（RTX 5060）、每任务 500–1000 条纯仿真轨迹零样本上真机；但仓库只有展示页与视频，无训练代码、无权重、无论文、无成功率——五段全在纯白桌面、单色背景、固定物体上完成，作者自认「one shot」指相机未停而非一次成功；arXiv 与 HuggingFace 无对应产物，「Solved」对应的官方代码在宣示后 13 天继续缺位。复现仓进入维护态：12-21 与 12-24 两个 commit 均为 checkpoint 加载的 weights_only=True 兼容修复，无新基准——热度 886★ → **973★**（五天 +87，增速回落；fork 183）。当前两条线各缺一半：官方有演示无材料，复现有材料但只覆盖泄露方案的仿真侧，不含 INTACT-Zero 的真机工作。

## 十一、源码拆解：三个仓库

想自己验证或复用，三个仓库的定位与代码结构如下（2026-12-17 检索）。

### 11.1 zju3dv/SADL——正则与训练底座

Supply And Demand Loss 的官方 PyTorch 实现，口号是「No architecture changes · No extra trainable parameters · One hyperparameter」；同时训练 **LeWM 与 INTACT 两类世界模型**，HuggingFace 上有 checkpoints 与训练数据。代码结构：

- `src/model/collapse_study/regularizers.py`（41 KB）：SIGReg 的核心——`GaussianQQRegularizer`、`VISRegularizer`、`CanonicalCapacityMatching` 等正则类，附容量谱统计与边际/激励容量分数等辅助函数；
- `src/engine.py`：训练引擎；
- `src/kernels/`：自带的执行层（`fa4_execution` / `sadl_execution` / `native_execution` / `infra_execution_shared` 等）——这条谱系连 kernel 执行都自己实现；
- `eval/`：action_history、planners、protocol、checks（评测协议）。

团队：浙大 CAD&CG + RoboParty + 阿里巴巴；Hao Zhao（清华 AIR）与 Guofeng Zhang 为通讯作者。本篇复现仓 import 的「SIGReg 抗坍塌正则」与 `CanonicalCapacityMatching` 就来自这里。

### 11.2 zju3dv/INTACT-JEPA——免搜索动作世界模型

定位是「Train a world model to answer the control query it will receive at deployment」：目标条件机器人控制的端到端 JEPA 世界模型，不依赖宽动作搜索（arXiv:2607.26056，HuggingFace 有模型）。代码结构：

- `jepa.py` / `module.py`：JEPA 世界模型本体；
- `abcd_solvers.py` / `cem_solvers.py` / `direct_solver.py`：三类求解器——含免搜索的 direct 路线；
- `history_policy.py`：带历史的策略（对照组）；
- `paper_runtime/`：论文精确复现运行时（jepa/module/eval 独立成套）；
- `clear_eval.py`：CLEAR 评测接入；`config/train/`：goal / multitask / waypoint 三种训练配置。

本篇复现仓的 4-slot `IntentActionActor` 与 ARPredictor 来自这里；「search-free」即第六节说的「免 CEM 采样直出动作」。

### 11.3 vanwayplus/open_solved_jepa——社区审计与压力测试

本篇的审计仓（24 小时复现 + 持续迭代）。代码结构：

- `src/models.py`（`DualViewSpatialEncoder` / `TangentBundleMorphism` / `UnifiedPlatonicJEPA`）、`src/cka_losses.py`（Linear CKA + tangent hybrid loss + 官方 SADL SIGReg 包装）；
- `src/train.py`：三模式统一训练器（visual_intact / frame_align / platonic_intact）；
- `src/eval_offline.py`（对拍 / 检索 / 180 反转 / 未见副词）、`eval_mujoco.py`（40 任务闭环）、`bimanual_handoff.py`（双臂压力测试）；
- `benchmarks/`：JSON 结果套件 + leaderboard；`campaigns/`：attention、megakernel 与 MoE 训练案例——审计仓 12-16 起把范围扩展到 kernel 组件化案例，超出了 JEPA 本身。

第五至九节的全部判定表与对拍数字都来自这个仓库的运行。

### 阅读顺序建议

SADL README（方法）→ `regularizers.py`（SIGReg 实现）→ INTACT README（免搜索世界模型）→ `jepa.py` / `abcd_solvers.py` → open_solved_jepa README + `src/`（审计复现）→ 回到本文判定表对照。

## 十二、谱系、意义与延伸

- **JEPA 谱系**（I-JEPA/V-JEPA 表示学习）→ **SADL**（表征坍缩正则）→ **INTACT**（免搜索动作世界模型）→ **宣称的 Platonic INTACT**（语言接地）→ **社区复现实测**（机制成立、宣称过度）：本篇第三节与第六节正好覆盖这条谱系的两端。
- **切空间 Δz 对齐是一个可迁移的接口设计模式**：把语言对齐到「状态的变化量」而非「状态本身」，天然消解静态背景——适用于任何「指令 → 动态」的接地问题。
- **复现检验方法**：泄露数据对拍 + 三臂对照 + 全链路 JSON 公开，是本仓「实测口径」文化在机器人学习社区的呼应——任何「解决了 X」的宣称，都可以用这套流程在 24 小时内检验。

## 参考与链接

- 仓库：[vanwayplus/open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) · [项目博客（GitHub Pages）](https://vanwayplus.github.io/open_solved_jepa/) · [TECHNICAL_REPORT.md](https://github.com/vanwayplus/open_solved_jepa/blob/main/docs/TECHNICAL_REPORT.md) · [FAQ_CN.md](https://github.com/vanwayplus/open_solved_jepa/blob/main/docs/FAQ_CN.md)
- 事件源头：[@DavidSunok47 原帖](https://x.com/DavidSunok47) · [@HaoZhang623 转述帖](https://x.com/HaoZhang623)
- 主流评论跟进：[一年级博士生宣称攻克 AI 顶级难题：可能吗？](https://mp.weixin.qq.com/s/68rvldjlVv8PMi5oRmY4nA)（「不教授」，2026-12-15）
- 底层开源组件：[zju3dv/SADL](https://github.com/zju3dv/SADL)（arXiv:2611.21596）· [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA)（INTACT: Isomorphic Intent-to-Action Learning for Search-Free World Models，arXiv:2607.26056）
- 本文图 1-2（JEPA 科普）为本文自绘；图 3-6（架构对齐图 / 1:1 复刻计分卡 / 三面板基准图 / 同房间三命运 GIF）均取自 open_solved_jepa 仓库 assets/ 目录（MIT 许可）
- 概念谱系：[world-model-introduction](world-model-introduction.md)（RSSM、JEPA 与生成式世界模型）

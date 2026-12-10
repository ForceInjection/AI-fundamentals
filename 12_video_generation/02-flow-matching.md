# 流匹配与整流：视频生成模型的训练目标

> **元信息**：基于三份公开材料整理——《An Introduction to Flow Matching and Diffusion Models》教程（arXiv:2506.02070，Cambridge（Frey et al.））、Rectified Flow 原论文（arXiv:2209.03003，Liu et al. 2022）、SD3 论文（arXiv:2403.03206，Esser et al. 2024），PDF 均归档于 [papers/foundations/](papers/foundations/)（不入库，下载地址见 [papers/README.md](papers/README.md)）。整理日期 2026-12-10。Wan 与 HunyuanVideo 的架构对照出自各自技术报告（厂商口径）。学术材料为论文自述口径，本文未复现。

## 结论先行

扩散与流匹配是同一个生成思想的两种微分方程实现：前者学随机微分方程（SDE）的 score，后者直接学常微分方程（ODE）的向量场。流匹配的公式更简单、约束更少，而 Rectified Flow 的「整流」程序能把采样轨迹逐步拉直，让少步采样成为可能。SD3 在规模实验中确认了整流流在多种扩散形式里的比较优势，并给出 logit-normal 时间步加权这一关键训练技巧。当前旗舰视频模型（Wan、HunyuanVideo 等）全部采用「流匹配 + DiT」组合。理解流匹配，是理解这个领域训练与推理成本的第一课。

## 一、生成即采样：ODE 与 SDE 两种视角

生成模型的任务，是从数据分布里采样。流与扩散模型的做法是构造一条从噪声分布到数据分布的连续路径，用微分方程描述这条路径：确定性路径用 ODE，随机路径用 SDE（教程 §1–§2）。两条路线共享同一套数学工具箱，差别在采样时是否引入随机性。

扩散模型（DDPM 一系）学的是 SDE 的 score 函数，即数据密度对数对输入的梯度。流匹配换了一个更直接的目标：参数化一个神经网络向量场 `v(z, t)`，让轨迹「沿场的方向走」（教程 §3）。直觉上，score 是「往密度高的方向推」，向量场是「沿这条路径以这个速度走」，后者把「路径形状」显式交给模型，绕开了 SDE 推导的整套技术负担。

## 二、流匹配的训练目标

训练目标是一个简单的回归：从噪声分布 `π₀` 和数据分布 `π₁` 各采一个点 `X₀`、`X₁`，构造中间点 `X_t`，让网络 `v(X_t, t)` 逼近两端连线方向 `(X₁ − X₀)`，最小化均方差（RF 论文 §2，式 5）。推理时解这个 ODE 即可采样。

这个目标里藏着一个自由度：`X₀` 与 `X₁` 如何配对（耦合）。朴素做法是独立采样（独立耦合）；Rectified Flow 论文指出可以用最优传输（OT）耦合做配对，让轨迹交叉更少、训练更稳；代价是大规模数据上 OT 配对的计算开销（RF 论文 §3；SD3 论文 §4 的实验对此有更细致的讨论）。

## 三、整流：把轨迹拉直

独立耦合训出的流，轨迹会交叉弯曲，采样需要很多步。Rectified Flow 的核心贡献是「整流」（rectification）程序（RF 论文 §4）：

1. 训出一个初始流（1-rectified flow）；
2. 用它自己采出样本对 `(X₀, X₁ = 1-流的采样)` 构成新配对，重新训练：把弯曲轨迹上两点的连线当作新目标；
3. 重复可得到越来越直的流（2-rectified flow 轨迹接近直线）。

直线轨迹的意义在推理端：直线可以用最粗糙的欧拉离散化精确模拟。论文的图像实验显示，1-rectified flow 在 ≥2 步时已有好结果，2-rectified flow 单步欧拉采样也能出像样样本（RF 论文 Figure 1）。少步采样直接压推理成本，这正是视频生成这种逐帧开销巨大的场景最在意性质。

![本文手绘：流匹配训练目标演化与整流作用。左列 DDPM→DDIM→EDM→流匹配四步谱系，中列整流前后轨迹对比，右列 Wan 2.1 与 HunyuanVideo 已统一训练目标](img/fm-trajectory.png)

## 四、规模化：SD3 的两个确认

SD3 把 rectified flow 推到 8B 参数与高分辨率文生图，给出两个可迁移的确认（SD3 §1、§5）。其一，在 rectified flow、LDM-Linear、EDM 等多种形式的受控对比里，整流流变体胜出，且验证损失呈现可预测的缩放趋势：低验证损失对应更好的文生图人工评分。其二，训练时对时间步采样做 logit-normal 加权（把训练集中在中间噪声水平、两端稀疏），是 rectified flow 相对早期工作的关键改进：中间噪声水平感知上最相关，均匀采样会浪费训练预算。

架构上 SD3 同时提出 MM-DiT：文本与图像 token 各自持有独立权重、拼接后做双向全注意力（SD3 §3）。这个设计直接影响了视频侧（HunyuanVideo 的双流转单流结构与之同源，见 [dit-3d-tokenization.md](03-dit-3d-tokenization.md)）。

## 五、视频模型全部用它

旗舰视频模型的训练目标已统一到流匹配 + DiT：Wan 报告自述采用「DiT + Flow Matching」框架并加全时空注意力（Wan 报告 §3.1）；HunyuanVideo 同样以流匹配训练（HunyuanVideo 报告 §模型架构）。选它的理由回到本文三个概念：训练目标简单（一个回归）、轨迹可整流（少步采样压推理成本）、时间步加权可控（训练预算集中到感知相关区间）。

少步采样是视频推理成本的第一杠杆：视频 DiT 单步前向的 token 量本就数倍于图像，步数每减一半，端到端延迟近似减半（推断口径，实际还受注意力与 VAE 解码占比影响）。整流提供的「轨迹直 → 步数少」通道，因此是流匹配在视频场景里最被看重的性质。

## 六、边界

1. 教程（2506.02070）是教学材料，为自足式讲解做了简化；严格表述以其参考文献为准。
2. RF 论文的整流定理在二次代价耦合的最优传输设定下陈述；SD3 论文实测指出大规模数据上 OT 配对的计算开销限制其实用性，改用 logit-normal 时间步加权取得主要收益。
3. 「旗舰视频模型全部采用」是 2026-12 的格局快照，新模型的训练目标需逐份核对。
4. 本文未涉及流匹配在条件注入（CFG）上的变体，该主题见教程 §5 与各模型报告。

## 参考

- 《An Introduction to Flow Matching and Diffusion Models》，arXiv:2506.02070（教程，本地 [papers/foundations/flow-matching-intro-2506.02070.pdf](papers/foundations/flow-matching-intro-2506.02070.pdf)）
- Rectified Flow：Flow Straight and Fast，Liu et al. 2022，arXiv:2209.03003（本地 [papers/foundations/rectified-flow-liu-2022-2209.03003.pdf](papers/foundations/rectified-flow-liu-2022-2209.03003.pdf)）
- SD3：Scaling Rectified Flow Transformers for High-Resolution Image Synthesis，Esser et al. 2024，arXiv:2403.03206（本地 [papers/foundations/sd3-esser-2024-2403.03206.pdf](papers/foundations/sd3-esser-2024-2403.03206.pdf)）
- 对照报告：[Wan 2.1 技术报告](papers/models/wan-21-report-2503.20314.pdf)、[HunyuanVideo](papers/models/hunyuanvideo-2412.03603.pdf)（厂商口径）
- 姊妹篇：[3D token 化：视频 DiT 的架构分野与推理成本](03-dit-3d-tokenization.md)

## 来源章节索引

| 来源                    | 章节  | 内容                             | 本文对应 |
| ----------------------- | ----- | -------------------------------- | -------- |
| 流匹配教程              | §1–§3 | 生成即采样、ODE/SDE、向量场      | 第一节   |
| RF 论文                 | §2–§3 | 训练目标、OT 耦合                | 第二节   |
| RF 论文                 | §4–§5 | 整流程序、直线轨迹实验           | 第三节   |
| SD3 论文                | §1–§5 | 形式对比、logit-normal、缩放趋势 | 第四节   |
| Wan / HunyuanVideo 报告 | §3    | 视频模型的流匹配采用             | 第五节   |

# 3D token 化：视频 DiT 的架构分野与推理成本

> **元信息**：基于四份本地材料整理——DiT 论文（arXiv:2212.09748，Peebles & Xie）、CogVideoX 论文（arXiv:2408.06072，ICLR 2025）、Wan 2.1 技术报告（arXiv:2503.20314，阿里）、HunyuanVideo 技术报告（arXiv:2412.03603，腾讯），PDF 均归档于 [papers/](papers/README.md)（models/ 与 foundations/ 子目录，不入库）。整理日期 2026-12-10。各模型架构描述出自对应报告（厂商自述口径），本文未复现；文中标「推断」的为本文推断。

## 结论先行

图像 DiT 靠「patchify + Transformer 缩放律」证明了替换 U-Net 的价值；视频化把 patch 数放大了一到两个数量级，注意力随 token 数平方增长，架构设计从此围绕一个取舍展开：**分离式时空注意力省算力，3D 全注意力保一致性**。2025 年之后的旗舰（CogVideoX、Wan、HunyuanVideo）几乎都站到了 3D 全注意力一边，代价由 FlashAttention 的效率与 3D VAE 的压缩率分摊。对推理侧的含义直接：token 基数由 VAE 压缩率决定，注意力是平方项主成本，序列并行与缓存复用都围绕它展开。

## 一、DiT 起点：2D patchify 与缩放律

DiT 论文（Peebles & Xie）做的事可以一句话说清：把潜空间扩散模型里的 U-Net 骨干换成 Vision Transformer，其第一层「patchify」把潜空间切成 patch、每个 patch 当一个 token，之后全是标准 Transformer 结构。它的贡献不在单点效果，而在缩放律：以 GFLOPs 衡量前向复杂度，更深更宽或 token 更多的 DiT **一致地**拿到更低 FID，最大型号 DiT-XL/2 在 ImageNet 256×256 类条件生成上做到 2.27 FID 的当时最优（DiT 论文 §4，Figure 9）。缩放律给了后续所有工作一个可预期的投资回报曲线。

## 二、视频化的 token 暴涨与文本注入

视频直接沿用 2D patchify 有一个缺口：帧间依赖没有任何 token 直接承载，只能靠模型隐式学。两条改造路线随之出现。

其一，**token 化从 2D 扩到 3D**：ViViT 与 STDiT 把时空一起切块，连续帧被处理成时空 patch，CogVideoX 用这类骨干建模时空演化（VDM 综述 §2.5.2）。

其二，**文本注入的两派**（Wan 报告 §2 的分类）：原版 DiT 一系用 cross-attention 注入文本 embedding（Wan 也是这一派）；MM-DiT 一系（SD3、Mochi、HunyuanVideo）把文本 token 与视觉 token 拼接后做全注意力，双向信息流动。

真正的代价在 token 数量。token 总数 = 帧数 ÷ 时序压缩 × (宽 ÷ 空间压缩 ÷ patch 尺寸) × (高 ÷ 空间压缩 ÷ patch 尺寸)，随时长与分辨率线性增长；而注意力的计算量随 token 数平方增长。同一段视频在同样模型下的 token 数，比单张图像高出成倍到数十倍（推断口径，具体倍数取决于 3D VAE 压缩率与分辨率），注意力从此成为视频 DiT 推理的主要成本项。

## 三、两条注意力路线

CogVideoX 论文（§3.3）把分野讲得最直白。老一代工作（Imagen Video、AnimateDiff 一系）用**分离式时空注意力**：空间注意力与时序注意力分开算，计算量省下来，也方便从文生图模型微调。但分离式有个结构性缺陷：第 i 帧的 patch 无法直接注意第 i+1 帧的同位置 patch，视觉信息只能经过背景 patch 隐式传递，学习复杂度上升，大幅运动物体的一致性难以保持。

**3D 全注意力**把时空 token 拉平到一个注意力里：CogVideoX 提出 3D 文本-视频混合注意力，效果更好，且借着 FlashAttention 的效率与 LLM 长上下文训练的先例，容易适配各类并行加速。Wan 在 14B 规模上同样采用全时空注意力机制（cross-attention 管文本）；HunyuanVideo 走得更细：双流转单流结构（视频与文本 token 先独立处理、后拼接融合）加全注意力，位置编码用 RoPE 并对时间/高度/宽度坐标分别计算旋转频率矩阵，让模型同时感知时序与空间位置。

两条路线的取舍表：

| 维度           | 分离式时空注意力        | 3D 全注意力                        |
| -------------- | ----------------------- | ---------------------------------- |
| 计算量         | 低（两组线性注意力）    | 高（一次平方级全注意力）           |
| 从文生图微调   | 容易（保留 2D 结构）    | 需重训时空交互                     |
| 大幅运动一致性 | 弱（隐式传递）          | 强（直接跨帧注意）                 |
| 代表           | AnimateDiff、早期 Latte | CogVideoX、Wan、HunyuanVideo、Sora |

![本文手绘：token 暴涨公式与两条注意力路线。左路分离式省算力但一致性弱，右路 3D 全注意力一致性强但平方开销](img/dit-token.png)

_本文手绘 · token 暴涨与两条注意力路线_

推断口径：分离式的「隐式传递」缺陷是架构性的，靠加大模型缓解的空间有限；3D 全注意力的高成本则被底层算子效率（FlashAttention）与并行策略持续摊薄，这正是 2025 年后旗舰集体转向全注意力一边的原因。

## 四、对推理成本的直接含义

架构分野直接决定推理成本结构。token 基数由 3D VAE 压缩率锁死（时序压缩 × 空间压缩 × patch 尺寸），3D 全注意力的计算量随 token 基数平方增长，分离式则近似线性，这正是省算力的设计在长视频上仍有生命力。但旗舰选择全注意力说明：一致性收益优先于算力开销，算力问题交给推理侧解决。推理侧的三块应对，即注意力 KV 的缓存与复用、DiT 量化（少步采样配合）、时空 token 的序列并行，与本目录 [inference/](papers/inference/) 归档的两篇论文（NaviCache、S²Q-VDiT）一一对应，也是本目录后续系列的主线（见[综述地图](01-video-generation-survey-map.md)第六节）。

## 五、边界

1. CogVideoX/Wan/HunyuanVideo 的架构描述均为各自报告的厂商自述口径，本文未做源码级复核。
2. 分离式与全注意力的对照结论出自 CogVideoX 论文的论述与 Figure 5 图示，属厂商论证而非第三方基准。
3. 两路线的效率差距随注意力算子演进（FlashAttention 版本、序列并行方案）变化，结论有时效性。
4. 本文不覆盖 U-Net 时代的时序层改造细节，该部分见 VDM 综述 §2.5.1 与[综述地图](01-video-generation-survey-map.md)。

## 参考

- DiT：Scalable Diffusion Models with Transformers，arXiv:2212.09748（本地 [papers/foundations/dit-peebles-xie-2212.09748.pdf](papers/foundations/dit-peebles-xie-2212.09748.pdf)）
- CogVideoX：Text-to-Video Diffusion Models with An Expert Transformer，ICLR 2025，arXiv:2408.06072（本地 [papers/models/cogvideox-2408.06072.pdf](papers/models/cogvideox-2408.06072.pdf)）
- Wan 2.1 技术报告，arXiv:2503.20314（本地 [papers/models/wan-21-report-2503.20314.pdf](papers/models/wan-21-report-2503.20314.pdf)）
- HunyuanVideo：A Systematic Framework For Large Video Generative Models，arXiv:2412.03603（本地 [papers/models/hunyuanvideo-2412.03603.pdf](papers/models/hunyuanvideo-2412.03603.pdf)）
- 姊妹篇：[流匹配与整流](02-flow-matching.md)、[综述地图](01-video-generation-survey-map.md)

## 来源章节索引

| 来源              | 章节      | 内容                                      | 本文对应   |
| ----------------- | --------- | ----------------------------------------- | ---------- |
| DiT 论文          | §3–§4     | patchify、GFLOPs-FID 缩放律               | 第一节     |
| Wan 报告          | §2        | 两派文本注入、全时空注意力                | 第二、三节 |
| CogVideoX 论文    | §3.3      | 分离式 vs 3D 全注意力、expert transformer | 第三节     |
| HunyuanVideo 报告 | §模型架构 | 双流转单流、RoPE 分轴                     | 第三节     |

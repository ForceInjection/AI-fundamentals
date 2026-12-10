# papers/ 论文库索引

> 本目录按主题归档论文 PDF。**PDF 不入 git 仓库**（`.gitignore` 屏蔽），下载地址见各条 arXiv 链接，本地缺失时直接从链接下载放到对应子目录即可。归档快照 2026-12-10。

## surveys/ 综述（本目录知识的底座）

| 论文                                                                                                       | 出处                | 页数 | 下载                                      |
| ---------------------------------------------------------------------------------------------------------- | ------------------- | ---- | ----------------------------------------- |
| Survey of Video Diffusion Models: Foundations, Implementations, and Applications（Waterloo，TMLR 2025-09） | arXiv:2504.16081 v3 | 93   | [arXiv](https://arxiv.org/abs/2504.16081) |
| Controllable Video Generation: A Survey（HKUST）                                                           | arXiv:2507.16869    | 41   | [arXiv](https://arxiv.org/abs/2507.16869) |

## models/ 旗舰模型报告

| 论文                                                                       | 团队        | 页数 | 下载                                                 | 一句话                                         |
| -------------------------------------------------------------------------- | ----------- | ---- | ---------------------------------------------------- | ---------------------------------------------- |
| Movie Gen: A Cast of Media Foundation Models                               | Meta        | 96   | [arXiv:2410.13720](https://arxiv.org/abs/2410.13720) | 数据管线与音视频联合生成信息密度最高的公开报告 |
| HunyuanVideo: A Systematic Framework For Large Video Generative Models     | 腾讯        | 35   | [arXiv:2412.03603](https://arxiv.org/abs/2412.03603) | 13B 开源旗舰，数据到推理全流程                 |
| Wan: Open and Advanced Large-Scale Video Generative Models（2.1 技术报告） | 阿里        | 60   | [arXiv:2503.20314](https://arxiv.org/abs/2503.20314) | 开源权重 + 标准流匹配 DiT 范本                 |
| Open-Sora 2.0: Training a Commercial-Level Video Generation Model in $200K | HPC-AI Tech | 18   | [arXiv:2503.09642](https://arxiv.org/abs/2503.09642) | 商业级复现的诚实成本账                         |
| CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer       | 智谱        | 30   | [arXiv:2408.06072](https://arxiv.org/abs/2408.06072) | STDiT + 因果 3D VAE 范本（ICLR 2025）          |

## foundations/ 底座经典（按谱系顺序）

| 论文                                                                                             | 年份 | 下载                                                 | 谱系位置                  |
| ------------------------------------------------------------------------------------------------ | ---- | ---------------------------------------------------- | ------------------------- |
| Denoising Diffusion Probabilistic Models（DDPM，Ho et al.）                                      | 2020 | [arXiv:2006.11239](https://arxiv.org/abs/2006.11239) | 扩散概率框架起点          |
| Denoising Diffusion Implicit Models（DDIM，Song et al.）                                         | 2020 | [arXiv:2010.02502](https://arxiv.org/abs/2010.02502) | 确定性采样、可跳步        |
| High-Resolution Image Synthesis with Latent Diffusion Models（LDM，Rombach et al.）              | 2021 | [arXiv:2112.10752](https://arxiv.org/abs/2112.10752) | 潜空间扩散标准前置        |
| Elucidating the Design Space of Diffusion-Based Generative Models（EDM，Karras et al.）          | 2022 | [arXiv:2206.00364](https://arxiv.org/abs/2206.00364) | 模块化设计 + 自适应求解器 |
| Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow（Liu et al.） | 2022 | [arXiv:2209.03003](https://arxiv.org/abs/2209.03003) | 整流拉直采样轨迹          |
| Scalable Diffusion Models with Transformers（DiT，Peebles & Xie）                                | 2022 | [arXiv:2212.09748](https://arxiv.org/abs/2212.09748) | Transformer 替掉 UNet     |
| Scaling Rectified Flow Transformers for High-Resolution Image Synthesis（SD3，Esser et al.）     | 2024 | [arXiv:2403.03206](https://arxiv.org/abs/2403.03206) | 流匹配 DiT 的图像侧集大成 |
| An Introduction to Flow Matching and Diffusion Models                                            | 2025 | [arXiv:2506.02070](https://arxiv.org/abs/2506.02070) | 自足式教程，入门首选      |

## inference/ 推理优化（本目录主攻方向）

| 论文                                                                                                     | 年份 | 下载                                                 | 方向                                                                                                         |
| -------------------------------------------------------------------------------------------------------- | ---- | ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| NaviCache: Test-Time Self-Calibration Caching for Video Generation                                       | 2026 | [arXiv:2606.26795](https://arxiv.org/abs/2606.26795) | 测试时自校准缓存                                                                                             |
| S²Q-VDiT: Accurate Quantized Video Diffusion Transformer with Salient Data and Sparse Token Distillation | 2025 | [arXiv:2508.04016](https://arxiv.org/abs/2508.04016) | 视频 DiT 量化（谱系：ViDiT-Q arXiv:2406.02540 → Q-VDiT ICML 2025 arXiv:2505.22167 → 本篇 → S²Q-VDiT⁺ TPAMI） |

## controllable/ 可控生成代表工作（按控制信号分类，对应可控生成综述 §5）

| 论文                                                                                     | 控制信号类                   | 下载                                                 |
| ---------------------------------------------------------------------------------------- | ---------------------------- | ---------------------------------------------------- |
| VideoComposer: Compositional Video Synthesis with Motion Controllability（NeurIPS 2023） | 结构/运动/风格组合（§5.1）   | [arXiv:2306.02018](https://arxiv.org/abs/2306.02018) |
| I2VGen-XL: High-Quality Image-to-Video Synthesis via Cascaded Diffusion Models           | 图像条件（§5.3）             | [arXiv:2311.04145](https://arxiv.org/abs/2311.04145) |
| DynamiCrafter: Animating Open-domain Images with Video Diffusion Priors                  | 图像条件（§5.3）             | [arXiv:2310.12190](https://arxiv.org/abs/2310.12190) |
| Panacea: Panoramic and Controllable Video Generation for Autonomous Driving              | 多视角+世界模型（§5.6/应用） | [arXiv:2311.16813](https://arxiv.org/abs/2311.16813) |
| VideoBooth: Diffusion-based Video Generation with Image Prompts（CVPR 2024）             | ID/主体引导（§5.2）          | [arXiv:2312.00777](https://arxiv.org/abs/2312.00777) |
| DreamVideo: Composing Your Dream Videos with Customized Subject and Motion（CVPR 2024）  | ID/主体+运动（§5.2）         | [arXiv:2312.04433](https://arxiv.org/abs/2312.04433) |
| Champ: Controllable and Consistent Human Image Animation with 3D Parametric Guidance（ECCV 2024） | 人体动画/多条件引导（§5.7 相关） | [arXiv:2403.14781](https://arxiv.org/abs/2403.14781) |
| EchoMimic: Lifelike Audio-Driven Portrait Animations through Editable Landmark Conditions（AAAI 2025） | 音频条件（§5.5）             | [arXiv:2407.08136](https://arxiv.org/abs/2407.08136) |

> 通用控制（§5.7）暂以 Champ（多条件引导）与 VideoComposer（多信号组合）近似覆盖；综述 §5.7 本身引用的通用方法清单待原文双栏重排后补全。

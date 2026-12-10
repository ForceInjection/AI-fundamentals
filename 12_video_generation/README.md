# 视频生成模型（12_video_generation）

> 视频生成大模型的知识目录：以两篇综述为骨架（TMLR《Survey of Video Diffusion Models》93 页 +《Controllable Video Generation: A Survey》41 页），底座收敛于流匹配 DiT。领域月级迭代，条目均为快照口径（2026-12-09 起建）。

- 综述整理：[01-video-generation-survey-map.md](01-video-generation-survey-map.md)——两篇综述的地图式整理：范式演化（GAN/自回归→扩散→流匹配 DiT）、视频化三个新问题（时序一致/时空潜空间/数据算力）、VAE 演化线（2D 复用→混合→全 3D→因果）、实现与工程、可控性七类信号分类学；第六节给出综述缺口（视频 DiT 推理成本）作为本目录后续方向

## technologies/（关键技术拆解）

- [流匹配与整流](02-flow-matching.md)——旗舰视频模型的训练目标：ODE 向量场替代 SDE score、整流程序把采样轨迹拉直（少步采样的理论来源）、SD3 的 logit-normal 时间步加权；素材：Rectified Flow 原论文 + 流匹配教程 + SD3
- [3D token 化](03-dit-3d-tokenization.md)——视频 DiT 的架构分野与推理成本：DiT 的 patchify 缩放律、token 暴涨公式、分离式时空注意力 vs 3D 全注意力两条路线（CogVideoX/Wan/HunyuanVideo 对照）、对推理成本三块的直接含义；素材：DiT + CogVideoX + Wan + HunyuanVideo

## 精读系列（推理优化，本目录主攻方向）

- [NaviCache 精读](04-navicache-inference.md)——视频 DiT 缓存跳步的自校准卡尔曼滤波：三代方法缺陷（离线校准/零阶近似）、LGSSM 状态跟踪三组件（初始对齐/先验投影/观测修正）、误差界定理；Wan 2.1 2.23× 加速、HunyuanVideo 同包络 PSNR 优于 EasyCache
- [S²Q-VDiT 精读](05-s2qvdit-quantization.md)——视频 DiT 量化的两个观察与两组件：token 暴涨对 PTQ 的校准方差与学习困难冲击、Hessian 感知显著数据选择（SDS）、注意力引导稀疏 token 蒸馏（STD）；W4A6 无损 + W4A4 首探，3.9× 压缩

## papers/（论文归档，PDF 不入库）

> 全部论文的索引与 arXiv 下载地址见 **[papers/README.md](papers/README.md)**；PDF 只留本地（`.gitignore` 屏蔽），克隆后按链接下载放到对应子目录即可。

- **surveys/ 综述（底座）**：VDM 综述（[arXiv:2504.16081](https://arxiv.org/abs/2504.16081)，TMLR 2025-09，93 页）· 可控生成综述（[arXiv:2507.16869](https://arxiv.org/abs/2507.16869)，41 页，HKUST）
- **models/ 旗舰模型报告**：Movie Gen（Meta，96 页）· HunyuanVideo（腾讯，35 页）· Wan 2.1（阿里，60 页）· Open-Sora 2.0（18 页）· CogVideoX（智谱，30 页，ICLR 2025）
- **foundations/ 底座经典**：DDPM · DDIM · LDM · EDM · Rectified Flow · DiT · SD3 · 流匹配教程（8 篇按谱系排序）
- **inference/ 推理优化（本目录主攻方向）**：NaviCache（测试时自校准缓存）· S²Q-VDiT（视频 DiT 量化，谱系 ViDiT-Q → Q-VDiT → S²Q-VDiT⁺ TPAMI）
- **controllable/ 可控代表**：VideoComposer（结构/运动组合，NeurIPS 2023）· I2VGen-XL（图像条件级联）· DynamiCrafter（开放域图生视频）· Panacea（自动驾驶多视角）

## 相关目录

- [09_inference_system/kv_cache](../09_inference_system/kv_cache/)：视频 DiT 推理成本缺口（缓存复用/量化/并行）与 KV Cache 工程的同构视角
- [09_inference_system/minimax_m4](../09_inference_system/minimax_m4/)：MSA2 稀疏注意力（视频生成与理解共用的注意力底座）

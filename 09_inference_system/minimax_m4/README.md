# MiniMax M4（MiniMax-AI，2026-12）

> 技术报告 78 页逐节精读 + 三方口径对照（官方发布文 / 新智元实测 / 技术报告）。权重未开源（截至 2026-12-04，官方称「未来几周」），报告与公众号数字均为厂商口径，第三方数据仅 SemiAnalysis InferenceX 一处。

- 精读报告：[minimax-m4-report.md](minimax-m4-report.md)——MSA2 设计链逐层推演、MFlashKV 与 [kv_cache/04_memory_tiering](../kv_cache/04_memory_tiering/) 系列的系统侧/模型侧对照、部署栈（AFD/功耗外部性/Fast MegaEngine）、RL 三支柱（MSynth / CISPO+28 专家 / MOPD）、§6.6 自动密码分析与仓库审计实证、13 条公众号口径差异、折扣清单
- 路线对照篇：[mflashkv-vs-tiering.md](mflashkv-vs-tiering.md)——MSA2 + MFlashKV 与 memory-tiering 五篇论文的系统侧/模型侧对照：四个咬合点（缺一环即退回系统侧世界）、第六条路线「计划暴露」、vLLM/SGLang 支持快照与三条移植路径（2026-12-04 快照）
- 技术报告 PDF：[papers/minimax-m4-technical-report.pdf](papers/minimax-m4-technical-report.pdf)（78 页，GitHub MiniMax-AI/MiniMax-M4 归档，2026-12-04 抓取）

## 相关目录

- [kv_cache/04_memory_tiering](../kv_cache/04_memory_tiering/)：KV 分层缓存学术系列（DirectKV/Neo/Ellm/Strata/Flatcake）——MFlashKV 的系统侧对照面
- [deepseek_ascend](../deepseek_ascend/)：DeepSeek 昇腾开源栈；本目录同属「厂商模型 × 国产芯片」主题

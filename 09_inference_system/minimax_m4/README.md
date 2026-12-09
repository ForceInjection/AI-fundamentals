# MiniMax M4（MiniMax-AI，2026-12）

> 技术报告 78 页逐节精读 + 三方口径对照（官方发布文 / 新智元实测 / 技术报告）。权重未开源（截至 2026-12-04，官方称「未来几周」），报告与公众号数字均为厂商口径，第三方数据仅 SemiAnalysis InferenceX 一处。

- 精读报告：[minimax-m4-report.md](minimax-m4-report.md)——MSA2 设计链逐层推演、MFlashKV 与 [kv_cache/04_memory_tiering](../kv_cache/04_memory_tiering/) 系列的系统侧/模型侧对照、部署栈（AFD/功耗外部性/Fast MegaEngine）、RL 三支柱（MSynth / CISPO+28 专家 / MOPD）、§6.6 自动密码分析与仓库审计实证、13 条公众号口径差异、适用边界
- 路线对照篇：[mflashkv-vs-tiering.md](mflashkv-vs-tiering.md)——MSA2 + MFlashKV 与 memory-tiering 五篇论文的系统侧/模型侧对照：四个咬合点（缺一环即退回系统侧世界）、第六条路线「计划暴露」、vLLM/SGLang 支持快照与三条移植路径（2026-12-04 快照）
- 开源解析：[mflashkv-open-source.md](mflashkv-open-source.md)——MFlashKV 开源首读（2026-12-06 开源，HEAD `d9abc9d`）：公告四句口径逐句回源（99.4% 为介质单价推算、「性能一致」实为 99.3%+ 与容量变吞吐、昇腾适配有代码无论文数字）、论文三观察四设计、质量代价（training-free 检索崩到 32.8%，需两阶段续训）、代码走读（CUDA 两段式内核 / 昇腾裸 WQE / target 独占接管）、开源范围边界（I/O 引擎 ✅，MSA2/planner/serving ❌）与适用边界
- 论文解读：[mflashkv-paper.md](mflashkv-paper.md)——论文文本层全文通读（pdftotext 逐数核对）：companion paper 定位与两套硬件生态的分界（论文硬件中性、M4 报告列于超节点节、评估转 companion paper）、三观察四设计、评估全表数字复核、模型质量代价（training-free 32.8% → 续训恢复）、论文自己的五条边界
- 部署栈拆解：[m4-deployment-stack.md](m4-deployment-stack.md)——§3.3 五个系统对策逐节拆解：950DT vs GB300 规格差与 1,589 tps/卡、超节点三项内核优化（投机 online softmax / indexer 独立部署 / TP GEMM 融合）、MFlashKV 部署定位、AFD 工作点分析与 EP16 论证、功耗墙（外部性 + 占位投影消融）、Fast MegaEngine 持久内核链；硬件归属表、五条存疑与口径说明（式 20 系数 s / Figure 13 图注 / 真武 M890 身份 / 950DT 绝对规格 / Fast MegaEngine 数字出处）
- MFlashKV 论文 PDF：[papers/mflashkv-minimax.pdf](papers/mflashkv-minimax.pdf)（35 页，随开源仓库 docs/ 归档，2026-12-07 抓取）
- 技术报告 PDF：[papers/minimax-m4-technical-report.pdf](papers/minimax-m4-technical-report.pdf)（78 页，GitHub MiniMax-AI/MiniMax-M4 归档，2026-12-04 抓取）

## 相关目录

- [kv_cache/04_memory_tiering](../kv_cache/04_memory_tiering/)：KV 分层缓存学术系列（DirectKV/Neo/Ellm/Strata/Flatcake）——MFlashKV 的系统侧对照面
- [deepseek_ascend](../deepseek_ascend/)：DeepSeek 昇腾开源栈；本目录同属「厂商模型 × 国产芯片」主题

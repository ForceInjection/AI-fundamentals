# Token Factory 演讲项目

对外演讲《Token Factory》系列（南京大学校友分享）的完整素材库。两个版本：**1.0《AI 推理的成本革命》**（24 页，2026-09 已讲）、**2.0《词元工厂的四条路线》**（29 页，2026-11 在制——新增第三部分「四条路线」与审计口径、市场级指数证据）。

**对外图文讲解（1.0）**：[《Token Factory：AI 推理的成本革命》24 页 PPT 逐页配图讲解](talk-illustrated-1.0.md)——按 PPT 页序完整还原现场内容，适合直接阅读与转发。

**逐页口播**：已并入 [outline-2.0.md](outline-2.0.md) 各页「口播」段——全稿可直接排练，防追问与口径备料仍在各节备料条。

<img src="./img/cover.jpg" width="600" alt="Token Factory：AI 推理的成本革命 — 演讲封面"/>

## 2.0（在制，2026-11）

| 文件 | 说明 |
| --- | --- |
| [outline-2.0.md](outline-2.0.md) | **可排练版演讲提纲 2.0（自足稿）**：29 页/约 47 分钟；每页附「口播」段可直接念；新增第三部分「四条路线」（A 超节点/B 云巨头/C 独立厂商两子路线/D 模型厂商+三方分工收束页），沿用页正文只写更新点；六个反直觉点、Q&A 预判 24 条、演讲前数据核查清单 |
| `Token Factory 2.0：词元工厂的四条路线.pptx` | **2.0 deck 本体**（本地，不入库） |

## 1.0（已讲存档，2026-09）

| 文件 | 说明 |
| --- | --- |
| [outline-1.0.md](outline-1.0.md) | **可排练版演讲提纲（1.0 存档）**：四部分结构 + 时间分配 + 逐小节要点/数据/转场句/观众收获 + Q&A 预判 15 条 + 数据核查清单；第 07 页含三条防追问口播（电费口径/电费 8% 应答/利用率辨析） |
| [talk-illustrated-1.0.md](talk-illustrated-1.0.md) | **对外图文讲解**：PPT 24 页逐页配图（img/cover+01–23）讲解——「白菜化/Token 单位化 → 产品制造商 → 两件事 → 国产算力差距」全文口径 |
| `Token Factory_AI 推理的成本革命_最终版.pptx` | **1.0 deck 本体**（本地，不入库） |

## 对外发布

| 文件 | 说明 |
| --- | --- |
| [cluster-capacity-measurement.md](cluster-capacity-measurement.md) | 《Token 工厂的产能怎么算？》——Goodput 框架 + AIPerf 落地（概念公开、内部数据脱敏） |

## 素材库 references/

| 文件 | 说明 |
| --- | --- |
| [references/01-wechat-token-factory-model.md](references/01-wechat-token-factory-model.md) | 两年砍柴《Token工厂财务运营测算工具》微信原文（8 张 Sheet 模型全拆解，含下载方法） |
| [references/02-ai-factory-ecosystem.md](references/02-ai-factory-ecosystem.md) | AI Factory 定义/黄仁勋叙事/分类框架/全球格局 |
| [references/03-business-model-and-finance.md](references/03-business-model-and-finance.md) | 商业模式变革、财务测算结果、**电力占比口径矛盾辨析**、仓库成本锚点 |
| [references/04-cost-technology.md](references/04-cost-technology.md) | **物理三维框架（算/存/传 + 能量统一）**、模型架构稀疏化（MoE/MoD/MLA/DSA）、KV Cache、硬件代际、价格历史 |
| [references/05-jevons-demand-future.md](references/05-jevons-demand-future.md) | 杰文斯悖论、需求爆发数据、政策落地、未来方向 |
| [references/06-listed-companies.md](references/06-listed-companies.md) | **上市公司财报证据**：硅基流动招股书（毛利率 −24%）、CoreWeave 季报（66% 毛利仍净亏）、一级市场同行数据 |
| [references/07-tokenfactory-whitepaper-2026.md](references/07-tokenfactory-whitepaper-2026.md) | **TokenFactory 白皮书 2026**（九章云极 × InfoQ）结构化全文：八章核心内容、成本结构（60/10/8/10/10/2，「带宽人力」为合并项）、产业链三层、趋势风险、原文算术错误勘误 |
| [references/08-hf-open-models-summer-2026.md](references/08-hf-open-models-summer-2026.md) | HF《State of Open Models: Summer 2026 Observations》报告摘要：万亿参数开源竞赛、开源追平闭源、296 万个模型与 Agent 流量 |
| [references/09-model-price-performance.md](references/09-model-price-performance.md) | **模型性价比跃迁**：GLM-5.3-Flash 与 Qwen3.8-Flash 同日双发（2026-08-26）——性能/价格/架构数据、演讲用法、口径注 |
| [references/10-cluster-capacity-assessment.md](references/10-cluster-capacity-assessment.md) | **集群产能评估框架**（内部仓库引入）：SLO Goodput、单卡产能/集群日上限/日产值四数、品质承诺 P99 体系——「利用率是第一杠杆」的运营量化版 |
| [references/11-parameter-vs-throughput.md](references/11-parameter-vs-throughput.md) | **模型选型对产能的影响**：V4 Pro/Flash 实测——单卡产能 ~2×、同卡数端到端 3.8×、通信税（拓扑 NVLink/IB 决定税率） |
| [references/12-silicon-data-token-index.md](references/12-silicon-data-token-index.md) | **Silicon Data LLM Token 支出指数**：全市场平均支付价 8 月跌破 $1/百万、11-20 已至 $0.68（较峰值 −68%）且总支出翻倍——市场级价格锚点（11-23 增补核实） |
| [references/13-siliconflow-ipo-progress.md](references/13-siliconflow-ipo-progress.md) | **硅基流动港股 IPO 进展与招股书分析（2026-11）**：6-30 递表（18C/H 股）→ 10-19 备案已接收 → 11-20 证监会要求补充新增股东说明、尚未聆讯；日吞吐 478 亿→5,785 亿（11 倍）、国内第四 1.5% 份额；招股书 347 页本地分析——毛利率三段 83.3%→39.4%→−24.0%、经调整净亏 1.87 亿、供应商单一依赖 100%→20.4% 的分散化、行业增速 1,602.6% vs 公司 7.5 倍 |
| [references/14-token-economy-report-2026.md](references/14-token-economy-report-2026.md) | **信通院《词元（Token）经济发展研究报告（2026 年）》读图提炼版**（2026-09 出品，2026-11-23 逐页提取）：国家数据局定名「词元」、日均调用 140 万亿、词元价值光谱 10 万倍价值差、智算 2,185 EFLOPS、幻灭期研判与企业终止采购、六大趋势——含图 2 口径冲突等七条折扣清单 |
| [references/15-token-factory-landscape.md](references/15-token-factory-landscape.md) | **词元工厂的四条路线——行业真方案盘点素材（2.0）**：A 超节点软硬一体（CloudMatrix384/浪潮 HC1000/新华三 UniPoD）/ B 云巨头 MaaS（火山 49.5%/阿里 Token Hub）/ C 独立厂商两子路线（硅基流动补贴派 −24% vs 趋境技术派跨过成本线）/ D 模型厂商自营（智谱亏 47 亿、提价 83%）——含 NVIDIA 五档定价一手出处、行业锚点与待补清单（11-23 起） |

## 演示与品牌资产

| 文件 | 说明 |
| --- | --- |
| `《流言终结者》演示：GPU与CPU对比.mp4` | **现场演示视频**：GPU 与 CPU 执行对比（讲座互动环节用，本地不入库） |
| `Transwarp 带文字 白色/红色logo+股票代码-中文.png`（两枚） | 星环科技品牌 logo，deck 封面/尾页嵌入用（已在 git 跟踪，md 无引用） |
| `img/`（cover + 01–23） | 1.0 deck 逐页截图，[talk-illustrated-1.0.md](talk-illustrated-1.0.md) 配图 |

## 注意

- **入库口径**（`.gitignore`）：`*.pptx`、`*.pdf`、`~$*` 不入库；两个 deck 本体仅本地留存
- references/01–12 的市场数据均为 2026 年 8 月搜索所得；**2026-11-23 增补**：12（token 指数 11-20 新低 $0.68 + 总支出翻倍）、13（硅基流动 IPO 进展、2025 年报口径数据与招股书 347 页本地分析）、14（信通院《词元经济报告》50 页读图提炼）、15（四条路线盘点）。引用前请按各文件头部时点复核
- 公众号原文全文原则上仅本地留存、提炼版入库（13/14 的 fulltext 读图或提炼完成后已删除）
- **演讲前核查**：按 outline-2.0 §十 数据核查清单执行（演讲前 3 天；SDLLMTK 指数演讲前 1 天再查）

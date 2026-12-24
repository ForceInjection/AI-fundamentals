# AI Agent 开发与实践

大模型本身只会生成 token，真正能够端到端完成复杂任务的是围绕模型搭建起来的 Agent 系统：它需要有自己的认知回路、可靠的上下文与记忆管理、标准化的工具接口，以及稳定的运行基础设施。本目录按照这一工程路径自下而上展开，从认知理论与架构设计，到上下文、记忆、工具协议、Sandbox 等核心工程组件，再到多智能体协作、企业级系统落地与前沿学术研究，给出一条可复用的生产级智能体建设路线。

读者可以按模块深入——想先把理论脉络理清就从「核心理论与框架」开始；想直接看能跑的系统就跳到「实战项目与代码」；关心工程化边界则优先阅读 Agent Infra 与记忆/上下文两章。**零基础想从外部课程学起，先看 [Agent 学习课程 Hub](./agent_course_hub/README.md) 中的学习路线图。**

---

## 1. 核心理论与框架

一个复杂场景往往需要多个 Agent 分工协作：有的做规划，有的做执行，有的负责反思与审计。本章先把单体 Agent 的认知循环讲清楚，再延伸到多智能体之间的通信与协作模式，以及数据、世界模型等特定方向的认知范式，为后续所有工程决策提供理论锚点。

### 1.1 多智能体系统 (Multi-Agent Systems)

聚焦于多个智能体如何通过通信与协作解决单一智能体难以处理的复杂问题，涵盖 BDI（信念-愿望-意图）架构、通信总线机制及企业级落地框架。

- [多智能体AI系统基础：理论与框架](./multi_agent/02_part1_multi_agent_ai_fundamentals.md) - 深入解析多智能体系统的核心理论，包括 BDI 架构、多 Agent 协作与通信机制，以及 LangGraph 框架的底层原理。
- [企业级多智能体 AI 系统构建实战](./multi_agent/03_part2_enterprise_multi_agent_system_implementation.md) - 基于 LangGraph 的架构设计与企业级代码落地，涵盖状态管理、消息总线设计以及系统监控等生产级需求。
- [评审、修改、测试、裁决：Claude Code 多会话协作实践手册](./multi_agent/01_claude-code-multi-session-playbook.md) - Claude Code 原生多会话协作的操作手册：从上下文隔离与多视角评审出发，覆盖跨窗口消息、Agent Teams 编队与 Dynamic Workflow 三条路线，附消息模板、审批规则、故障排查与评判者（judge）设计。配三张手绘图；其 skill 化与端到端实测见[《一个人调度四个角色》](./agent_skills/02_multi-role-agent-skill.md)。

### 1.2 智能体设计模式 (Agent Design Patterns)

单个 Agent 内部到底如何组织「思考→行动→反思」？这里汇总了业界经过验证的主流模式，包括推理-行动交织的 ReAct、面向复杂长文本创作的写作工作流、对话系统中的指代消解，以及在真实业务中落地的 TradingAgents 等案例。

- [Cursor IDE ReAct Agent 技术架构深度分析](./agent_design/deep-dives/01_react-agent.md) - 以 Cursor IDE 为标本，深度解析 ReAct 推理-行动循环在真实产品中的工程落地：分层架构、工具调用、上下文管理与性能优化。
- [确定性工程驯服不确定的 Agent：OpenCodeReview 三阶段架构深度解析](./agent_design/deep-dives/06_open-code-review-deep-dive.md) - 基于阿里开源项目源码与论文的原理分析：规则引导调度、有界工具审查循环、信息边界反思如何以确定性约束超越自由 Agent（SEM-F1 25.1% vs 11.6%），并提炼可迁移的 Agent 设计原则。
- [技术博客撰写 Agentic RAG Agent 系统设计](./agent_design/deep-dives/03_writing-agentic-agent.md) - 针对复杂长文本内容创作领域的智能体工作流架构设计与实践优化。
- [支持多轮对话指代消解的 ChatBot 系统：架构设计与实现详解](./agent_design/deep-dives/04_coreference-resolution-dialogue-system.md) - 探讨高级对话状态管理、上下文理解以及多轮交互中的指代消解技术。
- [12-Factor Agents - 构建可靠 LLM 应用的原则](./concepts/12-factor-agents-intro.md) - 借鉴云原生应用设计理念，提出构建高可靠、可扩展 LLM 应用的 12 要素原则。
- [七张图看懂 Jev：Agent 的每一步都需要大模型吗](./concepts/jev-seven-charts.md) - 手绘图解 TypeSafe 的决策模型 Jev（System One Models）：三种接口零幻觉、判断与生成的分工、confidence ≠ 准确率、三档置信度门禁与成本账；数字对照官方 docs 与 Browser Use 实测记录。
- [递归自我改进：从 60 年的思想实验到 Gemini 4 的研发战略](./concepts/recursive-self-improvement.md) - RSI 概念谱系与三级工程台阶：Gödel machine 证明不可行、AlphaEvolve 反哺训练基础设施（kernel +23%、调度回收 0.7%）、DGM 自改（SWE-bench 20.0%→50.0%）、2026 年三家实验室把 RSI 升级为研发战略；附 METR 时间线、三条边界（无权重级自改/范式跃迁未见/评测即靶子）、开源复现 OpenEvolve 与带适用边界的总评。全部数字经一手来源核对，Gemini 4 案例出处为 DeepMind 官方播客。
- [TradingAgents-CN 多智能体设计与交互分析](./agent_design/deep-dives/05_trading-agents-cn.md) - 探讨大模型技术如何创造商业价值，以及交易领域的智能体设计与交互分析。
- [All Agentic Architectures 深入详解](./agent_design/deep-dives/02_all-agentic-architectures-deep-dive.md) - 系统梳理 17 种可运行的 LangChain + LangGraph 智能体架构（Reflection、ReAct、Planning、Blackboard、Ensemble、Tree of Thoughts、Graph World-Model、Metacognitive 等），覆盖从单 Agent 到多 Agent、从记忆推理到安全可靠的完整设计谱系。
- [DeepSeek 把整个 App 开放成了 API：全家桶应用 API 深拆](./agent_design/deep-dives/07_deepseek-app-api-deep-dive.md) - 基于官方文档与开源 Demo 源码（chat-demo v0.1.1）拆解 2026-11-13 发布的全家桶应用 API：三协议服务端工具与内容块协议、深度思考搜索的 20 步工具循环、signature 多轮记忆边界、被托管参数清单、工具计费口径（按查询词条数计费、被拦截网页照常计费），以及纯前端 Demo 如何直连官方 API 复刻 App 体验。含作者独立测量（默认开思考、safety_tokens 字段、计费双字段实证）与三张手绘机制图。

### 1.3 数据智能体 (Data Agents)

用自然语言直接查数据、做分析、出报表，是 Agent 在企业里最容易创造商业价值的场景之一。但真实的企业数据环境有权限、成本、语义歧义等一系列硬约束。本节用四篇深拆覆盖三个视角：领域综述与自治分级、生产案例的机制落地、开源项目的源码实现。阅读路线与资产清单见[专题门户](./data_agent/README.md)。

- [数据智能体：是重塑生产力的“自动驾驶”，还是换壳的平庸炒作？](./data_agent/data-agent-survey.md) - Data Agent 综述深拆（arXiv:2510.23587 v3）：L0–L5 自治分级与五次跃迁、L1/L2/Proto-L3 三张系统地图（约 32/60 余/11 个系统）、L2→L3 四个缺口，附领域九篇综述的分类轴对照与折扣清单。配手绘阶梯图。
- [Agent 的领域知识工程：美团搜索运营本体实践深拆](./data_agent/data-agent-knowledge-engineering.md) - 美团服务零售搜索运营 Data Agent 生产案例深拆：把分析师隐性知识固化为实体/关系/指标注册的业务语义层，配脚本硬门禁与独立 Verifier 治理幻觉，四层指标加三层漏斗评测长程任务；效果数字全部标注自报口径与折扣清单，独立 Verifier 设计与信息边界等评审纪律对照，转述断言经外部来源逐条核对。配手绘机制图。
- [WrenAI 深拆：把 SQL 生成让位给 Agent 之后](./data_agent/wrenai-deep-dive.md) - WrenAI（★18.6K）@ `f985275` 换血架构深拆：旧 Docker 三件套冻结为 Classic，main 转向 agent-native（Rust 语义引擎 + CLI + Skills），SQL 生成让位给用户 coding agent；CTE 规划链、五层治理执行与 README 宣称逐条核对。
- [SQLBot 源码深拆：一次问数的五次调用与四道安全闸](./data_agent/sqlbot-deep-dive.md) - SQLBot（★7.4K）@ `69ccd04` 深拆：2236 行 LLMService 的五次调用管线、pgvector 三类向量的三层 schema linking 漏斗、「不信任 AI 返回 tables」的四道安全闸；行权限 LLM 改写与闭源 xpack 的开源/闭源切分辨析。

### 1.4 智能体认知模型 (Cognitive Models)

让 Agent 像人类一样建立对物理与数字世界的内部模型、能够预测未来并进行长期规划，是从「任务型助手」走向「自主性智能」的关键跳转。

- [世界模型简介：智能体理解世界的内部引擎](./concepts/world-model-introduction.md) - 解析智能体理解世界的内部引擎，涵盖 RSSM、JEPA 架构及生成式世界模型的最新进展。
- [JEPA 深度解析：路线之争、动作世界模型与「我解决了 JEPA」复现实测](./concepts/jepa-deep-dive.md) - JEPA 科普（路线之争 / 表征坍缩 / 抽象度甜点）+ 「I have completely solved JEPA」热帖的 24 小时社区复现实测：切空间 Δz 语言接地机制的成立项与三个结构性局限，40 个 LIBERO 任务实测对拍（51.7% vs 17.5%），泄露图对拍方法论与开源跟踪。

---

## 2. 核心组件与工程

理论落地的关键在于工程组件是否足够牢靠。本章拆解智能体系统的四块核心底座——上下文窗口的动态管理、长短期记忆系统、标准化工具互操作协议、以及支撑系统运行的底层 Agent Infra——回答「怎么把系统真正推进到生产」的工程问题。

### 2.1 上下文工程 (Context Engineering)

上下文窗口是 Agent 的「工作记忆」，也是成本与性能的最大变量。哪些东西应该装进去、哪些应该压缩或丢弃、如何和检索系统携手，就是上下文工程要回答的问题。

- [上下文工程原理](./context/context-engineering-principles.md) - 介绍动态上下文组装的理论基础、实现机制及性能权衡。
- [面向 AI 智能体的高效上下文工程](./context/anthropic-context-engineering-zh.md) - 深度翻译并解读来自 Anthropic 官方的 Context Engineering 最佳实践与提示词技巧。
- [基于上下文工程的 LangChain 智能体应用](./context/langchain-with-context-engineering.md) - 结合 LangChain 框架，展示如何在实际工程中落地上下文组装与管理策略。
- [字节 OpenViking 深度剖析：AI Agent 的“第二大脑”与上下文革命](./context/openviking-deep-dive.md) - 字节跳动开源的 AI Agent 上下文数据库深度解读，学习其基于文件系统范式统一管理记忆与资源的架构创新。
- [上下文工程原理简介](./context/context-engineering-intro.md) - 以通俗易懂的方式介绍上下文工程的核心概念，从提示词工程到动态上下文组装的演进。
- [Claude Code 上下文压缩机制深度解析](./context/claude-code-context-compression.md) - 深度剖析 Claude Code 如何在不丢失核心逻辑的前提下主动丢弃冗余信息，保证复杂任务长时稳定运行。

### 2.2 记忆系统 (Memory Systems)

纯依赖上下文窗口的 Agent 在跳出当前会话后就「失忆」了，个性化与长期协作无从谈起。本节从理论模型、主流架构到 MemoryOS、Mem0 等落地方案，给出赋予 Agent 长期记忆的完整设计选型。

- [AI 智能体记忆系统](./memory/README.md) - 涵盖基于主流设计模式的增强型分层记忆架构设计图及各子模块导读说明。
- [AI 智能体记忆系统：理论与实践](./memory/research/theory/ai-agent-memory-theory.md) - 系统性梳理记忆系统的理论模型、技术路线与演进方向。
- [MemoryOS 智能记忆系统架构设计与开发指南（2026-03）](./memory/research/systems/memoryos-architecture-guide.md) - 模块化智能记忆管理系统的详细设计，涵盖多模态记忆、实体识别与图谱构建。
- [AI 记忆系统 Mem0 快速入门](./memory/research/systems/mem0-quickstart.md) - 个性化记忆库 Mem0 的实战指南，展示如何为应用快速接入用户记忆能力。
- [从硅谷杀出的 AI 记忆革命：MemMachine 如何重新定义智能体交互体验](./memory/research/systems/memmachine-deep-dive.md) - 深度解析 MemMachine 如何通过创新架构重新定义智能体交互体验与长记忆管理。
- [Hermes Agent 内存管理架构：源码解析与设计哲学](./memory/research/systems/hermes-agent-memory-management.md) - 深度解析 Hermes Agent 的四层内存栈架构与设计哲学。
- [大模型 Agent 记忆系统：理论基础与交互机制](./memory/research/theory/llm-agent-memory-survey.md) - 系统梳理大语言模型 Agent 记忆系统的理论基础、分类机制与最新学术研究进展。
- [记忆系统已死，而记忆管理永存](./memory/research/theory/memory-systems-are-dead.md) - 探讨独立记忆系统向 Agent 框架内化的结构性演进趋势。

### 2.3 工具与互操作性 (Tools & MCP)

Agent 的能力边界很大程度上由它能调用哪些工具决定。以 MCP 为代表的跨平台协议、以 Claude Skills 为代表的工具封装规范，正在把分散的集成方式统一成可互操作的标准。

- [深度解析 MCP 与 AI 工具化的未来](./mcp/docs/01_deep_dive_into_mcp_and_the_future_of_ai_tooling.md) - Anthropic 推出的 Model Context Protocol (MCP) 原理与实战，探讨 AI 工具链的未来。
- [用 agent 逆向一个 agent：REA 拆解 Codex.app 实战](./mcp/docs/02_reverse_engineer_anything_in_practice.md) - 27 万 star 的逆向工程 MCP（REA）本机实测：用 ollama 与 Codex.app 三层目标走通 fail-closed 三道闸门、预算对照实验与视图投影阶梯，提炼可迁移的六条 agent 工具设计纪律。配三张手绘图。
- [给 Claude 写本“标准操作手册”：Agent Skills 实战与深度解析](./agent_skills/01_claude_skills_guide.md) - 扩展智能体能力的工具定义规范、调试方法与最佳实践。
- [一个人调度四个角色：多会话协作 Skill 的实测与边界](./agent_skills/02_multi-role-agent-skill.md) - 把《[评审、修改、测试、裁决](./multi_agent/01_claude-code-multi-session-playbook.md)》装进一个用户级 skill：四个角色各开一个会话、一个人调度与拍板的实践，含三层结构、端到端实测、四个缺口与设计边界。配三张手绘图。
- [12 小时、636 个测试：自驱型 Skill 能走多远](./agent_skills/03_self-driving-skill-for-complex-projects.md) - 从 Simon Willison 的 SPARQLite 实验切入，区分 Skill 的策略层与运行时：Skill 单独适合单会话有界任务，跨 session 的复杂项目需要 Workflow 或 Agent SDK harness。含协作层、编排层、运行时三层路径与最小骨架。配三张手绘图。
- [Claude Skills 构建完整指南 (PDF)](./agent_skills/01_the_complete_guide_to_building_skill_for_claude.pdf) - 官方提供的高阶指导手册，详细说明如何为 Claude 扩展自定义技能。

### 2.4 基础设施 (Agent Infrastructure)

Agent Infra 是「让 Agent 能真正可靠运行、能操作真实世界、能被规模化托管」的那层底座——沙箱隔离、执行环境、编排引擎、运维接入等环节决定了系统能否从 demo 走向生产。本节盘点了 DeepSeek Harness、OpenHarness、Kagent、Agent Sandbox 等主流方案的架构思路。

- [AI Agent 基础设施——三个决定性层次：工具、数据、编排](./agent_infra/01_ai-agent-infra-stack.md) - 全面梳理工具层、数据层与编排层的三层架构体系。
- [AI Agent 基础设施的崛起](./agent_infra/02_the-rise-of-ai-agent-infrastructure.md) - 分析基础设施生态的演进趋势、核心玩家与未来投资方向。
- [OpenHarness 深入浅出：解密开源智能体基础设施](./agent_infra/03_openharness-deep-dive.md) ([配套 PPT](./agent_infra/03_openharness-deep-dive.pptx)) - 大型语言模型 (LLM) 在推理与生成能力上取得了突破性进展，但它们本身受限于静态的上下文窗口，无法直接与真实世界进行交互。要让模型成为能够自主解决复杂任务的工程化智能体 (Agent) ，必须为其配备执行动作的工具、持久化的记忆以及安全隔离的运行边界。这就是“智能体基础设施” (Agent Harness) 的核心使命。
- [4 个工具、42 家供应商、11 万 star：Pi 的极简 harness，与 DeepSeek Harness、OpenHarness 的路线对比](./agent_infra/04_pi-agent-deep-dive.md) - 极简 Agent harness 源码深读（Pi @ `a276dabe5`）：默认 4 个工具、系统提示实测 677 token、41 个事件与「内置实现可被撞名整体接管」的可替换协议、42 家供应商的统一层；并与 DeepSeek Harness（「一切皆插件」——其 LLM 层用的正是 Pi 的 pi-ai 包）、OpenHarness（43+ 工具、大而全）做路线对比，附六条诚实边界。配两张手绘图。
- [一切皆插件：DeepSeek Harness 是怎么把 Agent 装起来的](./agent_infra/05_deepseek-harness-deep-dive.md) - 拆解 DeepSeek 开源的 Agent 框架 dsh：基于 Cordis 的「一切皆插件」架构（连 agent loop 本身都是插件）、profile/bundle 分层组装、事件溯源会话日志、四个内置预设与能力 seam，以及它在开发者预览阶段必须正视的四条边界；文末推荐《Harness工程实战》一书。
- [DeepSeek Harness：一本书讲透 Agent 怎么组织](./agent_infra/06_deepseek-harness-book-charts.md) - 书介与概念图解（图解《DeepSeek Harness 技术入门与架构原理》）：以同模型换 Harness 差 8.6 分的评测数字切入，用五张手绘图讲清 Harness 的位置、「一切皆插件」、Skill/Tool/Hook 与 Guard/Approval/Sandbox、四套 Preset；概念解释对照 dsh 源码核对结果，并评点全书「先跑起来、再拆开、最后动手」的认知阶梯。
- [一天 300 万个沙盒：DeepSeek 怎么给 Agent 造环境](./agent_infra/07_dsec-deep-dive.md) - 深度解读梁文锋署名的 DSec 论文（arXiv:2609.22978）：单单元 160 节点、日 300 万沙盒的生产平台，如何用分层组合、按需镜像加载与高密度资源管理撑起 Agent RL 的执行环境，以及 Agent 钻训练环境漏洞的生产实录。
- [Agent Sandbox 的演进与设计范式](./agent_infra/08_agent-sandbox-design.md) ([配套 PPT](./agent_infra/08_agent-sandbox-design.pptx)) - 探讨 Agent Sandbox 的核心设计理念，对比 OpenShell、Sandlock 等沙箱方案，揭示从“硬件级隔离”向“策略优先”演进的技术趋势。
- [深度解析 Kagent：从零打造 Kubernetes 运维智能体](./agent_infra/09_deep-dive-kagent-k8s-ops-agent.md) ([配套 PPT](./agent_infra/09_deep-dive-kagent-k8s-ops-agent.pptx)) - 深度解析 Kagent 的核心架构与工作机制，并以“构建阿里云 ACK 运维智能体”为实战案例，展示大模型与运维工具的编排。
- [云原生 AI Agent 基础设施：OpenClaw Operator 架构深度解析](./agent_infra/10_openclaw-operator-deep-dive.md) - 深入探讨 OpenClaw Kubernetes Operator 的核心架构设计与工程实践，涵盖从 Server-Side Apply 的冲突解决到 StatefulSet 的持久化绑定，以及容器级软隔离与进程级沙箱的安全边界设计。
- [Claude Code Sandbox 安全隔离机制解析](./agent_infra/11_claude-code-sandbox.md) - 从 Claude Code 的实际运行环境切入，系统性地探讨其面临的安全挑战及核心防护边界，深度剖析基于 Bubblewrap 的底层隔离架构与工程实现。
- [DeepSeek-TUI 实战：榨干 DeepSeek V4 长上下文红利的命令行编程 Agent 实战指南](./agent_infra/12_deepseek-tui-in-practice.md) - 以 DeepSeek V4 的 1M 超长上下文与前缀缓存为切入点，走通从安装、配置到 Plan/Agent/YOLO 审批模式的完整实战闭环，并通过“发现 Bug → 修复 → 验证”演示 Coding Agent 的典型工作流。
- [扩展托管智能体：让决策与执行解耦，各行其职](./agent_infra/13_scaling-managed-agents.md) - 探讨 AI 原生基础设施的“POSIX 时刻”，通过定义通用接口解耦智能体应用与底层模型，实现长周期任务智能体的灵活托管与扩展。
- [在 Elasticsearch 之上实现一个虚拟文件系统](./agent_infra/14_virtual-filesystem-elasticsearch_zh.md) ([Implementing a virtual filesystem over Elasticsearch](./agent_infra/15_virtual-filesystem-elasticsearch.md)) - 以 Mintlify 的虚拟文件系统设计为蓝本，在 Elasticsearch Serverless 之上实现 `ElasticsearchFs`，通过 DLS 做访问控制、在内存中支撑 `ls`/`cd`/`find`，并用两阶段检索优化 `grep`，为 Agent 暴露一层形似 POSIX 的只读文件接口。
- [Agent Substrate 深拆：Google 给百万级 Agent 造的沙箱底座](./agent_infra/16_substrate-deep-dive.md) - Google 主导、捐入 CNCF 生态的 K8s Agent 沙箱运行时深拆（@ `cf5768a0`）：Actor/Worker 快照复用实现 10-30x 超售、双层资源模型绕开 apiserver 规模瓶颈、请求停车吸收池饱和抖动、沙箱内零凭证的零信任安全模型；性能数字均为官方口径并附安全 In Progress 诚实清单，配手绘机制图。

---

## 3. 实战项目与代码

看过理论之后，真正让人理解 Agent 的还是一份能跑起来的代码。本章给出从按业务场景组装的完整系统到面向单点能力的小型工具集，帮助开发者把前两章的组件拼接成可落地的应用。

### 3.1 完整系统实现

三份端到端可运行的示例，覆盖从对话系统、多智能体协作到 MCP 工具暴露三类典型场景，代码结构与工程细节均与理论章节直接对应。

- [多轮指代消解对话系统](./agent_design/coref-dialogue-system/README.md) - 基于深度学习和 NLP 技术的多轮指代消解对话系统完整实现，支持实体识别、状态管理与微服务部署。
- [企业级多智能体 AI 系统](./multi_agent/multi_agent_system/README.md) - 基于 Python 构建的完整 MAS (Multi-Agent System) 实现，包含异步通信总线、状态监控与容错机制集成。
- [MCP 智能体演示项目](./mcp/mcp_demo/README.md) - Model Context Protocol 服务端与客户端完整示例代码，展示如何快速暴露本地计算资源与数据。

### 3.2 专项工具与集成

面向文档翻译、记忆集成等特定任务的小型积木——既可独立使用，也可作为构造更复杂系统的零件。

- [PDF Translator Skill](./agent_skills/pdf_translator/README.md) - 结合 OCR 与大语言模型的文档处理工具，支持高精度的多模态解析与结构化翻译。
- [multi-session-collab Skill](./agent_skills/multi-session-collab/README.md) - 评审/修改/测试/裁决的多会话协作 skill：选路、任务卡与回报模板、findings schema 与 rubric、启动清单脚本；目录内含仓库副本与安装方式。
- [使用 LangChain 实现智能对话机器人的记忆功能（LangChain 0.3+ / LangGraph 版）](./memory/langchain/langchain_memory.md) - 演示多种记忆模式 (ConversationBuffer, Summary 等) 在 LangChain 框架中的代码实现。
- [LangChain 记忆功能演示（LangChain 0.3+）](./memory/langchain/code/README.md) - 包含基础记忆类型、智能客服应用和现代 LangGraph 记忆管理的完整可运行演示项目。

---

## 4. 前沿研究与报告

Agent 领域的技术脉络仍在快速演化。本章保留了我们追踪的学术论文与行业报告清单，供技术选型、架构演进与未来规划时作前瞻性参考。

### 4.1 行业洞察报告

汇集主流技术社区与咨询机构的深度调研报告，分析 Agent 工程化的现状、痛点与开发者生态演进。

- [智能体工程现状](./reports/langchain-state-of-agent-engineering.md) - 解析 2024 年度 Agent 领域的最新技术趋势、主流框架占比与开发者核心诉求。
- [DeepSeek《系统性风险管理政策摘要》精读](./reports/deepseek-systemic-risk-policy.md) - 开源权重渠道的无护栏评测、边际风险对标与 L1-L3 发布规则；失控风险明确列入自我改进，附政策原文 PDF。
- [AI 发现的密码学弱点影响了什么](./reports/ai-crypto-event/ai-crypto-event.md) - 2026 年 11-12 月 AI 密码分析事件拆解：「银河级」格攻击为何打不中现实参数、256 位椭圆曲线的信心危机、CIRG 披露制度首单；结论按「未受影响/理论受影响/信心受影响/制度受影响」分层。15 份原文存档（其中 10 份一手）于 references/。

### 4.2 学术前沿论文

精选 AI Agent 领域的核心论文，涵盖工作流综述与深度研究智能体等前沿突破。

- [论文解读：深度研究智能体（Deep Research Agents）的定义与核心能力](./papers/deep-research-agent.md) - 探讨深度研究智能体的定义、多步推理规划能力、核心架构设计与评估基准。
- [A Survey on Agent Workflow – Status and Future - 速览](./papers/agent-workflow-survey.md) - 系统性总结涵盖 24 种主流 Agent 工作流模式的权威综述论文。
- [Agent 核心论文资源](./papers/README.md) - AI Agent 领域必读核心论文的持续更新索引与解读。

---

## 5. 学习入口与外部资源

本目录的深度文章适合"想懂原理"的读者；想从零系统学习 Agent 开发，或寻找外部课程与参考项目，从这里开始。

- **[Agent 学习课程 Hub](./agent_course_hub/README.md)** - 按「知名度 × star 数 × 开源」筛选的外部课程与项目导航（star 数 2026-08-24 实时核实）
  - [Agent 学习路线图：先跑通，再理解，最后造轮子](./agent_course_hub/learning-roadmap.md) - 七个阶段循序渐进，每阶段附参考课程、项目与本仓库关联文章
  - [2026 年 AI Agent 学习路线图：先跑通，再理解，最后造轮子](./agent_course_hub/2026-agent-learning-roadmap-blog.md) - 学习路线图的对外发布版，仓库内部链接替换为 GitHub 直链，适合公众号等渠道发布
  - [Agent 学习课程 Hub](./agent_course_hub/agent-course-hub.md) - 系统课程 4 门、开源框架 8 个、Harness/编码 Agent 7 个、案例库与生态协议 6 个
  - [Agent 术语速查](./agent_course_hub/glossary.md) - 27 个高频术语按七类分组，一句话解释 + 本仓库深读文章与官方出处

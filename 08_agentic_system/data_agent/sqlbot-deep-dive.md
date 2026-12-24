# SQLBot 源码深拆：一次问数的五次调用与四道安全闸

> **仓库**：[dataease/SQLBot](https://github.com/dataease/SQLBot) @ `69ccd04`（v1.10.5，2026-12-24 clone，浅克隆），★7.4K；许可：FIT2CLOUD Open Source License（GPLv3 + 附加条款：不得改动 Logo 与版权信息）。
> **核对**：2026-12-24。全部断言锚定该 HEAD 源码，锚点格式 `文件:行`；README 宣称逐条核对见第四节。

## 结论先行

SQLBot 是 DataEase 团队的开源智能问数系统（ChatBI）。它的工程答案是「产品内管线 + 不信任生成结果」：一次自然语言提问收口在 2236 行的 `LLMService` 类里，最多触发 5 次 LLM 调用（问题补全、关键词提取、选数据源、生成 SQL、生成图表），每一步写入审计日志；SQL 落地前要过四道安全闸：方言级只读校验、CTE 感知的表名白名单、行权限改写后复检、结果行数双保险。RAG 的三类向量（SQL 示例、术语、表元数据）全部存在自己控制的 Postgres（pgvector），embedding 模型随镜像内置。需要打折的地方同样明确：行/列权限的规则引擎在闭源 xpack 包里，开源仓只有胶水层；全仓没有任何 Text-to-SQL 基准，backend/tests 下 69 个测试文件几乎全是安全回归与工程测试。

主要判断：

1. 管线的全部逻辑收口在 `LLMService`（backend/apps/chat/task/llm.py:102），主流程 `run_task`（llm.py:1485-1803）十一步走完，另有行权限改写、分析、预测、猜你想问四个独立 LLM 调用；审计用 `OperationEnum` 记录 16 步操作（chat_model.py:35-52）。
2. 提示词工程有两个特色：XML 风格规则标签体系（`<Rules><SQL-Generation-Process>` 等，backend/templates/template.yaml），以及用「预置 AI 确认回复」伪造多轮对话来锁定规则遵循（`init_messages`，llm.py:294-310）。
3. schema linking 是三层漏斗：数据源向量预筛 → 表融合评分（α·向量 + (1-α)·关键词档位分，显式表名无条件保留，上限 10 张）→ M-Schema 拼接一跳外键邻接表。
4. SQL 安全四道闸的关键假设写在注释里：「不信任 AI 返回的 tables」：sqlglot 从 SQL 本身做 CTE 感知的表名提取，对照白名单，越表拒绝。
5. 行权限的实现方式是「LLM 改写 SQL 注入 WHERE」，属于生成式执行，好在改写后要重新过校验闸；规则本体在闭源 xpack，开源侧无法完整审计。
6. 「越问越准」（术语库 + SQL 示例库 + 自定义提示词）的运营回路与美团篇同构，但其中自定义提示词功能被 License 校验门控，术语与 SQL 示例开源。

## 一、五次调用问数：管线与提示词工程

![SQLBot 问数管线与四道安全闸（依据 dataease/SQLBot @ 69ccd04 源码绘制）：五次 LLM 调用（补全、关键词、选数据源、生成 SQL、生成图表）串起三层漏斗与四道安全闸，16 步审计全程落库](img/sqlbot-01-pipeline-gates.png)

### 1.1 管线全景

后端是 Python 3.11（pinned）+ FastAPI 0.115.x + SQLModel + Alembic 的单体应用（backend/main.py:101-267 组装），容器内由 supervisord 同时拉起 8000 主应用、8001 独立 MCP 进程（FastApiMCP，只暴露 7 个操作，main.py:237）、内嵌 PostgreSQL 与 g2-ssr Node 图表服务。

一次提问的主流程 `run_task`（llm.py:1485-1803）：

1. **问题补全** `complete_question`（llm.py:434-519）：LLM 补全多轮对话中的指代，失败回退原问题；补全结果只用于检索，不影响原问记录。
2. **关键词提取** `extract_keywords`（llm.py:578-653）：先判断是否闲聊（闲聊直接返回 `ERROR:NOT_DATA_QUERY`），再提取关键词并经术语库同义词扩展。
3. **知识召回**：术语模板（llm.py:372）、SQL 示例模板（llm.py:521）、自定义提示词（llm.py:406，xpack 门控）依次过滤注入。
4. **表筛选** `choose_table_schema`（llm.py:655）：走 1.4 节的三层漏斗。
5. **选数据源** `select_datasource`（llm.py:876-1038）：向量预筛后 LLM 从候选 JSON 里选 id，返回值必须在候选集合内（llm.py:974-976 白名单校验）；单候选直接跳过 LLM。
6. **生成 SQL** `generate_sql`（llm.py:1040）：要求 JSON 输出 `{"success", "sql", "tables", "chart-type", "brief"}`。
7. **SQL 安全闸**（llm.py:1585-1598）：见第三节。
8. **行权限改写** `generate_filter`（llm.py:1196）→ `build_table_filter`（llm.py:1147）：过滤条件 JSON 交 LLM 重写 SQL 注入 WHERE，改写后重新过校验。
9. **执行** `execute_sql`（llm.py:1433）→ `exec_sql`（backend/apps/db/db.py:983），前置只读校验，结果截断 1000 行（`save_sql_data`，llm.py:1413-1428）。
10. **图表配置** `generate_chart`（llm.py:1213）：第二次 LLM 调用产出坐标轴与字段 JSON。
11. **渲染** `request_picture`（llm.py:2022）：非会话流场景 POST 给 g2-ssr 生成 PNG；会话页面走前端 AntV G2 v5 交互图（frontend/src/views/chat/component/BaseG2Chart.ts:3）。

每一步写 `chat_log` 审计：`OperationEnum` 定义 16 步操作（chat_model.py:35-52），落库内容含 token 用量、reasoning_content、失败原因枚举（completed / invalid_output / model_error / query_too_long）。`ChatFinishStep` 允许管线提前终止。这套逐步审计是「越问越准」运营回路的数据地基，与美团评测篇的 manifest 落盘是同一思路的两种实现。

### 1.2 提示词的 XML 规则体系

全部 prompt 集中在 backend/templates/template.yaml（加载器 template/template.py:27-45），SQL 生成的方言正反例按引擎各一份（backend/templates/sql_examples/，13 个方言）。SQL 生成的 system prompt 用 XML 风格标签分区：`<Instruction><Info><db-engine><m-schema><terminologies><sql-examples><Rules><SQL-Generation-Process>`。几条 critical 规则体现了明确的工程判断：只生成查询 SQL；标识符逐字保真（繁简不转换）；最外层必须带 1000 行 LIMIT 且禁止把 LIMIT 塞进子查询或 CTE（与代码层截断双保险）；禁止向用户索要额外信息。

消息编排是特色：`init_messages`（llm.py:275，确认消息块 :300-312）在 system 规则后预置 AI 的确认回复（「我已掌握所有规则…」「我已确认…不会超出您提供的范围」），术语、示例、自定义提示词各注入一段就各配一条 AI 确认，用伪多轮锁定规则遵循。模板拼装在 `AiModelQuestion`（chat_model.py:241 起）。

LLM 接入是四型工厂（apps/ai_model/model_factory.py:190-206）：openai、tongyi、vllm、azure，底层统一走自定义的 `BaseChatOpenAI` 子类，核心改造是兼容两种思考流字段（DeepSeek 风格 reasoning_content 与 Ollama/LMStudio 风格 reasoning）。任何 OpenAI 兼容端点可接，key 与 endpoint AES 加密落库。

## 二、三层漏斗：RAG 与 schema linking

### 2.1 三类向量，一个控制面

RAG 的向量不存在独立向量库里，全在 SQLBot 自控的 Postgres（pgvector）：SQL 示例问答对（data_training.embedding，data_training_model.py:18）、术语（主词 + 同义词 + 描述，terminology_model.py:19）、表元数据 M-Schema 文本（新格式走 `metadata_embedding` 内部表的分块向量 + 输入指纹 + 模型 ID + 格式版本，metadata_chunks.py:115-157）。embedding 模型是本地 HuggingFace `text2vec-base-chinese`（common/core/config.py:103），随镜像内置（Dockerfile:7），无远程 embedding API，「开箱即用」的宣称由此成立。

检索方式：SQL 示例是字面 ILIKE 匹配 ∪ pgvector 余弦相似度的并集（data_training/curd/data_training.py:462-472），文档明确「字面与向量是并集不是优先级」；阈值与 topN 是运行时参数（embedding_config.py:19-44，默认相似度 0.4、top 5）。

### 2.2 表筛选的融合评分

schema linking 的核心在 `calc_table_embedding`（datasource/embedding/table_embedding.py:245-362）：`final = α·vec + (1-α)·keyword`，α 默认 0.4（config.py:134）。关键词分数是手工档位（`calc_keyword_score`，table_embedding.py:117-230）：表名全匹配 1.0 / 表注释 0.9 / 注释子串 0.7 / 字段注释 0.5、0.4 / 字段名 0.3。显式提到的表名与完整注释无条件保留（`_select_tables`，:46-84），入选上限 10 张表。漏斗第一层是数据源预筛（ds_embedding.py:19-84），第三层是 M-Schema 拼接：从 table_relation 图抽选中表之间的外键边，生成 `【Foreign keys】` 块并补一跳邻接表（datasource/crud/datasource.py:685-737）。

这套设计的完整度在于降级路径：查询向量先用 tokenizer 副本数 token，超限抛 `QueryEmbeddingUnavailable` 走字面回退，绝不静默截断（apps/ai_model/query_embedding.py:21-88）；融合筛选拿不到嵌入时回退保留全候选（table_embedding.py:352-362）；元数据分块有 advisory lock 生命周期管理（唯一 ADR：docs/adr/0001-runtime-embedding-configuration.md）。向量不可信时的每一步都有出路。

## 三、不信任生成结果：四道安全闸与权限边界

### 3.1 四道闸

SQL 落地前依次过四道闸：

1. **方言级只读校验** `check_sql_read`（db.py:1315-1375）：危险函数黑名单、CTE 内写操作拦截，按方言差异化。
2. **CTE 感知的表名白名单**：`extract_tables_from_sql`（llm.py:78-99）用 sqlglot 从 SQL 本身提取真实表名（CTE 不会骗过它），对照会话内白名单，越表拒绝。代码注释写明设计动机：「不信任 AI 返回的 tables」，LLM 在 JSON 里声明的 `tables` 字段不作数。
3. **行权限改写后复检**（llm.py:1600-1622）：行权限过滤条件由 LLM 改写进 SQL（`build_table_filter`，llm.py:1147），改写产物重新过 `check_save_sql` 与执行前 `check_sql_read`。
4. **行数双保险**：prompt 层要求最外层 1000 行 LIMIT + 代码层 `save_sql_data` 截断（llm.py:1413-1428）。

第三道闸的机制值得单独评估：行权限靠 LLM 把权限 JSON 重写成 WHERE 注入 SQL，属于生成式执行：好处是方言适配灵活，风险是改写本身可能出错；缓解措施是改写后强制复检 + 执行前再校验，但「改写丢了权限条件」这类失败仍依赖校验规则的完备性。

### 3.2 xpack：开源与闭源的切分线

行/列权限的规则模型在闭源的 `sqlbot-xpack` 包里（必装依赖，缺失则后端无法启动，main.py:267；索引指向 TestPyPI）。开源侧的胶水层是 permission.py：`get_row_permission_filters`（:15-55）查 xpack 的行权限规则树转 WHERE 字符串，`get_column_permission_fields`（:58-86）把不可见列从喂给模型的 schema 里剔除（列权限走「不喂」而不是「改写」，这条更稳），管理员旁路是硬编码的用户 id 判断（:89-90）。自定义提示词功能同样被 `SQLBotLicenseUtil.valid()` 门控（llm.py:406-408）。

对使用者的含义：开源部分可以完整审计「LLM 生成的 SQL 如何被约束执行」，但「谁能看哪些数据」的规则引擎要看不见的代码才能完整评估。安全敏感场景引用 SQLBot 的权限模型时，需要注明这一条。

DataEase 生态的对接靠三种助手形态（`AssistantModel.type` 0/1/4）而非代码依赖。源码 grep 不到任何 DataEase 直接引用：页面嵌入走宿主自签 JWT 验签，高级应用的动态数据源每次会话从宿主 API 实时拉取（llm.py:187-189，LLM 生成 SQL 引用临时表名、执行前字符串替换回宿主子查询，llm.py:1083-1145），MCP 以真实用户身份接入且 token 绑定密码指纹防重放（apps/mcp/mcp.py:61-92）。

## 四、宣称核对与边界

| 宣称                                     | 判定             | 依据                                                                                               |
| ---------------------------------------- | ---------------- | -------------------------------------------------------------------------------------------------- |
| 基于大模型和 RAG 的智能问数系统          | 成立             | pgvector 三类召回 + 本地 embedding，链路完整                                                       |
| 开箱即用：仅需配置大模型与数据源         | 成立             | embedding 模型随镜像内置，召回失败全链路有回退                                                     |
| 安全可控：工作空间隔离 + 细粒度权限      | 部分成立，需打折 | 工作空间隔离真实；行/列权限规则在闭源 xpack；行权限是 LLM 改写式生成执行，兜底靠表白名单与只读校验 |
| 易于集成：Web 嵌入、弹窗、MCP            | 成立             | 助手三形态 + FastApiMCP，MCP 按真实用户鉴权                                                        |
| 越问越准：自定义提示词、术语库、SQL 示例 | 成立但半数收费   | 术语与 SQL 示例开源；自定义提示词被 License 门控                                                   |

边界三条：其一，没有任何 Text-to-SQL 基准（全仓 grep Spider/BIRD 零命中），backend/tests 下 69 个测试文件、501 个测试函数几乎全是安全回归与工程测试，CI workflow 也不跑 pytest，「问数准确率」无外部可验证口径；其二，许可证是 FIT2CLOUD Open Source License（GPLv3 + 品牌/Logo 附加条款），不是 Apache/MIT，商用集成前需要过法务；其三，SQLBot 自带的 AI coding 文档（AGENTS.md / CONTEXT.md / docs/agents/）质量很高，docs/agents/backend.md:82-108 的十步问数黄金路径与源码逐条对得上，CONTEXT.md 的领域词汇表连「Knowledge Scope 不是权限」这类混淆都预设了反例。这既是深拆的捷径，也说明团队重度使用 AI coding，安全回归测试的密度与此互为印证。

## 五、总评

贡献排序：**融合式表筛选 ≥ SQL 四道安全闸 > 提示词编排与逐步审计 > 图表双通道**。最值得搬走的两个工程样本：α 加权 + 档位评分 + 显式保留 + 全链路回退的表筛选（向量不可信时的完整降级设计），和「不信任 LLM 自述、从 SQL 本身提取表名」的白名单校验（llm.py:78-99 一百行出头，可单独移植）。

放进「SQL 生成谁来干」的谱系：SQLBot 与《WrenAI 深拆》（[wrenai-deep-dive.md](wrenai-deep-dive.md)）是两种相反的当代答案——SQLBot 把生成留在产品内并层层设防，WrenAI 把生成外包给用户 agent 只保留语义层与治理执行；美团篇（[data-agent-knowledge-engineering.md](data-agent-knowledge-engineering.md)）的 Skill 优先路由则是第三条路。对综述篇（[data-agent-survey.md](data-agent-survey.md)）的 L1/L2 定位而言，SQLBot 是标准的 L2 形态：预定义流程内自主执行，审批与规则由人定义。

折扣清单：行权限是 LLM 改写式生成执行，规则引擎闭源不可审计；无任何问数质量基准，「越问越准」只有机制没有外部验证数字；crud/curd 拼写并存、2236 行单文件 LLMService，可维护性有折损；「完美契合」「彻底消除」类措辞在 README 层存在，本文只核了源码行为。

## 源文件索引

| 文件                                                 | 关键内容                    | 锚点                                 |
| ---------------------------------------------------- | --------------------------- | ------------------------------------ |
| backend/apps/chat/task/llm.py                        | LLMService 全部管线与安全闸 | :78-99、:102、:1485-1803、:1585-1598 |
| backend/apps/chat/models/chat_model.py               | 16 步审计枚举、模板拼装     | :35-52、:241-376                     |
| backend/templates/template.yaml                      | XML 规则 prompt 体系        | 全文件                               |
| backend/apps/datasource/embedding/table_embedding.py | 融合评分与档位              | :117-230、:245-362                   |
| backend/apps/datasource/embedding/metadata_chunks.py | M-Schema 分块向量           | :115-157                             |
| backend/apps/ai_model/query_embedding.py             | 查询防截断守卫              | :21-88                               |
| backend/apps/db/db.py                                | 方言执行与只读校验          | :983、:1315-1375                     |
| backend/apps/datasource/crud/permission.py           | 行/列权限胶水层             | :15-55、:58-86、:89-90               |
| backend/apps/mcp/mcp.py                              | MCP 真实用户鉴权            | :61-92                               |
| backend/main.py                                      | 应用组装与 xpack 必装       | :101-267                             |
| docs/agents/backend.md                               | 作者自写问数黄金路径        | :82-108                              |

## 参考资料

1. dataease/SQLBot @ `69ccd04`（v1.10.5）：<https://github.com/dataease/SQLBot>；许可 FIT2CLOUD Open Source License
2. 本仓关联：《数据智能体综述》（[data-agent-survey.md](data-agent-survey.md)）；《WrenAI 深拆》（[wrenai-deep-dive.md](wrenai-deep-dive.md)）；《Agent 的领域知识工程》（[data-agent-knowledge-engineering.md](data-agent-knowledge-engineering.md)）
3. sqlglot：<https://github.com/tobymao/sqlglot>；pgvector：<https://github.com/pgvector/pgvector>
4. AntV G2 SSR：<https://g2.antv.antgroup.com>

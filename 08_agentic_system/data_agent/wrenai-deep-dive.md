# WrenAI 深拆：把 SQL 生成让位给 Agent 之后

> **仓库**：[Canner/WrenAI](https://github.com/Canner/WrenAI) @ `f985275`（2026-12-24 clone，浅克隆），★18.6K；许可：core/sdk/skills/examples Apache-2.0，docs CC BY 4.0，AGPL-3.0 预置未启用（见 [LICENSE](https://github.com/Canner/WrenAI/blob/main/LICENSE) 映射表）。
> **核对**：2026-12-24。本文全部断言锚定该 HEAD 源码，锚点格式 `文件:行`；README 宣称逐条核对见第四节。

## 结论先行

WrenAI 完成了一次架构换血：大家熟知的 Docker 三件套（wren-ui 管理界面 + wren-ai-service 的 LangGraph 生成管线 + engine-ibis）被 README 正式宣布为 **Wren GenBI Classic**，冻结在 legacy/v1 分支；main 分支上这些组件全部不存在：我们在全仓 grep 了 langgraph、qdrant、fastapi、llama-index，零命中。取而代之的是一个 **agent-native** 架构：Rust 语义引擎（构建在 Apache DataFusion 上）+ Python CLI/SDK + Agent Skills 发现桩。最关键的变化是：**SQL 生成被移出仓库**。Wren 不再自带任何生成管线，LLM 就是用户自己的 coding agent（Claude Code、Cursor 等），Wren 只保留四类「正确性原语」：语义检索、CTE 规划、策略验证、治理执行。

主要判断：

1. 换血是事实而非传闻：README.md:229-231 宣布旧产品为 Classic 并指向 legacy/v1（tag v1-final）；main 的 7 个 core 组件里没有任何服务端生成代码。
2. 语义层的核心机制是 **CTE 规划链**：sqlglot 按目标方言 qualify → 识别引用的 model → 每个 model 调一次 Rust `transform_sql` 展开为 Wren 方言 SQL → 注入为 CTE → 按目标方言输出。这条链路的每一步都有明确的工程取舍。
3. 「受治理（governed）」在源码里是五层具体机制：只读 AST 白名单、strict mode 的数据读取 TVF 封禁（黑名单注释自带 CVE 级威胁模型）、Rust 侧行列级安全 trait、治理查询沙箱（子进程 + 匿名管道 + 结果封顶）、planner/worker 分权的私有 agent 服务（Cedar 策略按 evidence 字段粒度授权）。
4. 行/列级安全的执行原语在开源引擎里完整存在；README 把它归为商业版卖点，卖的其实是「用户和组」管理面，引用时需要辨析。
5. 评测是明显短板：只有一个自研 A/B 评测（20 题 × 三维打分），无 Spider/BIRD 基准，golden eval runner 还躺在 README 的 What's next 里。
6. README 有三条宣称需要修正口径：「22+ 数据源」「hybrid retrieval」「行/列级安全属商业版」。
7. 把本文与《SQLBot 源码深拆》对读，能看到 Data Agent 对「SQL 生成谁来干」的两种当代答案：WrenAI 外包给用户 agent，SQLBot 在产品内自建管线且不信任生成结果。

## 一、架构换血：从 Docker 三件套到 agent 原语

旧架构的三件套各自独立容器：wren-ui（Node，管理界面与服务端）、wren-ai-service（Python FastAPI + LangGraph，管 prompt 编排与 SQL 生成）、engine-ibis（查询引擎）。main 分支的 README.md:229-231 明确宣布这套产品为 Wren GenBI Classic，源码保存在 legacy/v1 分支（tag v1-final）。浅克隆拿不到历史，换血的具体过程无法从 git 层核实，但新架构的组件边界是清晰的，core/ 下七个组件没有一个带长驻服务端口：

| 组件                     | 形态           | 职责                                                                                                           |
| ------------------------ | -------------- | -------------------------------------------------------------------------------------------------------------- |
| core/wren-core/core      | Rust crate     | 语义引擎：MDL-based 语义 SQL 层与查询规划器，构建在 Apache DataFusion 上（core/wren-core/core/Cargo.toml:1-8） |
| core/wren-core-base      | Rust           | manifest 类型 + MDL builder（`pub struct ManifestBuilder`，core/wren-core-base/src/mdl/builder.rs:33）         |
| core/wren-core-py        | PyO3 绑定      | PyPI 包 `wren-core` 0.9.0，abi3-py311                                                                          |
| core/wren-core-wasm      | npm 包         | 浏览器版引擎 `@wrenai/wren-core-wasm`，GenBI 仪表盘在浏览器里执行 SQL 的底座                                   |
| core/wren-mdl            | 单文件         | MDL JSON Schema（623 行，draft 2020-12）                                                                       |
| core/wren                | Python CLI/SDK | PyPI 包 `wrenai` 0.19.0，入口 `wren = "wren.cli:app"`（core/wren/pyproject.toml:90），agent 真正面对的表面     |
| core/wren-context-loader | Rust CLI       | 把 wren 项目渲染成 prepared-context 文档供私有 agent 消费                                                      |

组件间的通信方式同样「去服务化」：Python 调 Rust 走 PyO3 进程内调用；对外暴露走 MCP stdio（`wren serve mcp`，基于 FastMCP）；治理查询每次 spawn 子解释器 worker，凭据走匿名管道 + 8 字节长度帧协议（core/wren/src/wren/governed_query.py:190-232）；私有 agent 与宿主之间是自定义 IPC 协议 `warble-private-service/1`（core/wren/src/wren/agent_ipc.py:19）。

生成为什么可以外包？docs/core/reference/architecture.md:10-26 把哲学写成了一张表："Correctness is a system"，六个支柱：schema linking、值画像、歧义检测、生成轨迹、重试修复、eval。Wren 的判断是：这六件事都可以做成 agent 可调用的确定性原语，而「写 SQL」这件事本身，当代 coding agent 已经做得足够好。`wren ask` 命令是新旧范式的过渡样本：它只渲染一份 Markdown 工作流指南（guided 模板全文 17 行）交给调用方 agent，自己不执行任何查询（渲染逻辑 core/wren/src/wren/ask.py:26-33）。

## 二、MDL 语义层的机械真相：CTE 规划链

![WrenAI 的 CTE 规划链（依据 Canner/WrenAI @ f985275 源码绘制）：用户 SQL 经解析前策略检查、sqlglot 解析与识别 model 后，经 PyO3 桥逐 model 调用 Rust transform_sql 展开并注入为 CTE，再过规划后与执行前两道策略闸输出目标方言 SQL](img/wrenai-01-cte-plan-chain.png)

### 2.1 MDL 的双形态

仓库内的权威格式是 JSON Schema（core/wren-mdl/mdl.schema.json）：根属性含 catalog、schema（required）、models、relationships、cubes、views、enumDefinitions 等。models 的列支持 isCalculated/expression/isHidden；列级访问控制字段 `columnLevelAccessControl`（mdl.schema.json:40，operator 枚举加 requiredProperties 引用 session 属性），模型级 `rowLevelAccessControls`（mdl.schema.json:397）。metrics 不是独立顶层概念：度量定义在 cubes 的 measures 里。

用户编写形态是 YAML 项目（examples/v5-jaffle 是标准样例）：`wren_project.yml` + `models/<name>/metadata.yml`（含 ref_sql.sql）+ `cubes/` + `relationships.yml` + `views/` + `knowledge/`（rules、sql、glossary、metrics 四个子目录）。`wren context build` 把项目编译成 target/mdl.json（路径常量见 core/wren/src/wren/context.py:17-19）。

### 2.2 dry_plan：从用户 SQL 到物理 SQL 的六步

整条规划链路的入口是 `WrenEngine.dry_plan`，其 docstring（core/wren/src/wren/engine.py:100-115）写明了流程：sqlglot 按目标方言 parse → qualify_tables/qualify_columns → 识别引用的 model/column → 每个 model 调一次 Rust `transform_sql` 生成 Wren 方言 SQL → 注入为 CTE → 按目标方言输出。实现主体在 `_plan`（engine.py:216-303），CTE 生成在 core/wren/src/wren/mdl/cte_rewriter.py:1230-1299 的 `_build_model_ctes`，其中第 1261 行的 `self.session_context.transform_sql(model_sql)` 是 Python 到 Rust 的桥，Rust 侧入口是 `pub fn transform_sql`（core/wren-core/core/src/mdl/mod.rs:481）。

三个值得驻留的取舍：每个 model 只发一条 `SELECT col FROM model` 给 Rust 展开而不是整条 SQL 一次翻译；views 不经 Rust 展开，其 statement 作为 CTE 原样注入（cte_rewriter.py 模块 docstring :8-13）；BigQuery 的递归引用坑由 `_rename_outer_alias` 专门处理，注释（:1266-1274）记录了踩坑过程。

### 2.3 三道策略闸与 strict mode

正确性验证是三道闸的叠加：输入解析前过一次策略检查（policy.py:330）、规划后再查一遍（:287-305 `validate_planned_sql`，因为 CTE 重写会把 view statement 和 model ref_sql 内联进输出——「无害的 SELECT \* FROM some_view 可能产出变更语句」）、执行前再过一次函数白名单（read_only.py，约 70 个分析函数，未知 UDF fail-closed）。

只读强制是常开的：`validate_read_only_ast`（policy.py:268-284）维护白名单根节点（Select/SetOperation/Subquery/Values，:211-216），并对全树扫描禁写节点（:226-251，显式列出 Alter/Insert/Merge 等，注释解释了为什么不能依赖 sqlglot 自带的 DDL/DML 标记）。

strict mode 是 opt-in 的强化（`validate_sql_policy`，policy.py:308-343）：所有表引用必须是 MDL model；数据读取 TVF 全位置封禁：黑名单（:64-134）收录了约 60 个函数（read_csv、dblink、postgres_scan、url、query_table 等），注释逐条标注攻击面（路径穿越、SSRF、横向移动），并引用了 issue #2409 的绕过修补史（UNNEST(read_csv(...)) 形式的绕过）；生成器函数默认封禁防 DoS（:146）。

## 三、治理执行五层

「governed」在 WrenAI 的源码里不是形容词，是五层可以逐层走读的机制。README.md:150-156 声明商业版才有「用户和组」，但需要辨析：执行原语在 OSS 侧完整存在，商业版卖的是管理层与 UI。

**第一层：只读强制。**见 2.3，常开，无配置项。

**第二层：strict mode。**opt-in，核心是 TVF 黑名单与 MDL 白名单的组合。

**第三层：行/列级安全（Rust 侧）。**可插拔 trait（core/wren-core/core/src/logical_plan/analyze/access_control/provider.rs:35-60）定义 `row_filter` / `column_access` / `collect_required_fields` 三个方法；默认实现 `WrenAccessControlProvider`（同目录 wren_provider.rs:12-56）按 MDL 规则加 session properties 求值，行过滤多规则 AND 合并，列级拒绝时从 `SELECT *` 的通配展开中直接剔除该列。

**第四层：治理查询沙箱。**core/wren/src/wren/governed_query.py：每次查询 spawn 独立子解释器，凭据走匿名管道（8 字节长度帧协议，:190-232 `_exchange`），90 秒绝对 deadline，超时按进程组 kill（:41-69），结果封顶 `_bounded_table`（:262-299）：最多 100 行、1-20 列、字符串 ≤256 字符、总字节 ≤65536，且调用 `compact.take()` 防止 pickle 携带超配额的底层 buffer。

**第五层：分权的私有 agent 服务。**最独特的部分。`build_mcp`（core/wren/src/wren/agent_service.py:1749-1843）只注册当前 Cedar 策略允许的工具（capabilities / open_session / ask_data / continue_task / get_evidence / read_metadata 六个）；外部 planner 只见 capabilities 与 evidence 引用，永不接触 schema；Cedar 策略由 Warble 运行时经 IPC authorize 求值（agent_service.py:647-655），样例见 examples/serve-agent/policy.cedar，按 `answer.evidence.*` 字段粒度授权证据披露，披露模式分 hidden/structure/rules/full 四档。配套还有一个「声明式默认规则」机制（core/wren/src/wren/declared_defaults.py:1-31）：knowledge/rules/\*.md 的 YAML front-matter 声明三种可机器执行的查询约束（exclude_rows 排除测试订单、require_rate_join 汇总金额必须连汇率表、sale_statuses 状态域精确匹配），规则写错就是错误，静默跳过。

检索侧的双层 memory 也属于「正确性原语」：knowledge/sql/_.md 是 NL→SQL 对的 source of truth，LanceDB 向量索引是派生物（`recall_queries`，core/wren/src/wren/memory/store.py:427），schema 检索有尺寸阈值策略：小 schema 全文返回、大 schema 才走向量（:326-345），无 LanceDB extra 时降级 grep（memory/cli.py:200-219）。skills/wren/SKILL.md 只有 57 行，frontmatter 声明 `allowed-tools: Bash(wren:_)`，正文自述为 discovery stub，真正的工作流指南打包进 CLI wheel（skills_content/ 七个目录），`wren skills get <name>` 按已安装版本拉取，避免 skill 缓存与版本漂移。

## 四、评测现状与宣称核对

### 4.1 评测：一个 A/B，没有基准

evals/ 目录只有一个自研对比评测 spodbtify_ab：把同一个 DuckDB + dbt 项目分别用「dbt 集成」和「仅 schema」两条工作流变成 Wren 语义层，再让 agent 回答 20 道分析题，按三维 0/1/2 打分（每题满分 6，总满分 120），人工或外部 grader 判分。run_eval.py 提供 validate / prompt / run-agent / score 四个子命令，run-agent 接任意 agent 命令模板（README 给了 codex 与 claude 的示例）。两条边界值得注意：数据集与评分结果都不入库（evals/spodbtify_ab/README.md:30、:132）；全仓 grep spider/bird 零命中，README.md:193 自己承认 golden eval runner 还在 What's next。对一个把「Correctness is a system」写进架构文档的项目，评测是六支柱里最薄弱的一根。

### 4.2 README 宣称逐条判定

| 宣称                                      | 判定       | 依据                                                                                                                                                                                                  |
| ----------------------------------------- | ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pip install wrenai`，CLI 入口 `wren`     | 成立       | core/wren/pyproject.toml:6、:90                                                                                                                                                                       |
| `npx skills add Canner/WrenAI`            | 成立       | skills/wren/SKILL.md 全文 57 行，自述 discovery stub                                                                                                                                                  |
| 22+ data sources on one DataFusion engine | 口径敏感   | 枚举恰好 22 个（model/data_source.py:58-82），「+」无来源；「DataFusion engine」只覆盖规划/展开，执行是 16 个独立 Python 连接器直连（connector/factory.py:7-33），Doris/Starrocks 实为 MySQL 协议复用 |
| LanceDB memory with hybrid retrieval      | 措辞不成立 | 检索是纯向量（store.py:427）加尺寸阈值策略与 grep 降级，没有 BM25+向量融合                                                                                                                            |
| Row/column-level security 属商业版        | 需辨析     | 执行原语（RLAC/CLAC）在 OSS Rust 引擎完整存在；商业版卖「用户和组」管理面                                                                                                                             |
| Dashboards 部署到 Vercel/Cloudflare Pages | 成立       | genbi/providers/ 两个 provider 存在；composer 还有硬规则禁止凭据进静态站点并做凭证扫描                                                                                                                |

### 4.3 折扣清单

- 浅克隆无历史：「2026-05-07 并仓、旧产品冻结」的叙事依赖 README 单方宣称，git 层未能核实
- 「Works with 50+ agents」是营销口径，源码能证的只是通用 Skill + CLI 形态
- 私有 agent 依赖的外部 npm 包（@warble/pi）不在仓库内，Cedar 求值的实现只能从策略样例与 IPC 契约反推
- 评测薄弱：无基准、无结果入库，六支柱的 eval 一根未立

## 五、总评

贡献排序：**CTE 规划链与三道策略闸 ≥ 治理沙箱与分权 agent > MDL schema 设计 > 评测**。前两者是可直接借鉴的工程样本：一个展示「语义层如何编译进 SQL」的每一步机械细节，一个展示「AI 生成的 SQL 在执行前还能加多少道确定性防线」。MDL schema 是合格的语义建模参考。评测是空位。

把它放进「SQL 生成谁来干」的谱系里，三个项目给出了三种答案：**WrenAI 把生成外包给用户自己的 coding agent**，自己收缩为语义层与治理执行；**SQLBot（见 [SQLBot 源码深拆](sqlbot-deep-dive.md)）在产品内自建五次调用管线**，且对生成结果层层设防；**美团搜索运营（见 [美团本体深拆](data-agent-knowledge-engineering.md)）用 Skill 优先路由绕开大部分生成**。曾经最流行的 NL2SQL RAG 框架 vanna（★23.8K）已于 2026 年归档——「生成」这个环节正在被重新定价。

折扣清单：换血叙事依赖 README 单方宣称；「50+ agents」与「22+」是营销数字；Cedar 求值实现在仓库外；评测六支柱缺一根；旧管线（wren-ai-service）的生成质量与新范式（agent 自带生成）孰优孰劣，文中无数据——这是把生成外包这个决策本身最大的未验证假设。

## 源文件索引

| 文件                                                                    | 关键内容                                | 锚点                                   |
| ----------------------------------------------------------------------- | --------------------------------------- | -------------------------------------- |
| README.md                                                               | Classic 宣布、商业版边界、评测边界      | :229-231、:150-156、:193               |
| core/wren/src/wren/engine.py                                            | dry_plan 流程与 `_plan` 实现            | :100-115、:216-303                     |
| core/wren/src/wren/mdl/cte_rewriter.py                                  | CTE 生成、transform_sql 桥、BigQuery 坑 | :1230-1299、:1261、:1266-1274          |
| core/wren-core/core/src/mdl/mod.rs                                      | Rust transform_sql 入口                 | :481                                   |
| core/wren/src/wren/policy.py                                            | 只读白名单、strict mode、TVF 黑名单     | :211-216、:268-284、:308-343、:612-644 |
| core/wren-core/core/src/logical_plan/analyze/access_control/provider.rs | 行/列级安全 trait                       | :35-60                                 |
| core/wren/src/wren/governed_query.py                                    | 治理查询沙箱                            | :41-69、:190-232、:262-299             |
| core/wren/src/wren/agent_service.py                                     | 分权 MCP 与 Cedar authorize             | :647-655、:1749-1843                   |
| core/wren/src/wren/declared_defaults.py                                 | 声明式默认规则                          | :1-31                                  |
| core/wren/src/wren/memory/store.py                                      | LanceDB memory 与 schema 策略           | :326-345、:427                         |
| core/wren-mdl/mdl.schema.json                                           | MDL JSON Schema 与行列控制字段          | :40、:397                              |
| core/wren/src/wren/model/data_source.py                                 | 22 个数据源枚举                         | :58-82                                 |

## 参考资料

1. Canner/WrenAI @ `f985275`：<https://github.com/Canner/WrenAI>；架构文档 docs/core/reference/architecture.md
2. 本仓关联：《数据智能体综述》（L0–L5 分级与语义层谱系，[data-agent-survey.md](data-agent-survey.md)）；《SQLBot 源码深拆》（[sqlbot-deep-dive.md](sqlbot-deep-dive.md)）；《Agent 的领域知识工程》（[data-agent-knowledge-engineering.md](data-agent-knowledge-engineering.md)）
3. Apache DataFusion：<https://github.com/apache/datafusion>；sqlglot：<https://github.com/tobymao/sqlglot>
4. vanna 归档事实：<https://github.com/vanna-ai/vanna>（archived，2026 年核实）

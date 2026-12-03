# 第 10 讲图解教程：生产运维与生态——从一次请求到一组服务（学生版）

> **元信息**：面向学生的自学与复习教材。素材为本讲课件全部 22 页的逐页截图（[assets/ppt/](assets/ppt/)），内容以 [README 讲义](README.md) 与 vLLM 基线 `2f5d8a2b1`（v0.34.1rc0-84，2026-11-25 核对）为准，课件与讲义冲突处已按讲义口径加「注意」标注。课件文件「第 10 讲：生产运维与生态——从一次请求到一组服务.pptx」在本目录（文件名含空格，请直接从目录打开）。行号文件缩写：health.py / metrics.py / basic.py 同在 `vllm/entrypoints/serve/instrumentator/`，register.py 在 `vllm/entrypoints/serve/middleware/`，sagemaker/api_router.py 在 `vllm/entrypoints/serve/sagemaker/`，FT 端点的 api_router.py 在 `vllm/entrypoints/serve/fault_tolerance/`，api_utils.py 在 `vllm/entrypoints/serve/utils/`，cli/serve.py 与 main.py、benchmark/ 同在 `vllm/entrypoints/cli/` 下，loggers.py 与 stats.py 在 `vllm/v1/metrics/`，engine_core_sentinel.py 在 `vllm/v1/fault_tolerance/`，multiproc_executor.py 在 `vllm/v1/executor/`，core_client.py 在 `vllm/v1/engine/`。
>
> **怎么用**：复习时先盖住讲解自己回忆，再看截图与讲解对照；每页末尾掌握要点是自测清单；第 18 页对应 [hands-on-exercise.md](hands-on-exercise.md) 的三个实验，第 22 页对应 [homework.md](homework.md) 的结课作业。

---

## 开场（第 1–2 页）

### 第 1 页：封面——十讲机制的生产对应物

![第 1 页](assets/ppt/slide-01.jpg)

封面把收官讲的定位钉在两问上：**一个引擎变成一组服务，K8s、网关、控制面怎么接？前九讲的机制，各对应哪条命令、哪个端点、哪张面板？** 底部给出全讲的转换主线：**机制 → 指标 / 命令 / 面板 / 协议**，两个抓手分别是「黑盒压测与白盒指标互相校准」「引擎暴露状态与接口，控制面执行部署和恢复决策」。右侧全十讲环绕图把「生产运行面」放在圆心——架构、调度、KV、后端、图、并行、投机、量化、分载九讲的机制都汇到这一讲收拢。

**掌握要点**：能复述本讲两问与「机制 → 指标 / 命令 / 面板 / 协议」的转换主线。

### 第 2 页：核心问题与议程

![第 2 页](assets/ppt/slide-02.jpg)

六段议程各带时间与页码：nano 回顾 10 min（第 3 页）→ server 运维面 15 min（第 4–6 页）→ metrics + bench 30 min（第 7–12 页）→ FT 与生态 20 min（第 13–17 页）→ 实验 25 min（第 18 页）→ 答疑与收官 20 min（第 19–22 页）。学习闭环一句话：**注入负载 → 读取面板 → 解释瓶颈 → 明确引擎与控制面的分工**。右侧四项「离开课堂时应能」是退出自测：正确使用四类运维端点；区分 ITL/TPOT 与黑盒/白盒；跑通压测 → 面板 → 瓶颈闭环；说明 FT 协议和生态三层分工。底部边界注明：K8s HPA/PDB 工程细节不展开，llm-d/AIBrix 定位，精度评估另见方法论课。

**掌握要点**：能复述六段议程与四项退出能力，把退出能力当作复习自查清单。

---

## 第一部分：nano 回顾（第 3 页）

### 第 3 页：nano 回顾——运维四缺

![第 3 页](assets/ppt/slide-03.jpg)

nano 的「运维」形态是一条单机链：`LLM.generate` → `bench.py` → 吞吐结果。它回答「这一批请求跑了多快」，回答不了服务是否可用、请求为何排队、引擎死后由谁恢复——先修课的 API 是离线 `LLM.generate`，脚本给不出服务探活、观测与恢复。右侧四缺表给出生产对应物：缺 server 端点（/health /metrics /version /load）、缺 metrics（Logging + Prometheus 双出口）、缺健康检查（validate_alive 与 /health 503）、缺故障恢复（FT apply / status 与 K8s 重拉）。底部结论句是全讲的收拢逻辑：**前九讲的每个机制都需要一个可观测面与一个故障面；本讲逐项收拢**。

**掌握要点**：能说出四缺与各自的生产对应物，并解释 bench.py 为什么填不上它们。

---

## 第二部分：server 运维面（第 4–6 页）

### 第 4 页：运维端点四件

![第 4 页](assets/ppt/slide-04.jpg)

四个通用端点分工明确：/health 供 K8s liveness / readiness 探活，引擎死亡返回 503（health.py:22-33）；/metrics 供 Prometheus 抓取（metrics.py:56-81，ASGI mount 绕开 307 重定向）；/version 返回版本信息，用于记录部署版本、复核行为基线（basic.py:53）；/load 供网关查看在途负载、辅助分流，需 `--enable-server-load-tracking` 显式开启（basic.py:30-50）。红色陷阱框是高频错误来源：**/ping 不是通用端点**，它仅在 SageMaker 适配层注册（sagemaker/api_router.py:117-118），按旧教程写 /ping 探活会拿到 404；路由总装见 launchers/api_server/routers.py:12-78。

**掌握要点**：给任一端点，能说出生产用途、HEAD 行为/启用条件与代码入口；能解释探活为什么写 /health 而非 /ping。

### 第 5 页：中间件洋葱与断连取消

![第 5 页](assets/ppt/slide-05.jpg)

入口职责按洋葱顺序六层展开（register.py:19-75）：CORS 跨域 → 认证（`--api-key` 优先于 `VLLM_API_KEY`）→ Request-Id 请求追踪 → elastic_ep Scaling → 调试日志（带生产警告，谨慎开启）→ 自定义 `--middleware a.b.Class`。红字结论要记牢：**没有限流中间件**，生产限流放在上游网关；引擎侧可观察的准入拒绝是 `vllm:admission_rejections` 计数器（loggers.py:861）。右侧断连取消链四步：ASGI disconnect → `listen_for_disconnect` 监听任务（api_utils.py:53-111）→ CancelledError → 引擎侧 `abort(request_id)`（async_llm.py:818-826）。为什么不用 `is_disconnected`：源码注释明确要求独立监听 ASGI disconnect；异常边界是引擎已死时不再重复 abort，取消逻辑让位于死亡处理。

**掌握要点**：能默写六层洋葱顺序与断连四步链，并说出无限流中间件时限流该放在哪、引擎侧用什么指标观察准入拒绝。

### 第 6 页：多 API server 与 headless

![第 6 页](assets/ppt/slide-06.jpg)

一个引擎组可以配多个 API 前端，也可以完全不起 HTTP，两种开关解决不同问题：`--api-server-count N` 让同一引擎组挂 N 个前端，摊销 API / 序列化开销；`--headless` 完全不起 API server（cli/serve.py:69-77），引擎裸跑、等待外部控制面 Orchestrator 接管。第 6 讲 DP / Wide-EP 部署可与前者组合，回看示例中的 `--api-server-count=8`；注意**前端数量不等于 DP rank 数**。headless 的部署代价写在右下：服务发现、流量入口、探活与故障动作都要另行明确，不能假定已有本地 HTTP 端点。底部表格给出两种形态各自的上线前必答题：多前端问「前端数与 DP 如何组合」，headless 问「谁负责路由、探活与恢复」。

**掌握要点**：能说出两种形态各自解决的问题，以及 headless 模式下探活与路由这些职责由谁接手。

---

## 第三部分：metrics + bench（第 7–12 页）

### 第 7 页：metrics 双出口与数据流

![第 7 页](assets/ppt/slide-07.jpg)

数据流四站：Scheduler 每步产 `SchedulerStats`（stats.py:224-262）→ 装进 EngineCoreOutputs 跨进程回传 → client 侧 `StatLoggerManager` 总管（loggers.py:1372）→ 分往 `LoggingStatLogger`（终端 / 文件日志）与 `PrometheusStatLogger`（/metrics 抓取）。观察分两层读：server-level（running / waiting、吞吐、缓存水位、引擎状态）适合看服务整体压力与容量趋势；request-level（TTFT、ITL、TPOT、E2EL、finish reason）先确认记录粒度与分布，再比较平均值。课堂检查的答案就在课件原句里：**同一份 SchedulerStats 可以进入两个出口；两个出口不代表两套独立统计来源**。

**掌握要点**：能画出四站数据流，并说明终端日志与 /metrics 的数字为什么同源。

### 第 8 页：指标族归类表

![第 8 页](assets/ppt/slide-08.jpg)

五族指标回答五类生产问题（全部带 `vllm:` 前缀，行号属 loggers.py，换版本需重核）：调度 / 引擎族 `num_requests_running/waiting`（:541/:551）、`kv_cache_usage_perc`（:633）、`admission_rejections`（:861），回答队列是否增长、KV 水位是否逼近容量、是否发生准入拒绝；吞吐族 `prompt_tokens`（:762）、`generation_tokens`（:813）、`request_success` 按 finish reason（:823）；缓存族 `prefix_cache_queries/hits`（:675/:686）与 `cached_by_source`（:795-807，device / host / disk / p2p 分层）；延迟族 `time_to_first_token_seconds`（:944）、`inter_token_latency_seconds`（:954）、TPOT（:964）、`request_num_preemptions`（:1024）；外挂族 `spec_decoding`、`kv_connector` / `ec_connector`、PerfMetricsProm（出口在扩）。两条重点回指：`cached_by_source` 是第 3/9 讲来源标签的合流处，`request_num_preemptions` 是第 2 讲抢占的生产可见面。底部读面板顺序要背：**队列与水位 → 吞吐与结束原因 → 缓存来源 → 延迟分布 → 外挂机制**。

**掌握要点**：给任一 `vllm:` 指标，能归入五族之一、说出它回答的生产问题与对应讲次；能默写读面板五步顺序。

### 第 9 页：ITL vs TPOT

![第 9 页](assets/ppt/slide-09.jpg)

时序图给两个口径的定义：ITL 逐流式输出事件记录（ITL₁ = t₁−t₀，ITL₂ = t₂−t₁……），TPOT = (E2EL − TTFT) / (n − 1) 每请求汇总一次；比较前先数「记录了几次」，再看数值，示意时间不代表实测结果。分叉场景有两个：投机解码一步输出多个 token 时，一次 ITL 间隔可能对应多个 token，TPOT 按 token 数摊销，两者不必相等；bench 侧另一个分叉来源是 **TPOT 排除 ≤1 token 请求，这类请求的 TPOT 直方图记 0**——比较 bench 与 metrics 前先核对样本集合。出处：docs/design/metrics.md:54-55、74-80。

**掌握要点**：能默写 TPOT 公式与两个口径的记录粒度，说出投机解码、bench 排除规则这两个分叉来源。

### 第 10 页：vllm bench 七子命令

![第 10 页](assets/ppt/slide-10.jpg)

七个子命令按测量对象分工（入口注册 entrypoints/cli/main.py:56-63，实现位于 entrypoints/cli/benchmark/）：serve 注入在线请求负载（本讲基线压测）、throughput 离线吞吐（引擎容量对照）、latency 离线延迟（单批执行观察）、forward 更底层的执行测量、startup 启动耗时（冷启动与发布检查）、sweep 参数扫描（配置敏感性分析）、mm-processor 多模态预处理瓶颈定位。数据集入口 `--dataset-name` 全集 13 种（datasets.py:1614-1631，默认 random），第 7 讲的 spec_bench 也在全集内（datasets.py:301）。右侧提醒：**选数据集就是选负载假设，不能只看最后的吞吐数字**。底部操作链：选测量对象 → 固定模型与负载 → 保存原始输出 → 与 /metrics 同一时间窗对照。

**掌握要点**：七个子命令与测量对象能一一配对，并能解释「选数据集就是选负载假设」。

### 第 11 页：bench 输出与黑盒 × 白盒

![第 11 页](assets/ppt/slide-11.jpg)

serve 输出 BenchmarkMetrics 五字段（serve.py:352-393）：throughput 是请求与 token 的处理速率（聚合速率）；TTFT / TPOT / ITL / E2EL 各取均值与百分位，分别对应首 token 前的排队与 prefill、首 token 后每 token 摊销、相邻流式输出间隔、请求端到端总时延。互补读法：**bench 黑盒从外部注入负载，得到用户体验分布；metrics 白盒从内部解释压力，给队列 / 水位 / 缓存 / 抢占**——两组证据在同一配置、同一时间窗合流。页面给的瓶颈解释范例要会用：P95 TTFT 上升只是现象，结合 waiting、KV 水位和缓存来源才能形成可检验的解释。第 7 讲收益验证闭环在此回收：`vllm bench serve --dataset-name spec_bench` 加同窗口抓取 `vllm:spec_decode*`；TPOT 仍需先核对两边口径。

**掌握要点**：五字段各自「读什么」与汇总方式能配对；能复述黑盒 × 白盒互补读法与 spec_bench 验证闭环。

### 第 12 页：文档滞后两处

![第 12 页](assets/ppt/slide-12.jpg)

两处旧指标名会直接让面板失效：`vllm:prompt_tokens_total` / `vllm:generation_tokens_total` 在 HEAD 已去掉 `_total`（现名 `vllm:prompt_tokens` / `vllm:generation_tokens`），修复动作是更新 PromQL、告警与仪表盘字段，不同时保留无依据的旧名查询；`vllm:num_requests_swapped` 在 V1 已删除，运行与排队看 running / waiting，研究分载改看 `cached_by_source` 与 connector 指标。docs/design/metrics.md 的设计解释仍有价值，但指标名以 docs/usage/metrics.md 与代码为准。核查顺序四步要默写：**docs/usage/metrics.md → loggers.py → curl /metrics | grep vllm: → 面板查询**。页面留的两个填写位（本机实际导出片段、失效面板与修复结果）属于实验记录，自己跑完再填。

**掌握要点**：两处旧名与 HEAD 事实、修复动作能配对；四步核查顺序能默写。

---

## 第四部分：FT 与生态（第 13–17 页）

### 第 13 页：EngineCoreSentinel 显式协议

![第 13 页](assets/ppt/slide-13.jpg)

状态机四态（engine_core_sentinel.py:55；状态定义 :67；迁移 :173-186）：HEALTHY → DIAGNOSING → UNHEALTHY → DEAD。busy loop 异常触发 `on_fault`（:142-194），两步处置：① 清脏块——`_clear_contaminated_blocks`（:231-255）清除失败步骤可能写脏的 KV 块；② 处理在途请求——按策略 recompute 抢占或 finish。恢复由外部 orchestrator 驱动：`GET /v1/fault_tolerance/status` 先读状态，`POST /v1/fault_tolerance/apply` 执行 retry 或 `scale_down`（api_router.py:41-103）；retry 由幸存引擎经 gloo 投票（:469-511），MIN 归约的语义是一败俱败。红色边界框是本页考点：**这不是自动自愈**——`start_worker_monitor`（multiproc_executor.py:389-424）发现任一 worker 死亡，即 `shutdown()` 整个 executor，随后 /health 变 503，由 K8s 等上层系统重拉；第 1 讲曾引用的 :287 已漂移，本讲以 :389-424 为准。

**掌握要点**：能默画四态状态机、写出 on_fault 两步处置与 orchestrator 两个标准动作，并说出「不是自动自愈」的代码依据。

### 第 14 页：FT 接口与 API 层反应

![第 14 页](assets/ppt/slide-14.jpg)

故障链按四列角色读（沿「状态发现 → API 反应 → 外部决策 → 引擎执行」）：① EngineCore（异常、Sentinel 状态、executor shutdown）→ ② API / client（validate_alive、错误映射、FT 簿记）→ ③ Orchestrator（状态查询、retry / scale_down 决策）→ ④ K8s / 部署层（Pod 重拉、流量摘除与容量恢复）。死亡如何变成 /health 503：`validate_alive`（core_client.py:617-620）发现 ENGINE_CORE_DEAD → EngineDeadError → /health 503。client 侧另有 FT 簿记（core_client.py:1496-1531）跟踪故障与恢复相关状态，排障不能只看一个 HTTP 状态码。本页方法论句直接背：**引擎暴露原料（状态、事件、接口），控制面做决策（何时恢复、如何降级）**——下一页的三层图由此而来。

**掌握要点**：能沿四列角色复述完整故障链，并写出 validate_alive → EngineDeadError → 503 的映射。

### 第 15 页：生态三层图

![第 15 页](assets/ppt/slide-15.jpg)

三层各管一段，边界不是绝对代码边界，比较的是优化范围与运维责任：引擎层 vLLM（本课第 1–9 讲）回答「怎么执行」，暴露 metrics / KV 事件 / FT 接口；部署栈层 production-stack（vllm-project）用 Helm 组装多 engine 与智能路由器，作为轻量 K8s 参考部署栈，社区存在向 llm-d 迁移的迹象；控制面层做跨引擎 / 跨副本决策——AIBrix（字节）是 replica 级控制面全家桶（autoscaler / router / gateway，覆盖弹性、路由与模型生命周期），llm-d（Red Hat · CNCF Sandbox）是分布式推理框架，走 well-lit paths 与 prefix-cache-aware routing。两侧箭头标出流动方向：向上是遥测 / 状态 / 事件，向下是路由 / 弹性 / 恢复。底部一句把第 3/9 讲接进生态：**KV 事件在 llm-d 中可成为前缀感知路由的输入**。

**掌握要点**：给一层能说出代表项目与定位；能说出 llm-d 的前缀感知路由消费的是什么事件、来自哪两讲。

### 第 16 页：arXiv 综述收束

![第 16 页](assets/ppt/slide-16.jpg)

arXiv:2609.23130（2026-09-19，T. Sisodia，单作者系统综述，非 vLLM 官方立场）的标题就是主旨：From Inference Engine to Inference Control Plane。核心判断：LLM 推理正从引擎局部优化转向分布式控制问题，涉及可复用状态、阶段放置、异构加速器、网络、弹性与可靠性；稀缺资源从单纯 FLOPs 扩展到被管理的状态、放置、网络搬运、可靠性与决策质量。右侧映射表把课程机制放回大图：第 2 讲调度（引擎内请求放置 → 路由与准入）、第 3 讲 KV（可复用状态 → 缓存感知路由）、第 6 讲 EP（异构执行与放置 → 容量形状选择）、第 9 讲 offload（状态层级与搬运 → KV 来源与传输计划）、第 10 讲 FT（可靠性与 SLO → 恢复和降级决策）。左下的阅读纪律要记住：综述贡献是综合与研究议程，不是新的性能基准，不把综述观点当成官方路线承诺。

课件思考题（读后讨论）：**当路由器选错副本时，哪些引擎内优化会被重算、排队或传输成本抵消？** 答：前缀 KV 命中落空，prefill 要对不含该前缀的副本重算（第 3 讲前缀复用失效）；host / disk / p2p 分层的缓存块对误选副本不可用，要么重新搬运要么重算（第 9 讲分层命中的收益被传输成本吃掉）；排队上升推高 TTFT——引擎内省下的算力被控制面的路由失误抵消。

**掌握要点**：能复述综述核心判断与五讲机制在大图中的位置，并回答「路由选错副本的代价」。

### 第 17 页：外部课与官方资料

![第 17 页](assets/ppt/slide-17.jpg)

课后延伸两条线。DeepLearning.AI × Red Hat 短课 Fast & Efficient LLM Inference with vLLM（2026-06-03，约 1.5 小时，9 节视频 + 3 个 JupyterLab 实验，中级）：Compress 用 LLM Compressor 量化并测困惑度（补第 8 讲精度权衡）、Serve 起 OpenAI API 服务看实时 metrics（回收第 2/3 讲）、Benchmark 用 GuideLLM 压测加 lm-eval 质量评估（延伸本讲闭环）；适合作为课后连续实验——同一模型依次完成压缩、部署、压测和质量复核，课程中的性能与精度结果仍需在自己的硬件和负载上重测。官方资料索引四项：docs/usage/metrics.md 权威指标清单、docs/benchmarking/cli.md 命令与数据集、docs/usage/usage_stats.md 匿名上报开关、docs.vllm.ai 集成页与各项目 GitHub。精度评估方法论另见 kv_cache/08_methodology/02_inference-benchmark-methodology.md，本讲不展开该方法论。

**掌握要点**：短课三阶段与课程讲次的对应能配对；四项官方资料各自管什么能说出。

---

## 第五部分：实验与收官（第 18–22 页）

### 第 18 页：本讲实验

![第 18 页](assets/ppt/slide-18.jpg)

三组实验交三类证据。实验 1 运维面巡检（核心，纯 CPU 可做）：请求 /health /metrics /version，按需启用 /load，确认 /ping 不作为通用探活，产出端点、启用条件、HTTP 状态、关键指标名与失效项清单。实验 2 基线压测（核心，`vllm bench serve`）：固定模型、数据集、请求数与并发，保存 bench 原始输出同时抓取同窗口 metrics，产出 throughput 与 TTFT / TPOT / ITL / E2EL 均值百分位加瓶颈解释。实验 3 故障演练（可选，隔离环境）：在可丢弃测试环境杀 worker，观察 executor、/health 503 与外部恢复，严禁对生产服务操作，产出故障注入、状态变化、503、重拉与恢复流量的时间线及日志原文。统一记录格式四行（模型 / 硬件 / 启动参数；bench 数据集 / 请求数 / 并发 / 抓取时间窗；HTTP 状态 / 指标读数 / 百分位 / 日志原文；故障时点 / 503 时点 / 恢复时点 / 证据链接）——课件不预填，全部自己填写。

**掌握要点**：三组实验的操作、对照与必交产出能复述；动手前先把统一记录格式列好。

### 第 19 页：请求旅程全景收官图

![第 19 页](assets/ppt/slide-19.jpg)

这张图把十讲机制收进一条请求旅程。主路径六格，每格带生产证据：01 API 与进程（API → client → EngineCore → worker；进程与启动日志）、02 调度（拼批、排队、抢占；running / waiting、`request_num_preemptions`）、03 KV 管理（分配、复用、分层命中；`kv_cache_usage_perc`、`cached_by_source`）、04 注意力后端（后端矩阵选择 kernel；启动日志 backend / kernel 行）、05 CUDA Graph（捕获与重放减少开销；capture 日志与编译配置）、10 生产运维（/health /metrics /load、vllm bench + FT 接口；状态、面板、百分位）。横向机制四格改变主路径的执行方式与成本：06 并行 TP 到 EP（进程 / rank / 通信共同扩展；部署拓扑与进程公式）、07 投机解码（一步接受多个 token；spec_bench、spec_decode* / accept length）、08 量化（权重与 KV 的精度、kernel 联动；启动日志 quantization 方法行与精度复核）、09 KV 分载与 PD（host / disk / p2p 与远端 KV；cached_by_source、connector 指标与 PD 配置）。底部排障方向要记住：**沿相反方向走——从端点或百分位异常出发，回到具体机制、配置与代码证据**。

**掌握要点**：给任一讲的机制，能说出它的生产证据落在哪个指标、哪条日志或哪张面板。

### 第 20 页：生产十条

![第 20 页](assets/ppt/slide-20.jpg)

十条可直接贴进运维手册（实际地址、token、日志路径、告警阈值和恢复策略由部署方填写）：01 探活 `curl localhost:8000/health`（503 = 引擎死，供 K8s 探针，第 1/10 讲）；02 抓全量指标 `curl localhost:8000/metrics | grep vllm:`（盯 running / waiting、KV 水位、TTFT，第 2/3 讲）；03 版本与负载 /version、/load（记录行为基线；/load 需显式启用，供网关分流）；04 上线基线 `vllm bench serve --dataset-name random --num-prompts 1000`（保存 TTFT / TPOT / E2EL 百分位，固定负载假设）；05 投机收益 `--dataset-name spec_bench`（同窗口抓 `spec_decode*`，第 7 讲验证闭环）；06 关闭匿名上报 `VLLM_NO_USAGE_STATS=1`（依据 usage_stats 文档核查）；07 排障日志 `VLLM_LOGGING_LEVEL=DEBUG`（需固定格式时配合 `VLLM_LOGGING_CONFIG_PATH`，注意生产日志量）；08 前端形态 `--api-server-count N` / `--headless`（摊销前端开销或交控制面，第 1/6 讲）；09 最小认证与扩展 `--api-key <token>` 配合 `--middleware mypkg.MyMiddleware`（限流仍靠网关）；10 DP 故障动作 `GET /v1/fault_tolerance/status` 再 `POST /v1/fault_tolerance/apply`（retry / scale_down，由 orchestrator 决策）。底部使用顺序三段：**上线前固定版本与基线 → 运行时看队列、缓存和延迟 → 故障时先查状态，再由控制面执行恢复**。

**掌握要点**：十条各自的命令 / 端点与机制回指能配对；三段使用顺序能默写。

### 第 21 页：课程总结——九连问

![第 21 页](assets/ppt/slide-21.jpg)

回到第 1 讲的原始问题「一次请求从 API 进来，经过哪些进程、哪些类」——第 1 讲建立主路径，后续九讲逐层展开，九个变体现在都能给机制与生产证据：02 批怎么拼（Scheduler、waiting / running、策略化调度与抢占；证据 running / waiting、preemptions）、03 KV 放哪（PagedAttention、block 生命周期、前缀复用；KV 水位、prefix hits、source）、04 kernel 谁跑（注意力后端矩阵与分发链；启动日志 backend / kernel 行）、05 为什么快（CUDA Graph 捕获、重放与编译边界；capture 日志、延迟与吞吐对照）、06 怎么扩（TP / PP / DP / EP 与通信拓扑；进程公式、rank、部署拓扑）、07 怎么多 token（投机解码、验证与接受长度；spec_bench、spec_decode*）、08 怎么省显存（权重量化、KV 量化与 kernel 约束；quantization 方法行、精度复核）、09 装不下怎么办（CPU / disk / remote 分载、Connector、PD；host / disk / p2p、connector 指标）、10 生产怎么盯（端点、双出口、bench、FT 与控制面；/health /metrics /bench /FT）。底部结课能力句是收官标准：**从一个生产现象回到机制假设，再用日志、指标或压测验证，而不是背组件名**。

**掌握要点**：九连问与各自「机制答案所在 + 生产证据入口」能默写，作为全课程总复习清单。

### 第 22 页：结课与后续路径

![第 22 页](assets/ppt/slide-22.jpg)

结课交付一份生产部署方案（计考核，具体要求见 homework.md），自查结构四块：01 执行拓扑与配置（模型、硬件、并行方式、量化、KV / offload、API 前端形态及理由）；02 观测与压测闭环（端点、指标族、仪表盘、bench 数据集、SLO 与百分位记录方法）；03 故障与恢复分工（探活、摘流、FT apply / status、K8s 重拉及验证门槛）；04 生态层选择与边界（自建网关、production-stack、AIBrix 或 llm-d 的选用理由与不展开项）。验收要求附至少一组自行采集的端点、bench 或故障证据，无实测的部分明确标为设计假设。右侧后续路径三条：① KV 八讲纵深——继续钻缓存与传输；② nano 仓课程——回到最小实验验证机制；③ 权重开源后——按验证清单重跑精度与性能。最后一条提醒沿用全课程纪律：基线 `b9dd55a` / `2f5d8a2b1` · 2026-11-25，换版本按「以代码为准」重核行号与接口；课程仓库链接由课程组填写，课件不虚构。

**掌握要点**：结课作业的四块自查结构与「证据 + 设计假设」验收标准能复述。

---

## 配套动手自测（对应 hands-on-exercise.md）

本讲没有交互页，动手环节落在端点、bench 与故障链路上。五个自测覆盖四项退出能力：

1. **端点巡检**（能力①）：按 [hands-on-exercise.md](hands-on-exercise.md) 实验 1 跑四条 curl 并记录返回码，再验证 /ping 的 404 与无认证时的 401，对照第 4/5 页。可用 [code/ops_inspect.py](code/ops_inspect.py) 复核（端点四件 + /ping 陷阱 + metrics 按族盘点）。
2. **口径辨析**（能力②）：回答实验 2 的思考题——bench 的 TPOT 与 metrics 的 TPOT 直方图为什么不完全一致？答案要点在第 9 页：ITL 与 TPOT 记录粒度不同 + bench 排除 ≤1 token 请求（直方图记 0），样本集合不同。
3. **压测闭环**（能力③）：按实验 2 固定负载跑 `vllm bench serve`，产出百分位表，同时记录同窗口 metrics 的 running 峰值、KV 水位峰值与 TTFT 分布，写出一条可检验的瓶颈解释，对照第 11 页。
4. **故障链路**（能力④）：白纸默画 Sentinel 四态 + orchestrator 两动作 + validate_alive → EngineDeadError → 503 链，对照第 13/14 页；有条件时按实验 3 在隔离环境补一条带时刻的故障时间线。
5. **生产十条**（收官）：给十条中的任一条，说出它的机制回指讲次与使用边界，对照第 20 页。

**使用约定**：所有行号按基线 `2f5d8a2b1` 核对（2026-11-25）；换基线后行号会漂移，按「文件 + 符号」重新定位而不是背数字。

---

## 相关文件

- [README 讲义](README.md) — 本讲的完整源码走读（与课件互为详略）
- [ppt-outline.md](ppt-outline.md) — 课件大纲
- 课件「第 10 讲：生产运维与生态——从一次请求到一组服务.pptx」在本目录；逐页截图在 [assets/ppt/](assets/ppt/)
- [hands-on-exercise.md](hands-on-exercise.md) · [homework.md](homework.md) — 实验与结课作业
- [code/ops_inspect.py](code/ops_inspect.py) — 实验 1 巡检脚本（用法见 [code/README.md](code/README.md)）
- [syllabus.md](syllabus.md) — 教学目标与时间安排

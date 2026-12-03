# 第 1 讲图解教程：引擎总架构——从单进程到三进程（学生版）

> **元信息**：面向学生的自学与复习教材。素材为本讲课件全部 22 页的逐页截图（[assets/ppt/](assets/ppt/)），内容以 [README 讲义](README.md) 与 vLLM 基线 `2f5d8a2b1`（v0.34.1rc0-84）核对，课件行号核对日期 2026-11-25。课件文件「第 1 讲：引擎总架构——从单进程到三进程.pptx」在本目录（文件名含空格，请直接从目录打开）。行号文件缩写：core.py = `vllm/v1/engine/core.py`，async_llm.py = `vllm/v1/engine/async_llm.py`，output_processor.py / core_client.py 同在 `vllm/v1/` 下。
>
> **怎么用**：复习时先盖住讲解、自己回忆这一页在讲什么，再看截图与讲解对照；每页末尾的「掌握要点」是自测清单；第 21 页对应 [hands-on-exercise.md](hands-on-exercise.md) 的三个实验。

---

## 开场（第 1–2 页）

### 第 1 页：封面——本讲的问题声明

![第 1 页](assets/ppt/slide-01.jpg)

封面页把课程跨度钉在一句话上：**一次请求如何穿过 API、EngineCore 与 Worker，最终变成持续流出的 token？** 左下角对比：nano-vllm 约 1,400 行、一个进程、一条路径；vLLM V1+MRV2 是 20 万+ 行的代码规模、一类进程家族、两套 IPC。这门课讲的就是中间这段路。

**掌握要点**：能说出 nano 与 vLLM 在「代码规模 / 进程数 / IPC」三个维度上的差异。

### 第 2 页：核心问题与议程

![第 2 页](assets/ppt/slide-02.jpg)

本讲只追一个问题：**一次请求从 OpenAI 兼容接口进来，经过哪些进程、哪些类、哪些方法，怎么变成 token 流出去？** 四段议程（nano 回顾 10 min / 演进三步拆分 15 min / 现状走读七环节 45 min / 实验 40 min）+ 10 min 答疑。右侧四项退出能力：① 画三类进程拓扑；② 沿 file:line 追一次请求；③ 解释两套 IPC 的分工；④ 识别过时的源码入口。

**掌握要点**：能复述四段议程各自回答的问题；把这四项能力当作课后自测清单。

---

## 第一部分：nano 已学形态（第 3–4 页）

### 第 3 页：nano 回顾——一条路径走到底

![第 3 页](assets/ppt/slide-03.jpg)

nano 的三段式（锚点行号）：`LLMEngine.generate`（`llm_engine.py:68-98`）里 `add_request`（`:46-50`）把 prompt tokenize 为 Sequence 加入调度器，随后循环 step；`step` 循环（`:52-63`）每步在 prefill / decode 中二选一；直到所有 Sequence 完成后 decode 文本输出。三段式 = **调度 → 执行 → 回写**。

本页最重要的那句：**请求进入 → 调度 → 执行 → 状态回写 → 输出**。这条因果链 vLLM 完全保留——变的是进程边界，不是这条链。

**掌握要点**：能默画 nano 三段式，并指出 tokenize 发生在 `add_request` 里。

### 第 4 页：三堵墙

![第 4 页](assets/ppt/slide-04.jpg)

教学形态很好，生产环境撞三堵墙，每堵墙指向一个进程边界：① **GIL**——异步 IO 与 GPU 循环互相干扰，流式输出可能卡住计算循环；② **扩展**——单进程无法自然走向多卡多机，缺少 Executor 抽象；③ **故障**——API 崩溃让引擎状态陪葬，没有故障边界。同一进程意味着同一 GIL、同一扩展单元、同一故障域。

底部结论是本讲的立场句：**V1 的三进程拆分不是增加复杂度，而是把三类矛盾放到各自边界内处理**。

**掌握要点**：能说出每堵墙的现象、对应的进程边界拆分理由。

---

## 第二部分：演进（第 5–7 页）

### 第 5 页：演进要分开看

![第 5 页](assets/ppt/slide-05.jpg)

时间线三个节点解决三个不同问题：**V0**（2023-06 起）单进程 `LLMEngine`，调度与执行纠缠，多卡依赖旧 Ray worker；**V1**（2025-01 发布）三类进程拆分——API server / EngineCore / GPU Worker，DP>1 时另有 coordinator；**MRV2**（2025-11 PR #25266 落地，2026-11-07 旧 `gpu_model_runner.py` 由 PR #63373 删除）重构 Worker 内部。

红框关键澄清必须记住：**当前基线上 MRV2 不是开关，而是唯一实现**——网上「V1/V2 Model Runner 切换」的说法已过期，不要寻找不存在的切换参数。

**掌握要点**：能说出三次变化各自解决的问题（执行纠缠 → 进程边界 → Model Runner 可维护性），不把它们混为一谈。

### 第 6 页：三类进程

![第 6 页](assets/ppt/slide-06.jpg)

读拓扑时同时看「持有什么」和「不持有什么」：**API server × A** 持有 InputProcessor（tokenizer）/ OutputProcessor（detokenizer）/ 每请求 RequestOutputCollector；**EngineCore × DP** 持有 Scheduler / KV cache 状态 / StructuredOutputManager / Executor 客户端——**没有 tokenizer，只收发 token ids**（红字）；**Worker × N** 持有 Model Runner / 权重 / CUDA Graph / 采样 kernel。DP>1 时另有 1 个 coordinator，它协调多核心，不替代三类进程的职责划分。

进程公式 **A + DP + N**：示例单机 tp=4 → A=1、DP=1、N=4，共 6 个进程。coordinator 按上述条件另加。

**掌握要点**：能默写公式、算出给定配置的进程数，并说出「tokenizer 只在前端」这层职责划分。

### 第 7 页：两套 IPC

![第 7 页](assets/ppt/slide-07.jpg)

两套 IPC 不是重复建设——**前端重路由，执行层重载量**：前端 ↔ EngineCore 走 ZMQ（输入 ROUTER/DEALER、输出 PULL/PUSH、msgpack 帧，前端 bind / Core connect），因为多 API × 多 Core 需要多对多路由，两个 IO 线程把 socket 与计算循环解耦；Executor ↔ Worker 走共享内存 MessageQueue + zmq 通知（`shm_broadcast.py:498`），因为 SchedulerOutput 含全部 block table、大而重，共享内存避免反复序列化拷贝。

判断口诀直接背：**跨服务路由看 ZMQ；同机大体量执行消息看共享内存**。

**掌握要点**：给定一条消息（小而多 / 大而重），能判断它走哪套通道并说出理由。

---

## 第三部分：现状走读（第 8–20 页）

### 第 8 页：全链路总图（锚点页）

![第 8 页](assets/ppt/slide-08.jpg)

全讲锚点页：五个泳道（API 进程 / ZMQ / EngineCore 进程 / shm / Worker 进程）上的**七个环节**——①入口（POST `/v1/chat/completions`，`serving.py:411`）②AsyncLLM（Input/Output Processor、每请求 collector，`async_llm.py:742`）③第一套 IPC（ROUTER/DEALER + PULL/PUSH）④EngineCore（schedule → execute → update_from_output，`core.py:701-731`）⑤Executor 选择（uni/mp/ray，`abstract.py:66-107`）⑥第二套 IPC（共享内存 + 通知）⑦Worker/Model Runner（`gpu/model_runner.py:1865`）。底部数据形态链要能背：**文本 → token ids → SchedulerOutput → ModelRunnerOutput → token ids → 文本**。输出回流（token ids → detokenize → collector → 流式响应）沿虚线原路流回。

后续每页右上角都有当前位置指示（①–⑦ 高亮）——读每一页时先回这张总图确认「我在哪」。

**掌握要点**：能默画五个泳道 + 七环节 + 底部数据形态链。

### 第 9 页：环节① 入口

![第 9 页](assets/ppt/slide-09.jpg)

两条线在 `engine_client.generate` 汇合：**服务启动线**——`entry.py:94` `AsyncLLM.from_vllm_config(...)`，`entry.py:115-161` `build_and_serve` 创建 FastAPI，`app_state.py:24-181` 把 engine_client 挂到 app.state；**请求路由线**——`POST /v1/chat/completions`（`api_router.py:44-59`）→ `OpenAIServingChat.create_chat_completion`（`serving.py:290`）→ **`serving.py:411` `self.engine_client.generate(...)`**。

红框旧入口警示要当工具用：`vllm/entrypoints/openai/api_server.py` 已废弃、计划 v0.37.0 移除，网上大量旧教程仍从这里讲起；核对方法 = 打开文件第一行先看 `warnings.warn`，再从 `vllm serve` 的 main 追真实入口。课堂检查：应用状态里的 engine_client 与路由里的 self.engine_client 是同一个对象吗？

**掌握要点**：能从 `vllm serve` 出发追出两条线，并能用第一行 warnings 识别 shim 文件。

### 第 10 页：环节② AsyncLLM 装配

![第 10 页](assets/ppt/slide-10.jpg)

AsyncLLM（`vllm/v1/engine/async_llm.py`，`__init__ :97-249`）装配三件 + 一个常驻任务：**InputProcessor**（`:173`，prompt → EngineCoreRequest）、**OutputProcessor**（`:181-187`，**tokenizer 在这里**，注册 detokenizer / collector）、**EngineCoreClient**（`:196`，`make_async_mp_client`）。`generate`（`:742`）四步：建流 → InputProcessor 生成 EngineCoreRequest → 注册 detokenizer → 提交 `_add_request`（`:583-600`），跨进程落点在 `:600` `await self.engine_core.add_request_async(request)`。常驻后台任务 `_run_output_handler`（`:872`）持续取回核心输出并按请求送入 collector。

**掌握要点**：能说出三个装配件各自职责，以及 generate 四步与跨进程落点行号。

### 第 11 页：输出回流

![第 11 页](assets/ppt/slide-11.jpg)

输出回流的生产者只有一个：`_run_output_handler`（`async_llm.py:872` → `get_output_async() :896` → `OutputProcessor :919` 起）；消费者是每个请求自己的 generate 异步迭代；中间**每请求一个 RequestOutputCollector 信箱**（`output_processor.py:54-127`），各自等待、各自 yield、互不混流。

DELTA 模式的背压处理：生产快于消费时，`add(output, aggregate=...)` **合并增量**而不是无限堆积小块；同层完成 detokenize——这就是「EngineCore 没有 tokenizer」的另一半：文本还原只发生在前端。

**掌握要点**：能画出生产者 → 信箱 → 消费者的图，并解释 DELTA 合并解决了什么问题。

### 第 12 页：环节③ 第一套 IPC（ZMQ）

![第 12 页](assets/ppt/slide-12.jpg)

输入 ROUTER/DEALER、输出 PULL/PUSH，msgpack 帧支持 A 个 API × DP 个 Core 的多对多路由：前端 **bind** ROUTER（输入）与 PULL（输出）（`core_client.py:688-701`），每个 EngineCore 以固定 identity（`engine_index`）**connect** DEALER 并 connect PUSH（`core.py:2200-2203 / 2311-2318`）。任意 API 可路由到任意 Core。

两个追问的答案在页面上：为什么 bind 在前端——前端提供固定地址，Core 作为客户端连接，identity 让 ROUTER 识别回包目标；socket 为什么不打断计算循环——两个 daemon 线程搬运 socket ↔ 内存队列（`core.py:1420-1449`），busy loop 只消费队列。

**掌握要点**：能说出 bind/connect 方向、identity 的作用、IO 线程与 busy loop 的分工。

### 第 13 页：环节④ EngineCore 初始化顺序

![第 13 页](assets/ppt/slide-13.jpg)

`EngineCore.__init__`（`core.py:131-288`）四步顺序本身就是依赖关系：1 Executor（`executor_class(vllm_config)`，`:166`）→ 2 KV cache（profile 显存后分配，`_initialize_kv_caches :289`）→ 3 StructuredOutputManager（`:188`）→ 4 Scheduler（`:192-208`）。**Scheduler 排最后**：它需要知道 KV cache 的容量与配置，才能决定哪些请求可运行、如何分配块——先建立执行与显存条件，再建立调度策略。核心进程只处理 token ids，不持有 tokenizer。

进程入口：`run_engine_core`（`core.py:1642` 起），由 `CoreEngineProcManager`（`utils.py:305`）作为 Process target 拉起。

**掌握要点**：能复述四步顺序并解释为什么 Scheduler 最后；记住「EngineCore 没有 tokenizer」。

### 第 14 页：EngineCore.step 五步

![第 14 页](assets/ppt/slide-14.jpg)

`EngineCore.step`（`core.py:701-731`）五步：1 `scheduler.schedule()`（`:711`）产出 SchedulerOutput；2 `execute_model(..., non_block=True)`（`:714`）拿 Future；3 `get_grammar_bitmask`（`:715`）准备结构化输出约束；4 `_wait_for_output`（`:717`）future.result()；5 `scheduler.update_from_output`（`:725`）打包 EngineCoreOutputs。浅蓝框点出关键间隔：**② 发出执行 → ④ 等待结果，这里可见 CPU 等 GPU 的间隔**（第 2 讲的 async scheduling 会填上）。

易错澄清（红框）：EngineCore 自身没有 execute_model 方法，也没有旧教程常说的 `poll()`；输入等待由 input_queue 与 IO 线程承担。

**掌握要点**：能默写五步及各自行号，并说出「向下 / 向上」两条数据方向。

### 第 15 页：busy loop

![第 15 页](assets/ppt/slide-15.jpg)

`run_busy_loop`（`core.py:1801-1812`）只碰内存队列，socket 收发由独立 IO 线程完成。代码摘录四行 + 三个自问自答：① 无活时 `_process_input_queue` **阻塞等待输入**，busy loop 不直接轮询 ZMQ socket；② 每轮 `_maybe_publish_request_counts` 上报负载，让外部路由看到核心状态；③ 进程由 `run_engine_core`（`:1642`）经 `CoreEngineProcManager`（`utils.py:305`）作为 Process target 拉起。阅读顺序：shutdown → input → counts → engine step。

**掌握要点**：能默写四行循环并说出「无活等输入、有活推进 step」的分工。

### 第 16 页：环节⑤ Executor 选择

![第 16 页](assets/ppt/slide-16.jpg)

选择顺序：1 显式指定 `distributed_executor_backend` 直接使用（"uni"/"mp"/"ray"）；2 未指定时读并行配置——单卡默认 "uni"，多卡默认 "mp"，存在 Ray 环境时解析为 "ray"（先查显式参数，再看环境；不要只凭「多卡」猜后端）。三种实现的进程关系：uni = UniProcExecutor 同进程直调（**单卡默认，服务里可能没有独立 Worker 进程**——这解释了实验 1 里进程数比直觉少）；mp = MultiprocExecutor 逐卡拉起 WorkerProc；ray = RayExecutorV2 继承 MultiprocExecutor。

**掌握要点**：能按选择顺序推断给定配置的 Executor，并解释 uni 情形下进程数为什么比公式少。

### 第 17 页：环节⑥ 第二套 IPC

![第 17 页](assets/ppt/slide-17.jpg)

Executor 与 Worker 用共享内存搬运大消息：MultiprocExecutor 的 `collective_rpc` 广播 SchedulerOutput、收集 ModelRunnerOutput，经共享内存 MessageQueue（`multiproc_executor.py:203-209`，`shm_broadcast.py:498`）+ zmq 通知——`rpc_broadcast_mq` 发 SchedulerOutput，`worker_response_mq` 回收 ModelRunnerOutput（回传与响应队列 `:750-782`）。Node 侧 WorkerProc 0…N-1 跑同一个 RPC 循环。

为什么不用裸 ZMQ：SchedulerOutput 含全部 block table、消息大，共享内存环形队列减少序列化与拷贝，zmq 只负责通知。Worker 是纯 RPC 循环：`worker_busy_loop`（`:1191`）dequeue → 按方法名反射或执行 cloudpickle 闭包 → response 入队。

**掌握要点**：能对照第 12 页说出两套 IPC 的选型逻辑（路由 vs 载量），并描述 Worker 纯 RPC 循环的三步。

### 第 18 页：环节⑦ 五级调用链

![第 18 页](assets/ppt/slide-18.jpg)

五级垂直调用链（每级只回答「谁转发、谁执行、跨了哪条边界」）：1 `EngineCore.step`（`core.py:701-731`）→ 2 `MultiprocExecutor.execute_model`（`:431`，collective_rpc 经 MessageQueue 广播）→ 3 `WorkerWrapperBase.execute_model`（`worker_base.py:419`，Worker 侧 RPC 包装入口）→ 4 `Worker.execute_model`（`gpu_worker.py:1517-1560`，处理 PP 中转与模型类型分支）→ 5 `GPUModelRunner.execute_model`（`gpu/model_runner.py:1865`，**本讲到此为止**）。

两个容易漏看的分支：Pipeline Parallel 非 first rank 先 `irecv_tensor_dict` 接收上游中间张量（`gpu_worker.py:1513-1541`）；Pooling 模型生成后补 `.pool()`。边界：Model Runner 前向内部、CUDA Graph 与采样细节留第 5 讲。

**掌握要点**：能默写五级链（类名 + file:line），并说出两个分支的处置。

### 第 19 页：MRV2 四特征

![第 19 页](assets/ppt/slide-19.jpg)

MRV2 不是开关，而是当前基线的唯一实现。设计文档（`docs/design/model_runner_v2.md`）四个概念逐一映射到 HEAD 代码落点：Persistent Batch → `gpu/model_states/` ModelState 体系；StagedWriteTensor → `gpu/block_table.py:34` + `BlockTables.apply_staged_writes`（`model_runner.py:1888` 附近调用）；显式 CudaGraphManager → `gpu/cudagraph_utils.py:154 / 641`；GPU-native 采样 → `gpu/sample/gumbel.py` 等（Gumbel-max / Triton sampler）。左侧大数字 **7,285 行**是旧 V1 `gpu_model_model_runner.py` 在 PR #63373 删除时的规模——解释重构的可维护性动机。

课堂检查：给出任一特征，能反查目录与调用点吗？

**掌握要点**：四组「设计概念 → 代码落点」配对 + 7,285 行这个动机数字。

### 第 20 页：文档说的 vs 代码看到的

![第 20 页](assets/ppt/slide-20.jpg)

三个真实滞后案例（每个都是「文档原话 → 代码事实 → 核对动作」三段）：① `arch_overview.md` 仍指向 `vllm/engine/llm_engine.py` 的 LLMEngine——实为别名 shim（`LLMEngine = V1LLMEngine`），实体在 `v1/engine/async_llm.py`，核对动作 = 打开文件顶部查别名与重导出；② 旧教程从 `entrypoints/openai/api_server.py` 讲服务入口——该文件是废弃 shim，实体在 `entrypoints/launchers/api_server/entry.py`，核对动作 = 从 `vllm serve` 的 main 追、查 warnings.warn；③ 「EngineCore 有 poll()」——当前没有 poll()，input_queue 阻塞等待 + 独立 IO 线程搬运，核对动作 = 搜符号定义、沿 run_busy_loop 与 IO 线程交叉验证。

底部方法论框整句背下来：**从 main 追入口 · shim 看第一行 · 留意文档没提的目录 · 所有行号附基线与核对日期**。

**掌握要点**：能复述三个案例与四句方法论——这是「识别过时教程」能力的操作化。

---

## 第四部分：实验与收尾（第 21–22 页）

### 第 21 页：本讲实验

![第 21 页](assets/ppt/slide-21.jpg)

实验验收标准：**进程能归类，日志能逐项映射到七环节**。实验 1（纯 CPU·必做）：运行 `process_topology.py` 列出进程，按 API / EngineCore / Worker / 其他归类，结合 executor 后端对照 A+DP+N 解释数量——数量差异要能用 DP、TP 或 uni/mp 配置解释。实验 2（GPU·必做）：以 DEBUG 日志启动服务发一次请求，从入口到 Worker 再到输出回流逐行标注环节，对齐第 8 页总图——提交「日志行 ↔ 环节号」标注表，至少 7 行、覆盖去程与回流。实验 3（GPU·可选）：`--enforce-eager` 对照，保留配置与观察记录，**不要求本讲给出性能结论**（留给第 5 讲）。本讲产出 = 进程归类表 + 全链路日志标注表（≥7 行），对应 [hands-on-exercise.md](hands-on-exercise.md)。

**掌握要点**：三个实验的输入/操作/完成标准能复述；先列记录模板再动手。

### 第 22 页：结课与预告

![第 22 页](assets/ppt/slide-22.jpg)

结课验收三项：**能画**三类进程拓扑（标出持有对象、A+DP+N 与两套 IPC）；**能追**全链路（从 `serving.py:411` 到 `gpu/model_runner.py:1865`）；**能核对**可疑过时教程（shim、别名、poll() 等结论都能回代码复核）。作业 1（计考核）：画一页「请求全生命周期图」，同时标注进程、类、方法、数据形态四个层级，验收标准是去程与输出回流完整、行号附基线。

下一讲进入 EngineCore 内部：打开 `scheduler.schedule()`（`vllm/v1/core/sched/scheduler.py:700-1815`，全量 1,116 行）。带着问题预习：**长 prompt 和短请求混着来，batch 怎么拼？** 课前材料：第 2 讲 syllabus 的函数级阅读清单（15 条）。

**掌握要点**：三项验收 + 作业 1 的四个标注层级，能不看讲义复述。

---

## 配套动手自测（对应 hands-on-exercise.md）

第 1 讲没有交互页，动手环节落在仓库与实验上。五个自测覆盖四项退出能力：

1. **画拓扑**（能力①）：白纸默画三类进程拓扑 + A+DP+N 公式，标出每类进程的持有物与「没有 tokenizer」的红线，对照第 6 页。
2. **追链路**（能力②）：在 DEBUG 日志里找 `serving.py:411`、`async_llm.py:600`、`core.py:711-725`、`gpu/model_runner.py:1865` 的对应行，编制「日志行 ↔ 环节号」标注表（≥7 行），对照第 8 页总图。
3. **判 IPC**（能力③）：给出三类消息——用户 prompt 文本、EngineCoreRequest、SchedulerOutput——判断各走哪套通道并说理由，对照第 7 页判断口诀。
4. **识 shim**（能力④）：打开 `vllm/entrypoints/openai/api_server.py`，用第一行 warnings.warn 说出它的废弃状态与真实入口位置，对照第 9/20 页。
5. **算进程**（对照实验 1）：给定 tp=2 双机 DP=2 的配置，用 A+DP+N 算进程总数并说明 coordinator 是否出现，对照第 6/16 页。

**使用约定**：所有行号按基线 `2f5d8a2b1` 核对（2026-11-25）；换基线后行号会漂移，按「文件 + 符号」重新定位而不是背数字。

---

## 相关文件

- [README 讲义](README.md) — 本讲的完整源码走读（与课件互为详略）
- 课件「第 1 讲：引擎总架构——从单进程到三进程.pptx」在本目录；逐页截图在 [assets/ppt/](assets/ppt/)
- [ppt-outline.md](ppt-outline.md) — 课件大纲
- [hands-on-exercise.md](hands-on-exercise.md) · [homework.md](homework.md) — 实验与作业
- [code/](code/) — 本讲实验代码（含 process_topology.py）

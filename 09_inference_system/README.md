# 推理系统技术体系

一个 70B 模型在 H100 上跑 128K 上下文的推理——KV Cache 大约要吃掉 42 GB 显存（GQA-8 口径；若为 MHA-64 头则约 320 GB），attention kernel 的 GPU 利用率不到 25%，Prefill 的一次长 prompt 能把 Decode 阻塞数秒。**推理系统优化的本质，就是解决这三个数字背后的核心矛盾：显存不够、算力空转、延迟抖动。**

本目录从底层机制到上层系统，覆盖 LLM 推理优化的完整纵深。建议按 §1→§7 顺序阅读——每章建立在前一章的基础之上，最后以成本分析和工程实践收尾。

---

> **KV 压缩推到极限**：DeepSeek-V4 与 Kimi K3 从架构层面重写了 attention，1M 上下文下 KV 从 250GB 量级降到个位数 GB，旧叙事随之作废；一个月后 V4.1-Flash 又把全局 KV 压到 V4-Flash 的 1/4，并推翻前篇三处判断。但压缩只是把问题换了位置：单层的绝对量小到极点之后，杠杆从「每层压多少」转向「几层共用一份」，而一个 token 的状态不再是连续张量，变成了一组异构池，其中还混着不是 KV 的压缩器状态。系列入口：**[KV 压缩推到极限：从架构改造到分层缓存](kv_cache/07_kv_compression/README.md)**（体积账 → 报告精读 → 分层缓存 → LastKV 四篇深挖；核对口径各不相同：源码验证、报告章节与 `config.json` 对照、`文件:行号` 逐条复验、论文文本层与开源代码双源核验）。
>
> **新负载**：Agent 流量正在取代 Chat 成为主要负载——KV 生命周期错配、调度语义失真、会话粘性、容量公式失效四个连锁问题，两引擎源码级现状，以及基础设施侧的回应：Evolving Infra 论文精读（branch count 目录、在线 PD split、对称引擎 6.2 秒换相）与四连锁映射、PD 适配方案对照地图、SGLang role-switch 源码核对；集群路由层另有 [SGLang Gateway 与 vLLM Router 源码对照](agent_serving/05_gateway-routing.md)（阈值门控趋同、前缀树两代、会话状态三放法、PD 双发）。系列入口：**[Agent 推理服务](agent_serving/README.md)**（vLLM `43d691ec6b` / SGLang `f7101b0ae6` 源码验证）。
>
> **输出合法性税**：同系列姊妹篇——[约束解码的性能账单：vLLM 与 SGLang 的结构化输出实现拆解](agent_serving/04_constrained-decoding-engines.md)，编译/每步/交互三笔账单 + 双引擎逐项对照 + jump-forward 重分词差异。
>
> **线性注意力**：没有 KV Cache 的模型来了——delta-rule 一脉（KDA/Gated DeltaNet，Qwen3-Next 与 Kimi K3 都在其中）落地后，prefill 串行化、前缀缓存重写为状态检查点、状态池成硬并发上限。系列入口：[线性注意力与推理系统](linear_attention/README.md)（总览 + 机制/调度/状态语义三篇深挖）。
>
> **内存介质**：算法把每步读取压下去之后，介质本身成了下一个变量。Hot Chips 2026 上 OXMIQ 用一套 (β, α) 坐标系和一行 `max()` 公式回答「HBF 是不是便宜的 HBM」——容量便宜 8–16 倍，但单位容量带宽只有 HBM 的 1/25，折算成带宽单价反而贵 1.7 倍，结论是它只在一个很窄的低带宽区间里划算。详见 **[HBF 是 HBM 的替代吗？单位存储便宜了，Token 成本却可能更高](kv_cache/04_memory_tiering/hbf-vs-hbm.md)**（22 页幻灯片逐页核对 + 独立报道交叉验证，含一份 2026-08 的反方实测）。
>
> **条件记忆**：稀疏有了第二根轴——V4.1-Flash 把 196B 参数从 HBM 搬进主机内存（LPDDR），靠 O(1) 查表替代多层对静态知识的重建。系列入口：**[Engram：条件记忆与主机内存参数](engram/README.md)**（首篇源码深读：官方 demo + SGLang 巨页手术，LPDDR 的优势与代价逐项算账）。
>
> **超节点**：把推理系统当 token 工厂看产能，华为这座工厂的厂房很特别——384 张昇腾 910 与 192 颗鲲鹏 CPU 经 UB 连成逻辑上的一台机器，跨节点带宽损失 <3%，EP 因此可以开到 320（每 die 一个专家）。配套服务栈 CloudMatrix-Infer 做 PDC 三池分离、FusedDispatch/FusedCombine 融合通信算子、UB 直连内存池；prefill 6,688 / decode 1,943 tokens/s/NPU 的数字附五条口径声明。详见 **[一座 384 卡的 TokenFactory：CloudMatrix384 论文精读](cloudmatrix_infer/cloudmatrix384-tokenfactory.md)**（arXiv 2506.12708 v3 逐章核对，厂商口径已标注）。
>
> **双栈开源**：DeepSeek 把生产栈搬上了昇腾——六个组件（TileLang/DeepGEMM/DeepEP/TileKernels/FlashMLA/DeepSelect）与英伟达版一一对应，TileLang 昇腾后端合入主线 0.1.15，全线绑定 Ascend 950（`dav-3510`），910 存量卡不支持；GEMM 自报 99%+ 硬件上限，复现依赖 10 月中才公开的商用 HDK。逐仓拆解见 **[DeepSeek 昇腾开源栈](deepseek_ascend/README.md)**（六个组件、三种双端模式与 950 微架构要点；硬件信息另整理有 [Ascend950 微架构速查](../01_hardware_architecture/ascend/Ascend950_微架构速查.md)）。
>
> **SOSP 2026 论文精读**：OS 顶会怎么收 AI 系统——本届约 65 篇中选 13 篇全文精读（AI 相关 9 篇 + CXL 内存介质层 4 篇），四条线：推理服务（Janus 多 LLM 双时间尺度调度、Bedrock 全球多区域 WLM、LLM-42 按请求计费的确定性推理、ACDC 离线推理刻画与在离线混合调度）、GPU 系统（StreamEP 无屏障 MoE 解码、CrystalLLM 少卡仿真万卡训练、Ave 用数据流不变量做 agent 优化内核的过程奖励）、Agent × OS（YoloFS 的 290 份事故研究与 Agent 原生文件系统、Skill VM 把技能当源码编译）、CXL 与内存（与 AI 负载无关的介质层：Borges 共享日志、Disk-Based LSMs 可更新表面积、StarfishOS 状态分区单系统映像、XTRA 一致性域缩到有界目录）。综述入口：**[从推理调度到 CXL 一致性](sosp2026/sosp2026-systems-review.md)**（负载假设 → 四条线综述 → 四条主线与适用边界；分篇笔记与 PDF 归档见 [目录门户](sosp2026/README.md)，生产系统数字均标厂商口径）。
>
> **OSDI 2026 AI Infra 论文精读**：推理侧 12 篇全部精读——KV 与推理服务（Strata 分层上下文缓存、ECHO 无损 KV 预取、DirectKV 零拷贝卸载、LMetric 乘法调度分数、Prism 显存气球多模型共存）、GPU I/O（CoPilotIO 把完成轮询摘给 CPU）、GPU 编译（MPK 取消 kernel 边界的 mega-kernel、Twill 可证明最优调度）、MoE 与检索（Local MoE 消费级 CPU-GPU 混合、BatchGen 序列协程批量推理、Helmsman 全闪聚类 ANNS 生产系统、FlowANN GPU 十亿级向量检索）。综述入口：**[从 KV 分层到 GPU 副驾驶](osdi2026/osdi2026-systems-review.md)**（负载假设 → 四条线综述 → 跨线观察复核；分篇笔记见 [目录门户](osdi2026/README.md)，PDF 走 USENIX 官方外链，生产系统数字均标厂商口径）。
>
> **循环深度**：模型优化的第三条轴出现——GLM-5.4 把基座中间 28 层改成共享权重跑两轮，750B 参数宣称 2-3T 级智能，配套门控渐进更新、KV 全局共享 + 滑窗独立、稀疏索引复用，把多一轮循环的显存、检索、输出三笔账压到接近零，输出长度反降 10–14%。详见 **[Loop Transformer：当「多想一轮」的边际成本趋近零——智谱 GLM-5.4 机制与成本拆解](model_optimization/08_loop-transformer-glm54.md)**（发布文与官方英文博客逐段核对，厂商口径逐条标注，权重开源前七条适用边界）。
>
> **算力约束下的前沿**：MiniMax M4（2.74T 总参/66B 激活）为 HBM 受限的国产芯片反向定制——68 层注意力全用 MSA2 稀疏注意力（128 query 头共享 1 KV 头，块 16 选 128），MFlashKV 把 decode 路径 KV Cache 的一级存储搬到 SSD（两层提前选块 + 4 KiB 页对齐 + GPU 驱动异步 I/O），950DT 上 100 tps/用户跑到 1,589 tps/卡（厂商口径，GB300 对比数据来自 SemiAnalysis）。精读入口：**[MiniMax M4 技术报告精读](minimax_m4/minimax-m4-report.md)**（78 页 PDF 逐节核对，官方发布文与新智元实测的 13 条口径差异对照、适用边界；[目录门户](minimax_m4/README.md)，权重未开源、PDF 已归档）。路线对照篇：**[MiniMax M4 的 KV Cache 搬进 SSD：MSA2 + MFlashKV 与五篇系统侧论文的路线对照](minimax_m4/mflashkv-vs-tiering.md)**（四个咬合点、第六条路线「计划暴露」、vLLM/SGLang 支持快照与移植路径推断）。开源解析：**[MFlashKV 开源解析：把 GPU 驱动的 SSD I/O 引擎拆开看](minimax_m4/mflashkv-open-source.md)**（2026-12-06 开源，I/O 引擎单层 MIT；公告表述逐句核对、论文三观察四对策、CUDA/昇腾代码走读；MSA2 索引器与规划器未开源，复现吞吐需补模型侧并续训）。论文解读篇：**[MFlashKV 论文解读](minimax_m4/mflashkv-paper.md)**（论文文本层全文通读、逐数核对：companion paper 定位与 NVIDIA/昇腾两套硬件生态分界、三观察四对策、评估全表复核、模型质量代价与论文自报边界）。部署栈拆解：**[算力受限下的万亿 MoE：M4 的五个系统对策](minimax_m4/m4-deployment-stack.md)**（§3.3 五个对策逐节拆解：950DT 规格差与 1,589 tps/卡、超节点三项内核优化、AFD 工作点与 EP16 论证、功耗墙外部性、Fast MegaEngine 持久内核链；硬件归属表与五条存疑口径说明）。
>
> **OS 即推理系统**：一条更激进的路线出现——ModelOS 不要 Linux，用 Rust 写了一个直接跑在裸机上的推理操作系统，把进程、页表、文件、socket 九组抽象逐个换成 Image/对象组/Step，从 ring 0 直写 GPU 页表与门铃，GPU kernel 原样取自 cuBLAS/SGLang 生产二进制。单块 RTX 5090 上批吞吐 2.4× llama.cpp、冷启动 11× SGLang（仓库自测口径，receipts 逐条对账），并为 agent 自我改进设计了可撤销修改与运行中换镜像。精读入口：**[没有进程、没有文件系统：把推理系统写成一个操作系统](modelos-bare-metal-os.md)**（HEAD `d3712af` 全量核对，语义+控制权论证、Exokernel→MPK→ModelOS 谱系与「以 GPU 为中心」两条路线判断；论文目标场景仓库自查仍落后基线，口径差异六处单列）。
>
> **最后一层共享**：压缩轴从「每层压多少」换到「存几层」——LastKV 让每个历史 token 只保留最后一层的 KV，其余所有层直接读它，缓存量从 `L·T` 走向 `T+(L−1)·C`，3B 模型 128K 上下文实测 36 GiB 降到 3.75 GiB（随机初始化口径，只测运行开销）；收益大头在深层反馈回流而非压缩本身（去掉反馈 RULER 17.52→9.43，低于 Transformer 的 16.52），代价是训练每步慢 8%–13%。精读入口：**[只留最后一层的 KV Cache：LastKV 把长上下文缓存压向 1/L（ICLR 2027 深读）](kv_cache/07_kv_compression/08-lastkv.md)**（论文文本层与作者博客双源核对、知乎六条锐评逐条核验、开源数据管线两条复现 bug 读码确认、rebuttal 的 vLLM 并发数据为媒体转述口径；仓库基线 `cbc0bf6`）。

---

## 1. 基础原理

在讨论任何优化之前，先理解推理的两阶段（Prefill/Decode）、KV Cache 为什么存在、以及并行策略如何把大模型塞进多张 GPU。

- **[KV Cache 技术体系](kv_cache/README.md)** — 从 KV Cache 基础到分布式管理的完整导航；含五个专题精读：FAST'26「KV Cache × 存储」（五场景）、内存层级（四种内存账）、安全（三种泄露面）、复用（四条路线与引擎落地现状）、压缩（三种二次决策）；另有实践方法论两篇——真机排查总结的性能分析框架（[TTFT 多了 15 毫秒之后](kv_cache/08_methodology/01_kv-cache-perf-methodology.md)），与官方基准工具的口径对照和六个测错点（[从 TTFT 到 goodput](kv_cache/08_methodology/02_inference-benchmark-methodology.md)）。
  - 基础：KV Cache 原理、PagedAttention、五种注意力存储格式
  - 优化：Prefix Caching、跨模型复用、压缩量化、淘汰策略、Chunked Prefill、PD 分离传输、Prefetching、CUDA Graph
  - 系统：LMCache、Mooncake、KVBM、HiCache、Tair KVCache
  - 容量：KV Pool 并发上限、GLM-5 推演、ROI 评估
- **[Prefill 与 Decode：两阶段的推理机制](prefill_decode/README.md)**（[交互可视化](prefill_decode/prefill_decode_visual.html) · [校验脚本](prefill_decode/prefill_decode_validate.py)） — 从一个具体例子出发，标注每一步的矩阵形状与计算量，从 compute-bound vs memory-bound 的根本差异推导出所有优化方向的必然性。
- **[Continuous Batching 深度解析](prefill_decode/continuous_batching.md)** — 将 batch 从请求级"静态容器"变为迭代级"动态流体"的核心技术。从静态 batching 的三重浪费出发，深入 vLLM V1 的 token-level 统一调度与 SGLang 的 prefill-first 主动驱逐，对比两种调度哲学的 TTFT/TPOT 权衡。
- **[大模型推理并行策略](parallelism/README.md)**（[交互可视化](../10_ai_related_course/vllm_course/06-parallelism-ep/assets/parallelism-explorer.html)） — DP、TP、PP、EP、SP 五种策略的维度拆解与混合部署案例。
  - 入门：[并行策略总览](parallelism/parallelism_strategies.md)
  - 深度：[专家并行（EP）深度解析](parallelism/expert_parallelism_deep_dive.md)、[dp-attention 与 DCP](sglang/sglang-dp-attention-dcp.md)

---

- **[GPU 访问 SSD 研究地图](gpu_ssd_io/02_gpu-ssd-research-map.md)** — BaM 之后机制线（谁来发起、怎么等）与应用线（KV 放 SSD 后读什么）的双线综述：14 个系统的对照总表、三条演进趋势、三个研究空白，逐系统标注深拆/精读/引用三级口径。
- **[BaM 深拆：GPU 主动发起 NVMe 访问的完整链路](gpu_ssd_io/01_bam-deep-dive.md)** — ASPLOS'23 论文 + HEAD `315fadf` 源码逐行核对：队列对驻留显存、`st.mmio` 门铃、ticket 轮换缓存、二次读一致性屏障，与 MFlashKV I/O 引擎同族对照。
- **[BaM 的算力账，CoPilotIO 来还](gpu_ssd_io/03_copilotio-deep-dive.md)** — OSDI'26 深拆：三类轮询停顿量化、SQ/CQ 分离与 barrier 挂起、自适应「切绑不迁移」，附公开仓库 5ac629b 的五点一手复验。
- **[机制线六系统精读](gpu_ssd_io/04-mechanism-line-synthesis.md)** — BaM→AGILE→CAM→CoPilotIO→GORIO→uGDS 逐系统归因与选型：四维决策坐标系、异步化独立增益 1.04-1.39×、跨硬件证据不互证的边界；四篇全文精读笔记见 [gpu_ssd_io/references/](gpu_ssd_io/references/)。
- **[没有进程、没有文件系统：把推理系统写成一个操作系统（ModelOS 调研）](modelos-bare-metal-os.md)** — 裸机推理 OS 全景：九组抽象替换逐组对到源码（`os/lib.rs`、`os/gpu/`、`os/engine/owner_loop.rs`）、语义+控制权的 policy 三点论证、Exokernel→dataplane→MPK/LithOS→ModelOS 谱系定位，与 BaM/MPK 连成「GPU 为中心」逐层下沉路线；亮点数字逐条对账 receipts，六处口径差异与证据边界单列成表。

## 2. 推理引擎

理解了 KV Cache 和并行策略之后，看主流引擎与 DeepSeek 自研引擎如何将这些概念落地为工程实现。

### 2.1 vLLM

- **[vLLM 推理系统](vllm/README.md)** — 模块分析、路由调度、硬件优化的完整导航。
  - 注意力架构：[MHA→MLA→NSA 演进](vllm/module_analysis/06_attention_mha_mla_nsa.md)、[DeepSeek V4 支持](vllm/module_analysis/07_deepseek_v4_attention_support.md)、[MLA→CSA/HCA 进化](vllm/module_analysis/08_deepseek_attention_evolution_mla_to_csa_hca.md)、[FlashAttention 深度解析](vllm/module_analysis/11_flashattention_deep_dive.md)、[Kimi K3 混合注意力](vllm/module_analysis/16_kimi_k3_attention.md)
  - 系统机制：[KVConnector 生态](vllm/module_analysis/02_kv_connector_ecosystem.md)、[权重加载路径](vllm/module_analysis/05_weight_loading_deep_dive.md)、[CUDA Graph](vllm/module_analysis/04_cuda_graph_deep_dive.md)、[Hybrid KV Cache Manager](vllm/module_analysis/03_hybrid_kv_cache_manager_deep_dive.md)、[投机解码方法全景](vllm/module_analysis/15_speculative_decoding_landscape.md)、[原生 KV Offloading](vllm/module_analysis/01_native_kv_offloading.md)、[PagedAttention 退役](vllm/module_analysis/12_pagedattention_retirement.md)、[gpu-memory-utilization 谢幕](vllm/module_analysis/13_gpu-memory-utilization-retirement.md)、[MLA 的 TP 切分](vllm/module_analysis/14_mla_tp_kv_redundancy.md)
  - 端到端走读：[DeepSeek-V3](vllm/module_analysis/09_deepseek_v3_inference_pipeline.md) / [DeepSeek-V4](vllm/module_analysis/10_deepseek_v4_inference_pipeline.md)
  - 路由：[Router 架构](vllm/routing/router.md)、[Semantic Router](vllm/routing/semantic_router_deep_dive.md)
  - 硬件：[WideEP](vllm/hardware_optimization/deepseek_blackwell_wide_ep.md)、[Blackwell 扩展性](vllm/hardware_optimization/scaling_deepseek_blackwell.pptx)、[GB200 优化](vllm/hardware_optimization/gb200_optimization.pptx)、[fused MoE Hopper 优化](vllm/hardware_optimization/vllm_fused_moe_hopper_optimization.md)

### 2.2 SGLang

- **[SGLang 推理引擎](sglang/README.md)** — 前缀缓存（统一 RadixTree）、HiCache 分层存储与调度器的源码级导航。
  - [UnifiedRadixTree](sglang/sglang-unified-radix-tree.md)：统一索引 + FULL/MAMBA/SWA 独立 LRU 与可插拔缓存语义（0.5.16 起默认）
  - [分叉点缓存](sglang/sglang-swa-branching-point-cache.md)：混合注意力下 Full/SWA 两个缓存边界的分叉点计算与窗口插入改写（命中率 43.8% → 60.8%）
  - [HiCache 深入详解](sglang/hicache_deep_dive.md)：L1–L3 三级缓存架构、HiRadixTree 元数据拓扑、预取与写回策略
  - [KV Pool 管理](sglang/sglang-kv-pool-management.md)：物理存储、Radix Tree 索引与请求视图，lock_ref 正确性保证、Pool/Allocator 类型体系
    - [KV Cache L1↔L2 数据流深度分析](sglang/sglang-kv-cache-dataflow-analysis.md)：write_backup / eviction / load_back 的逐操作代码路径
  - [调度器](sglang/sglang-scheduler.md)：Prefill > Decode 优先级、PrefillAdder 准入预算、retract_decode 内存保护、TTFT 时序拆解
  - [Overlap Scheduling](sglang/sglang-overlap-scheduling.md)：CPU-GPU 双流水线，将上轮 CPU 处理与本轮 GPU forward 并行执行
  - [Chunked Prefill 原理与实现](sglang/chunked_prefill.md)：长 prompt 切分为 chunk 与 decode 交替调度的源码级分析
  - [dp-attention 与 DCP](sglang/sglang-dp-attention-dcp.md)：MoE 切请求、长上下文切序列位置的两条并行轴与叠加条件
  - [SGLang 0.5.16 解读](sglang/sglang-0.5.16-release.md)：574 个 PR、DSpark 置信度驱动投机解码、统一 RadixTree 落地与 12 项破坏性变更
  - [超大规模推理调优案例](sglang/sglang-scaling-case-study.md)：PD 分离架构下的 KV Cache 竞态与时序缺陷定位
  - [HiSparse 深度解析](sglang/hisparse_deep_dive.md)：DSA 稀疏选择从 attention kernel 提升到系统 coordinator，page 级选择性加载
  - 可视化：[推理流水线](sglang/assets/inference-pipeline.html)、[调度器](sglang/assets/scheduler-visual.html)、[KV Pool 三层关系](sglang/assets/sglang-kv-pool-three-relation.html)

### 2.3 DeepInfer

- **[155 万亿 tokens/天背后的引擎：DeepInfer 源码拆解](deepinfer/deepinfer-source-deep-dive.md)** — DeepSeek V4.1-Flash 生产推理引擎的源码级拆解：ZOS 异步流水线、DSpark 变长验证、YOCO/SWA 截断、Wide-EP 与 EPLB；附开源边界与缺口清单。基线 `774ce24`（2026-10-20）。
- **[118 元一卡一小时：DeepInfer 昇腾生产代码拆解（二）](deepinfer/deepinfer-source-deep-dive-v2.md)** — 六周演进（社区 SM120 移植、昇腾代码落地）与关键机制重写（含 v1→v2 行号对照），分平台账本：950DT $17.6 vs SM100 $47.5（闲时每卡时收入）。

---

## 3. 模型优化

推理引擎提供了执行框架，模型层面的优化则进一步压缩算力和显存开销。

- **[模型优化技术](model_optimization/README.md)** — 覆盖量化压缩、投机解码、显存受限下的系统方法与循环深度架构的路径导航。
- **[推理量化技术基础](model_optimization/05_inference_quantization.md)** — FP8 格式（E4M3 vs E5M2）、四种量化粒度、权重 vs 激活 vs KV Cache 的量化差异、SmoothQuant / AWQ / GPTQ 三种权重量化算法对比。
- **[图解投机解码](model_optimization/01_illustrated-speculative-decoding.md)** — draft model 草拟 K 个候选、target model 批量验证，"猜和验"的核心机制。
- **[MTP 深度解析](model_optimization/02_mtp-multi-token-prediction.md)** — 训练时植入多 token 预测能力，推理时以 self-speculation 消除独立 draft forward，与投机解码并行的另一条加速路径。
- **[DFlash 2 块扩散投机解码](model_optimization/03_dflash-block-diffusion-speculative-decoding.md)** — 用块扩散把草稿生成也并行化（mask 占位 + 一次前向整块预测），路径选择器与局部卷积补齐 DFlash 1 的选择余量与块尾衰减缺口，四引擎内置、Blackwell 最高 15× 吞吐。
- **[DLite 无历史投机解码](model_optimization/04_dlite-history-free-speculative-decoding.md)** — 把历史建模留给 target，draft 只消费 target hidden states 做局部预测；Agent 负载下 2.07–2.74× 加速，含两阶段训练、消融与工程边界。
- **[NVIDIA 模型优化器](model_optimization/06_nvidia_model_optimizer.md)** — 工具链详解与优化实践。
- **[显存不够时系统怎么办：vLLM-Moet 方法栈](model_optimization/07_vllm-moet-moe-on-consumer-gpus.md)** — 2-bit 专家平面、CUDA 图内 CPU 专家握手、trellis-kv 4-bit KV 与 PCIe 自写集合通信的消费级部署方法栈，附位精确验证纪律拆解与自报数字折扣清单。
- 相关：KV Cache 层面的压缩与量化见 §1 中 [KV Cache 技术体系](kv_cache/README.md) 的压缩章节与 [KV Cache 量化深度解析](kv_cache/01_concepts/06_compression/02_kv_cache_quantization.md)。

---

## 4. 显存分析

把模型部署到具体硬件之前，先算清楚显存账。

- **[显存估算](memory_calc/README.md)** — LLM 推理显存估算的理论、脚本与配置。
- **[LLM 显存占用分析](memory_calc/memory_analysis.md)** ([配套 PPT](memory_calc/llm_memory_analysis.pptx)) — 模型参数、KV Cache 与激活值的全量估算方法。
- 计算脚本：`memory_calc/calculate_qwen3_memory.py`、`memory_calc/calculate_deepseek_v4_memory.py`

---

## 5. 参考设计与部署

企业级落地需要参考架构与运维方案。

- **[推理优化参考设计](reference_design/README.md)** — 15 篇系列文章：背景目标、集群规模分类、技术选型、架构设计、性能评估、实施检查清单。
- **[模型部署](deployment/README.md)** — DeepSeek-V3 H20、Qwen2-VL 昇腾、B300 部署配方与 KV Cache 实践三套方案，基于 logprobs 的输出精度判别与排错方法论，以及 FAST'26 可编程页缓存论文精读（模型加载延迟 −79%）。

---

## 6. 推理成本分析

所有优化的最终落脚点。API 按量计费、Coding Plan 订阅与单卡生产经济学的三线分析。

- **[推理成本分析](cost_analysis/README.md)** — 成本测算框架总览与按用户画像的口径选择指南。
- **[API 定价分析](cost_analysis/llm_api_pricing_analysis.md)** — 基于 OpenRouter 的多模型成本测算，配套 [抓取脚本](cost_analysis/fetch_pricing.py)。
- **[Coding Plan 对比](cost_analysis/coding_plan/coding_plan_report.md)** — 11 款 AI 编程工具订阅成本与隐藏条款解析。
- **[Coding Plan 定价总表](cost_analysis/coding_plan/data/pricing_table.md)** — 各家套餐月费、额度、限制条款与官方来源链接的结构化数据表（2026-04 采集口径）。
- **[DeepSeek 推理集群单卡经济学](cost_analysis/deepseek_inference_cluster_unit_economics.md)** — 用官方生产参数反推单卡账本：155 万亿 tokens/天、96% 缓存命中、38 美元/卡时，单卡年收入 33 万美元、93–96% 运营利润率，附价格/成本假设与敏感性。

---

## 7. 推理框架学习资料

- **[nano-vllm](https://github.com/ForceInjection/nano-vllm)** — 极简版 vLLM 实现，约 1400 行代码中保留 PagedAttention、连续批处理、TP 与 CUDA Graph。在线 PPT：[nano-vllm 实战课程](https://forceinjection.github.io/nano-vllm/)。

# OSDI 2026 AI Infra 论文精读

OSDI '26（USENIX 操作系统设计与实现研讨会），2026 年 7 月 13–15 日。本届 AI 论文已成专场：KV Cache and Long Context、Resource-Efficient LLM Serving、GPU Compilers and Kernels、Expert Mixture、Agentic AI and LLM Operations 等八个 AI 专场约 40 篇（全场 137 篇）。本目录聚焦**推理侧 AI Infra**，从 AI 专场中选出 12 篇做精读；训练侧论文（LLM Training at Scale、RL Training at Scale、Training Reliability 三个专场）暂缓，见文末备忘。

**入口综述：[从 KV 分层到 GPU 副驾驶：OSDI 2026 推理侧 AI Infra 论文精读](osdi2026-systems-review.md)**（十二篇全部精读完成，2026-12-23 复核成稿）。

**KV 线综述：[HBM 装不下 KV Cache 之后：OSDI 2026 KV 与推理服务线的五个答案](kv-capacity-problem-space.md)**（五篇精读：数据面三解 + 控制面二解的地图，与归因拆解——四篇的标题机制与实际收益主因素错位）。

每个条目一份编号笔记（`references/`）；论文原文 PDF 不入库（本地副本在 `papers/`，已 gitignore），USENIX 官方外链见各条目 PDF 列与 [papers/README.md](papers/README.md)（proceedings 2026-12-22 下载，对全员开放）。笔记中所有数字均为论文口径，生产系统论文（Strata、LMetric、Prism、Helmsman）的数字另属厂商口径，引用时注意区分。

## 论文清单

| #   | 论文                                                                                                   | 机构                     | 主题                                                                           | 线            | 笔记                                                             | PDF                                                                 |
| --- | ------------------------------------------------------------------------------------------------------ | ------------------------ | ------------------------------------------------------------------------------ | ------------- | ---------------------------------------------------------------- | ------------------------------------------------------------------- |
| 01  | Strata: Hierarchical Context Caching for Long Context Language Model Serving                           | Stanford + NVIDIA        | 长上下文分层上下文缓存：GPU 辅助 I/O + 缓存感知调度（SGLang 内实现，生产部署） | KV 与推理服务 | [笔记](references/01-strata-hierarchical-context-caching.md)     | [PDF](https://www.usenix.org/system/files/osdi26-xie-zhiqiang.pdf)  |
| 02  | ECHO: Efficient KV Cache Offloading with Lossless Prefetching for Serving Native Sparse Attention LLMs | 上交大 + 华为            | NSA LLM 的 KV 卸载：图内 cache manager + 无损 query 内/间预取                  | KV 与推理服务 | [笔记](references/02-echo-kv-offloading-lossless-prefetching.md) | [PDF](https://www.usenix.org/system/files/osdi26-liu-guangda.pdf)   |
| 03  | No Buffer, No Bottleneck: Efficient Zero-Copy KV Cache Offloading for Long-Context LLMs (DirectKV)     | Univ. of Virginia        | GH200/GB200 NVLink-C2C 上的零拷贝 KV 卸载：去 staging buffer                   | KV 与推理服务 | [笔记](references/03-directkv-zero-copy-kv-offloading.md)        | [PDF](https://www.usenix.org/system/files/osdi26-luo.pdf)           |
| 04  | Simple Is Better: Multiplication May Be All You Need for LLM Request Scheduling (LMetric)              | 上交大 + 阿里            | 两指标相乘做调度分数，免超参调优（已生产部署）                                 | KV 与推理服务 | [笔记](references/04-lmetric-multiplication-scheduling.md)       | [PDF](https://www.usenix.org/system/files/osdi26-zhang-dingyan.pdf) |
| 05  | Prism: Cost-Efficient Multi-LLM Serving via GPU Memory Ballooning                                      | UCLA + Berkeley + 字节等 | 显存气球做多 LLM 共存：kvcached balloon driver（开源，10K+ GPU 生产）          | KV 与推理服务 | [笔记](references/05-prism-gpu-memory-ballooning.md)             | [PDF](https://www.usenix.org/system/files/osdi26-yu-shan.pdf)       |
| 06  | CoPilotIO: CPU as a Co-Pilot for GPU I/O to Free GPU Compute                                           | 港科大（广州）+ 上科大   | GPU 按需发起 I/O + CPU 代轮询完成队列：SQ/CQ 分离 + 自适应协同轮询             | GPU I/O       | [笔记](references/06-copilotio-cpu-copilot-gpu-io.md)            | [PDF](https://www.usenix.org/system/files/osdi26-chen-guanyi.pdf)   |
| 07  | MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs                                       | CMU + NVIDIA 等          | multi-GPU 推理编译为单个 persistent mega-kernel（Mirage 项目开源）             | GPU 编译      | [笔记](references/07-mpk-mega-kernel-compiler.md)                | [PDF](https://www.usenix.org/system/files/osdi26-cheng.pdf)         |
| 08  | Optimal Software Pipelining and Warp Specialization for Tensor Core GPUs (Twill)                       | Stanford + NVIDIA        | SWP 与 warp specialization 联合最优调度：无启发式、可证明最优                  | GPU 编译      | [笔记](references/08-twill-optimal-swp-warp-specialization.md)   | [PDF](https://www.usenix.org/system/files/osdi26-soi.pdf)           |
| 09  | Achieving Cloud-Grade SLOs for Local MoE Inference through CPU–GPU Hybrid Design                       | 清华 + 行云集成电路      | 消费级 CPU-GPU 混合本地 MoE 推理：流式 prefill + FP8 AVX-512 内核              | MoE 推理      | [笔记](references/09-local-moe-cpu-gpu-hybrid.md)                | [PDF](https://www.usenix.org/system/files/osdi26-wang-wenxin.pdf)   |
| 10  | BatchGen: An Architecture for Scalable and Efficient Batch Inference                                   | Edinburgh + 腾讯         | 序列协程计算模型的批量推理：百万序列的负载波动与机群利用率                     | MoE 推理      | [笔记](references/10-batchgen-batch-inference-coroutine.md)      | [PDF](https://www.usenix.org/system/files/osdi26-xu-tairan.pdf)     |
| 11  | The Clustering Strikes Back: Building Cost-Effective and High-Performance ANNS at Scale with Helmsman  | 华东师大 + 小红书        | 全闪服务器上的聚类 ANNS 生产系统：用户态存储栈 + GPU 加速建图                  | 检索与存储    | [笔记](references/11-helmsman-clustering-anns-all-flash.md)      | [PDF](https://www.usenix.org/system/files/osdi26-huang-yuchen.pdf)  |
| 12  | Disentangling Graph Dependencies for Efficient Billion-Scale GPU Vector Search (FlowANN)               | 上交大                   | GPU 十亿级图 ANNS：step 级依赖拆为 node 级，边卸载 CPU 内存流水化              | 检索与存储    | [笔记](references/12-flowann-gpu-billion-scale-anns.md)          | [PDF](https://www.usenix.org/system/files/osdi26-zhao.pdf)          |

## 候选池（暂不精读，可晋升）

推理侧未入选的 AI 相关论文：GraCE（CUDA Graphs 编译器）、VTC（虚拟张量消除数据搬运）、Kairox（GPU-CPU 神经元在线均衡）、ADAngel（任意精度量化 mpGEMM）、EcoServe（商品 GPU 集群部分 PD 分离）、OpenTela（HPC 联邦 serving）、Sereno（移动端 LLM 推理 QoS）、Murakkab（agentic workflow 资源编排）、StriaTrace（在线 LLM 推理 tracing 诊断）、Revisiting Pipeline Parallelism for LLM Serving。论文页见 [OSDI '26 Technical Sessions](https://www.usenix.org/conference/osdi26/technical-sessions)。

## 训练侧备忘（暂缓）

LLM Training at Scale（Tessera、Syncopate、Hetu v2、字节数据管线 Best Paper）、Training Reliability（SDCHunter/AEGIS/OpGuard）、RL Training at Scale（Weave/RLinf/DynaRL/RollArt/Seer）三个专场本轮不做；Expert Mixture 专场的 UEP、UCCL-Tran 通信系统一并暂缓。后续需要时从 [technical sessions](https://www.usenix.org/conference/osdi26/technical-sessions) 页补 PDF。

## 阅读顺序建议

- 只关心 KV 与内存分层：01 → 02 → 03 → 05 → 04（分层缓存 → NSA 卸载 → 零拷贝卸载 → 多模型显存共享 → 调度兜底）
- 只关心 GPU 系统与编译：06 → 07 → 08（I/O 引擎 → mega-kernel → 最优流水线调度）
- 只关心推理部署形态：09 → 10 → 11 → 12（消费级本地 → 集群批量 → 生产检索两条）

## 与本仓库其他内容的关联

- 01（Strata）与 [KV Cache 系列](../kv_cache/README.md)互补：LMCache 是它的对照基线之一
- 02（ECHO）在 [GPU 访问 SSD 研究地图](../../03_ai_cluster_ops/06_gpudirect_async/04_gpu-ssd-research-map.md)应用线已有引用条目
- 06（CoPilotIO）是研究地图机制线的一站，与 [BaM 深拆](../../03_ai_cluster_ops/06_gpudirect_async/03_bam-deep-dive.md)首尾呼应
- 07（MPK）与 [mega-kernel 文章](../../02_gpu_programming/05_compiler/01_kernel-compiler-megakernel.md)构成学术对位
- 09（Local MoE）与 [vLLM-Moet 方法栈](../model_optimization/07_vllm-moet-moe-on-consumer-gpus.md)同题对打：同是消费级硬件上的 MoE 推理
- 11/12（Helmsman/FlowANN）与 07_rag 的向量检索内容互为系统侧参照

## 来源说明

12 篇 PDF 均为 USENIX 官方 proceedings 版（`usenix.org/system/files/osdi26-<作者>.pdf`，2026-07-13 起对全员开放），2026-12-22 通过各论文 presentation 页对应的官方链接下载；本地副本不入库，clone 后按 [papers/README.md](papers/README.md) 的对应表自行下载。论文官方页格式：`usenix.org/conference/osdi26/presentation/<作者 slug>`。会议官方议程见 [OSDI '26 Technical Sessions](https://www.usenix.org/conference/osdi26/technical-sessions)。

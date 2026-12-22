# 从 KV 分层到 GPU 副驾驶：OSDI 2026 推理侧 AI Infra 论文精读

> OSDI '26（USENIX 操作系统设计与实现研讨会，2026 年 7 月 13–15 日，Seattle）。本文是本目录十二篇选文的入口综述，当前基于首批精读的 4 篇（Strata、ECHO、CoPilotIO、Local MoE）成文，其余 8 篇的位置已留出、精读后补入（进度见文末状态节）。选文范围是推理侧 AI Infra；训练侧（LLM Training、RL Training、Training Reliability 三个专场）本轮不做。所有数字均为论文口径：Strata 的生产部署声明与 LMetric、Prism 等后续论文的部署数字属厂商口径，引用时注意区分。分篇精读笔记见 `references/`；原文 PDF 不入库，官方外链见主清单的 PDF 列与 [papers/README.md](papers/README.md)。

## 结论先行

OSDI '26 把 AI Infra 收进了专场：KV Cache and Long Context、Resource-Efficient LLM Serving、GPU Compilers and Kernels、Expert Mixture 等八个 AI 专场约 40 篇（全场 137 篇，约 29%）。本目录从中选 12 篇推理侧论文，首批精读 4 篇。四篇的共同主题是介质错配的软件补偿：HBM 装不下的东西放在更低一层（host DRAM、CPU 内存、NVMe），系统的全部设计都在补偿层与层之间的带宽差，补偿的粒度从 KV 页一路细化到单条 I/O 命令。

四个可以独立站住的主张：

- KV 分层的核心矛盾是页尺寸两难：页从 1 token 拉到 512，命中率下滑使平均与 P90 TTFT 最差涨 2× 和 2.9×；而 8192 token 按页 32 传输只跑出 PCIe 5.0 理论带宽的 22%（GH200 上 5%）。Strata 的答案是布局解耦：GPU 池保持计算友好的 layer-first，host 与外存保持传输友好的 page-first，搬运侧用 128 字节粒度的 GPU 辅助 I/O 做换布局（§4.2）
- KV 卸载的吞吐收益来自并发抬升而非预取：ECHO 对 SGLang 最高 2.15×，主因是 HBM 卸载后有效 batch 从约 30 抬起来；预取机制本身的端到端贡献只有 +4%，代价是轻载延迟 +15.9–19.2%（§6.2–6.4）
- GPU I/O 的下一步是分工而非搬家：CoPilotIO 把完成轮询交给 CPU、保留 GPU 的发起权，24 个 SM 打满 25 GB/s，BaM/AGILE 要 72 个以上；「切绑不迁移」（只改新完成项的队列归属、不动轮询线程）是可借鉴的设计（§5.4）
- 消费级 MoE 存在两条不重叠的路线：本目录 09 篇用 1.15 TB CPU DRAM 常驻原精度权重换 21.5 tokens/s 的 FP8 decode，vLLM-Moet 用 2-bit 专家平面压进 GPU 显存换单流 145 tokens/s（其项目自测口径）——前者保精度、后者保吞吐，前提不同，数字不可互比

## 一、这届 OSDI 为什么值得整体读

操作系统顶会收 AI 论文不新鲜，新鲜的是收进来什么。OSDI '26 直接设了 AI 专场：KV Cache and Long Context、LLM Training at Scale、RL Training at Scale、Expert Mixture、Resource-Efficient LLM Serving、GPU Compilers and Kernels、Training Reliability and Silent Errors、Agentic AI and LLM Operations，八个 session 约 40 篇。与 SOSP 2026（65 篇中 AI 相关 20+，散布在各 session）相比，两届 AI 论文占比相当（约 29% 对 31%）；OSDI '26 的不同在组织方式：八个 AI 专场把这类工作收拢成主线。

本目录的选文逻辑：从 AI 专场与相近 session 中取推理侧 12 篇，按四条线组织：

- **KV 与推理服务线（5 篇）**：Strata、ECHO、DirectKV、LMetric、Prism
- **GPU I/O 线（1 篇）**：CoPilotIO
- **GPU 编译线（2 篇）**：MPK、Twill
- **MoE 推理与检索线（4 篇）**：Local MoE、BatchGen、Helmsman、FlowANN

训练侧三个专场与通信系统（UEP、UCCL-Tran）本轮明确不做，理由与清单见 [README 的训练侧备忘](README.md)。首批精读选了与仓库既有内容勾连最深的 4 篇：CoPilotIO 接 GPU-SSD 研究地图机制线，Strata 接 KV Cache 系列（LMCache 是它的对照基线），ECHO 接研究地图应用线，Local MoE 接 vLLM-Moet 方法栈一文。

## 二、先立负载：四篇已读论文各自假设什么

每篇系统论文压在一个负载假设上，假设不同，设计走向不同。

**Strata 假设 KV 是可以被分层缓存的**，而分层的障碍不是带宽不够，是布局不匹配：GPU 侧要 layer-first（按层取才计算友好），传输侧要 page-first（按页搬才带宽友好），两套布局共用一份 KV 就互相锁死。它的全部机制（GPU 辅助 I/O、缓存感知调度）都是这个错配的补偿。

**ECHO 假设负载是训练时稀疏注意力（DSA）的长上下文**：indexer 打分选 token 的机制使 KV 读写有强可预测性，无损预取建立在这个模型特性上；同时容量瓶颈锁死有效 batch（sparse kernel 利用率 53% 对 dense 的 97%），所以它的第一收益来自「把 HBM 腾出来装更多并发」，预取是二阶收益。

**CoPilotIO 假设负载是计算与 I/O 混合的细粒度访问**（MoE 权重预取、DLRM 嵌入表、KV 卸载都在此列）：GPU-centric I/O 的三类轮询停顿（同 warp、同 SM、跨 SM）在这类负载上不是噪声而是主项，busy-waiting 最多吃掉 87% 的计算吞吐；纯计算或大块顺序负载则收益有限（论文 §6 自述）。

**Local MoE 假设本地硬件与云端 SLO 可以对齐**：双路 EPYC 加 1.15 TB DDR5 加消费级 GPU，成本结构（DDR5 约 3 美元/GB 对 HBM 约 30 美元/GB）决定了权重的家在 CPU 内存，GPU 只负责算。它不迁就云端假设，而是把 30 秒 TTFT、20 tokens/s 的云端基线直接搬进来当设计目标。

四篇的暗线由此可见：**介质错配是 2026 年推理系统的第一设计约束**。KV 在 HBM 与 DRAM 之间（Strata、ECHO），I/O 完成事件在 GPU 与 CPU 之间（CoPilotIO），权重在 DRAM 与 VRAM 之间（Local MoE）。每篇的机制清单，还原成「假设 → 错配 → 补偿」三段都成立。

## 三、KV 与推理服务线（已读 2/5）

### 3.1 Strata：布局解耦，让分层缓存不交税

Strata 落在 SGLang 里、生产部署（部署规模无数字，厂商口径）。三个机制各对一类错配：GPU 辅助 I/O 解「传输粒度」——两个 CUDA block 就能把小页 KV 的搬运打到 48 GB/s，prefill 损失不足 5%，小页从此不必 inflate 换带宽；布局解耦解「两套布局互斥」——GPU 池 layer-first、host 与外存 page-first，搬运线程做一次偏移算术完成换布局，磁盘实验里把平均 TTFT 从 5.03 s 压到 2.42 s；缓存感知调度解「加载延迟进调度视野」——delay-hit 推迟、批次均衡、气泡填充三件套，单加调度至多 1.8×、单加 I/O 至多 2.3×，必须一起改才兑现新硬件（GH200 上持续带宽 19.43 → 150.50 GB/s，但带宽翻倍软件不改吃不到）。疑点与折扣见[笔记](references/01-strata-hierarchical-context-caching.md)：两个默认阈值硬编码无敏感性分析，deferral 的个体代价（谁被推迟了多久）未量化。

### 3.2 ECHO：把动态 KV 管理塞进 CUDA graph

ECHO 最扎实的资产不是预取，是图内 cache manager：把 per-layer 动态驱逐与 recall 全部改写成定长张量运算塞进单一解码 graph，offloading 全套操作每步 1.15 ms，只占解码延迟 0.28%。「卸载破坏 graph 执行」这个工程死结被解开，对一切带动态稀疏选择的系统可迁移，不依赖 DSA 特性（论文 §7 自己这么定位）。无损预取是二阶贡献：靠「当前步真实分数触发 + guaranteed recall 兜底」与 InfiniGen/FreeKV 一类相似度近似划清界限，但端到端贡献只测得 +4%（命中率 0.97–0.99 的负载稀释了它）。吞吐 2.15×/4.1× 依赖四个前提：4-bit 量化模型、约 1 TB 主存的 host pool、80K–100K 长上下文、DP8 部署。一处需要向读者交代的口径：ECHO 的卸载层是 host DRAM，全文没有 SSD 路径（详见[笔记](references/02-echo-kv-offloading-lossless-prefetching.md)与研究地图增补）。

### 3.3 同一条线上的两代思路

Strata 与 ECHO 常被并排摆放，实际是两代思路：Strata 做 request-level 的静态分层（推理时 KV 从哪一层来是调度问题），ECHO 做 token-level 的动态卸载（推理时逐 token 决定谁驻留 HBM）。ECHO 的 Table 1 把 Strata 一类归入 static 档，理由是静态卸载「推理时不降 HBM 占用也不改善并发」；反过来，ECHO 的延迟代价（轻载 +15.9–19.2%）是静态分层不必付的。两者是负载光谱的两端：上下文长、并发优先选动态卸载；延迟敏感、上下文中等选静态分层。DirectKV（GH200 零拷贝）与 Prism（显存气球）精读后，这条光谱上的中间形态会补进来。

### 3.4 待补：DirectKV / LMetric / Prism

- DirectKV（UVA）：NVLink-C2C 上零拷贝 KV 卸载，去 staging buffer，自报传输量降 50%、GPU 内存省 43%
- LMetric（上交大+阿里）：两指标相乘做调度分数，免超参，已生产部署（厂商口径）
- Prism（UCLA+Berkeley+字节等）：memory ballooning 做多 LLM 共存，kvcached 开源，10K+ GPU 生产（厂商口径）

## 四、GPU I/O 线（已读 1/1）

### 4.1 CoPilotIO：GPU 发起，CPU 副驾驶

本目录与研究地图机制线（BaM→AGILE→CAM→CoPilotIO→GORIO→uGDS）的共同一站。问题定义干净：GPU-centric I/O 的三类轮询停顿逐一微基准量化（intra-warp 停顿最高 1.87×、共跑拖慢 1.71×、跨 SM 争用后 I/O 带宽 5.82→3.22 GB/s），解法是组合拳：SQ 留 GPU 保提交、CQ 进主机内存保轮询、cuda::barrier 把等待 warp 挂起而非空转、按 CQ 积压在 CPU/GPU 双 agent 间切绑。「切绑不迁移」是全文最值得借鉴的设计。引用数字前先看[笔记](references/06-copilotio-cpu-copilot-gpu-io.md)的疑点节：摘要的「停顿降 55.5%」在正文找不到对应实验，「SM 减少 50%」与 §5.4 实测的 24 对 72+（约 3 倍）对不齐；公开仓库（论文脚注地址已 404，实际为 ScaleXLab 下的同名仓库）与论文存在五点机制差异，复现前需确认版本。

## 五、GPU 编译线（0/2，待补）

- MPK（CMU+NVIDIA 等）：multi-GPU 推理编译为单个 persistent mega-kernel，SM 级任务图 + kernel 内去中心化调度，自报端到端延迟降 1.7×；Mirage 项目开源。与本仓 [mega-kernel 文章](../../02_gpu_programming/05_compiler/01_kernel-compiler-megakernel.md)构成学术对位
- Twill（Stanford+NVIDIA）：SWP 与 warp specialization 联合调度表述为约束求解问题，无启发式、可证明最优；复现并证明了 FlashAttention 在 Hopper/Blackwell 上的专家调度

## 六、MoE 推理与检索线（已读 1/4）

### 6.1 Local MoE：把云端 SLO 搬进双路 EPYC

论文未给系统命名，四个机制封堵 §1 列的四条差距：SLP 流式 prefill（loader/model/unloader 三线程 + 专家权重环形缓冲区管 44.5K 张量）补 prefill 延迟，1,200 tokens/s、双卡 DSLP 超 1,800；SmallEP（All-Gather 全量 token + 只传部分和）把 EP 通信量削约 50%，适用前提 S≤A、小 EP、PCIe 拓扑；节点内 prefill-decode 分离 + 零拷贝共享权重补并发；AVX-512 FP8 GEMV 内核（vdpbf16ps 入 FP32 累加器，95 百分位 L1 差异 0.0017）补 CPU 侧算力。与 vLLM-Moet 是同题对打：容量问题一个靠 CPU DRAM 当权重仓库（本篇）、一个靠压比特留 GPU（vLLM-Moet）；CPU 的角色一个是 decode 常态计算单元、一个是溢出路径。折扣清单（数字绑定双路 EPYC 9355 + 24 通道 DDR5-6400 + PCIe 5.0，换硬件缩水）见[笔记](references/09-local-moe-cpu-gpu-hybrid.md)。

### 6.2 待补：BatchGen / Helmsman / FlowANN

- BatchGen（Edinburgh+腾讯）：序列协程计算模型做批量推理，128 GPU 集群自报批完成时间降 2.3×
- Helmsman（华东师大+小红书）：全闪服务器聚类 ANNS 生产系统（Operational，厂商口径），自报硬件成本省 90%+
- FlowANN（上交大）：图 ANNS 的 step 级依赖拆成 node 级，边卸载 CPU 内存流水化，自报对 SOTA 4.08–45.7×

## 七、跨线的三个初步观察

基于 4 篇，随精读扩充或推翻：

1. **CUDA graph 正在成为兼容性硬约束**。ECHO 花最大力气把动态管理改写成 graph 可捕获的定长张量运算；Local MoE 用显式 event 编排绕开隐式机制。等 MPK（把整个推理编进一个 mega-kernel）精读后，这条线是否会收束成「一切状态管理必须可回放」值得回头看。
2. **CPU 的角色是重新分工而非退场**。CoPilotIO 把 CPU 定位成对等副驾驶（轮询、切绑），Local MoE 让 CPU 承担 decode 的 MoE 计算。十年 GPU-centric 化之后，2026 年的顶会论文在给 CPU 派新活：便宜、量大、离数据近的那部分工作回流。
3. **生产部署叙事在变密，口径纪律要跟上**。Strata 声明生产部署但无任何数字；LMetric、Prism 已部署；Helmsman 是 Operational 论文。本目录的口径纪律（论文口径/厂商口径分开标注）在后面几篇会越来越重要。

## 阅读顺序建议

- 只关心 KV 与内存分层：[Strata](references/01-strata-hierarchical-context-caching.md) → [ECHO](references/02-echo-kv-offloading-lossless-prefetching.md) → 03 DirectKV → 04 LMetric → 05 Prism（静态分层 → 动态卸载 → 零拷贝 → 调度 → 多模型共享）
- 只关心 GPU 系统：[CoPilotIO](references/06-copilotio-cpu-copilot-gpu-io.md) → 07 MPK → 08 Twill（I/O 分工 → mega-kernel → 最优调度）
- 只关心部署形态：[Local MoE](references/09-local-moe-cpu-gpu-hybrid.md) → 10 BatchGen → 11 Helmsman → 12 FlowANN（消费级 → 集群批量 → 生产检索两条）

## 与本仓库其他内容的关联

- Strata/ECHO/DirectKV/Prism 与 [KV Cache 系列](../kv_cache/README.md)：LMCache 与 vLLM 是 Strata 的对照基线，vLLM 侧读者可对照 [vLLM 课程第 9 讲](../../10_ai_related_course/vllm_course/09-kv-offload-disagg/)看两边的设计差异
- CoPilotIO 与 [GPU-SSD 研究地图](../../03_ai_cluster_ops/06_gpudirect_async/04_gpu-ssd-research-map.md)、[BaM 深拆](../../03_ai_cluster_ops/06_gpudirect_async/03_bam-deep-dive.md)：机制线首尾呼应，ECHO 在地图应用线
- MPK 与 [mega-kernel 文章](../../02_gpu_programming/05_compiler/01_kernel-compiler-megakernel.md)：工程实践与学术对位
- Local MoE 与 [vLLM-Moet 方法栈](../model_optimization/07_vllm-moet-moe-on-consumer-gpus.md)：消费级 MoE 两条路线对照
- Helmsman/FlowANN 与 07_rag 的向量检索内容：系统侧参照

## 状态

- 已精读（4/12）：01 Strata、02 ECHO、06 CoPilotIO、09 Local MoE
- 待补（8 篇）：03 DirectKV、04 LMetric、05 Prism、07 MPK、08 Twill、10 BatchGen、11 Helmsman、12 FlowANN（PDF 已在 `papers/`，精读后补入对应节与本文各线）
- 本综述第二、七节与阅读顺序在全部精读完成后复核一次：跨线观察可能被后 8 篇推翻，负载假设清单会随 DirectKV/MPK 的加入而变

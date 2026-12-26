# 从 KV 分层到 GPU 副驾驶：OSDI 2026 推理侧 AI Infra 论文精读

> OSDI '26（USENIX 操作系统设计与实现研讨会，2026 年 7 月 13–15 日，Seattle）。本文是本目录十二篇选文的入口综述，全部十二篇精读完成后成稿（2026-12-23）。选文范围是推理侧 AI Infra；训练侧（LLM Training、RL Training、Training Reliability 三个专场）本轮不做。所有数字均为论文口径：LMetric、Prism、Helmsman 等生产系统论文的部署数字属厂商口径，引用时注意区分。分篇精读笔记见 `references/`，原文 PDF（USENIX 官方 proceedings，2026-12-22 下载）不入库，官方外链见主清单的 PDF 列与 [papers/README.md](papers/README.md)。

## 结论先行

OSDI '26 把 AI Infra 收进了专场：KV Cache and Long Context、Resource-Efficient LLM Serving、GPU Compilers and Kernels、Expert Mixture 等八个 AI 专场约 40 篇（全场 137 篇，约 29%）。本目录从中选 12 篇推理侧论文，全部精读完毕。十二篇的共同主题是介质错配的软件补偿：HBM 装不下的东西放在更低一层（host DRAM、CPU 内存、NVMe），系统的全部设计都在补偿层与层之间的带宽差，补偿的粒度从 KV 页一路细化到单条 I/O 命令。

六个可以独立站住的主张：

- KV 分层的核心矛盾是页尺寸两难：页从 1 token 拉到 512，命中率下滑使平均与 P90 TTFT 最差涨 2× 和 2.9×；而 8192 token 按页 32 传输只跑出 PCIe 5.0 理论带宽的 22%（GH200 上 5%）。Strata 的答案是布局解耦：GPU 池保持计算友好的 layer-first，host 与外存保持传输友好的 page-first（§4.2）
- KV 卸载的吞吐收益来自并发抬升而非预取：ECHO 对 SGLang 最高 2.15×，主因是 HBM 卸载后有效 batch 从约 30 抬起来；预取机制本身的端到端贡献只有 +4%，代价是轻载延迟 +15.9–19.2%（§6.2–6.4）
- GPU I/O 的下一步是分工而非搬家：CoPilotIO 把完成轮询交给 CPU、保留 GPU 的发起权，24 个 SM 打满 25 GB/s，BaM/AGILE 要 72 个以上；「切绑不迁移」是可借鉴的设计（§5.4）
- 消费级与集群级 MoE 各有一条硬路线：消费级靠 CPU DRAM 当权重仓库（Local MoE：FP8 DeepSeek-R1 671B decode 21.5 tokens/s），集群批量靠序列协程模型扛负载波动（BatchGen：KV offload 把并发从 8–16 抬到 1800+，DeepSeek-R1 671B 与 Kimi-K2 上全基线 OOM/失败、BatchGen 唯一可跑）（§6.1/§6.5）
- 编译器的边界在推进：MPK 取消 kernel 边界本身（每 token 293 个 kernel 编成单个 persistent kernel，kernel 内调度器仅占运行时间 0.28%），Twill 证明 SWP+warp specialization 可联合求解且复现了 FA3/FA4 专家调度——但 Twill 自己给出反例：约束最优 ≠ 端到端最优（Hopper forward 联合版反不如纯 SWP 版）
- 论文与工件/复现的距离是系统性风险：CoPilotIO 公开仓库与论文五点机制差异（barrier 与切绑缺席）、BatchGen 的 9.6× 对手是作者复现接入自家 runtime 的版本、FlowANN 摘要的「最高 172.6×」在正文无出处——本目录的精读笔记逐篇给出了核对结论（各笔记「公开仓库与论文的差异」/「疑点与待核」节）

## 一、这届 OSDI 为什么值得整体读

操作系统顶会收 AI 论文不新鲜，新鲜的是收进来什么。OSDI '26 直接设了 AI 专场：KV Cache and Long Context、LLM Training at Scale、RL Training at Scale、Expert Mixture、Resource-Efficient LLM Serving、GPU Compilers and Kernels、Training Reliability and Silent Errors、Agentic AI and LLM Operations，八个 session 约 40 篇。与 SOSP 2026（65 篇中 AI 相关 20+，散布在各 session）相比，两届 AI 论文占比相当（约 29% 对 31%）；OSDI '26 的不同在组织方式：八个 AI 专场把这类工作收拢成主线。

本目录的选文逻辑：从 AI 专场与相近 session 中取推理侧 12 篇，按四条线组织：

- **KV 与推理服务线（5 篇）**：Strata、ECHO、DirectKV、LMetric、Prism
- **GPU I/O 线（1 篇）**：CoPilotIO
- **GPU 编译线（2 篇）**：MPK、Twill
- **MoE 推理与检索线（4 篇）**：Local MoE、BatchGen、Helmsman、FlowANN

训练侧三个专场与通信系统（UEP、UCCL-Tran）本轮明确不做，理由与清单见 [README 的训练侧备忘](README.md)。

## 二、先立负载：十二篇论文各自假设什么

每篇系统论文压在一个负载假设上，假设不同，设计走向不同。按线分述，线内的假设差异就是设计差异的根源。

**KV 与推理服务线（五篇）**：

- Strata 假设 KV 可以静态分层：障碍不是带宽不够，是布局不匹配（GPU 要 layer-first、传输要 page-first），全部机制都是这个错配的补偿
- ECHO 假设负载是训练时稀疏注意力（DSA）的长上下文：indexer 打分使 KV 读写可预测，无损预取建立在模型特性上；第一收益来自「腾 HBM 装并发」
- DirectKV 假设 KV 读的延迟由 HBM 访存模式决定且可以软件重排：方阵乘案例里 naive zero-copy 的 L2 命中率从 77% 掉到 32%，把 B 设为 stationary 后 CPU→GPU 流量从 33.5 GB 压到 0.4 GB（§2.3–2.4）
- LMetric 假设双目标（KV 命中 + 负载均衡）可以用一个乘法分数统一：最优线性权重随负载漂移（ChatBot 0.7、API 0.55），相乘让权重在比较中隐去
- Prism 假设模型活跃是突发的：四条生产 trace 里同时活跃模型仅 23%–50%、活跃集合每小时变 54–766 次、前后两天请求率相关聚在零附近——历史规律不可用，只能按需弹性

**GPU I/O 与编译线（三篇）**：

- CoPilotIO 假设负载是计算与 I/O 混合的细粒度访问：GPU-centric I/O 的三类轮询停顿在这类负载上是主项（busy-waiting 最多吃掉 87% 计算吞吐）；纯计算或大块顺序负载收益有限（§6 自述）
- MPK 假设 kernel 边界本身可以消除：Qwen3-8B 每 token 293 个 kernel、CUDA Graphs 后仍剩 0.2 ms/token 的 launch 开销，把整张计算图编进一个 persistent kernel 才能清零
- Twill 假设最优调度存在且可求解：SWP 与 WS 各自的启发式会错过联合可行解（B100 backward 的最小 I=15 联合不可行），约束求解器能系统性地找到并证明

**MoE 推理与检索线（四篇）**：

- Local MoE 假设本地硬件与云端 SLO 可以对齐：DDR5 约 3 美元/GB 对 HBM 约 30 美元/GB，权重的家在 CPU 内存，GPU 只负责算
- BatchGen 假设批量负载波动极端：DeepSeek-R1 生产 trace 输出长度 P99 = 3.78×P95、最大 9.2×P95（§2.2）——静态批量必然欠利用，序列需要成为可独立调度的协程
- Helmsman 假设内存带宽先于 I/O 成瓶颈：12 块 Gen5 SSD 共约 140 GB/s 只能用约七成，瓶颈在 12 通道 DDR5 的 300–350 GB/s（§6.2）——全闪 ANNS 的第一性约束是 DRAM 带宽
- FlowANN 假设图遍历的 step-level 依赖可以解开：95.6% 的搜索步 discovery 与 expansion 之间有 5 步以上窗口（§3），边取回可以延迟流水化

四篇首批论文的暗线在十二篇的完整视野下依然成立但需要限定范围：**介质错配约束的是 I/O 与内存分层线**（Strata/ECHO/DirectKV/CoPilotIO/Local MoE/Helmsman），编译线的 MPK/Twill 压在另一个假设上（kernel 边界与调度可求解），LMetric 压在调度可统一上。介质错配不是全场公理，是本目录选文主线的公理。

## 三、KV 与推理服务线

### 3.1 Strata：布局解耦，让分层缓存不交税

Strata 落在 SGLang 里、生产部署（部署规模无数字，厂商口径）。三个机制各对一类错配：GPU 辅助 I/O 解「传输粒度」——两个 CUDA block 就能把小页 KV 的搬运打到 48 GB/s，prefill 损失不足 5%，小页从此不必 inflate 换带宽；布局解耦解「两套布局互斥」——磁盘实验里把平均 TTFT 从 5.03 s 压到 2.42 s；缓存感知调度解「加载延迟进调度视野」——单加调度至多 1.8×、单加 I/O 至多 2.3×，必须一起改才兑现新硬件（GH200 上持续带宽 19.43 → 150.50 GB/s，但带宽翻倍软件不改吃不到）。疑点与折扣见[笔记](references/01-strata-hierarchical-context-caching.md)：两个默认阈值硬编码无敏感性分析，deferral 的个体代价未量化。

### 3.2 ECHO：把动态 KV 管理塞进 CUDA graph

ECHO 最扎实的资产是图内 cache manager：per-layer 动态驱逐与 recall 全部改写成定长张量运算塞进单一解码 graph，offloading 全套操作每步 1.15 ms，只占解码延迟 0.28%。「卸载破坏 graph 执行」这个工程死结被解开，对一切带动态稀疏选择的系统可迁移。无损预取是二阶贡献：靠「当前步真实分数触发 + guaranteed recall 兜底」与 InfiniGen/FreeKV 一类相似度近似划清界限，但端到端贡献只测得 +4%（命中率 0.97–0.99 的负载稀释了它）。吞吐 2.15×/4.1× 依赖四个前提：4-bit 量化模型、约 1 TB 主存的 host pool、80K–100K 长上下文、DP8 部署。一处口径要交代：ECHO 的卸载层是 host DRAM，全文没有 SSD 路径（详见[笔记](references/02-echo-kv-offloading-lossless-prefetching.md)与研究地图增补）。

### 3.3 DirectKV：把 CPU 内存变成注意力的第一级缓存

DirectKV 的立足点是 GH200/GB200 的 NVLink-C2C：CPU 内存不再是要绕开的外设，是可以被 attention kernel 直读的一级容量。核心观察是访存模式可软件重排：同一份数据，naive zero-copy 让 L2 命中率从 77% 掉到 32.3%、PCIe 慢 20× 以上；CPU-memory-aware tiling 把 B 设为 stationary，CPU→GPU 流量从 33.5 GB 压到 0.4 GB。KV 投影与注意力融合进单 kernel 后 HBM 吞吐 1.9 TB/s。端到端：Llama-8B 30 req/s 下 0.75 s 对其他卸载系统 1.55–2.95 s，GPU 占用省 43%。边界要读清楚：作者自述 PCIe 上 DirectKV 只是容量扩展手段，「降 50% 传输量」的唯一出处的对比对象是自比的 naive zero-copy；互联对照实验在 512 序列长度下测（详见[笔记](references/03-directkv-zero-copy-kv-offloading.md)疑点节）。

### 3.4 LMetric：两个指标相乘的调度分数

LMetric 的贡献是证明「简单」可以被生产验证：新 prefill tokens（KV 命中感知）乘 current batch size（负载感知），无超参，对 vLLM-v1 平均 TTFT 降 92%、对调优过的 Preble TTFT 降 56%、生产灰度对原调度器 TTFT 降 39%（厂商口径）。两个超出标题的贡献更值得读：P-token 指标选型比乘法本身干活更多（P95 TTFT 比用 1−命中率 低 42.8%）；失败条件有数学刻画（类流行度/缓存覆盖面 > |M|/|M̄| 时失衡）并配了两阶段检测器——生产 BAILIAN 翻出过一起反例。两处口径要留意：正文与 Figure 12 方向矛盾（引用以图为准）；「超参相消」的核心声明全文无公式推导（详见[笔记](references/04-lmetric-multiplication-scheduling.md)）。

### 3.5 Prism：显存气球统一两种共享

Prism 用 CUDA VMM 做显存气球（kvcached）：给每个引擎预留大段虚拟地址冒充独占显存，物理页按需懒惰映射，2MB 粒度、毫秒级开销、attention kernel 零改动，对接 SGLang 只改 22 行。99% SLO 达标率下比静态切分多扛 3.5× 请求；58 模型 32 卡场景 16 卡即近 99% TTFT。生产声明（10K+ GPU、吞许 3.89×）全部厂商口径（详见[笔记](references/05-prism-gpu-memory-ballooning.md)）。一个口径问题已核实：§1 称 trace 覆盖「58 heterogeneous models」，Table 1 加总实为 253 个——58 与评测集一致，疑为口径混用。

### 3.6 光谱与分工

五个系统铺出 KV 容量管理的一条光谱：Strata 的静态 request-level 分层（推理时 KV 从哪层来是调度问题）→ ECHO 的 token-level 动态卸载（逐 token 决定谁驻留 HBM）→ DirectKV 的零拷贝直读（CPU 内存成为 attention 的第一级缓存）→ Prism 的跨模型共享（显存本身成为可再分配资源）→ LMetric 的调度兜底（容量之外，把请求路由到对的实例）。ECHO 的 Table 1 把 Strata 一类归入 static 档；反过来 ECHO 的延迟代价（轻载 +15.9–19.2%）是静态分层不必付的。选型按负载光谱走：上下文长、并发优先选动态卸载；延迟敏感选静态分层；多模型混部署选气球；GH200 类 C2C 机器上零拷贝是免费午餐。

KV 五篇的完整问题空间分析另成一篇精读：KV 总量是乘法（单 token 大小 × 保留 token 数），解空间分五个正交方向——这五篇全部落在搬运/分配/路由三向，模型侧（改架构）与数据侧（量化/淘汰）两个往往更便宜的选项不在系统论文射程内，选型前应先排查。归因拆解（标题机制 vs 实际收益主因素）、两级选型与 FAST '26 KV 存储线对照见 [KV 容量问题空间精读](kv-capacity-problem-space.md)。

## 四、GPU I/O 线

### 4.1 CoPilotIO：GPU 发起，CPU 副驾驶

本目录与研究地图机制线（BaM→AGILE→CAM→CoPilotIO→GORIO→uGDS）的共同一站。问题定义干净：三类轮询停顿逐一微基准量化，解法是组合拳——SQ 留 GPU 保提交、CQ 进主机内存保轮询、cuda::barrier 把等待 warp 挂起、按 CQ 积压在 CPU/GPU 双 agent 间切绑。「切绑不迁移」是全文最值得借鉴的设计。引用数字前先看[笔记](references/06-copilotio-cpu-copilot-gpu-io.md)的疑点节：摘要的「停顿降 55.5%」在正文找不到对应实验，「SM 减少 50%」与 §5.4 实测的 24 对 72+（约 3 倍）对不齐；公开仓库（论文脚注地址已 404，实际为 ScaleXLab 仓库）与论文存在五点机制差异，复现前需确认版本。

## 五、GPU 编译线

### 5.1 MPK：取消 kernel 边界本身

MPK 把 multi-GPU 推理的整张计算图编译成单个 persistent kernel：算子拆到 SM 粒度 task、依赖收成 event、kernel 内去中心化调度。三个数字撑起主张：Qwen3-8B 每 token 293 个 kernel，CUDA Graphs 后仍剩 0.2 ms/token launch 开销；kernel 内调度器仅占运行时间 0.28%；事件融合把 69,000–162,000 条 task 级依赖压到 1,142–2,366 个 event。单卡单 batch 对 vLLM/SGLang 1.0–1.7×，A100 上 Qwen3-8B 单 token 解码 14.5→12.5 ms。边界要读：评估全部 offline、prompt 64 tokens、无长上下文与投机解码；「逼近硬件极限」的下界只算权重搬运；部分收益来自把 page allocation 与请求调度搬进 kernel，与执行模型本身无关（论文自列，详见[笔记](references/07-mpk-mega-kernel-compiler.md)）。与本仓 mega-kernel 工程文章构成学术对位，注意两边核对基准的版本差异（笔记有注）。

### 5.2 Twill：可求解的最优调度，及其边界

Twill 把 SWP 与 warp specialization 的联合决策表述为约束求解（初始 modulo scheduling 与 cost normalization 走 ILP，联合约束走 SMT），自动复原了 FA3/FA4 的专家调度（Hopper 达官方 1% 以内、Blackwell 与 FA4 策略相同且实现差 2% 以内），并实证了联合求解的必要性：B100 backward 纯 modulo scheduling 给出的 I=15 联合不可行，最终落 I=20。最诚实的部分是它自己的反例：Hopper forward 上联合版反不如只做 SWP 的 Twill-SWP——约束最优 ≠ 端到端最优。「与手工实现差 1%」的引言口径只在 Hopper forward 成立，Hopper backward 落后参考 11%（详见[笔记](references/08-twill-optimal-swp-warp-specialization.md)）。

## 六、MoE 推理与检索线

### 6.1 Local MoE：把云端 SLO 搬进双路 EPYC

论文未给系统命名，四个机制封堵四条差距：SLP 流式 prefill（loader/model/unloader 三线程 + 专家权重环形缓冲区管 44.5K 张量）补 prefill 延迟（1,200 tokens/s、双卡 DSLP 超 1,800）；SmallEP（All-Gather 全量 token + 只传部分和）把 EP 通信量削约 50%，适用前提 S≤A、小 EP、PCIe 拓扑；节点内 prefill-decode 分离 + 零拷贝共享权重补并发；AVX-512 FP8 GEMV 内核补 CPU 侧算力。与 vLLM-Moet 是同题对打：容量问题一个靠 CPU DRAM 当权重仓库、一个靠压比特留 GPU；CPU 的角色一个是 decode 常态计算单元、一个是溢出路径。折扣清单见[笔记](references/09-local-moe-cpu-gpu-hybrid.md)。

### 6.2 BatchGen：序列协程扛批量波动

BatchGen 的动机数字是全目录最极端的负载刻画：DeepSeek-R1 生产 trace 输出长度 P99 = 3.78×P95、最大 9.2×P95，SGLang 即使开 PD 分离 GPU 仍欠利用约 50%。序列协程模型让每条序列成为可独立调度的单元：8×H20 上并发从基线的 8–16 抬到 1800+（1.31–1.85×），128 GPU 对优化版 SGLang 1.71–2.3×。两个「能不能跑」比倍数更硬：Kimi-K2 全基线 OOM、DeepSeek-R1 671B 全基线失败，BatchGen 是唯一完成的系统。引用前要知道：9.6× 的 MoE-Lightning 对手是作者复现接入自家 runtime 的版本；BatchGen*（SGLang 内核 + BatchGen runtime）全面快于自带内核且论文未解释（详见[笔记](references/10-batchgen-batch-inference-coroutine.md)）。

### 6.3 Helmsman：全闪聚类 ANNS 的生产账本

Operational 论文，数字全部厂商口径。三条最有信息量的账：维持 SLA 只用到 in-DRAM 满载吞吐的 32–43%，其余 DRAM 是为突发备容量；libaio 内核栈开销占端到端至多 58%，这是用户态存储栈（SPDK）的直接依据；上线约 40 台全闪服务器替换原先约 35,000 核 + 0.35 PB DRAM 的负载（年省数千万美元量级）。10B 规模 1.2 → 10 QPS/$（8.3×）要带规模条件：同节点对 in-DRAM HNSW 吞吐只有 25–70%，「up to 85%」是十分片场景最优值。工程账本之外的一处空白被笔记抓出：Table 2 数据集体量倒推出 int8 量化，全文未声明 posting list 精度（详见[笔记](references/11-helmsman-clustering-anns-all-flash.md)）。

### 6.4 FlowANN：解开图依赖的窗口流水

FlowANN 的根因分析是检索线最干净的一节：best-first 图遍历的 discovery 与 expansion 之间平均隔 5 步以上（95.6% 的步有窗口），边取回可以延迟流水化；配合 xCopier（BAR mapping + MMIO 绕 DMA，64B–1KB 小传输从 21–22 µs 降到个位数 µs）把整个搜索融进单个不 trap 的 kernel。recall@10=0.9 下对聚类系 4.08–8.41×、对 BANG 平均 45.7×。引用时避开摘要的「最高 172.6×」——正文无出处（详见[笔记](references/12-flowann-gpu-billion-scale-anns.md)疑点节）。

## 七、跨线的观察（全部精读后的复核结论）

首批综述基于 4 篇立了三个观察，全部 12 篇到位后复核：**三个全部被强化而非推翻**，并新增第四条。

1. **CUDA graph 正在成为硬约束，而 MPK 把这条线推到了终点**。ECHO 花最大力气把动态管理改写成 graph 可捕获的定长张量运算；MPK 更进一步——取消 kernel 边界，整张计算图编进一个 persistent kernel，CUDA Graphs 剩余的 0.2 ms/token launch 开销也被清零。执行模型收敛方向明确：状态管理必须可回放、边界必须消失。
2. **CPU 的角色是重新分工而非退场**。CoPilotIO 把 CPU 定位成对等副驾驶（轮询、切绑）；Local MoE 让 CPU 承担 decode 的 MoE 计算；DirectKV 把 CPU 内存变成 attention 的第一级 KV 缓存；Helmsman 的全闪路线整条建在 CPU DRAM 带宽上；LMetric 的调度器跑在 CPU 侧。六篇从 I/O、计算、容量、调度四个方向给 CPU 派了新活。
3. **生产部署叙事密度极高，口径纪律是第一道防线**。12 篇里 6 篇有生产/部署声明（Strata、LMetric、Prism、Local MoE 关联线、Helmsman、BatchGen 的产业伙伴），但 LMetric 的灰度与测试床用了不同型号模型、Prism 的 10K+ GPU 无第三方复核、Helmsman 的全部数字是厂商口径。本目录的纪律（论文口径/厂商口径分离、疑点清单逐篇留档）在这批论文上不是形式，是刚需。
4. **（新增）论文与工件/复现的距离是系统性风险，逐篇核对是唯一对策**。CoPilotIO 公开仓库与论文五点机制差异；BatchGen 的 9.6× 对手是复现接入版；FlowANN 的 172.6× 无正文出处；LMetric 的核心声明无公式推导；Twill 的 1% 口径以偏概全。八个精读 agent 在「论文自身口径问题」一节累计抓出 20+ 处，没有一篇的疑点清单是空的——顶会论文的可引用性需要逐条核对后才成立。

## 阅读顺序建议

- 只关心 KV 与内存分层：[Strata](references/01-strata-hierarchical-context-caching.md) → [ECHO](references/02-echo-kv-offloading-lossless-prefetching.md) → [DirectKV](references/03-directkv-zero-copy-kv-offloading.md) → [Prism](references/05-prism-gpu-memory-ballooning.md) → [LMetric](references/04-lmetric-multiplication-scheduling.md)（静态分层 → 动态卸载 → 零拷贝 → 多模型共享 → 调度兜底）
- 只关心 GPU 系统：[CoPilotIO](references/06-copilotio-cpu-copilot-gpu-io.md) → [MPK](references/07-mpk-mega-kernel-compiler.md) → [Twill](references/08-twill-optimal-swp-warp-specialization.md)（I/O 分工 → 取消边界 → 最优调度）
- 只关心部署形态：[Local MoE](references/09-local-moe-cpu-gpu-hybrid.md) → [BatchGen](references/10-batchgen-batch-inference-coroutine.md) → [Helmsman](references/11-helmsman-clustering-anns-all-flash.md) → [FlowANN](references/12-flowann-gpu-billion-scale-anns.md)（消费级 → 集群批量 → 生产检索两条）

## 与本仓库其他内容的关联

- Strata/ECHO/DirectKV/Prism 与 [KV Cache 系列](../kv_cache/README.md)：LMCache 与 vLLM 是 Strata 的对照基线，vLLM 侧读者可对照 [vLLM 课程第 9 讲](../../10_ai_related_course/vllm_course/09-kv-offload-disagg/)看两边的设计差异
- CoPilotIO 与 [GPU 访问 SSD 研究地图](../../03_ai_cluster_ops/06_gpudirect_async/04_gpu-ssd-research-map.md)、[BaM 深拆](../../03_ai_cluster_ops/06_gpudirect_async/03_bam-deep-dive.md)、[深拆篇](../../03_ai_cluster_ops/06_gpudirect_async/05_copilotio-deep-dive.md)：机制线首尾呼应
- MPK 与 [mega-kernel 文章](../../02_gpu_programming/05_compiler/01_kernel-compiler-megakernel.md)：工程实践与学术对位（注意版本差异，见笔记）
- Local MoE 与 [vLLM-Moet 方法栈](../model_optimization/07_vllm-moet-moe-on-consumer-gpus.md)：消费级 MoE 两条路线对照
- Helmsman/FlowANN 与 07_rag 的向量检索内容：系统侧参照
- LMetric 的调度与 [vLLM 课程第 2 讲](../../10_ai_related_course/vllm_course/02-scheduler/README.md)：两指标各自的调度语义在课程里有工程版

## 状态

- 全部 12 篇精读完成（2026-12-23）：01 Strata、02 ECHO、03 DirectKV、04 LMetric、05 Prism、06 CoPilotIO、07 MPK、08 Twill、09 Local MoE、10 BatchGen、11 Helmsman、12 FlowANN
- 本综述第二、三、六节已按全部精读复核重写；第七节三观察复核结论：全部强化，新增第四观察（论文与工件距离）
- 后续候选：OSDI '26 候选池（GraCE、VTC、Kairox、Sereno 等，见 [README 候选池](README.md)）与训练侧三个专场，按需再启

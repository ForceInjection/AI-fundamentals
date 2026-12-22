# 01 · Strata：GPU 当 I/O 引擎的分层上下文缓存

> OSDI '26 论文精读笔记。来源：`../papers/01_strata-hierarchical-context-caching.pdf`（USENIX 官方 proceedings，2026-12-22 下载）。文中数字均为论文口径（作者实测或论文引用）；Strata 已在 SGLang 内实现并生产部署，部署相关数字属厂商口径。

## 一句话

长上下文分层缓存有两类瓶颈：小页 KV 传输打不满互联带宽，调度器看不见加载时延与 delay hit。Strata 用跑在 GPU 上的 I/O kernel 和缓存感知调度分别解决，端到端吞吐最高到 vLLM-LMCache 的 5×、TensorRT-LLM 的 3.75×，已并入 SGLang 生产使用。

## 问题与背景

主流模型的上下文窗口已到百万 token 量级（§1，p.1），容量是第一道坎：40 GB HBM 对 Llama-8B 只装得下约 0.3M token，一份长文档或几百轮对话就放不下（§1，p.1）。通用解法是把 KV 状态分层放，CPU 内存、本地 SSD、远端内存池都有系统在用（§1，p.1；§2.3，p.3）。论文聚焦其中 prefill 主导的长上下文负载（§3，p.3）。

搬出去再搬回来成了新瓶颈。作者用 SGLang 在 LooGLE 数据集上实测，KV 从 CPU 加载的传输吃掉 74% 的 prefill 时间，吞吐最多掉 4×（§1，p.2，Figure 1）。归因两条。

一是布局碎片化。PagedAttention 靠小页治 GPU 显存碎片，TensorRT-LLM、vLLM、SGLang 的典型页尺寸是 32 或 1 token，而单个 token 的 KV 跨几十 KB 到几 MB（§2.2，p.2）。KB 级小块要打出 PCIe 5.0 理论带宽的 75–80%，传输得凑到 1–2 MB 量级（§3.1，p.3，引 [9,13,32]）。实测 8192 token 按页 32 从 CPU 搬到 GPU，只跑到 PCIe 5.0 理论值的约 22%；GH200 用 NVLink 换掉 PCIe、峰值带宽高 6×，利用率反而跌到 5%（§3.1，p.3–4，Figure 3）。放大页能救传输但伤命中：Mistral-24B 配 ShareGPT 把页从 1 拉到 512，命中率明显下滑，平均与 P90 TTFT 最差涨 2× 和 2.9×（§3.1，p.3，Figure 2）。

二是调度失明。现有系统默认加载 layer N 的 KV 能被 layer N+1 的计算盖住（§3.2，p.4，引 [14,52]），缓存上下文长、新增 token 少时假设不再成立。即便 I/O 机制已跑到 PCIe 理论带宽的 75%，仍有最多 24% 的 prefill 时间卡在等缓存（§3.2，p.4，Figure 1）。再叠加 delay hit（§3.2，p.4，引 [8]，网络缓存领域的老问题）：同一上下文的多个请求在 miss 还没解决时陆续到达，本该是命中却全被当成 miss 重复计算。Mooncake 的 agent 工具 trace 里，38% 的请求在一秒窗口内与至少一个其他请求共享 6k token 以上前缀（不含 system prompt），高吞吐调度下 delay hit 很容易成规模出现（§3.2，p.4）。

## 核心设计

Strata 分两件套：Cache Controller 管数据面的搬运与布局，Scheduler 管控制面的组批；页表用 HiRadixTree，是 SGLang RadixTree 的扩展，额外记录每个 KV 页的元数据（§4.1，p.4–5，Figure 4）。执行时 GPU executor 用 CUDA event 与 Cache Controller 逐层同步，某层缓存到位才跑那层；prefill 完成后请求经 continuous batching 并入合并的 decode 批（§4.1，p.5）。整体是 P-D 共置形态，prefill 与 decode 批在同一 GPU 上时间交错，prefill 优先保 TTFT，decode 攒大批保吞吐（§4.1，p.5）。

**GPU 辅助 I/O（§4.2）**。思路是把小块搬运从 CPU 侧 API 挪进 GPU 上的 kernel：不再反复调 `cudaMemcpyAsync`，而是 launch 一个 CUDA kernel，上千线程各自从源地址（GPU 全局内存或 CPU registered pinned 内存）取一小块进寄存器，再流式写到目的地。三个收益（§4.2，p.5）：并发度，GPU 扛得起上千路并发 I/O，CPU 侧通常只有几十路；粒度，高效 GPU 辅助 I/O 的下限只有 128 字节（引 [39]），KB 级单页 KV 足够，不必为大页 inflate 页尺寸；布局，I/O kernel 里的轻量计算近乎免费，搬运路上能顺带换布局。

代价是与计算 kernel 抢 SM、占寄存器、污染缓存（§4.2，p.5，引 [31]）。对策是反着 launch：少量大 block（1024 线程）诱导硬件调度器把 I/O kernel 关进极少数 SM（最少 1 个），再配低层指令绕过缓存；实现走 ROCm 后端，兼容 AMD GPU（§4.2，p.5）。配额由 H200 微基准定（Figure 5）：仅 2 个 block 就跑出 48 GB/s，prefill 损失不足 5%、decode 损失 10%，于是加载（关键路径）默认 2 个 block、回存（非关键路径）默认 1 个（§4.2，p.5–6）。

**布局解耦（§4.2.1）**。GPU 显存池保持 layer-first：每层全部 token 连续存放，attention kernel 把 K/V 当一段连续内存读，对计算最优，对传输最差，因为一个逻辑页（一个 token 跨所有层的 KV）被拆成 L 个 KB 级碎片。host 内存与外存改 page-first：一个页的所有层连续，大块传输打满互联，但会逼每个 attention kernel 多绕一层地址间接（§4.2.1，p.6，Figure 6）。GPU 辅助 I/O 让两种布局各得其所：搬运线程多做一次偏移算术算出目标地址，开销可忽略（§4.2.1，p.6）。

外存走 best-effort 预取：存储层发现命中就机会主义预取进 host 内存，预取时延与请求排队时延重叠；调度器一旦选中请求执行，cache controller 终止在途预取，手上有什么用什么。也可配成 wait-complete（预取完才放行）或带 timeout 的策略，看部署场景（§4.2.1，p.6）。

**缓存感知调度（§4.3）**。三步。第一步 deferral：HiRadixTree 加 transient node，带 in-queue（有请求引用了新上下文）或 in-flight（对应缓存正在构建）标记；命中 in-queue 节点的请求推迟到下一轮调度，但排到等待队列最前，蹭即将变热的缓存；请求进入执行时标 in-flight，完成后转正为标准节点。默认 token 匹配超过 100 才推迟，避免误伤短前缀的偶然重合（§4.3.1，p.6–7）。第二步 balanced batch：组批前从 HiRadixTree 取每个请求的 load 与 compute 需求，聚合 load 与 compute 的比值超过阈值（默认 100，对应 Figure 1 里失速开始出现的位置）就不再往批里加加载重的请求，转而优先挑能共享上下文的请求凑 bundle，一次加载喂多个请求，顺带省显存与片上带宽，论文称 bundle hit，是 delay hit 的反面（§4.3.2，p.7，Algorithm 1）；一轮没填满的请求挂起降级，降级者保持原序、每轮组批仍从队首开始，防饿死（§4.3.2，p.7）。第三步 bubble filling：仍有加载受限的批次时塞一个 decode 批并行跑，decode 主要吃 HBM 带宽，加载主要吃 PCIe 带宽，资源错开干扰小；塞 prefill 批也行，更适合 P-D 分离系统（§4.3.3，p.7）。核心调度逻辑从 SGLang 的 Python 实现重写成 C++，压调度开销（§4.3，p.6）。

**Cache Controller 写策略（§4.4）**。单一 write-once 策略应付不了分层缓存里写带宽、容量、持久性、复用之间的取舍，于是开三档：write-back 到驱逐边缘才写，省带宽省容量，适合资源紧张的环境，代价是可能把回写卡进关键路径；write-through 新缓存生成即写，适合要求对话内容永久保存的场景；默认 selective-write-through，HiRadixTree 每节点挂访问计数，超过阈值才回写，阈值 1 等价 write-through，默认 2，写带宽紧张可调大。各层淘汰统一 LRU（§4.4，p.8）。

## 效果与代价

环境（§5.1，p.8–9）。三个平台：H200 节点（8 卡 NVLink，Sapphire Rapids CPU，1.6 TB DRAM，每卡 PCIe 5.0 x16 峰值 64 GB/s 单向）；H20-storage（8×H20 加 Intel P5510 NVMe，盘读至多 7 GB/s）；GH200（H100 加 Grace 64 核 ARM CPU，464 GB LPDDR5X，单向 384 GB/s）。模型 Llama-3.1-8B-Instruct、Qwen2.5-14B-Instruct-1M、Llama-3.1-70B-Instruct，8B/14B 单卡，70B 四卡 TP。基线 vLLM v0.8.5、vLLM-LMCache（LMCache v0.2.1，chunk 256）、TensorRT-LLM v0.17.0、TRT-LLM-HiCache、SGLang v0.4.5，外加作者实现的 SGLang-HiCache（layer-wise 传输重叠加 `cudaMemcpyAsync` 分层缓存，对齐 CachedAttention、Pensieve、FlashGen 的做法）。页尺寸 SGLang 与 Strata 为 1（SGLang 默认），SGLang-HiCache 与其余分层基线为 32。数据集四个（Table 1，p.8）：LooGLE（Wikipedia 部分，平均输入 21613 token）、NarrativeQA（平均 54797，取 50 篇文档）、ReviewMT（17708 入、208.3 出，多 agent 评审的 agentic 流）、ShareGPT（680.9 入、260.9 出，200869 条查询）。Poisson 到达，在途请求上限 128，ShareGPT 显存压到约 500K token 以凸显分层基线，CPU 侧 1 TB pinned（GH200 因平台限 400 GB），磁盘只在 §5.3.5 启用。

主要数字（作者实测）：

- 分层缓存的必要性：无分层方案在 LooGLE 上吞吐崩塌，分层方案靠 CPU 内存稳定在约 95% 命中率（§5.2.1，p.9，Figure 8）。
- 长上下文端到端（§5.2.1，p.9）：Llama-8B 在 LooGLE 上同 TTFT 吞吐较 SGLang-HiCache/vLLM-LMCache/TRT-LLM-HiCache 至多 3.2×/2.6×/1.9×；Qwen-14B 为 3.9×/2.1×/1.9×；Llama-70B 达 5×/5×/3.75×。输出更长的 ReviewMT 上 Llama-8B 仍有 1.7×/2.3×/2.3×。
- 暖缓存（§5.2.2，p.9）：NarrativeQA 先把 CPU 内存预热（预计算全部评测 context 的 KV）再清空 GPU；TRT-LLM-HiCache 不支持预热，不参与此组。较 vLLM-LMCache 吞吐至多 2.3×/2.6×/2.5×（Llama-8B/Qwen-14B/Llama-70B）。
- 短上下文（§5.2.3，p.9–10）：ShareGPT 上与各基线持平；注 SGLang 引擎本身因 kernel 差异在 Llama-8B/70B 上略逊于 vLLM 与 TRT-LLM 基座。
- 消融（§5.3.1，p.10–11，Figure 9，LooGLE 加 Qwen-14B 加 H200）：SGLang-HiCache 之上，单加调度至多 1.8×、单加 GPU 辅助 I/O 至多 2.3× 峰值吞吐；低请求率调度收益更大，速率上去后 I/O 成主导瓶颈。与同样用 CUDA kernel 做 I/O 的 vLLM-LMCache、TRT-LLM-HiCache 相比，Strata-IO 低速率持平、速率上升后保持更高吞吐；Strata-IO-LPM 低速率受益、高速率因频繁淘汰失守，Strata 靠显式带宽记账保持增益。
- 页尺寸脱敏（§5.3.2，p.11，Figure 10）：Strata 对页尺寸不敏感；SGLang-HiCache 最优设置（页 512）也只有 Strata-IO 的 93%，主要输在 2.4% 命中率差距。
- 负载模式归因（§5.3.3，p.11，Figure 11）：最小缓存距离（同上下文请求扎堆）时分层缓存都没必要，delay hit 缓解贡献 +42% 峰值吞吐；shuffle 与最大距离下，I/O 效率机制分别贡献 76% 与 95%，balanced batch 再加 11% 与 12%，stall hiding 再加 8% 与 3%。
- delay hit 成因（§5.3.4，p.11–12，Figure 12）：缓存 resolve 时间（由 prefill 与调度时延决定）和系统吞吐共同放大 delay hit；1k token 输入的典型 resolve 时间从几百 ms 到几秒，随模型与硬件而变。用 Mooncake trace 模拟，缓存不设上限以排除淘汰干扰。
- 磁盘布局（§5.3.5，p.12，Figure 13）：DeepSeek-V3、8×H20、12 req/s，page-first host 布局把平均 TTFT 从 5.03 s 降到 2.42 s，生成吞吐从 27.43 升到 36.41 tokens/s。
- GH200（§5.4，p.12，Figure 14/15）：持续传输带宽 SGLang-HiCache 在 PCIe 与 GH 平台分别为 10.80 与 19.43 GB/s，Strata-IO 分别 40.30 与 150.50 GB/s（论文文字口径：从 40 GB/s 提到 150 GB/s）。SGLang 换 GH200 拿到更高带宽，仍跑不赢 H200 上的 Strata-IO；Strata-IO-GH 带宽翻倍仍不敌完整 Strata 的 PCIe 版本；完整 Strata-GH 逼近 Oracle（模拟无限 CPU-GPU 带宽）。

论文自述的代价与边界（§6，p.13）：I/O kernel 与计算有少量 SM 争用；CUDA 12.8 的 `cudaMemcpyBatchAsync` 走 DMA 引擎不与计算抢资源，但同款 H200 微基准只有 38 GB/s 对 48 GB/s，故只配给非关键的 GPU 到 CPU 回存路径，CPU 到 GPU 加载仍走 I/O kernel；调度以聚合 I/O 与算力效率优先，可能不均对待单个请求、造成 SLO 违约；机制只覆盖标准 attention 的稠密 KV，稀疏与线性注意力的混合架构不支持。

## 总评

立场选得聪明。一是把「页尺寸换传输效率还是换命中率」的二选一直接拆掉：GPU 池 layer-first、host 与外存 page-first，搬运路上顺带换布局，两端各自最优（§4.2.1，p.6）。这招的前提论证，即 I/O kernel 里的轻量计算近乎免费，是全文最值钱的一个观察。二是调度器把 CPU-GPU 带宽当一等公民显式记账，Strata-IO-LPM 高速率失守而 Strata 一路增益的对比（§5.3.1，p.10–11）说明增益能否延续正取决于这套记账。工程上选在 SGLang 内做扩展而非另起引擎，HiRadixTree、C++ 调度器、三档写策略都贴着现有生态，评估与消融共用同一基线，归因干净。

边界画在三处：只做 exact prefix 匹配，不做近似共享，所以不影响模型精度（§7，p.13）；管的是单实例内的内存管理与调度，不依赖高速网络这类专用硬件，与 Mooncake、MemServe 的集群级 disaggregation 定为互补（§7，p.13）；只支持标准 attention 的稠密 KV（§6，p.13）。

折扣清单：5× 与 3.75× 是 Llama-70B（4 卡 TP）在测试床上的峰值口径，8B 对 SGLang-HiCache 是 3.2×；NarrativeQA 主结果是预热缓存后的稳态曲线，对分层缓存是上界情形（§5.2.2）；ShareGPT 的「不掉点」掺着 SGLang 基座相对 vLLM/TRT-LLM 的 kernel 差距，持平是 SGLang 系内部的比较（§5.2.3）；生产部署只有「several leading AI companies」一句，无规模、无 trace、无前后对比（§1，p.2），属厂商口径。

不能外推的数字：42%、76%、95%、11%、12%、8%、3% 这组组件归因全部出自 LooGLE 加 Qwen-14B 加 H200 单一配置（§5.3，p.10–11）；磁盘实验只有 12 req/s 一个速率点、一个模型（§5.3.5）；GH200 的 150.50 GB/s 绑定其 384 GB/s 单向带宽，PCIe 平台的对应值是 40.30 GB/s（Figure 15），跨硬件互推没有依据。

对本仓库读者：本篇与仓内 KV Cache 系列（../../kv_cache/README.md）互补，LMCache/vLLM 是它的对照基线之一，SGLang 集成意味着 vLLM 侧用户需要对照 vllm_course 的 KV offload 内容（../../../10_ai_related_course/vllm_course/09-kv-offload-disagg/）看差异：vLLM 系的分层缓存走 CPU 侧 `cudaMemcpyAsync` 加大 chunk 的路线（LMCache chunk 256、页 32，§5.1，p.8），Strata 的答案是 GPU 侧 kernel 加小页，两条路线在同一张 Figure 8 上直接分出了吞吐差距。另一个值得带走的是 §5.4 的观察：带宽翻倍之后软件不改就吃不到，Strata-IO-GH 带宽到了 150.50 GB/s 仍输给完整 Strata 的 PCIe 版本，传输与调度要一起改才兑现新硬件。

## 疑点与待核

- 生产口径无数字。「deployed in production environments at several leading AI companies」（§1，p.2）没有规模、trace、时长或上线前后对比；摘要的 5×/3.75× 全部来自测试床基准。Strata 落在 SGLang 哪个版本、经哪些开关启用，论文未说明。
- 两个默认阈值没有敏感性分析。loading-bound 比例默认 100（§4.3.2，p.7）与 delay-hit 推迟阈值 100 token（§4.3.1，p.7）都是硬编码；论文承认 loading-bound 阈值随硬件与模型变化、应单独 profile，但评估全用默认值。GH200 带宽高 6×、失速点前移，同一阈值是否仍成立没有验证（§5.4 只给了端到端）。
- deferral 的个体代价未量化。§6（p.13）承认调度以聚合效率优先、可能造成单请求 SLO 违约，但全文没有 deferral 触发率、被推迟请求的 TTFT 分布；100 token 阈值的选择同样无消融。
- 暖缓存设置偏向分层缓存：NarrativeQA 主实验先把所有评测 context 的 KV 预计算进 CPU 内存再清空 GPU（§5.2.2，p.9），脚注称非预热结果与 LooGLE 类似但未给数字；磁盘实验也只有 12 req/s 单速率点、DeepSeek-V3 单模型（§5.3.5，p.12）。

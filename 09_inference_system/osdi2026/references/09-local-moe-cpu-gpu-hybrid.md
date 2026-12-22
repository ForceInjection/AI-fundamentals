# 09 · CPU-GPU 混合本地 MoE 引擎（论文未命名）：消费级 CPU-GPU 混合本地 MoE 推理

> OSDI '26 论文精读笔记。来源：`../papers/09_local-moe-cpu-gpu-hybrid.pdf`（USENIX 官方 proceedings，2026-12-22 下载）。文中数字均为论文口径（作者实测或论文引用）。

## 一句话

清华与行云集成电路的作者把云端 SLO（30 秒 TTFT、每请求 20 tokens/s）当作本地 MoE 推理的设计目标，在双路 EPYC 加两张 RTX 5090 上组合流式 prefill、SmallEP 专家并行、节点内 prefill-decode 分离、AVX-512 FP8 GEMV 内核与细粒度 CPU 并行。DeepSeek-R1 671B 这类原精度大 MoE 在本地跑出 1,800 tokens/s 的 prefill 和 21.5 tokens/s 的全精度 decode（§1，§4.2-4.3，Figure 13-15）。

论文没有给系统起正式名字，全文自称 "our system" 或 "our engine"（§1，§4）。

## 问题与背景

作者在 §1 列出本地 MoE 推理与云端的四条差距：

1. **Model quality**。本地系统通常只能跑量化、蒸馏或改过路由的能力缩水模型（INT4），受 VRAM 容量和内存带宽预算挤压，用户拿不到云端公开的原始全精度模型（§1）。
2. **Prefill Latency**。云服务以 30 秒 TTFT 为目标（引用 [37] Mooncake），本地即便配了高端 CPU 也难达标；DeepSeek-V3 INT4 的 12K token 以上 prefill，KTransformers 实测 8K 约 20 秒、12K 估计 30 秒以上（§1，§2.2.1）。
3. **Decode Latency**。云服务普遍以 20 tokens/s 以上作为响应基线（引用 [12,51]），KTransformers 在 INT4 DeepSeek-V3 上只有约 16 tokens/s（§1，§2.2.1）。作者用其发表的 74% CPU 时间占比和 20.4B 激活 MoE 参数推算，decode 有效内存带宽只有约 221 GB/s，约为双路 Xeon DDR5 聚合带宽的 50%，说明硬件大量闲置（§2.2.1）。
4. **Concurrency**。本地系统里 prefill 和 decode 往往互斥：prefill 优先会拖 decode 的 TPOT，decode 优先会拖长 TTFT；并发 decode 时每请求的专家激活相互叠加，小批量下 TPOT 也明显恶化（§1）。

背景判断有两层。其一，Figure 1 显示 MoE 激活权重（20 tokens/s 服务级每秒激活约 20 倍权重）把推理带宽需求压到约 1 TB/s，参数总量则逼近 1 万亿（约 1 TB 原始权重），双路 DDR5 的聚合带宽已经进入同一量级；而 DDR5 约 3 美元/GB 对 HBM 约 30 美元/GB，容量成本差一个数量级（§2.1，Figure 1）。其二，现有混合系统把算力密集的 attention 和共享专家放 GPU、参数密集的路由专家放 CPU（KTransformers 的算术强度原则，§1，§2.2.1），但 prefill 阶段 CPU 侧 MoE 是主要瓶颈：Intel AMX 优化后峰值也只有 500 tokens/s 量级（§2.2.2），8K/16K/32K prompt 的 TTFT 分别约 20 秒、40 秒（估计）和 100 秒（估计）（§2.2.2）；weight-offloading 类 GPU 方案又只对小模型做延迟优化，扛不住大 MoE prefill（§2.2.2）。

由此得出全文的关键洞察：本地 MoE 推理应该围绕本地节点实际拥有的资源（大容量 CPU DRAM、消费级 GPU 算力、PCIe 级互联）做协同设计，而不是继承云端的假设（§1）。

## 核心设计

### 流式 prefill（SLP）

prefill 只在 GPU 上算，权重从 host DRAM 流式供数，计算与搬运重叠（§3.1）。实现是 loader、model、unloader 三个线程（配三条 CUDA stream），靠 event tuple 把设备侧 CUDA event 和主机侧线程事件配对同步：loader 探测并预载下一模块的权重，发出 ON 事件；model 线程等 ON 再执行，执行完发 OFF；unloader 等 OFF 回收显存（§3.1，Figure 5）。

工程核心是一个专家权重环形缓冲区（experts ring buffer）：DeepSeek-V3 有 58 个 MoE 层、每层 256 专家、每专家 3 个 FP8 线性模块，合计约 44.5K 个张量，逐个 `cudaMalloc`/`cudaFree` 的开销不可接受，于是跨层复用同一批显存槽位（§3.1，Figure 5 红框）。缓冲区长度随 prefill 长度调整：短 prompt 时设为单层专家数，让搬运带宽饱和；超过约 50K token 后计算成为瓶颈、中间张量挤占 VRAM，缩到 2（ping-pong）压住显存峰值（§3.1）。稠密权重用约 1 GB 的固定预算暂存，loader 在装载前探测显存余量决定是否阻塞（§3.1）。作者明确对比了 `cudaMemPrefetchAsync` 和 CUDA UVM 这类隐式机制，理由是显式编排能给出可预测的内存占用和确定的计算搬运重叠（§3.1）。

### 分布式 SLP（DSLP）与 SmallEP

DSLP 把 prefill 摊到多卡，组合上下文并行（CP）与专家并行（EP），attention 用 zig-zag StripedAttention（引用 [7,58]）均衡负载（§3.2，Figure 2）。

EP 在小规模下的障碍是通信。标准 EP 里每对设备要交换 N·A·D/S 大小的张量（N 为总 token 数，A 为激活专家数，D 为隐状态大小，S 为 EP size），S 大时 All-to-All 均摊到高速链路，S 小又没有 NVLink 时传输成本集中爆发；实测中 Dispatch 和 Combine 占本地双卡部署层时间的约 31%（§2.2.3，§3.2，Figure 3，Figure 6a）。

SmallEP 的改法是先 All-Gather 未排序 token，每个 rank 持有全量副本后本地做门控与排序，只保留本地专家对应的 token 参与计算，最后对约 D 大小的部分和做 All-to-All 加本地规约（§3.2，Figure 6b）。通信量从 N·A·D/S 降到受部分和支配，峰值链路流量减少约 50%，20K token 单层微基准上端到端层延迟比标准 EP 再降 18%，DSLP 总计达到单卡 SLP 的 1.64 倍（§2.2.3）。代价是每 rank 要对全量 token 做冗余门控与排序，作者的测量是这部分（含 Figure 3 的 misc 分量）每层不到 10 ms、低于端到端延迟的 5%（§3.2）。适用前提也写明了：激活专家数 A 大于 EP size S 时才有优势，且只在 small-EP 区间成立，因为每设备服务的专家池大，路由倾斜在设备内部就消化了，不容易出现大 EP 部署的 expert load imbalance（§3.2）。

### 节点内 prefill-decode 分离与零拷贝共享权重

并发方面做两件事（§3.3）。一是节点内分离：一张 GPU 专职 prefill，另一张跑 chunked decode，prefill 任务与 decode 隔离（§3.3.2）。权重不复制，SLP/DSLP 管线之间通过进程间共享机制共用单一模型权重副本和专家环形缓冲区，做到零拷贝，降低 DRAM 带宽消耗；分离后权重经 PCIe 5.0 x16 穿越 CPU-GPU 路径，相对 DRAM 侧大于 1 TB/s 的带宽规模，作者认为代价可控（§3.3.2）。调度策略：短请求（小于 2K token）走 chunked prefill；长 prefill 若 5 分钟窗口内没有 decode 请求就路由到 DSLP 求吞吐，否则路由到 SLP 保 decode 延迟；decode 请求先到先服务，凑批目标 Y=6（§3.3.2）。

二是 dual-batch attention-MoE overlap（§3.3.1，Figure 7）。批量 decode 在混合系统里的矛盾是：并发请求让激活专家数相乘，带宽需求激增；而 CPU 算 MoE 时 GPU 又闲置。测量显示 attention 每层约 350 微秒、MoE 每层约 450 微秒，两者量级相当（§3.3.1）。方案是用两条 CUDA stream 代表 A、B 两批请求，交错执行 GPU 上的 attention 和 CPU 上的 MoE，最小化空闲；仅剩的同步点在 token embedding 和 lm head 这类 GPU 独占操作上，开销小于 5 ms，相对 61 层 decoder 约 50 ms 的每 token 时间可以忽略（§3.3.1）。

### AVX-512 FP8 GEMV CPU 内核

DeepSeek-V3 的 FP8 是 E4M3FN 格式（1-bit 符号、4-bit 指数、3-bit 尾数、无 NaN），GPU 有原生 FP8 单元和 WMMA 内核，CPU 没有（§2.2.5，§3.4.1）。常规做法是权重反量化到 BF16 再跑 SGEMM，Figure 4 标出的代价是反量化开销和显存足迹翻倍（§2.2.5，Figure 4）。作者做了原生 FP8 的 CPU 内核（§3.4）：

- 基线（post-scaling，模仿 ChiiTu 引擎，引用 [45]）：FP8 转 FP32、乘 scale 逆、修指数偏置、截断 BF16、做点积，超过 15 条向量指令，受 FP32 寄存器压力限制，每 16 元素迭代约 36 cycles 延迟、12 cycles 吞吐（§3.4.1，Figure 8）。
- 优化后：FP8 权重直接转 BF16，激活装入 `_m512bh`，用 `vdpbf16ps` 做 BF16-BF16 点积累加到 FP32，最后统一后缩放。热路径不再有 FP32，每寄存器元素数从 16 提到 32，估计延迟 27 cycles、吞吐 4.96 cycles/迭代（§3.4.1，Figure 9）。
- 数值影响：与 PyTorch BF16 GEMV 参考实现相比，端到端 MoE 算子的 L1 差异 95 百分位只有 0.0017；作者认为 BF16 中间格式保住了绝大多数负载的推理保真度，模型级质量另在 §4.7 验证（§3.4.1）。
- 分层结构（Figure 10）：M 维 Tiling、K 维按 128 元素的 Scale-Block 迭代、块内 SIMD Dot-Pros 流水，每块只装一次 scale 并在累加完成后应用，把缩放次数压到基线的 1/4。post-scaling 版本测得 815 GB/s 内存带宽，重构循环层级后到 947 GB/s，超过基线设计（§3.4.2，Figure 10）。

### CPU 细粒度并行

decode 的 MoE 在 CPU 上算，每个专家有 gate、up、down 三个投影，gate 和 up 相互独立，down 要等两者完成（§3.5.1，Figure 11）。KTransformers 的 CPU 后端在 M 维切 GEMV 并跨 NUMA 节点均分激活专家，但 gate/up 合并处需要全局 barrier，代价高（§3.5.1，Figure 12）。本篇改为 per-expert 细粒度 barrier，把 combine 操作融合进 stage 1（§3.5.1）。再配量化算子融合：研究的 Q4_K_M 配置里 gate_proj 和 up_proj 用 `Q4_K`、down_proj 用 `Q6_K`，激活要在 FP32、`Q8_0`、BF16 之间来回转换，作者把输入转换融进 gate/up 与 down 的并行投影，输出派发融合进 down 的启动，每 MoE 层的全局 barrier 从多处减到 2 个（§3.5.2）。任务划分上，输出维度切成 m 段，与每 token 8 个激活专家组成 m×8 个独立任务，每线程跑向量化 FP8-BF16 内核，per-expert barrier 既保安全又减少同步（§3.5.1，Figure 12）。

## 效果与代价

评估平台（§4.1）：双路 AMD EPYC 9355，24 条 DDR5-6400 48GB 内存条分布在 24 个内存通道，总容量 1.15TB，理论聚合带宽 1228GB/s；GPU 为两张 NVIDIA RTX 5090（各 32GB GDDR）。对照系统：KTransformers、llama.cpp、ik_llama.cpp，CPU BLAS 库 OpenBLAS 与 AOCL-BLAS。模型：全精度 FP8 DeepSeek-R1 671B（主基准）、Q4_K_M 量化的 DeepSeek-R1 671B（404GB 内存可跑）、Kimi-K2（decode 对照），质量评估用 DeepSeek-V3.1 与 Kimi-K2-Instruct（§4.1，§4.4，§4.7）。

主要数字（作者实测，除注明引用外）：

- Prefill（Figure 13，Figure 14，§4.2）：SLP 最高 1,200 tokens/s；DSLP（双卡）超过 1,800 tokens/s。20-32K token 区间 SLP 比 CPU AVX 基线快一个数量级以上，比线性外推的 KT AMX「估计上界」快 2.8 倍；DSLP 达到 SLP 的 1.64 倍。4K-32K 区间 SLP 与 DSLP 的 TTFT 全部压在 30 秒目标以内；极长上下文（32-64K）下 SLP 尤其 DSLP 比 KT-AMX 更接近实用延迟预算。256-2K 短 prompt 上 CPU 基线（AVX FP8/INT4、KT AMX INT4）反而占优，4K 以上流式加载才明显划算；引擎据此在 4K 以内用 AVX FP8 内核、以上切 SLP/DSLP（§4.2）。结论口径：32K-45K prompt 达成 30 秒 TTFT（§7）。
- 全精度 decode（Figure 15，§4.3）：FP8 DeepSeek-R1 671B 单流 21.5 tokens/s（短 prompt），32K 上下文内维持约 20 tokens/s；Kimi-K2 单流 22.4 tokens/s。双批并发下系统吞吐升到 33.6 tokens/s，32K 上下文仍有 31.1 tokens/s，每请求约 16 tokens/s；批 2/4/6 的吞吐增益为 1.56 倍、1.58 倍、1.61 倍（相对各自批 1 归一化）。批 2 时每请求 16.8 tok/s，比批 1 降 21.7%；对照 KT 从 22.7 降到 13.6 tok/s（降幅 40.0%）（Figure 16，§4.3）。
- 量化 decode（Figure 17，§4.4）：Q4_K_M DeepSeek-R1 671B 在 1K-8K 上下文维持 28 tokens/s，约为 ik_llama.cpp（14 tokens/s）的 2 倍，比 KTransformers（22 tokens/s）高 25%；128K 时本引擎降到 19 tokens/s，KT 掉到约 15 tokens/s（KT INT4 上限约 7 tokens/s，跑原精度 FP8 时与本引擎 FP8 相当）。
- 并发（Figure 18，§4.5）：五种工作负载（1P/1D/1P+1D/2D/1P+2D）下，TTFT 在 1P+2D 只增加 18%（注意力-MoE 并行的额外 DRAM 流量拖慢 SLP 权重搬运）；TPOT 最坏 1.54 倍（KT 最坏 2.45 倍）；总延迟最坏 1.67 倍（KT 2.53 倍）。
- FP8 内核（Table 1，§4.6）：优化版 15.5 微秒、947.1 GB/s；标准版 21.7 微秒、678.0 GB/s；OpenBLAS FP32 69.5 微秒、844.42 GB/s；AOCL-BLAS FP32 59.2 微秒、992.70 GB/s；AOCL-BLAS BF16 69.5 微秒、422.26 GB/s。对既有 CPU 库的延迟降低 4-5 倍（摘要口径）。
- 端到端质量（Table 2，§4.7）：DeepSeek-V3.1 的 MMLU-Redux 91.00（官方 91.8）、MMLU-Pro 83.41（官方 83.7）；Kimi-K2-Instruct 的 MMLU-Redux 91.53（官方 92.7）、MMLU-Pro 80.00（官方 81.1），偏差约 1-1.2 个百分点，作者归因于生成配置差异而非系统能力损失。

代价与论文自述边界：KT AMX 的 prefill 数字引用自其发表值且测在 KT 自己的平台上，超过 8K 的部分是按 attention 与 MoE 时间随长度线性假设做的估计，非本平台实测（§4.1，Figure 13 注，Figure 14 注）。实证只覆盖双路 CPU 加 1-2 张 PCIe 附加消费 GPU 的配置，降带宽或降级 PCIe 的组合留给 §6 讨论（§4.1）。§6 给出外推判断：低端 CPU 上 decode 主要受有效 DRAM 带宽约束，CPU 侧 MoE 约占 decode 时间 60%，双批下暴露更多；skinny GEMM 算术强度约为 2 倍批量，本地批量 1-4 远低于 CPU 约 50 FLOPs/byte 的算功比，瓶颈在带宽不在算力。低端 GPU 上，中等长度 prefill（约 16K）取决于专家环形缓冲的 VRAM 容量与搬运/计算的权衡：DeepSeek-V3 与 Kimi-K2 需要 11.3-16.9 GB 缓冲空间，双卡分摊则每卡 5.6-8.5 GB；VRAM 不足时中等长度 TTFT 会退化，超过 50K token 后负载由 GPU 算力主导（§6）。

## 总评

这篇论文的立场是指标先行：把云端的 30 秒 TTFT 和 20 tokens/s 响应基线直接搬进本地硬件，系统设计围绕「双路大 DRAM、消费 GPU、PCIe 互联」这个资源三角展开，四个机制分别封堵四条差距，问题到方案的映射非常整齐（§1，§3）。最扎实的两个贡献，一是 SLP 把 weight offloading 从被动 prefetch 改成显式的 loader/model/unloader 流水，44.5K 个张量靠环形缓冲区管起来，这套编排对任何做 CPU-GPU 分层推理的人都有参考价值（§3.1，Figure 5）；二是 FP8 GEMV 内核让没有 FP8 硬件的 CPU 能跑原生 FP8 服务，95 百分位 L1 差异 0.0017 加上 Table 2 的质量数据形成了数值证据链（§3.4.1，§4.7）。评估口径总体克制，KT 对照分成「引用发表值」与「线性估计上界」两类且逐一标注（§4.2，Figure 13）。

不能外推的数字，列一份折扣清单：

- 1,200/1,800 tokens/s 的 prefill 绑定双路 EPYC 9355、24 通道 DDR5-6400 和 PCIe 5.0，换成单路、DDR4 或 PCIe 4.0 会缩水；论文自己在 §6 承认低端 CPU 上性能由带宽决定。
- 28 tokens/s 是 Q4_K_M INT4、1K-8K 短上下文的口径，128K 时降到 19 tokens/s（§4.4）；21.5 tokens/s 是 FP8 671B 短 prompt 口径，32K 后约 20（§4.3）。
- 30 秒 TTFT 只在 4K-32K（SLP）与 32K-45K（DSLP）成立，4K 以内 CPU 基线更快（§4.2）。
- SmallEP 的 50% 通信削减和 18% 层延迟收益只在 EP=2、PCIe 拓扑、S 不大于 A 的前提成立，NVLink 机器和大 EP 部署不适用（§3.2）。
- 1.56-1.61 倍并发增益是相对各自批 1 的归一化吞吐，不是绝对吞吐翻倍；批 2 时每请求速率仍降 21.7%（Figure 16）。
- 质量偏差 1-1.2 个百分点只在 MMLU-Redux/MMLU-Pro 两类基准上验证，长文本与代码能力未测（§4.7）。

仓内关联：本篇与 vLLM-Moet 方法栈一文（`../../model_optimization/07_vllm-moet-moe-on-consumer-gpus.md`）是同题对打，两边都在解决消费级硬件跑超大 MoE，技术路线几乎互补。容量问题的解法相反：本篇靠「让 CPU DRAM 当权重仓库」，1.15TB DDR5 常驻原精度权重，GPU 显存只放激活值和 KV；vLLM-Moet 靠「压比特加分级存储」，专家权重压到 2-bit 平面（约 1.73 GiB/层）加 FP4 热池加宿主三级存储，把权重尽量留在 GPU 侧。CPU 的角色也相反：本篇的 CPU 是 decode MoE 的常态化计算单元，21.5-28 tokens/s 的 decode 就靠 CPU GEMV 支撑；vLLM-Moet 的 CPU 只是放不下时的溢出路径，主力算力在 GPU 的 QMMA 上。数值格式一个保真一个有损：本篇用 FP8 E4M3FN 原精度（或 INT4），vLLM-Moet 用 2-bit 量化配 quintal 精修平面做补偿。

方法上两者确实同源：都用 AVX-512 处理量化算子（本篇 `vdpbf16ps` 后缩放 GEMV，vLLM-Moet 在 CPU 上逐位复刻 sm_120 MMA 舍入），都拒绝 UVM 和隐式 prefetch 这类机制、在 PCIe 拓扑上自己做数据编排。对使用者的含义：有双路大内存服务器、要原精度质量和长上下文 TTFT，选本篇路线；只有消费卡、接受量化精度损失、要 decode 吞吐，vLLM-Moet 路线的单流 145 tok/s（其项目自测口径，DeepSeek-V4.1-Flash 552B 4× RTX 5090）远高于本篇，但两者的精度与硬件前提不同，数字不能直接互比。

## 疑点与待核

1. 摘要写「28 tokens/s on INT4 DeepSeek-V3 and 21.5 tokens/s on intact FP8 V3」（p.1089），§1 与 §4.4 写的是 INT4 DeepSeek-R1 与 FP8 DeepSeek-R1 671B（p.1090，p.1100），V3 与 R1 两种模型名在摘要和正文之间不一致，28 tokens/s 究竟对应哪个模型需要回查 camera-ready。
2. 摘要说分离加双批方案「<15% latency increase and 50% throughput gains」（p.1089），§4.5 实测 IP+2D 下 TTFT 增加 18%（p.1100），两处口径对不上；50% 增益与 Figure 16 的 1.56-1.61 倍（相对批 1 归一化）如何对应也未说明。
3. 「4-5× lower CPU latency」的对照里，AOCL-BLAS FP32 是 59.2 微秒对 15.5 微秒，约 3.8 倍；4-5 倍只在 OpenBLAS FP32 和 AOCL BF16（均 69.5 微秒）上成立，Table 1 的区间实际是 3.8-4.5 倍（p.1101）。
4. SmallEP 的冗余门控排序开销引用了单层微基准（每层不到 10 ms、低于 5%，p.1095），58 层全模型的端到端累计开销占比没有单独报告；同时 SmallEP 要求每 rank 持全量 token 副本，长上下文下这部分激活显存的峰值影响未量化。

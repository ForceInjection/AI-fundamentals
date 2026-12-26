# BaM 的算力账，CoPilotIO 来还：GPU 主动 I/O 的下一步

> 论文：CoPilotIO: CPU as a Co-Pilot for GPU I/O to Free GPU Compute（OSDI '26，港科大广州 + 上科大，[USENIX 页](https://www.usenix.org/conference/osdi26/presentation/chen-guanyi)，2026-12-22 抓取）。开源仓库：[ScaleXLab/OSDI26-CoPilotIO](https://github.com/ScaleXLab/OSDI26-CoPilotIO) @ 5ac629b（本仓 clone，2026-12-22 逐点复验）。姊妹篇：[BaM 深拆](03_bam-deep-dive.md)。文中数字均为论文口径；第三节代码差异为本仓一手核对。

## 结论先行

BaM 把 I/O 发起权挪进 GPU，代价是轮询占住算力：打满四块 NVMe 要 80 个以上 SM。CoPilotIO（OSDI '26）保留 GPU 的发起权，把「等完成」整个摘出去：SQ 留显存保提交，CQ 进主机内存交 CPU 轮询，等待的 warp 用硬件屏障挂起，CPU 忙不过来时再按积压量把新条目切给 GPU 备用轮询。四盘 8 KB 随机读，CoPilotIO 用 24 个 SM 打满 PCIe 的 25 GB/s，BaM 和 AGILE 要 72 个以上。

四个可以独立站住的主张：

- 三类轮询停顿各有量化：同步轮询把 intra-warp 停顿时间抬高最多 1.87×，轮询 warp 共跑把总执行时间拖慢最高 1.71×，跨 SM 争用把 BaM 的 I/O 带宽从 5.82 压到 3.22 GB/s（§3）
- 「切绑不迁移」是全文最值得借鉴的设计：自适应切换只改新完成项进哪个队列，不动轮询线程，CPUAgent 永不下岗（§4.5）
- 论文与公开仓库（5ac629b）存在五点实质差距：barrier 机制、队列位置、对照组参数、错误码、自适应切绑——本仓逐点复验全部成立（第三节）
- 论文自身三处口径对不齐：「停顿降 55.5%」在正文找不到对应实验，「SM 减少 50%」与 §5.4 实测矛盾，引用时以后者的原始数字为准（第四节）

## 一、问题：发起权挪进 GPU 之后，算力账怎么算

MoE 推理里有一个反复出现的场景：一个 warp 提交了预取下一个专家权重的读请求，手头还有一段不依赖这次读取的计算要做。理想情况是提交完继续算，数据到了再等。BaM 满足不了这个理想情况：发起 warp 自己提交、自己轮询完成队列，轮询循环不退出，后面的指令一条也发不出去。

这是 GPU 主动 I/O 路线的共同代价，论文把它拆成三层（§3，Figure 1）：

1. **intra-warp 停顿**：warp 内按序执行，轮询挡住独立计算，整个 warp 卡住。单独量这个维度，BaM 的同步轮询把停顿时间抬高最多 1.87×（Figure 2a，图内标注 121.3 对 226.8 µs）。论文估计这类 busy-waiting 最多吃掉 87% 的 GPU 计算吞吐（§1）。
2. **inter-warp 停顿**：轮询 warp 一直被硬件调度器标成 ready，看不出它在空转，同 SM 其他就绪 warp 的发射机会被挤占。共跑实验里，BaM 轮询 warp 把总执行时间拖慢最高 1.71×（Figure 2b，79.4 对 135.9 µs）。
3. **inter-SM 停顿**：应用数据与 NVMe SQ/CQ 同住 GPU 全局内存，应用访存直接挤压轮询流量。应用带宽从零加到 1500 GB/s 的过程中，BaM 的 I/O 带宽从 5.82 GB/s 掉到 3.22 GB/s（Figure 2c）。

![论文 Figure 1：三类轮询停顿——(a) intra-warp：I/O 轮询挡住同一 warp 内的独立计算；(b) inter-warp：轮询 warp 持续占调度，计算 warp 排队等发射；(c) inter-SM：SQ/CQ 与应用数据争用 GPU 显存带宽](../../09_inference_system/osdi2026/assets/paper-fig01-three-stalls.png)

把三层停顿的账加到总量：打满四块 SSD 需要超过 80 个 SM（§3，引 Figure 10a）。AGILE 在 BaM 之上做了异步化，但四盘场景仍要在 A100 的 108 个 SM 里留 32 个纯做轮询（§3），算力换了个方式被锁死。CAM 把 SSD 管理交还 CPU，可提交路径变成两级，GPU 线程写元数据、CPU 线程发命令，多一道中转（§2.2）。

CPU 这边什么水平？作者用 CoPilot-CPUIOLib（SPDK 风格的用户态库）做了对照实验（§3）：用户态轮询下，I/O 尺寸超过 16 KB 时 16 个 CPU 线程就能打满单盘；但小尺寸 I/O 需要高队列深度撑轮询速率，打满 GPU 的 PCIe 得花 64 个以上的核，真实服务器里不现实。另一组实验把 SQ/CQ 放进主机内存、让 GPU 来轮询，吞吐接近全放显存的情形——控制路径每条命令只碰 4 B 的 cid 和状态字段，相对数据面 DMA 可以忽略（§3，Figure 3b）。三条观察合成论文 Table 1 的能力矩阵：GPU 发起省不掉，小请求的高速率 CPU 扛不住，队列放哪不影响吞吐。CoPilotIO 的设计就是把这三条拼起来。

## 二、设计：把「等完成」从 GPU 上摘下来

四个目标（§4.1）：消灭 I/O 停顿；GPU 侧高性能按需访问；CPU 核不够时仍守住 I/O 带宽；把 GPU 核留给计算。落到实现是两个库加两个 agent：GPU 侧 CoPilot-GPUIOLib 管发起和提交，CPU 侧 CoPilot-CPUIOLib 管队列、完成轮询和 DMA 协调；CPUAgent 默认开启，GPUAgent 默认关闭、按负载动态激活。

![论文 Figure 4：CoPilotIO 设计总览——CPUIOLib 与 GPUIOLib 双库、CPU Agent 经 barrier-table 按 cid 查回 barrier 并以 ⑦ wake up 唤醒 GPU 侧等待 warp，GPU Agent（dynamically on/off）备用](../../09_inference_system/osdi2026/assets/paper-fig04-design-overview.png)

**SQ/CQ 分开放**。SQ 留在显存，GPU 就地填命令，提交路径没有中转；CQ 挪进主机内存，CPU 在本地轮询，GPU 用 zero-copy load/store 跨 PCIe 读它（§4.3）。轮询流量从此不碰显存，inter-SM 停顿没了争用来源。论文同时提醒：光拆队列不够，不管 CQ 放哪，盯完成这件事还是要 warp 自己做，intra-warp 和 inter-warp 停顿原样保留，所以还需要一层异步架构。

**cuda::barrier 加无锁 barrier-table**。每个 I/O 请求建一个 cuda::barrier 实例（走 NVIDIA CUDA runtime 的硬件屏障支持），应用把它放在依赖计算之前；等待的 warp 被硬件挂起，调度器转头发其他就绪 warp（§4.4）。GPUIOLib 为请求分配 16-bit 的 NVMe 命令 ID（cid），把 (cid, barrier) 对写进主机内存里的 barrier-table，cid 直接当索引，每项 8 B；每张表绑定一个私有 warp，warp 之间无锁竞争。CPU 轮询到完成项后按 cid 查回 barrier 并触发，等待 warp 醒来继续算。内存账算得出来：128 对队列、每对深度 1024、四块 SSD，表总共 8 B × 1024 × 128 × 4 = 4 MB（§4.4）。cid 完成即回收；NVMe 报错时 CPU 照样触发 barrier 但置错误标志，warp 醒来先查标志再决定重试或上抛。平台不支持硬件屏障时，GDRCopy 写完成标志兜底（§4.4）。

**CQ 驱动的自适应协同轮询**。判据是 CQ 里 pending 的条目数：CPU 跟不上，积压就涨。Algorithm 1（§4.5）按队列记账，每积累 R 个请求做一次决策：CPU 模式下积压超过 T_high 就把新条目重定向进 GPU 轮询队列，唤醒同 SM 的轮询 warp；GPU 模式下积压跌破 T_low 就切回。它有三个要点：CQ 本体始终在 CPU 内存，GPUAgent 用 zero-copy 读；切换的只是新条目去向，轮询线程本身不动；CPUAgent 不下岗，两端各轮各的专用 CQ，无共享状态。GPUAgent 的形态也和 AGILE 不同：每 SM 至多一个 warp，与应用内核共存，不轮询时睡眠，全部轮询移回 CPU 后整个禁用。

![CoPilotIO 机制总结：GPU 发起 I/O（SQ 留显存、发完继续算），SSD 数据 DMA 直入显存，完成项写主机内存 CQ，CPUAgent 轮询按 cid 查 barrier-table 并触发 cuda::barrier 唤醒等待 warp，GPUAgent 按 T_high/T_low 切绑备用](../../09_inference_system/osdi2026/assets/copilotio-summary.png)

## 三、论文与开源代码的差距：仓库 5ac629b 复验

论文脚注 1 给的仓库地址（HKUST-GZ-SYSTEMS 组织）2026-12-22 核实返回 404，实际可访问的是 ScaleXLab 组织下的同名仓库；本仓 clone 其论文配套版本 5ac629b，对下表五点做了逐条核对。这些差距不影响论文自身实验的效力，但决定复现者拿到手的东西是什么。

| #   | 差异点     | 论文口径                        | 仓库 5ac629b 实况（一手核对）                                                                                                        |
| --- | ---------- | ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | 通知路径   | cuda::barrier 屏障表 + CPU 触发 | `cuda::barrier` 全仓 0 命中；实际走 notify[cid] + cq_table 双显存表 + GPU 侧轮询标志位（copilot-io/include/copilot.h、page_cache.h） |
| 2   | 队列位置   | SQ 留显存、CQ 放主机内存        | 读带宽基准在 `--copilot` 时硬编码双队列全进 CPU 内存，且强制 16 个 QP 覆盖用户参数（microbenchmark/copilotio_read_bw.cu:203-207）    |
| 3   | 对照组参数 | —                               | run.sh 给 BaM 配每线程块 32 warp、队列深度 1024；给 CoPilotIO 配每块 1 warp、队列深度 4096（microbenchmark/run.sh:46,60）            |
| 4   | 错误处理   | 错误标志机制                    | 轮询只提取 phase 与 cid（copilot.h:244-261），无 NVMe 错误状态传递，poll 接口无错误码返回                                            |
| 5   | 自适应切绑 | Algorithm 1（T_low/T_high）     | t_high/t_low/adaptive 全仓 0 命中，公开基准只统计 cq_pending 积压量                                                                  |

三点含义。其一，复现者跑的随机读基准走的是「GPU 发起 + CPU 轮询 + GPU 查表回收」这条路径，论文核心的 barrier 挂起机制在公开基准里不存在，其收益（intra-warp/inter-warp 停顿消除）无法从仓库代码直接验证。其二，`--copilot` 时连 SQ 也被搬进 CPU 内存，与论文 §4.3 的核心设计（SQ 留 GPU 保提交低延迟）相悖，说明该基准测的配置不是论文叙述的那个架构。其三，对照组参数不对称叠加错误码缺失，第三方据此复现的性能对比需要打折看待。作者仓库只有 5ac629b 一个提交（init），是否存在后续对齐版本，截至 2026-12-22 未见。

## 四、效果与边界

测试床（§5.1）：双路 Xeon Gold 6330 共 64 核、256 GB DDR5、A100 40 GB 与 H800 80 GB 各测、四块 1 TB Samsung 990 Pro（PCIe 4.0×4）、CUDA 12.4。对比对象 BaM 与 AGILE；GDS 不支持按需发起，只在随机读带宽上单独对比。

微基准三组（§5.2，Figure 6）。intra-warp：32 个 warp 各跑乘加加随机读，CoPilotIO 全程压 AGILE 一头，因为 AGILE 即便把整个 SM 让给轮询，应用 warp 仍要轮软件锁标志。inter-warp：BaM 下计算 warp 停顿率最高 20%，CoPilotIO 相比 BaM 最多降 18.6%（正文只给这两个数，图上柱高读数约 4-5%，见下文口径问题）。inter-SM：争用超过 24 个 SM 后 BaM 与 AGILE 带宽持续下滑、最深掉 50.6%，CoPilotIO 因 CQ 在 CPU 内存而保持平直。

![论文 Figure 6：三类停顿消除微基准——(a) intra-warp 加速比随 compute-I/O 比例的变化；(b) inter-warp 计算 warp 停顿率对比；(c) inter-SM 争用下 BaM/AGILE 的 I/O 带宽持续下滑而 CoPilotIO 保持平直](../../09_inference_system/osdi2026/assets/paper-fig06-stall-elimination.png)

纯 I/O 延迟（Table 2）：96 SM 每 SM 32 warp 的 4 KB 随机读，BaM 47.72、AGILE 38.77、CoPilotIO 37.75 µs；写为 43.11 / 34.28 / 33.14 µs。对 GDS 的单盘随机读对比里，CoPilotIO 在全部请求尺寸上占优，4 KB 处差距最大（§5.2.3）。

自适应轮询（§5.3）：模拟 IOPS 波动的负载下，CPU-only 组在高峰期吞吐跌到约 3.5 GB/s 量级而协同组保持接近 6 GB/s；CPU 轮询核从低负载的最多 16 个降到 GPU 接手后的 3、4 个。可扩展性（§5.4）：四盘 8 KB 随机读，CoPilotIO 用 24 个 SM 打满 25 GB/s，BaM 和 AGILE 要 72 个以上。

应用三件（§5.5-5.6）：GoFS 换引擎只改不到 20 行代码，4 KB 随机读 2.986 → 3.506 GB/s（+17.4%）；重造的 FlashMoE（2,048 专家、64 GB 权重存盘）对 BaM 最高 1.44×；DLRM（Criteo 1TB）对 BaM 1.85×、对 AGILE 1.41×。AGILE 在这三个实验里被排除了两次（GoFS 运行时错误、MoE 负载不支持），「对 AGILE 的优势」实际只有 DLRM 一处直接对比。

论文自述的边界（§6）：收益大的画像是计算与 I/O 混合、SM 争用激烈、细粒度高队列深的负载，数据库扫描、图遍历、RAG 取 embedding、KV cache 卸载被点名；收益有限的是纯计算负载、大块顺序传输、以及 CPU 核被其他应用抢占的场景——最后一种情况下自适应会把活推回 GPU，结果越来越像 GPU-centric 轮询，优势收窄。作者还给了收益上限的量化视角：MoE 里计算加轮询开销只占执行时间约 32%，消掉轮询得到 1.44×；DLRM 计算与 I/O 更均衡，冲到 1.85×。

这篇论文自己也有三处口径问题，引用数字前要留心：

- 「I/O 停顿最多降 55.5%」只出现在摘要与引言，正文没有任何实验对应这个数
- 「所需 SM 减少 50%」与 §5.4 实测的 24 对 72+（约 3 倍）对不上，§3 引同一张 Figure 10a 又说 BaM 需要 80+ SM，三处口径互不对齐
- inter-warp「最多降 18.6%」与 Figure 6b 的柱高读数（20% 对 4-5%）按百分点或相对比例两种算法都对不上

折扣清单：性能数字绑定四块消费级 990 Pro 与 PCIe 4.0×16，换企业盘或 PCIe 5.0 盘 CPU 轮询能否跟上要重新量；4 MB barrier-table 的账基于 128 对深度 1024，换评估里 MoE 的 108 对深度 128 会缩，运行时按配置分配的方式论文没有展开；公开仓库与论文的五点差距（第三节）使得微基准数字暂时无法从代码复现。

## 五、总评

这篇论文的问题定义是干净的：三类停顿每一层都有对应的微基准和图，机制与证据对得上。解法是组合拳而非单点：SQ/CQ 分离解决 inter-SM，barrier 挂起解决 intra-warp 与 inter-warp，自适应切绑解决 CPU 核数不足，每一拳都有明确的对手。新意在于定位：CPU 不是下级执行者，是对等的副驾驶，两端各轮各的队列，切换只改新条目去向。这个「切绑不迁移」的设计在任何「CPU/GPU 分摊异步事件」的场景都可以直接移植，不限于存储 I/O。

对照第三节看：公开基准与论文机制之间的距离不小，barrier 挂起与自适应切绑这两个核心创新点目前都无法从仓库代码验证，性能数字的第三方复现暂时没有基础。这不推翻论文实验本身，但意味着现阶段引用这篇论文时，机制描述可以采信，数字建议给 §5.4 的原始对比并注明复现受限。

放在 GPU 访问 SSD 机制线（BaM → AGILE → CAM → CoPilotIO → GORIO → uGDS，见[研究地图](04_gpu-ssd-research-map.md)）上看，CoPilotIO 把「等完成」的处理权收回 CPU，与 BaM 深拆里「GPU 全栈轮询的代价」构成首尾呼应：发起权在 GPU、完成处理在 CPU，各干各的。它也有这条线的共同边界——只覆盖本地 PCIe 直连存储，远端场景不适用，这一点 MFlashKV 论文引用它时明确指出过。

## 源文件索引

| 来源          | 位置                                        | 内容                                                                                          |
| ------------- | ------------------------------------------- | --------------------------------------------------------------------------------------------- |
| 论文 §2.2     | p.1481                                      | CPU-centric（GDS/GPUfs/ActivePointers）与 GPU-centric（BaM/CAM）路线综述                      |
| 论文 §3       | p.1481-1483                                 | 三类停顿定义与量化（Figure 1、2）、CPU 侧潜力实验（Figure 3）、Table 1 能力矩阵               |
| 论文 §4.2-4.3 | p.1484                                      | 双库双 agent、SQ/CQ 分离放置（Figure 4）                                                      |
| 论文 §4.4-4.5 | p.1484-1487                                 | barrier-table 与 cid 回收、自适应协同轮询（Algorithm 1）                                      |
| 论文 §5       | p.1487-1490                                 | 微基准（Figure 6、7、Table 2）、自适应（Figure 9）、可扩展性（Figure 10a）、应用（Figure 11） |
| 论文 §6       | p.1490-1491                                 | 适用边界与收益上限量化                                                                        |
| 仓库          | microbenchmark/copilotio_read_bw.cu:203-207 | `--copilot` 硬编码双队列进 CPU 内存、16 QP                                                    |
| 仓库          | microbenchmark/run.sh:42-60                 | BaM 与 CoPilotIO 对照组参数（32 warp/1024 对 1 warp/4096）                                    |
| 仓库          | copilot-io/include/copilot.h:244-289        | CPU 轮询：phase/cid/sq_head 提取，无错误码                                                    |
| 仓库          | copilot-io/include/page_cache.h             | kernel 侧 notify 表等待与回收路径                                                             |

## 参考资料

- 论文：[CoPilotIO（OSDI '26）](https://www.usenix.org/conference/osdi26/presentation/chen-guanyi)、[PDF](https://www.usenix.org/system/files/osdi26-chen-guanyi.pdf)
- 开源仓库：[ScaleXLab/OSDI26-CoPilotIO @ 5ac629b](https://github.com/ScaleXLab/OSDI26-CoPilotIO/tree/5ac629bcf256470ff542d9d25ce73567e5876fd5)（论文脚注所给 HKUST-GZ-SYSTEMS 地址已失效）
- 本仓：[BaM 深拆](03_bam-deep-dive.md)、[GPU 访问 SSD 研究地图](04_gpu-ssd-research-map.md)、[GPUDirect Storage 与 cuFile](02_gpudirect-storage-cufile.md)、[OSDI 2026 精读笔记](../../09_inference_system/osdi2026/references/06-copilotio-cpu-copilot-gpu-io.md)

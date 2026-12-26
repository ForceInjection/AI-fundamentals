# 06 · CoPilotIO：GPU 发起 I/O，CPU 当副驾驶轮询

> OSDI '26 论文精读笔记。来源：`../papers/06_copilotio-cpu-copilot-gpu-io.pdf`（USENIX 官方 proceedings，2026-12-22 下载）。文中数字均为论文口径（作者实测或论文引用）。

Guanyi Chen、Qi Chen、Jian Zhang 来自港科大（广州），Shu Yin 来自上科大，Jian Zhang 是通讯作者（标题页，p.1479）。系统约 5K 行代码，仓库见论文脚注 1 给出的 `github.com/HKUST-GZ-SYSTEMS/OSDI26-CoPilotIO`（§1，p.1480）；2026-12-22 核实该地址返回 404，实际可访问的仓库是 `github.com/ScaleXLab/OSDI26-CoPilotIO`（HTTP 200），下一节的第三方核对即基于该仓库。

## 一句话

CoPilotIO 把 NVMe 完成队列从 GPU 显存挪进主机内存，完成轮询交给 CPU 用户态库代劳；GPU 保留按需发起 I/O 的能力，等待用 cuda::barrier 硬件屏障挂起而不是空转。由此同时拿到 GPU-centric I/O 的高吞吐和 CPU-centric I/O 的算力利用率（Abstract，p.1479）。

![CoPilotIO 机制总结：GPU 发起 I/O（SQ 留显存、发完继续算），SSD 数据 DMA 直入显存，完成项写主机内存 CQ，CPUAgent 轮询按 cid 查 barrier-table 并触发 cuda::barrier 唤醒等待 warp，GPUAgent 按 T_high/T_low 切绑备用](../assets/copilotio-summary.png)

## 问题与背景

两类现有引擎各缺一半。CPU-centric 以 GDS 为代表，控制路径整个留在内核：系统调用、缓冲注册、DMA 映射、NVMe 队列管理都要过内核栈，16 个 CPU 线程打不满一块 SSD 的带宽（§2.2、§3，Figure 3a，p.1481、1483）。更要害的是它给不了按需发起：GPU 线程不能直接发起 I/O，只能依赖 CPU 侧轮询，数据得预先放进内存，带来读放大和多余搬运（§2.2，p.1481）。即便用 cuFileReadAsync 让传输与计算重叠，每请求的控制路径开销仍要 CPU 核去处理（§2.2，p.1481）。GPUfs 把文件系统 API 包装到 GPU 代码，实际执行走主机内核 I/O 栈，靠 RPC 与 CPU 通信，同步开销大（§2.2）；ActivePointers 把控制路径搬到 GPU 侧页错误处理，但每次大页错误仍要先把数据从 SSD 读进内存再拷给 GPU，数据面还是 CPU 说了算（§2.2，p.1481）。

GPU-centric 以 BaM 为代表，SQ、CQ、I/O buffer 全放 GPU 内存，GPU 线程自己准备命令、敲 doorbell、轮询完成（§2.2，p.1481）。吞吐上去了，代价是整条路径耗 GPU 算力：打满四块 SSD 需要 80 个以上 SM（§3，p.1481，引 Figure 10a）。AGILE 在 BaM 之上加专用轮询 SM，四盘场景要在 A100 的 108 个 SM 里留 32 个纯做轮询（§3，p.1482）。CAM 把 SSD 管理卸给 CPU，提交路径变两级：GPU 线程把请求元数据写进 CPU 内存，CPU 侧线程发真正的 NVMe 命令，提交多了一道 CPU 中转（§2.2，p.1481）。GeminiFS、GoFS 这批 GPU 文件系统都压在 BaM 之上（§2.2，p.1481）。

共位之后停顿分三层（§3，Figure 1，p.1482）：

1. intra-warp 停顿：发 I/O 的 warp 自己轮询 CQ，等数据到位才能跑后续指令。warp 内按序执行，独立计算发不出去，整个 warp 卡住（§3，Figure 1a）。论文估计这种 busy-waiting 最多吃掉 87% 的 GPU 计算吞吐（§1，p.1479）。
2. inter-warp 停顿：轮询 warp 一直被标成 ready，硬件调度器看不出它在空转，同 SM 其他就绪 warp 的发射机会被挤占（§3，Figure 1b）。共跑实验里 BaM 轮询 warp 拖慢总执行时间最高 1.71×（§3，Figure 2b，p.1482，图内标注 79.4 对 135.9）。
3. inter-SM 停顿：应用数据和 NVMe SQ/CQ 同住 GPU 全局内存，应用访存直接挤压轮询流量（§3，Figure 1c）。应用占用内存带宽从零加到 1500 GB/s 的过程中，BaM 的 I/O 带宽从 5.82 GB/s 掉到 3.22 GB/s（§3，Figure 2c，p.1482，图内标注）。

intra-warp 维度单独量，BaM 因同步轮询把停顿时间抬高最多 1.87×（§3，Figure 2a，p.1482，图内标注 121.3 对 226.8）。

![论文 Figure 1：三类轮询停顿——(a) intra-warp：I/O 轮询挡住同一 warp 内的独立计算；(b) inter-warp：轮询 warp 持续占调度，计算 warp 排队等发射；(c) inter-SM：SQ/CQ 与应用数据争用 GPU 显存带宽](../assets/paper-fig01-three-stalls.png)

论文的结论是：只要轮询发生在 GPU 上，这三类停顿就躲不掉，得把轮询整个摘出去（§3，Lesson 2，p.1483）。同时作者用 CoPilot-CPUIOLib 验证了 CPU 侧的潜力：用户态轮询一旦 I/O 尺寸超过 16 KB，16 个 CPU 线程就能打满 SSD 带宽（§3，Figure 3a，p.1483）；SQ/CQ 放 CPU 内存、GPU 来轮询，吞吐也接近全 VRAM 放置的情形，因为控制路径每条命令只碰几个字节（4B 的 cid 和状态字段），相对数据面 DMA 可以忽略（§3，p.1483，Figure 3b）。但单靠 CPU 也不行：小尺寸 I/O（<16 KB）需要高队列深度，CPU 并行度撑不住轮询速率，打满 GPU PCIe 得花 64 个以上的核，真实服务器里不现实（§3，p.1483）。这三条观察合成 Table 1 的能力矩阵，CoPilotIO 一列全勾（Table 1，p.1483）。

## 核心设计

四个目标（§4.1，p.1483）：消灭 I/O 停顿；GPU 侧高性能按需访问；CPU 核不够时仍守住 I/O 带宽；把 GPU 核留给计算而不是 I/O。

### 两个库加两个 agent

GPU 侧 CoPilot-GPUIOLib 负责发起请求和提交；CPU 侧 CoPilot-CPUIOLib 是 SPDK 风格的用户态库，管 NVMe queue pair、提交、完成轮询和 DMA 协调，全程不进内核（§4.2、§4.4，p.1484-1485）。CPUAgent 默认开启，GPUAgent 默认关闭、按负载动态激活，激活策略由 CQ 驱动的自适应机制决定（§4.2，p.1484）。Figure 4 给出完整链路（§4.2，p.1484）：应用 warp 建 cuda::barrier 和 cid 后发起 I/O，① 请求写入 SQ 后控制权立即返回应用；② cid 与 cuda::barrier 的映射写进驻留 CPU 内存的 barrier-table；③④ CPUAgent 轮询 CQ 收到完成项并取出 cid；⑤⑥ 按 cid 查回 cuda::barrier；⑦ 通知 GPU 上的等待 warp。图注编号与图内小标签（poll CQ / get cid / fetch barrier / wake up 等）存在错位，以上按图注文字转述。

![论文 Figure 4：CoPilotIO 设计总览——CPUIOLib 与 GPUIOLib 双库、CPU Agent 经 barrier-table 按 cid 查回 barrier 并以 ⑦ wake up 唤醒 GPU 侧等待 warp，GPU Agent（dynamically on/off）备用](../assets/paper-fig04-design-overview.png)

### SQ/CQ 分离放置

SQ 留在 GPU 内存保住提交低延迟，CQ 挪进 CPU 内存（§4.3，p.1484）。GPU 用 zero-copy load/store 直接访问主机内存，不走 cudaMemcpy（§4.3）。轮询流量不碰 GPU 内存，inter-SM 停顿自然消失（§4.3）。作者同时提醒：光拆队列不够，CQ 在哪，GPU warp 都得自己盯着它看完成没有，intra-warp 和 inter-warp 停顿原样保留，所以要再加一层异步架构（§4.3，p.1484）。

### cuda::barrier 与无锁 barrier-table

每个 I/O 请求建一个 cuda::barrier 实例，实现走 NVIDIA CUDA runtime 的硬件屏障支持；应用把它放在依赖计算之前（§4.4，p.1484）。与传统轮询不同，cuda::barrier 让等待 warp 挂起，硬件调度器转头发其他就绪 warp（§4.4）。GPUIOLib 为请求分配 NVMe 命令 ID（cid），把 (cid, cuda::barrier) 对用 GPU zero-copy 写写进 CPU 内存里的 barrier-table，cid 直接当索引，每项 8 B（§4.4，p.1485）。每个 barrier-table 绑定一个私有 warp 实例，warp 之间无锁竞争（§4.4）。CPU 侧轮到 CQ 完成项后取 cid、按索引取回 cuda::barrier 并触发，等待的 GPU warp 醒来继续算（§4.4，p.1485）。平台不支持硬件屏障时，可用 GDRCopy 由 CPU 直接往 GPU 内存写完成标志兜底（§4.4，p.1485）。

内存账算得出来（§4.4，p.1485）：cid 是 16-bit 字段，每对 SQ/CQ 最多 65,536 条在途命令；打满现代 NVMe 通常要 128 对队列、每对深度 1024，四块 SSD 就够打满 GPU PCIe。barrier-table 总占用 8 B × 1024 × 128 CQs × 4 SSDs = 4 MB，论文称可忽略。

cid 回收（§4.4，p.1485）：单个 cid 只绑一个在途请求，完成即回收，回收就是索引重置，不需要同步。NVMe 层报错时，CPU 照样回收 cid 并触发 barrier，但会在表里置错误标志，GPU warp 醒来先查标志再决定重试还是把错误上抛应用，cid 不会泄漏。

### CQ 驱动的 CPU/GPU 自适应协同轮询

要回答两个问题：GPUAgent 何时开、开了怎么少引入停顿（§4.5，p.1485）。判据是 CQ 里 pending 的条目数：CPU 跟不上，积压就涨（§4.5，p.1485-1486）。Algorithm 1（p.1486）按队列维护 pending 数 p_i，每 R_i 个请求做一次决策：CPU 模式下 p_i 超过上限 T_i^high 就切 GPU 模式，唤醒同 SM 的轮询 warp，把新 CQ 条目重定向进 GPU 轮询队列；GPU 模式下 p_i 跌破下限 T_i^low 就切回 CPU，GPU 轮询队列排空剩余条目。

三个设计要点（§4.5，p.1486）：第一，CQ 本体始终在 CPU 内存，GPUAgent 用 zero-copy 读轮询，因为 GPU 轮询 CPU 常驻队列的吞吐与放 VRAM 差不多（§4.5，引 Figure 3b）。第二，切换的不是轮询线程本身，只是新条目进哪个队列，躲开线程迁移和上下文切换的开销。第三，CPUAgent 不下岗，CPU 与 GPU 各轮各的专用 CQ，无共享状态、无同步开销，突发负载下靠双端分摊稳住吞吐。

GPUAgent 自身的形态也与前作不同（§4.5，p.1486-1487）：BaM 让每个发 I/O 的 warp 自己轮询，多 warp 抢调度器；AGILE 给每个 NVMe 队列配一个 agent warp、集中到几个专用 SM，算力白白锁死，且启动后不能停，负载再低也占着资源。GPUAgent 在内核启动时初始化，每个 SM 至多一个专用 warp 做轮询，与应用内核同 SM 共存；不轮询时睡眠，按需唤醒，全部轮询移回 CPU 后整个禁用，SM 上的 warp 全部还给计算。它与应用内核共享 barrier-table，检测到完成项后同样用 cid 查表触发 cuda::barrier（§4.5，p.1487）。

## 效果与代价

测试床（§5.1，p.1487）：双路 Intel Xeon Gold 6330（每路 32 核，共 64 核）、256 GB DDR5（4×64 GB）、NVIDIA A100 40 GB 与 H800 80 GB 各一块、四块 1 TB Samsung 990 Pro NVMe（PCIe 4.0×4）、Ubuntu 22.04.4、内核 5.15.0、CUDA 12.4、驱动 550.54.14。对比对象为 BaM 和 AGILE；GDS 只在 Figure 8 单独比，其余实验排除，理由是不支持按需发起且 §3 已展示其性能（§5.1）。

停顿削减（§5.2.1，Figure 6，p.1487-1488）：intra-warp 实验 32 个 warp 各跑 FMA 加随机读，计算与读回数据无关，横轴扫 compute-to-I/O 比例；比例过 1.0 后负载转为计算主导，双方加速比都回落，CoPilotIO 全程压 AGILE 一头，因为 AGILE 即便把整个 SM 让给轮询，应用 warp 仍要轮软件锁标志查完成（§5.2.1）。inter-warp 实验固定 4 个计算 warp、递增纯读 I/O warp，BaM 下计算 warp 停顿率最高 20%，CoPilotIO 相比 BaM 把 inter-warp 停顿最多降 18.6%（§5.2.1，Figure 6b；论文正文只给了这两个数，「降到 4% 左右」是从图上柱高读出的，正文没有写）。inter-SM 实验递增跑计算 warp 的争用 SM 数，BaM 与 AGILE 在争用超过 24 个 SM 后带宽持续下滑，最深处掉 50.6%，AGILE 因额外轮软件锁标志比 BaM 更差，CoPilotIO 因 CQ 在 CPU 内存而保持平直（§5.2.1，Figure 6c）。

![论文 Figure 6：三类停顿消除微基准——(a) intra-warp 加速比随 compute-I/O 比例的变化；(b) inter-warp 计算 warp 停顿率对比；(c) inter-SM 争用下 BaM/AGILE 的 I/O 带宽持续下滑而 CoPilotIO 保持平直](../assets/paper-fig06-stall-elimination.png)

纯 I/O 与延迟（§5.2.2，Figure 7、Table 2，p.1488）：4 KB 随机读写、SM 数从 12 扫到 96，CoPilotIO 吞吐全程领先 BaM 与 AGILE。96 SM、每 SM 32 warp 的 4 KB 延迟里，读为 47.72 / 38.77 / 37.75 µs，写为 43.11 / 34.28 / 33.14 µs（BaM / AGILE / CoPilotIO，Table 2）。论文把优势归给拆分设计：GPU 常驻 SQ 保提交快，CPU 常驻 CQ 靠高效用户态轮询保完成侧（§5.2.2）。

对 GDS（§5.2.3，Figure 8，p.1488）：单盘随机读、I/O 尺寸 4 KB 到 256 KB、GDS 16 CPU 线程，CoPilotIO 各尺寸全胜，4 KB 处差距最大，接近峰值带宽；归因是内核完全旁路，GPU 直写用户态队列，CPU 只做轻量 CQ 轮询（§5.2.3）。

自适应轮询（§5.3，Figure 9，p.1489）：模拟 IOPS 随时间波动的负载，对比 CoPilotIO-cpu-only 与 CoPilotIO-adaptive。CPU-only 在高峰期吞吐明显波动，adaptive 检测到 CQ 积压后逐步激活 GPUAgent 保持平稳；Figure 9b 的 CPU/GPU 处理条目占比随 IOPS 此消彼长，与算法预期一致。CPU 轮询核数在低负载时最多用 16 个，GPU 接手后降到 3、4 个；中等负载稳态一般只要 4 到 8 个专用核（§5.3）。

可扩展性（§5.4，Figure 10a，p.1489）：8 KB 随机读打四盘，每 SM 16 warp，配 108 对队列、深度 1024。CoPilotIO 用 24 个 SM 打满 PCIe 4.0×16 的 25 GB/s，BaM 和 AGILE 要 72 个以上；摘要与引言把这个结果表述为「所需 SM 减少 50%」（Abstract、§1，p.1479-1480），正文给出的两组数是 24 对 72+，约 3 倍关系（§5.4），口径见「疑点与待核」。

应用（§5.5、§5.6，p.1489-1490）：GoFS 随机读 4 KB，CoPilotIO 3.506 GB/s 对 BaM 2.986 GB/s，提升 17.4%，集成改动少于 20 行代码；AGILE 因跑 GoFS 出现未知运行时错误被排除（§5.5，Figure 10b）。MoE 推理基于重造的 FlashMoE，2,048 个专家、hidden 与 intermediate 维度 2,048、top-2 路由、序列长 8,192、capacity factor 1.0，每专家权重 32 MB FP32 共 64 GB 存盘，108 对队列深度 128、64 KB page，单 warp 32 线程协同读页，32 次预热后取 32 次 forward 平均延迟，CoPilotIO 对 BaM 最高 1.44×；AGILE 不支持此类未知运行时访问模式的 MoE 负载，同样排除（§5.6，Figure 11a）。DLRM 用 Criteo 1TB Click Logs，沿用 AGILE 论文的 Config-1（bottom MLP 三层 512、top MLP 三层 1024），batch 2,048，跑 10,000 次迭代，2 GB storage cache 配 clock 替换，128 对队列深度 256，CoPilotIO 对 BaM 1.85×、对 AGILE 1.41×；论文归因两条：AGILE 专职轮询的 4 个 SM 浪费算力，且其 I/O warp 轮软件锁标志带来残留停顿（§5.6，Figure 11b）。

论文自述的边界（§6，p.1490-1491）：收益大的画像是计算与 I/O 混合、SM 争用激烈、细粒度高队列深的负载，数据库扫描、图遍历、RAG 取 embedding、KV cache 卸载都被点名（§6.1）。收益有限的三类：纯 compute-bound，轮询本来就不占多少时间；大块顺序传输，浅队列就能打满盘，拆分设计与异步完成的锦上添花不明显；CPU 资源被其他应用抢占时，CPU 轮询会成为瓶颈，自适应把活推回 GPU，结果越来越像 GPU-centric 轮询，优势收窄（§6.2）。作者还给了收益上限的量化视角：MoE 里计算加 GPU 轮询开销约占执行时间 32%，消掉轮询得到 1.44×；DLRM 计算与 I/O 比例更均衡，流水线填得更满，冲到 1.85×（§6.1，p.1490-1491）。

## 公开仓库与论文的差异

以下 5 点来自第三方对公开仓库 ScaleXLab/OSDI26-CoPilotIO（版本 5ac629b）的代码核对（来源：微信公众号文章《[OSDI 26] CoPilotIO：GPU 按需发起 I/O，CPU 轮询完成队列》，本笔记未独立复验，仅作线索记录）：

1. 通知路径：论文写 cuda::barrier 屏障表 + CPU 触发；公开代码走 notify[cid] + cq_table 双显存表 + GPU 主动 poll_copilot() 轮询标志位
2. 队列位置：论文写 SQ 留显存、CQ 放主机内存；读带宽基准 copilotio_read_bw.cu 的 main() 在 --copilot 时硬编码 sq_on_cpu=cq_on_cpu=true，且强制 16 个 QP 覆盖用户 --qps
3. run.sh 参数不对称：BaM 组每线程块 32 warp、队列深度 1024；CoPilotIO 组每块 1 warp、队列深度 4096
4. 错误处理：公开路径不传 NVMe 错误状态，poll_copilot() 无错误码返回；论文的错误标志机制在公开基准里不可用
5. 自适应协同轮询（T_low/T_high 切绑）：论文有算法，公开基准只统计 cq_pending 积压量，未实现切绑

论文脚注 1 写的仓库地址是 `github.com/HKUST-GZ-SYSTEMS/OSDI26-CoPilotIO`（p.1479），2026-12-22 核实返回 404；ScaleXLab 组织下的同名仓库同日核实可访问（HTTP 200），上表五点差异的第三方核对即基于该仓库。正式引用以论文脚注的 HKUST-GZ-SYSTEMS 地址为准，但核对代码只能针对实际可访问的 ScaleXLab 版本；两者是镜像还是移交，论文未说明。

## 总评

论文的问题定义干净：三类轮询停顿拆得细，每个都有对应的微基准和图（Figure 1、Figure 2、Figure 6），机制与证据对得上。解法是组合拳而非单点，SQ/CQ 分离解决 inter-SM，cuda::barrier 解决 intra-warp 与 inter-warp，自适应切绑解决 CPU 核数不足。真正的新意在于把 CPU 定位成对等的 co-pilot 而非下级执行者：CPUAgent 与 GPUAgent 各轮各的队列，切换只改新条目的去向，不动线程。这个「切绑不迁移」的设计是全文最值得借鉴的一招。

有几组数字不能直接外推。摘要的「所需 SM 减少 50%」绑在四块 990 Pro、PCIe 4.0×16、8 KB 随机读、108 对队列深度 1024 这套条件下，换成企业盘或 PCIe 5.0 盘，CPU 侧轮询能否跟上要重新量。正文 §5.4 实测是 24 对 72+ 个 SM（约 3 倍），摘要却写 50%，两个口径对不上，引用时建议直接给 §5.4 的原始数字。GoFS、MoE、DLRM 三个应用实验分别排除了 AGILE 中的一个或全部（运行时错误或不支持），「对 AGILE 的优势」实际只有 DLRM 一处直接对比，样本偏薄。4 MB 的 barrier-table 账基于 128 对深度 1024 的配置，换成评估里 MoE 的 108 对深度 128 或 DLRM 的 128 对深度 256，表尺寸会缩，运行时如何按配置分配论文没有展开。

公开仓库与论文的五点差异（上一节）如果属实，说明基准脚本与论文机制之间存在不小距离：通知路径退化成 GPU 轮询标志位，自适应切绑缺席，对照组参数还不对称。这些差异不推翻论文本身的实验，但复现或引用性能数字前，值得先确认作者最终开源的版本与论文对齐程度。

仓内关联：本篇是 GPU 访问 SSD 研究地图（../../../03_ai_cluster_ops/06_gpudirect_async/04_gpu-ssd-research-map.md）机制线的一站（BaM→AGILE→CAM→CoPilotIO→GORIO→uGDS），与 BaM 深拆（../../../03_ai_cluster_ops/06_gpudirect_async/03_bam-deep-dive.md）首尾呼应：BaM 深拆讲清 GPU 侧全栈轮询的代价，本篇正好给出该代价的量化拆解与一条卸载路径。研究地图还记录了 MFlashKV 论文对它的限制引用：CoPilotIO 一类设计只覆盖本地 PCIe 直连存储，远端（网络挂载）存储场景不适用，跨节点场景需要另找方案。本笔记已扩写为对外文章：[BaM 的算力账，CoPilotIO 来还](../../../03_ai_cluster_ops/06_gpudirect_async/05_copilotio-deep-dive.md)，仓库五点差异经本仓 clone 5ac629b 独立复验。

## 疑点与待核

1. 「I/O 停顿最多降 55.5%」出现在摘要与引言（p.1479、1480），但正文没有任何一处实验明确对应这个数，无法从 Figure 2 或 Figure 6 的读数推出，需要跑仓库代码或问作者确认来源。
2. SM 缩减口径不一致：摘要写「50% fewer SMs」（p.1479），§5.4 实测 24 对 72+（约 3 倍，p.1489），§3 又引同一张 Figure 10a 说 BaM 需要 80 个以上 SM（p.1481）。三处数字放在同一张图上互相对不齐，引用时以 §5.4 原始数字最稳。
3. inter-warp 停顿「最多降 18.6%」与 Figure 6b 图读数（BaM 约 20%、CoPilotIO 约 4-5%）之间的关系说不通：按百分点算是 15 个点上下，按相对比例算约 78%，都对不上 18.6%。公众号的「20%→4%」是图读数，论文正文只有 20% 与 18.6% 两个文字数字。
4. 公开仓库的五点差异来自单一第三方渠道，本笔记未独立复验；尤其「--copilot 时 SQ 与 CQ 全在 CPU 内存」若属实，与论文 §4.3 的核心设计（SQ 留 GPU）直接冲突，值得克隆 5ac629b 版本后逐行核对 copilotio_read_bw.cu 与 poll_copilot()。

# CAM：GPU 发起、CPU 托管的存储访问精读

> CAM: Asynchronous GPU-Initiated, CPU-Managed SSD Management for Batching Storage Access，ICDE 2025（第 41 届，pp. 2309-2322，DOI 10.1109/ICDE65448.2025.00175）。作者来自浙江大学计算机学院（通讯作者 Zeke Wang，开源组织 RC4ML）与 Purdue University，一作 Ziyu Song。PDF 下载 2026-12-25，全文 14 页。笔记按 IEEE 版 PDF 文本层逐节核对，性能数字全部为论文自报口径，图上柱值单独标「图上读数」；GitHub 仓库未核对，见文末待核清单。

## 一、问题与负载假设

论文把 GPU 系统管 SSD 的方式分两类（§I）。一类是 **CPU-OS 托管**：Ginex、MariusGNN、ZeRO-Infinity 用 libaio 或 POSIX `pread`，CPU 负责发命令、轮询完成、通知 GPU，数据必经 CPU 内存。另一类是 **GPU 托管**：BaM 让 GPU 线程直接提交 NVMe 命令并轮询 CQ，数据 SSD 与显存直传。CAM 的立场是拆开这两类的短板：发起权留给 GPU，管理权交还 CPU 用户态。

CPU 路径的两宗罪（§II.A）。其一，OS 内核重：单盘 P5510 上 4KB 随机读，POSIX pread 约 1.4 GB/s、libaio 约 1.5 GB/s、io_uring 中断模式约 1.9 GB/s、io_uring 轮询模式约 2.0 GB/s，而盘本身上限 4.5 GB/s（Fig 2，图上读数）；耗时分解里 io_map 与逻辑块地址检索合计超过 34%（Fig 3，论文口径）。其二，冗余拷贝：CPU 内存做中转，`cudaMemcpyAsync` 在 4KB 粒度只能跑出 1.3 GB/s，等于 PCIe 峰值带宽的 6%（§II.A 论文口径）；ANNS 负载里 `cudaMemcpyAsync` 占总时间 78%（§II.A 论文口径）。

GPU 路径（BaM）的两宗罪（§II.B，Issue 3）。同步 API 下线程提交后原地等完成，随机读 15 微秒、随机写 82 微秒（引 [49] Solidigm P5510 产品手册口径），大量线程块闲置；SSD 数超过五块时，A100 要用上全部 SM 才喂得饱盘带宽（§I，Fig 4），GPU 计算与 GPU 发起的 I/O 在 SM 上正面争用，计算与 I/O 串行。作者拿 GIDS 做了 profile：Paper100M、12 盘、特征放 SSD、图结构放 CPU 内存的配置下，40%-65% 的训练时间花在取节点特征上（Fig 1），每步里训练计算只占 16%-44%（§II 论文口径）。

负载假设藏在标题的 Batching 里。CAM 面向「应用能提前算出下一批要读哪些 LBA」的批式访问：GNN 采样、外排排序、分块 GEMM 都是这种形状。读依赖上一轮计算结果的负载（先算才知道下一批读什么），流水线会出气泡，论文自认系统消除不了（§III.B Fig 6 讨论）。这个边界与 BaM 的「数据依赖随时解引用」正好相反：CAM 拿灵活性换流水线。

## 二、机制拆解

### 职责边界：什么在 CPU，什么在 GPU

Table I 的架构对照一行看清：POSIX 路径控制面是「CPU OS kernel」、数据面经 CPU 内存；BaM 控制面是「GPU user + IO queue」、数据面 SSD 直达显存；CAM 控制面是「CPU user + IO queue」、数据面 SSD 直达显存。初始化一栏，BaM 与 CAM 都写 GPU。

具体分工（§III.A）：

| 决策/动作                           | 归属                                                         | 依据锚点                                            |
| ----------------------------------- | ------------------------------------------------------------ | --------------------------------------------------- |
| 读什么（LBA 计算）                  | GPU（应用 kernel 自己算）                                    | §III.A，Fig 5 ①                                     |
| 发起（写 LBA 数组 + 批参数 + 信号） | GPU，仅 leading thread 干活，其余线程不做事                  | §III.B                                              |
| NVMe 命令构造与提交                 | CPU（SPDK 用户态，绕过块设备层、文件系统、page cache）       | §III.A                                              |
| 完成轮询                            | CPU 持久线程                                                 | §III.B，「requires a persistent thread on the CPU」 |
| 队列管理                            | CPU，每盘一个 NVMe queue pair，每线程管 1-2 盘，I/O 路径无锁 | §III.A                                              |
| CPU 核数动态调整                    | CPU 侧，按上一批计算与 I/O 时间比例，N 盘用 N/4 至 N/2 核    | §I、§III.A                                          |
| 等完成（同步点）                    | GPU，`prefetch_synchronize` 阻塞                             | §III.B                                              |
| 数据搬运                            | 无三方：SSD DMA 直写显存                                     | §III.A                                              |

「CPU 托管」的精确含义到这一步就清楚了：CPU 托管的是 SSD 控制面（命令、队列、完成事件、核数），GPU 保留的是「读什么」的决策权与发起时机。GPU 线程从头到尾不碰 NVMe 命令结构，所谓 GPU-initiated 指请求由 GPU 侧逻辑产生，不是 GPU 敲门铃。

数据面直传的实现是 GDRCopy 加 `nvidia_p2p_get_pages`（§III.A）：先 pin 一大块显存拿起始物理地址，块内连续，于是任意虚拟地址可换算出物理地址；发 NVMe SQE 时目标地址直接填这块 pinned 显存里的物理位置，SSD 的 DMA 落点就是显存。注意 CAM 没有软件缓存层，`CAM_alloc` 分配的缓冲由应用指定，读进来的数据落在调用者给的 `dest_addr`。BaM 那套 HBM 页缓存、替换策略、二次读一致性屏障在这里都不存在。

### 同步风格 API 与底层异步的矛盾怎么解

Table II 列了七个 API：host 侧 `CAM_init`、`CAM_alloc`、`CAM_free`；device 侧 `prefetch(LBA array, req_num, dest_addr)`、`prefetch_synchronize()`、`write_back(...)`、`write_back_synchronize()`。

对程序员暴露的是同步语义的两拍：`prefetch` 提交下一批读取，`prefetch_synchronize` 等它完成，读回来的数据在后续计算前「已就位」，论文说这「对齐传统编程习惯，降低认知负担」（§III.B）。底层异步靠两件事。第一，`prefetch` 本身立即返回，只有 leading thread 写参数和信号，其余线程零开销（§III.B）；第二，跨迭代软件流水：Fig 7 的 kernel 循环里，迭代 i 开头先 `prefetch_synchronize()` 等上一批数据落地，随后填下一批 LBA 数组、调 `prefetch` 发出下一批请求，然后才做本轮计算（采样与训练），配合 `read_buffer`/`temp_buffer`/`compute_buffer` 双缓冲轮换。Fig 6 画出对应流水线：批次 i 的读与批次 i+1 的采样、批次 i-1 的计算重叠。

所以「GPU 线程是否还会阻塞」的答案没有回避余地：会。`prefetch_synchronize` 里所有线程阻塞，leading thread 检查第四内存区，CPU 轮询线程处理完全部请求才写它（§III.B）。CAM 消灭的不是等待本身，而是把等待挪到计算已经填满的流水线缝隙里。若 I/O 时间长过计算时间，GPU 线程照样在同步点空等，端到端时间回到 I/O bound；论文在 §III.B 与 §IV.C 两处都承认了这一点。与 BaM 的差别在于 BaM 的等待内嵌在每次解引用里（同步 API，等完才能往下走），CAM 把等待变成显式的一拍，程序员可以把它排在计算后面。

### GPU-CPU 间通信：四个预分配内存区

§III.B：初始化时预分配四个区域。区一放 LBA 数组，区二放批参数（`req_num`、`dest_addr`），区三是「GPU 写完块号」信号，区四是「CPU 处理完所有请求」信号。前三区用 unified memory 实现，只有 GPU 写、CPU 读；第四区「位于 GPU 显存但其副本存在 CPU 内存」，只有 CPU 写、GPU 读。流程对应 Fig 5 的 ①-⑦：GPU 写 LBA（①），CPU 持久线程轮询发现新请求（②），GPU 发同步信号（③），CPU 提交并等 SSD 完成（④），GPU 在没有计算任务时轮询完成信号（⑤），CPU 通知 GPU（⑥），GPU 开始计算（⑦）。

一处机制留白：第四区既然「在 GPU 显存、CPU 内存有副本」，CPU 写完副本之后 GPU 侧如何可见，是 CPU 经 GDRCopy 反向写显存，还是 GPU 零拷贝跨 PCIe 读主机副本，论文没有写。同样没写的还有 GPU 侧轮询是忙等还是让出。这两处只能等仓库核对。

### 批处理调度算法是什么

没有复杂调度器。一个批 = 一次 `prefetch` 调用传入的 LBA 数组，批的内容和大小由 GPU 应用侧决定（GNN 场景就是采样得到的节点特征块号）。CPU 侧是 SPDK 线程池的静态划分：每线程绑定一或两块盘、每盘一个 queue pair、I/O 路径无锁（§III.A）。唯一的动态成分是核数调整：CAM 记录上一批的计算时间与 I/O 时间，按比例增减管盘的 CPU 核数，区间 N/4 至 N/2（§III.A）；§I 给的参照系是朴素配法下 12 盘要 13 核读加 13 核写共 26 核。评估里没有任何针对动态调整本身的实验（§IV.H 测的是静态的每线程盘数），这是机制叙述与实验覆盖之间的一个缺口。

## 三、实验与数字

测试床（§IV.A Table III）：2 路 Intel Xeon Gold 5320（2×52 线程 @2.20GHz），768 GB 内存，A100 80GB PCIe，12 块 3.84TB Intel P5510，PCIe Gen4 x16，Ubuntu 22.04、NVIDIA Driver 550.54、CUDA 11.4、DGL 0.10、PyTorch 1.13.0。数据集（Table IV）：Paper100M，1.11 亿节点、16.16 亿边、100 维特征、56 GB；IGB（正文与 Table IV 写 IGB-Full，Fig 9 横轴写 IGB260M，见第五节疑点），2.69 亿节点、39.96 亿边、1024 维特征、1.1 TB。GNN 配置（Table V）：节点分类，2 跳随机邻居采样，fan-out 25 与 10，隐藏维 128，batch size 8000。

**微基准（§IV.B Fig 8，横比 BaM/SPDK/POSIX）**。CAM 每盘一个 CPU 线程；BaM 配 262144 个 CUDA 线程、块大小 64、队列深度 1024、每控制器 128 个队列，是高配而非限制配；POSIX 用 O_DIRECT 加 RAID0（POSIX 不支持变盘数）。结果：12 盘 4KB 读，CAM、SPDK、BaM 三者接近，约 20-21 GB/s（图上读数），实测 PCIe 峰值 21 GB/s、理论 32 GB/s；POSIX 落后。12 盘 4KB 写约 15-16 GB/s（图上读数），论文归因于盘本身写弱于读。粒度越小的吞吐越低，512B 读只有约 6-7 GB/s（图上读数）。结论句口径：12 盘加 4096 粒度，CAM 达 20 GB/s（§IV.B）。同图条件下三方裸吞吐打平是后面所有归因讨论的基准事实。

**GNN 训练（§IV.C Fig 9，横比 GIDS）**。GCN、GAT、GraphSAGE 两个数据集，12 盘存数据，双方都不启用 CPU 内存缓存（论文原话「Neither GIDS nor our code uses the CPU memory cache」）。图上读数：Paper100M 上 epoch 时间 CAM 约 11-13 秒、GIDS 约 13-17 秒，差距约两到三成；IGB 上 GCN 约 42 对 75 秒、GAT 约 50 对 85 秒、GraphSAGE 约 41 对 72 秒，比值约 1.7-1.8。摘要与结论的「up to 1.84×」指这里（自报口径）。论文给的三条解释：I/O 与计算重叠；Paper100M 上 GAT 收益最大因为其计算最重、能盖住 I/O；IGB 上收益更大因为 I/O 占比更高。总括句「CAM enables the overlap of SSD I/O and computation」是论文自己给出的归因。

**排序（§IV.D Fig 10a，横比 SPDK/POSIX）**。ModernGPU mergesort，处理十亿级 int32。2 Billion：CAM 约 55 秒、SPDK 约 65 秒、POSIX 约 85 秒（图上读数）；4 Billion 与 8 Billion 两处，图中 SPDK 位置标 OOM，只有 CAM（约 110/255 秒）与 POSIX（约 175/430 秒）有柱（图上读数），正文对 SPDK OOM 一字未提。摘要「sort 1.5×」在图上唯一能对上的是对 POSIX 的 1.55-1.7 倍，不是对 SPDK。BaM 未参与 sort 评测（Table VI 该格为「/」）。

**GEMM（§IV.E Fig 10b/10c，横比 BaM/GDS/SPDK）**。矩阵 80K 至 224K。TFLOPS：CAM 与 SPDK 持平约 60-63，BaM 约 22-29，GDS 约 10-25（图上读数）。224K 的执行时间：CAM/SPDK 约 0.35（百秒）、BaM 约 0.8、GDS 约 1.17（图上读数）。论文口径的两个关键数字：GDS 12 盘只有 0.8 GB/s，CAM 接近 20 GB/s；GDS 慢的原因是 EXT4 文件系统、NVFS 管理与 CUDA 库相关的 I/O 无关任务占了 70% 处理时间（论文口径）。对 BaM 的赢面论文归给 overlap：「CAM outperforms BaM because CAM can overlap I/O with computation」。

**可编程性（§IV.F Table VI）**。SSD 管理相关代码行数：GNN 一步，BaM 65 行、CAM 66 行；sort，POSIX 644 行、CAM 510 行；GEMM，GDS 158 行、BaM 165 行、CAM 130 行。CAM 对 BaM/GDS 在 GEMM 上少约 30 行（论文口径）。

**同步 API 是否亏性能（§IV.G Fig 11，自比）**。CAM-Sync、CAM-Async、SPDK 三个版本同配置，12 盘读吞吐三者相同约 17-18 GB/s（图上读数），sort 执行时间 CAM-Sync 与 CAM-Async 几乎重合（2 Billion 处约 300 秒，图上读数），SPDK 4 Billion 起再次 OOM。结论：同步皮不亏性能。

**每线程盘数（§IV.H Fig 12，自比）**。12 盘随机读，一线程管 1 盘或 2 盘吞吐相同约 20 GB/s，3 盘约 19，4 盘约 15，即 1 盘/线程的 75%（图上读数，75% 为论文口径）；随机写各档差异小。工程结论：一线程管两盘无损，四盘掉 25%，N 盘至少配 N/2 个线程。

**CPU 代价（§IV.I Fig 13，横比 SPDK/libaio）**。实验明确不含 BaM，理由是 BaM 用 GPU 处理 SSD，比 CPU 指令与周期无意义（论文口径）。CAM 与 SPDK 的每 I/O 指令数远低于 libaio（图上读数约 3.2K 对 8K 量级），周期数更低；论文解释轮询是高 IPC 的忙循环，省的是周期不是指令；CAM 总代价与 SPDK 相当、低于 libaio。

**对 SPDK 路径的两项拆解（§IV.J Fig 14-16，横比 SPDK）**。内存带宽：CPU 中转路径的内存带宽消耗约为 SSD 带宽的两倍，喂饱一块 Gen4 x16 GPU 的 21 GB/s 要约 42 GB/s 内存带宽（论文口径）；CAM 直传，内存带宽随盘数增长平缓（Fig 14）。把内存通道限到 2 条，SPDK 吞吐在盘数多时明显下滑，CAM 不受影响（Fig 15，图上读数）。粒度：目的缓冲不连续时，SPDK 加 memcpy 路径 4KB 只有 1.3 GB/s，比 CAM 的约 20 GB/s 低 93.5%（论文口径），粒度小于 128MB 就显著掉速；CAM 在 4KB 到 128MB 全粒度保持约 20 GB/s（Fig 16，图上读数）。这一节反过来解释了 §II 动机里 1.3 GB/s 的来历：那是「CPU 中转 + 不连续目的缓冲 + 4KB」的最坏组合。

## 四、归因拆解

标题给了三个机制词：GPU-initiated、CPU-managed、batching。逐个对照数字，实际收益的主因素是谁，答案在论文自己的表述里就有：

**主因素是计算与 I/O 的重叠，不是裸吞吐。** 微基准里 CAM 的裸盘吞吐与 BaM、SPDK 打平（§IV.B），数据面直传也不是独门武器。三个端到端实验的赢面，论文每一次归因都落到 overlap：GNN「The reason is that the I/O overlaps with computation」（§IV.C），GEMM「CAM outperforms BaM because CAM can overlap I/O with computation」（§IV.E）。重叠的前提有两个：CPU 托管让 I/O 期间 SM 全部空给计算（§IV.B 结论句「all available GPU SMs can be dedicated to computational tasks」），以及跨迭代双缓冲流水把 I/O 塞进计算窗口。二者合起来，标题里真正干活的是 CPU-managed；GPU-initiated 的贡献是把「读什么」的计算留在 GPU、免了 LBA 数组的 CPU-GPU 往返，这部分论文没有单独量化。

**GNN 上赢 GIDS 的口径要拆开看。** 对比条件明确关掉了双方的 CPU 内存缓存（§IV.C），等于把 GIDS 拆到只剩「BaM 同步接口 + 直读」的骨架，其赖以成立的 CPU 缓存主机制（论文在 §V 自己复述：「Their primary approach focuses on utilizing CPU memory to cache data」）不在线上。所以 1.84× 度量的是「重叠式异步框架对无缓存同步直读」的差距，不是 CAM 对完整 GIDS 系统的差距。这个对照设计对隔离 I/O 栈是干净的，对「CAM 优于 GIDS」这个系统级命题是证据不足的。

**同步风格 API 不产性能，产可用性。** §IV.G 的自比实验证明 CAM-Sync 与 CAM-Async 同速，它的价值度量是 Table VI 的代码行数和「程序员按顺序读写的心智模型」（§III.C），与性能归因无关。

**CPU 托管还有一项与 BaM 无关的独立收益：省主机内存带宽。** §IV.J 的数据（21 GB/s 的 SSD 流量对应约 42 GB/s 内存带宽，多 GPU 并发时成瓶颈）只对「CPU 中转」这条路线成立，是 CAM 对 SPDK-class 方案的差异化论据，与 GPU 发起线（BaM）的对比无交集。

**batching 是成本设计，不是性能机制。** 批式 API 降低的是每请求 CPU 指令数与队列压力，配合每线程管两盘的无损点（§IV.H）。论文没有做批大小敏感性实验，批的收益没有被单独度量过。

一句话版本：这份工作的性能故事，是「把 BaM 占住的 SM 还给计算，把等完成的时间藏进计算窗口」；「CPU 托管」既是手段也是卖点，但真正可量化的增量来自流水线重叠，而流水线重叠的前提（下一批 LBA 可预知）在 §III.B 已被论文自己框成边界。

## 五、口径与疑点

1. **数据集名对不上**：正文与 Table IV 叫 IGB-Full，Fig 9 横轴叫 IGB260M；Table IV 的 2.69 亿节点、1024 维、1.1 TB 与 IGB-260M 的公开量级一致，而原 IGB 论文里的 IGB-Full 是百亿节点级。引用时应写 IGB-260M 并注明论文自称混乱。
2. **SPDK 在 sort 4B/8B OOM，正文不提**：Fig 10a 与 Fig 11b 的 OOM 标注都落在 SPDK 位置（本仓按 150 dpi 渲染图确认），但 §IV.D 仍写「CAM and SPDK achieve similar execution times」，§IV.G 的「同步 API 不亏性能」结论在 4B/8B 区间实际是「CAM 能跑完而 SPDK OOM」。SPDK 为何在 768 GB 内存、16-32 GB 数据的排序上 OOM，论文没有解释。
3. **摘要三倍数无法逐图对齐**：GNN 1.84× 与图上读数（约 1.7-1.8）接近；sort 1.5× 只能对上对 POSIX 的比值，而摘要把三个数统一框成「compared to the existing state-of-the-art GPU systems」，POSIX 不是 GPU 系统；GEMM 1.84× 在 Fig 10c 上对 BaM 约 2 倍以上、对 GDS 更多，找不到恰好 1.84 的实验点。引用时建议给 §IV 的原始数字而非摘要倍数。
4. **1.3 GB/s 的两处口径**：§II 写「6% of PCIe peak bandwidth」，§IV.J 写「93.5% lower than CAM」，两个说法自洽（1.3 对约 20 GB/s），但 §II 的语境把矛头指向 `cudaMemcpyAsync` 本身，§IV.J 才补全前提「目的缓冲不连续 + CPU 中转路径」。连续大块的目的缓冲下 CPU 中转没有这么差。
5. **动态核数调整没有实验**：Challenge 1 的答案是 N/4 至 N/2 核动态调整（§I、§III.A），但 §IV 的问题清单与实验都没有覆盖它；§IV.H 测出的「至少 N/2 线程否则掉 25%」与 §I 的 N/4 下限之间存在张力，只在「I/O 已被计算盖住」的前提下才不自相矛盾，而切换判据、调整粒度、伪代码论文都没给。
6. **完成信号的传播机制留白**：第四区「GPU 显存 + CPU 副本」如何让 GPU 可见（GDRCopy 主机写显存还是 GPU 跨 PCIe 读副本），GPU 侧轮询是否忙等，§III.B 均未写。
7. **§IV.C 与 §IV.B 的吞吐表述冲突**：微基准结论是 CAM 与 BaM 读吞吐相似，GNN 一节的归因却是「because CAM can achieve higher throughput than BaM」。后者只能理解为重叠后的有效吞吐，直接引用会自相矛盾。
8. **朴素核数账的算术**：§I 说 12 盘要「13 cores for reading and an additional 13 cores for writing」共 26 核，12 盘对 13 核的差额来源未解释。
9. **无软件缓存的设计代价未讨论**：CAM 没有 BaM 式页缓存，重复访问同一块要重走 I/O。GNN 特征每 epoch 读一次无所谓，论文未讨论有复用性的负载。
10. **动机数字是单盘最坏口径**：Fig 2 的 pread 1.4 GB/s 等是单盘 4KB 随机读的最坏组合（图上读数），多盘、大粒度、O_DIRECT 下 CPU 路径会好不少，§II 的对比基线取的是对 CAM 最有利的配置。
11. **「first」的口径**：论文自称第一个异步 GPU-initiated、CPU-managed 的批式存储访问管理（§V）。同期 AGILE（arXiv:2504.19365）走的是 GPU 侧异步化路线，机制不同，时间先后与会议周期交错，「第一」只应采信其弱化形式（第一个把控制面搬回 CPU 用户态的 GPU 发起批式框架）。

## 六、与机制线的位置

把 BaM、CAM、CoPilotIO 放在四个维度上（CAM 列为本笔记口径，BaM 见 [BaM 深拆](../03_bam-deep-dive.md)，CoPilotIO 见 [CoPilotIO 深拆](../05_copilotio-deep-dive.md)）：

| 维度     | BaM（ASPLOS'23）                     | CAM（ICDE'25）                                                           | CoPilotIO（OSDI'26）                                  |
| -------- | ------------------------------------ | ------------------------------------------------------------------------ | ----------------------------------------------------- |
| 发起权   | GPU SM 全权：构造命令、写 SQ、敲门铃 | GPU 只算 LBA 并写共享区，CPU（SPDK）代为提交                             | GPU 构造并提交，SQ 留显存                             |
| 等待策略 | 发起线程自旋 `cq_poll`，同步 API     | `prefetch` 即返回，`prefetch_synchronize` 在迭代头部阻塞，双缓冲流水隐藏 | `cuda::barrier` 硬件挂起 warp，CPU/GPU 自适应切绑     |
| 完成处理 | GPU 轮询显存 CQ，二次读做一致性屏障  | CPU 持久线程轮询（SPDK），经第四区通知 GPU                               | CPU 轮询主机内存 CQ，按 cid 触发 barrier              |
| 托管职责 | GPU 全托管：队列、软件缓存、一致性   | CPU 托管 SSD 控制面与核数；GPU 托管「读什么」；无软件缓存                | CPU 托管完成处理与调度；队列放置可调（SQ GPU/CQ CPU） |

三方对比看清了机制线的谱系。BaM 把控制面全搬上 GPU，代价是 SM 与等待；CAM 把控制面搬回 CPU 用户态，SM 全空，代价是提交路径变两级（GPU 写元数据、CPU 发命令），这正是 CoPilotIO 论文 §2.2 对 CAM 的批评点；CoPilotIO 折中：提交保住在 GPU（SQ 留显存，无中转），完成处理交回 CPU（CQ 进主机内存），等待用硬件屏障挂起而不是软件阻塞点。

等待的实现是三者的分水岭。BaM 同步自旋；CAM 用「显式同步拍 + 跨迭代流水」把等待错位到计算背后，靠的是负载可预知的批式假设；CoPilotIO 用 cuda::barrier 挂起 warp，不依赖批式假设，但要 CPU 核数兜底。另一个常被忽略的差异是缓存：BaM 有 HBM 软件缓存与替换策略，CAM 完全没有缓存层（应用指定目的缓冲，语义更像 GDS 的直写），CoPilotIO 的公开基准同样不含缓存。CAM 在 GNN 场景回避了这个问题（特征每批只读一次），这既是它的负载假设，也是它对 BaM 通用性的取舍。

与研究地图（[04_gpu-ssd-research-map.md](../04_gpu-ssd-research-map.md) §二机制线条目，本笔记成文时为引用级描述）对照：本笔记证实了「GPU 发起、CPU 托管 SSD 管理与批处理调度、同步风格 API、开源 RC4ML/CAM」全部成立，并补充了地图无法承载的细节：批处理调度实为静态线程池加核数调整（无复杂调度器）、GPU 线程在同步拍仍会阻塞、对照 GIDS 时双方缓存均被关闭。

## 七、开源实现核对

论文结论节给出的开源地址：<https://github.com/RC4ML/CAM> （§VI，文字层核验）。研究地图同一地址。本笔记只基于 PDF，未访问仓库。

按论文叙述，仓库若与论文一致，应能找到：SPDK 线程池与每盘一个 queue pair 的实现；GDRCopy 加 `nvidia_p2p_get_pages` 的直传路径；四个同步内存区与 leading thread 逻辑；`prefetch`/`prefetch_synchronize` 的 GPU 侧等待实现（忙等与否、第四区传播方式）；动态核数调整的判据代码。这五项里任何一项的缺失或变形，都会改变上文机制的采信范围，已列入待核清单。CoPilotIO 深拆里「论文与公开仓库五点差距」的前车之鉴在此同样适用。

## 疑点与待核清单

- [ ] RC4ML/CAM 仓库可达性与内容核对：五项机制代码（SPDK 线程池、直传路径、四区同步、`prefetch_synchronize` 等待实现、动态核数调整）与论文叙述逐条对账。
- [ ] 第四区完成信号的 CPU 到 GPU 传播机制（GDRCopy 反向写还是 GPU 零拷贝读），仓库与邮件/作者页均未写明。
- [ ] IGB-Full 与 IGB260M 命名：对照 GIDS 原文（arXiv:2506.16384）确认其实验数据集到底是哪个变体。
- [ ] SPDK sort 在 4 Billion/8 Billion OOM 的原因（16-32 GB 数据、768 GB 内存），仓库的 SPDK sort 基线实现是否分配了 pinned 显存或受限缓冲。
- [ ] 摘要 1.5×（sort）与 1.84×（GEMM）的确切实验点；必要时按图上读数区间转述。
- [ ] 动态核数调整的切换判据与实现是否存在。
- [ ] 后续跟进文献未读：ANNS 直传改造（arXiv:2507.10070）、FlashANNS（研究地图引用口径），读后再补本条线的应用侧演化。
- [ ] BaM 论文与 CAM 论文对「SSD 数超过五块占满 A100 SM」的口径是否一致（CAM §I Fig 4 与 BaM 深拆 §5.3 的多盘亚线性结论并读）。

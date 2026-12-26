# AGILE：轻量异步 GPU-centric I/O 库精读

> 论文：AGILE: Lightweight and Efficient Asynchronous GPU-SSD Integration。[arXiv:2504.19365](https://arxiv.org/abs/2504.19365)（v3 2025-08-26，cs.DC），已被 SC '25 收录（2025-11-16 至 21，St. Louis，DOI 10.1145/3712285.3793778，13 页），本地 [PDF](pdf/agile.pdf)。作者 Zhuoping Yang、Jimming Zhuang、Xingzhen Chen、Peipei Zhou（Brown University），Alex K. Jones（Syracuse University）；致谢 Brown 新教师启动基金与 NSF #2213701/#2217003/#2328972/#2511145/#2536952。开源仓库 [arc-research-lab/AGILE](https://github.com/arc-research-lab/AGILE)。PDF 下载 2026-12-25。文中数字均为论文口径，本仓未复现；姊妹篇：[BaM 深拆](../03_bam-deep-dive.md)、[CoPilotIO 深拆](../05_copilotio-deep-dive.md)，引用级口径出处见[研究地图](../04_gpu-ssd-research-map.md)。

## 一、问题与负载假设

立论链条（§1）：GPU 显存追不上数据量，外置内存有两条既有路径，CPU DRAM（UVM 一类统一内存）与 SSD（GPUDirect Storage），共同点是 CPU 发起、CPU 锁可见性，计算负载频繁与主机同步（§1，引文 [48] 处的表述）。BaM 把发起权交给 GPU 线程，但论文给它定了两条既有问题：

1. 同步 I/O 卡算力。摘要原话："GPU-centric approach adopt synchronous I/O, forcing threads to stall during long communication delays"。异步化之后通信与计算在同一 GPU 线程内无法交叠，只剩运行时 warp 调度抢占这一条救济路，"which is not always effective and leaves space for further optimization opportunities"（§1）。
2. 缓存策略写死。§1 原文："BaM [48] only supports a fixed cache policy for its software cache on GPU's HBM. This limits the cache policy customization for various applications."

死锁不在 BaM 的既有问题清单里，是作者为异步路线预付的风险分析（§2.3）：共享资源（SQ 项、软件缓存行）上的锁要跨长延迟持有，异步模型下多线程多请求并发就容易构成循环等待（§2.3.1、§2.3.2）；另有两类性能退化风险，SQ 门铃寄存器必须串行更新（并发写会产生不一致的 SQ tail，§2.3.3），以及完成集中在极少数 CQ 里，"a maximum of 128 queue pairs in Samsung 980 PRO NVMe SSD [57]"，海量线程挤少量队列会造成轮询瓶颈（§2.3.3）。

负载假设（§1、§4）：训练大模型参数与词表超出显存、推荐系统 DLRM 的 embedding 取数、图分析数十亿边。隐含前提有三条：计算与通信能按线程粒度交错（thread-level overlap 主张）；每 epoch 工作集能被缓存容纳（DLRM 默认缓存 2GB，Fig 10 显示 64MB 是异步模式的门槛）；每盘能吃下大量并发请求（Fig 5 约 3K 并发请求/盘后饱和）。

## 二、机制拆解

### 2.1 架构底座与 BaM 同源

Figure 2（§3.1）：admin 队列在 CPU DRAM，IO 队列与软件缓存在 GPU 显存（论文通篇称 GPU HBM），GPU 侧有 AGILE CTRL、Service、Share-Table 三个组件。建立方式照抄 BaM 家族：GDRCopy [42] 内核模块加 ioctl `nvidia_p2p` 把页放内核空间、用户态经映射表换物理地址；SSD 的 PCIe BAR 经 mmap 暴露，门铃寄存器用 `cudaHostRegister` 加 `cudaHostRegisterIoMemory` 标志注册进 CUDA 地址空间；GPU 线程直接往显存里的 SQ 填命令、敲门铃，SSD 取命令、把完成写回显存里的 CQ（§3.1）。初始化需要 CPU 介入，"must be performed at the beginning of the program using AGILE"（§3.1），此后运行期 CPU 不参与。

API 三件（§3.1、§3.5 Listing 1）：`prefetch(src, c)` 把 SSD 数据异步拉进软件缓存；`async_issue(src, dst)` 对齐 CUDA 的 `cuda::memcpy_async` [39] 与 `cp.async` [36]，但 src/dst 都可以是 SSD 地址或用户 GPU buffer，返回一个 barrier 供线程确认传输完成；数组式同步 API 把 SSD 看成二维数组（第一维盘号、第二维数据位置），缓存命中与否由库自动处理。CUDA 原生异步 API 只能在 global 与 shared/pinned host 之间搬运，且 shared memory 有容量上限（A100 每 SM 164 KB，§2.2），这是 async_issue 放宽 src/dst 的动机。

### 2.2 异步化：完成处理从应用线程剥离给服务内核

核心是一个常驻 GPU 的轻量服务内核："a lightweight kernel running in the background on the GPU to keep checking completion queue entries (CQE) for all the registered NVMe CQs in a non-blocking fashion"（§3.2）。应用线程发完命令即走，完成检测、SQ 锁释放全部由服务内核代办。

CQ 轮询做成 warp 协作式（§3.2.2，Algorithm 1）：一个 warp 负责一个 CQ，32 个 lane 各查 32 项窗口中的一个 CQE，比对 phase 位并置 mask 位；mask 全置位才算窗口处理完，此时更新 CQ doorbell 通知 SSD、复位 mask 进入下一窗口。服务只动用少量 warp 轮转全部 CQ："AGILE uses only a small number of warps for CQ polling and rotates across all registered CQs in a round-robin fashion"（§3.2.2）。warp 协作的好处论文给了机制解释："minimizing the divergence across threads in a warp because all threads operate on physically contiguous CQEs and follow the same polling logic"（§3.2.2）。服务内核自身的寄存器开销是 37/线程（§4.6）。

SQ 提交做三态序列化（§3.3.1，Algorithm 2）：EMPTY、UPDATED、ISSUE'D。线程拿锁后移动 tail、更新门铃，命令状态从 UPDATED 推进到 ISSUE'D；门铃只由持锁者更新，回应 §2.3.3 的并发写门铃问题。

### 2.3 死锁怎么消：锁移交加 barrier

§2.3.1 与 Figure 1 把死锁机制摆清楚：BaM 式纪律下，SQ 项的锁从发令一直持到「线程自己查 CQ 确认完成」才释放。Fig 1 的例子里线程 1、2 各占一个 SQ 项，队列被填满，两个线程都要再取一个项才能走到 wait(a)（③ 处）去查完成并释放手里的锁，项的释放权全在等待者自己手上，循环等待成立；线程数更大时同理，"many threads will request multiple operands in line 3, hence, filling the queue prior to anyone reaching ③"（§2.3.1）。

AGILE 的消法（§3.2.1，Figure 3）：线程成功拿到 SQ 锁就直接入队；队满时把锁移交给服务内核，换回一个代表事务状态的 barrier（lock-a）；服务收到完成即释放 SQ 项并清锁通知线程；线程到 wait 点时只等服务清 lock-a。锁的释放权从「发起线程自己查完成」移交给「持续消费 CQ 的服务」，等待者手里只剩一把轻量锁。命令标识用 NVMe 16-bit cid 做批内唯一（§3.2.1）。另有一个编译期调试选项（§3.5，Listing 1 第 6 行 AgileLockChain）：每线程把已获锁记成链表，取锁失败时扫描自身锁链检查目标锁的依赖链，发现循环依赖即报告死锁。

软件缓存一侧的死锁（§2.3.2：一个 kernel 要多个操作数、散在不同缓存行，防冗余的原子性与防驱逐约束叠加成循环等待）由 §3.4 的缓存状态机处理：命中但行处于 BUSY 时线程同步等待或挂到链表上（case c），驱逐遇到 BUSY 行则不可驱逐、交给用户策略决定等待或换线（case d），配合 Share Table 的指针共享消除重复缓冲（见 2.4）。

### 2.4 HBM 软件缓存怎么省开销

四态缓存行（§3.4）：INVALID、BUSY、READY、MODIFIED，对应四种情形：命中且有效（READY 直取）；失效且无驱逐（INVALID 发 NVMe 命令、置 BUSY）；命中但无效（BUSY，等或挂链）；失效且需驱逐（READY 直接重置，MODIFIED 先回写再置 BUSY，BUSY 不可驱逐）。缓存行对齐 SSD 4KB 粒度（§2.3.3）。策略用 CRTP 编译期多态，免虚函数，用户可自带策略（§3.5，Listing 1 第 1、2 行）。

省开销的三个手法：

1. 合并前移。两级去冗余（§3.3.2）：第一级在 warp 层用 warp primitives 查重，第二级由软件缓存过滤。刻意把 warp 级合并放在进缓存之前，理由是共享缓存的原子操作本身就贵："accessing the shared software cache requires atomic operations, which creates critical sections and serializes execution"（§3.3.2），临界区带来 stall 与 warp divergence。注意 `async_issue` 不做 warp 级合并，同 warp 各线程请求同一数据也各得一份拷贝，冗余只靠缓存层过滤，论文把 warp 级优化交给用户。
2. Share Table 指针共享（§3.4.1）。用户 buffer 可纳入缓存层级，Share Table 记录所有权与数据来源指针，后续线程请求同源数据时直接返回既有指针并抬引用计数，所有线程经指针访问同一物理区域，"eliminates redundant data duplication and avoids extra copies between threads"；一致性协议借 MESI [56] 改造，改动态由原 owner 在他人用完后向 GPU 显存的 L2 缓存行传播。Share Table 启用时在缓存层级中享有最高优先级。
3. 轮询卸载换寄存器（§4.6）。应用 kernel 不再内联 CQ 轮询逻辑，寄存器压力随之下降，"This improvement stems from the efficient implementation of AGILE and the offloading of the CQ polling logic to the dedicated AGILE service kernel, which alleviates pressure on application kernels"（§4.6）。

一处待明确的语义：wait 点的 barrier 本质是一把由服务清除的锁（lock-a，§3.2.1），论文未写硬件挂起；等待 warp 是否自旋要查开源仓库（第五节）。

## 三、实验与数字

### 3.1 实验设置（§4.1，逐一转录）

| 项     | 配置                                                                                               |
| ------ | -------------------------------------------------------------------------------------------------- |
| 服务器 | Dell R750，Ubuntu 20.04                                                                            |
| GPU    | Nvidia RTX 5000 Ada（PCIe Gen4 x16；NVIDIA 产品页口径为 GDDR6 显存，论文通篇写 GPU HBM，见第五节） |
| SSD    | 1 块 Dell Ent NVMe AGN MU AIC 1.6TB + 2 块 Samsung 990 PRO 1TB，各走 PCIe Gen4 x4                  |
| 软件   | Nvidia Driver 550.54，CUDA 12.8，Linux 5.4.0.200-generic（魔改内核驱动在此版本测试）               |

对照物只有 BaM（作者在其测试床上实现的口径），无 CAM、CoPilotIO、GDS。DLRM 实验统一参数（§4.4）：clock 替换缓存策略、缓存 2GB、128 个 queue pair、每队列深度 256；BaM 与 AGILE sync 同语义（同 epoch 内取数并计算，即同步口径），AGILE async 预取下一 epoch 换重叠；Criteo 1TB Click Logs 数据集、分类特征词表用前三天数据构建、cuBLAS 做矩阵乘、batch 2048、epoch 10,000。三个模型配置：Config-1（bottom MLP 512-512-512 三个矩阵乘 + top MLP 1024-1024-1024 三层）、Config-2（bottom/top 各减成一个矩阵乘，更轻计算）、Config-3（矩阵乘重复六次，更重计算）。

### 3.2 关键数字（全部论文口径，标注自比/横比）

| 数字                   | 出处           | 口径                                                                                                                                                                                                                                                                                                                |
| ---------------------- | -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1.88×，计算-通信重叠   | §4.2 Figure 4  | 自比：AGILE async 对 AGILE sync。微基准：1024 线程一个 block 发 64 条 NVMe 命令，CTC 从 0 扫到 2；峰值出现在 CTC 约 0.9，恰在 Eq 1 理想值（1+CTC，CTC 小于 1 时）2.0 之下，论文解释 prefetch 与 issuing 逻辑无法被完全隐藏（§4.2）                                                                                  |
| 1.75×，DLRM 对 BaM     | §4.4 Figure 8  | 横比：AGILE async 对 BaM，batch 16 处峰值（Config 未注明，按上下文推断 Config-1）。正文："AGILE sync mode shows stable gains over BaM with speedup from 1.18× to 1.30×. AGILE async also consistently outperforms sync across all batch sizes and reaches the peak speedup to 1.75× at a batch size of 16."（§4.4） |
| 3.12×，软件缓存开销降  | 摘要与结论 §6  | 横比组件开销：对 BaM。正文 §4.5 给的是 3.17×（SpMV K 图），摘要与结论写 3.12×，两处不一致（第五节第 1 条）                                                                                                                                                                                                          |
| 2.85×，NVMe I/O 开销降 | §4.5 Figure 11 | 横比组件开销：SpMV K 图的 I/O API 开销，对 BaM                                                                                                                                                                                                                                                                      |
| 1.32×，寄存器降        | §4.6 Figure 12 | 横比资源指标：SpMV 每线程寄存器 BaM 74 对 AGILE 56                                                                                                                                                                                                                                                                  |

其余实验数字：

- 多盘扩展性（§4.3 Figures 5/6，自比，无对照系统）：4KB 随机读 1/2/3 盘分别饱和在 3.7/7.4/11.1 GB/s（约 3K 并发请求/盘后），写 2.2/4.4/6.7 GB/s；请求按盘号交错分发（请求 0,2,4 进 SSD1，1,3,5 进 SSD2）。盘间近似线性，但只测到 3 盘。
- DLRM 三配置（§4.4 Figure 7，横比 BaM）：sync 1.30/1.39/1.27，async 1.48/1.63/1.32（Config-1/2/3，batch 2048）。注意 async 对 sync 的增益随计算加重而收窄（Config-3 只差 0.05）。
- 队列对敏感性（§4.4 Figure 9，横比 BaM，Config-1 batch 2048，QP 从 1 扫到 16）：单 QP 时 async 只比 sync 好一点，"When only one queue pair is used, the AGILE async mode provides only marginal speedup over the AGILE sync mode"（§4.4，图内读数两者约 1.33 与 1.32 持平）；QP 增多后 async 拉开（图内读数升至约 1.44 至 1.46）。机制解释：SQE 太少装不下一个 epoch 的请求，prefetch 阶段等服务回收 SQE，异步退化成同步行为。
- 缓存容量敏感性（§4.4 Figure 10，横比 BaM，Config-1 batch 2048，1MB 扫到 2GB）：正文称 sync 全尺寸优于 BaM、峰值 1.48× 在 256MB；async 小缓存时同时落后 BaM 与 sync，约 64MB 后超过 sync。机制解释：缓存太小，prefetch 既要等新缓存线又要驱逐下一 epoch 要用的数据，计算期被迫补发 NVMe 命令；论文随后给出一条重要让步："These results indicate that the asynchronous mode does not always outperform the synchronous one because an improper software cache size will cause stalls and introduce extra NVMe commands."（§4.4）。图内 1 至 8MB 区间 async 读数 0.95/1.04/1.09，即小缓存下 async 比 BaM 还慢；128 至 512MB 区间出现 1.56/1.63/1.73 读数，与正文两句口径都对不齐，列入第五节。
- 图应用 API 开销（§4.5 Figure 11，横比组件开销，对 BaM）：BFS 与 SpMV，GAP Benchmark Suite 生成 uniform random（U）与 Kronecker（K）图，CSR 存储，不做任何应用层优化，差异全部归因基础设施（API 开销、缓存访问、请求发起与完成轮询）。三步法隔离组件：纯 kernel（数据预存显存）、全运行时（含传输与缓存与 NVMe）、只缓存（全数据预载缓存、运行期零 NVMe）。结果：缓存开销降 BFS-U 2.27×、BFS-K 1.93×、SpMV-U 2.11×、SpMV-K 3.17×；I/O API 开销降 BFS-U 1.16×、BFS-K 1.86×、SpMV-U 1.06×、SpMV-K 2.85×。全文未给图应用的端到端加速比；Figure 11 为对数轴（0.5 至 128×），两系统的 I/O API 开销都高达 kernel 时间的几十倍量级（图内读数）。图规模与盘数未写明。
- 寄存器（§4.6 Figure 12，横比资源指标）：kernel 代码两边一致（"both BaM and AGILE use identical kernel implementations for fair comparison"），不限制寄存器使用。Vector Mean 56 对 54（1.04×）、BFS 56 对 46（1.22×）、SpMV 74 对 56（1.32×）。正文："Compared to BaM, AGILE achieves a reduction in per-thread register by 1.04×, 1.22×, and 1.32× in Vector Mean, BFS, and SpMV kernels, respectively."（§4.6）服务内核 "consumes 37 registers per thread and can assist multiple CUDA kernels simultaneously"（§4.6）。

## 四、归因拆解

五个摘要数字的兑现位置：1.88× 在 §4.2 微基准（自比）；1.75× 在 §4.4 Figure 8 batch 16（横比 BaM）；3.12× 与 2.85× 在 §4.5 Figure 11（横比组件开销，正文实为 3.17× 与 2.85×）；1.32× 在 §4.6 Figure 12（横比寄存器数）。五个数里只有 1.75× 是端到端应用加速，3.12×/2.85× 是开销组件之比，1.88× 是自比微基准，1.32× 是资源指标。

收益来源拆三层，数字各归各层：

1. 基础设施重构（不依赖异步语义）。AGILE sync 模式没有任何重叠，却已横比 BaM 拿到 1.18 至 1.48×（Figure 8/9/10 正文与图）；图应用的缓存开销降 2.11 至 3.17×、I/O API 开销降 1.06 至 2.85× 也与异步无关，测的是缓存路径与 API 实现。这一层的内容：完成处理与锁释放卸载到服务内核、SQ 三态序列化、合并前移到 warp 层避开缓存原子临界区、Share Table 指针共享、CRTP 策略定制。
2. 异步重叠（叠加在第 1 层之上）。自比口径下异步乘数有限且受资源约束：DLRM 三配置上 async 对 sync 只有 1.14/1.17/1.04（Figure 7 读数相除，本仓复算）；batch 16 处 async 1.75 对同图 sync 读数约 1.26 至 1.30，异步自身乘数约 1.35 至 1.39（本仓复算）；微基准把 CTC 调到最有利的 0.9 才冲到 1.88。约束条件论文自己给全了：CTC 偏离 0.9 就回落（§4.2）、缓存小于约 64MB 时 async 反而比 BaM 慢（Figure 10）、单 QP 时 async 退化成同步行为（Figure 9）。
3. 寄存器节省（与异步语义无关）。1.32× 的归因是轮询逻辑卸载出应用 kernel（§4.6），属第 1 层的伴生收益。

所以「收益主要来自异步化本身还是缓存改进还是别的」的答案：大头来自第三种，即把完成处理、锁管理、门铃序列化从应用线程剥离给服务内核的架构重构，加上软件缓存路径重设计；这层在完全不重叠的 sync 模式里就兑现了 DLRM 的大部分增益。缓存改进与异步重叠各占其余部分，异步的独立贡献在 DLRM 上限约 1.04 至 1.39 乘数，需要 CTC 适中、缓存不小于工作集、QP 充足三个条件同时成立；摘要把三层打包进一句 "improving performance by up to 1.88× across workloads"，引用时要拆开。

对照物判定：BaM 是已发表系统，但此处为作者移植实现口径（同步语义、同缓存策略与容量、同队列配置），不是上游 BaM 论文的 A100 加 Optane 测试床数字，公平性风险在复现保真度而非基线自设；与 [GORIO 精读](03-gorio-remote-gpu-io.md)那种自构阻塞基线性质不同。参照系缺失的是同代竞争方案：CAM（ICDE 2025）与 CoPilotIO（OSDI 2026）都做 CPU 协同，GDS 是产业路径，本文一概未比。CoPilotIO 论文的第三方口径可作旁参（其测试床 A100/H800 加四块 990 Pro 上：纯 IO 延迟 AGILE 38.77 µs 对 BaM 47.72、DLRM 对 AGILE 1.41×、四盘场景 AGILE 留 32 个 SM 纯轮询，均为第三方口径，跨硬件不互证，见 [CoPilotIO 深拆](../05_copilotio-deep-dive.md)）。

## 五、口径与疑点

摘要与正文、图与文的出入逐条列，共十三条：

1. 摘要与结论写 3.12×，正文 §4.5 同一实验同一指标写 3.17×："For SpMV, AGILE achieves even greater reductions – 2.11× and 3.17× in software cache overhead, and 1.06× and 2.85× in I/O API overhead on U-graph and K-graph, respectively."（§4.5）。两处取其一必须注明另一处存在。
2. Figure 10 文图对不齐。正文两句：sync 峰值 1.48× 在 256MB；async 约 64MB 后超过 sync。图内柱标在 128 至 512MB 区间出现 1.56/1.63/1.73，按柱序配对则 sync 峰应是 1.73 且 async 未见超过 sync，与两句正文都矛盾；柱标配对从文本层无法唯一还原，需回原图复核。
3. 1.88× 的基线身份摘要未披露。§4.2 的对照是 AGILE 自身 sync 模式（1024 线程一个 block 发 64 条命令的微基准），摘要与结论的表述（"improving performance by up to 1.88× across workloads"、"achieves up to 1.88× reduction in execution time by hiding data transfer with computation"）都读起来像通用成绩。引用必须写明自比。
4. 寄存器基线错位。BaM 论文自报 BFS 寄存器 28 对 112（基线对 BaM，见 [BaM 深拆](../03_bam-deep-dive.md)第五节）；本文测得 BaM 的 BFS 是 56。1.32× 是本文自测口径下的 74 对 56（SpMV），不能与 BaM 论文的 28 对 112 混用。
5. 硬件术语与实机不符。论文通篇写 GPU HBM，评估卡 RTX 5000 Ada 按 NVIDIA 产品页是 GDDR6；且属工作站卡，而 BaM 仓库要求 Tesla 级 GPU 才能暴露全量显存给 P2P。这既是疑点也是一个正面信息：该路线可在非数据中心卡上跑通，代价是绝对带宽口径（3 盘 11.1 GB/s 读）与 BaM 论文（10 盘 Optane）不可比。
6. 盘数缺失。§4.2 微基准、§4.4 DLRM、§4.5 图应用都没写用几块盘，只有 §4.3 写明 3 块且为混型号（Dell 1.6TB AIC 加两块 990 PRO 1TB）。
7. 图应用无端到端数字。只报 cache API 与 I/O API 两个组件开销比；Figure 11 对数轴显示两系统的 I/O API 开销都是 kernel 时间的几十倍量级，2.85× 是两个大数之比；且收益不均匀，SpMV-U 的 I/O API 只降 1.06×。把它当应用加速比引用会失真。
8. 无第三方对照。CAM、CoPilotIO、GDS 全部缺席，BaM 是唯一对照且为作者复现口径。
9. 敏感性有洞。盘数只到 3（BaM 的多盘亚线性在 10 盘口径才显现，本文无法判定是否修复）；QP 扫描 1 至 16，而默认配置是 128 QP；缓存扫描下限 1MB；队列深度无独立扫描；epoch 工作集大小未报，Figure 10 的 64MB 门槛只是间接证据。全部实验无重复次数与方差说明。
10. first 主张按时间口径理解。"To the best of our knowledge, AGILE is the first GPU-centric asynchronous I/O model."（§1 贡献列表）BaM 论文已把异步写回列为未来工作，CAM（ICDE 2025）同年做 CPU 托管批处理；主张成立于 2025-04 首贴时点。
11. `async_issue` 不做 warp 级合并（§3.3.2，各线程自得一份拷贝），细粒度同址访问下命令量可能放大，代价未量化。
12. async 模式的 prefetch 粒度是「下一 epoch」（§4.4），该设计依赖 epoch 工作集可被缓存容纳；工作集规模未报。
13. 与第三方刻画矛盾。本文自述轮询只占 "a small number of warps"（§3.2.2），CoPilotIO 论文 §3 口径是四盘场景留 32 个 SM 纯轮询（A100 108 SM）；CoPilotIO 还报 GoFS 上 AGILE 运行时错误、FlashMoE 负载不支持，本文无对应说明。版本与配置差异可能解释，待双方仓库对齐。

## 六、与机制线的位置

机制线序列（[研究地图](../04_gpu-ssd-research-map.md)）：BaM 发起权进 GPU（同步自旋），AGILE 把等待与完成处理从应用线程剥离但留在 GPU，CAM 托管回 CPU，CoPilotIO 完成轮询回 CPU，GORIO 上远端。地图§二机制线的 AGILE 条目此前是摘要口径，本篇将其升为全文精读口径。

对 [BaM 深拆](../03_bam-deep-dive.md)第七节五条局限的对应修复，逐条判定：

| BaM 局限                                                    | AGILE 的对应动作                                                                                          | 修复判定                                                                                   |
| ----------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| 写路径不重叠（vectorAdd 写密集 1.51× 慢，异步写回留作未来） | API 层给出 `asyncWrite` 与 `async_issue` 写方向（Listing 1 第 15 行，§3.1），写命令发出后 buffer 即可他用 | 只到 API 层。全文没有对 BaM 的写重叠对比实验，§4.3 写带宽数字是 AGILE 自身扩展性，未兑现   |
| 一致性开销（second-read 排序屏障）                            | 全文未讨论完成乱序与写序问题；Share Table 处理的是用户 buffer 级数据竞争（§3.4.1），不覆盖 GPUDirect 写序 | 未回应。AGILE 是否同样需要 second-read，论文没有说                                         |
| 多盘亚线性（10 盘口径启动开销占比变大）                     | §4.3 测到 3 盘线性（读 3.7/7.4/11.1 GB/s，写 2.2/4.4/6.7 GB/s）                                           | 未进大数目区间，不能判定                                                                   |
| 负载形状敏感（短邻接表 BFS frontier 太小）                  | 未讨论；BFS 在本文只作 API 开销基准（§4.5）                                                               | 未回应                                                                                     |
| 寄存器占用（BFS 28→112）                                    | §4.6 直接对应：轮询卸载到服务内核，SpMV 74→56（1.32×）、BFS 56→46（1.22×）、Vector Mean 56→54（1.04×）    | 修复主张成立，但基线是本文自测的 BaM 寄存器数，与 BaM 论文的 112 相差一倍（第五节第 4 条） |

与 [CoPilotIO](../05_copilotio-deep-dive.md) 的异同，同题异解：两者都针对「发起线程被 I/O 等待拖住」。AGILE 全 GPU 内闭环，服务内核在 GPU 上轮询 CQ、释放锁，CPU 只在初始化介入，运行期零 CPU 参与；CoPilotIO 把 CQ 挪进主机内存、完成处理交 CPU 副驾驶，等待 warp 用硬件屏障挂起，CPU 核不足时自适应切绑。两处实质差别：其一，等待语义，AGILE 的 barrier 是一把由服务清除的软件锁（§3.2.1），CoPilotIO 论文口径下 AGILE 应用 warp 在 wait 处轮软件锁标志，硬件挂起是 CoPilotIO 自己的方案；其二，轮询流量的落点，AGILE 的 CQ 留显存，轮询仍占显存带宽（CoPilotIO 三类停顿里的 inter-SM 一项在 AGILE 架构下依然存在），CoPilotIO 把这部分流量移出显存。代价函数也不同：AGILE 花 GPU 上的少量 warp，CoPilotIO 花主机核（小 IO 高速率时需要 64 核以上，CoPilotIO §3 口径）。

## 疑点与待核清单

- [ ] Figure 10 柱标归属复核：sync/async 各柱数值逐一确认，裁决正文「sync 峰 1.48×@256MB」「async 过约 64MB 超 sync」与图内 1.56/1.63/1.73 的矛盾
- [ ] 3.12×（摘要/结论）与 3.17×（§4.5）的出入原因，可对照 arXiv v1/v2 判断是否中途改数
- [ ] 服务内核资源占用（warp 数、SM 占用、调度策略）论文未给，开源仓库 arc-research-lab/AGILE 待核；与 CoPilotIO 的「32 SM」第三方口径对齐
- [ ] wait()/barrier 实现：软件锁自旋还是硬件挂起，待仓库核对
- [ ] §4.2 微基准、§4.4 DLRM、§4.5 图应用的盘数与图规模（顶点/边数）补齐
- [ ] BaM 对照组的实现来源（上游 ZaidQureshi/bam 改造还是作者重写）与参数对齐细节
- [ ] RTX 5000 Ada 显存类型（GDDR6）与论文「GPU HBM」表述的差异，及其对缓存带宽结论移植性的影响
- [ ] `async_issue` 无 warp 级合并的命令放大代价，仓库或后续版本是否补充量化
- [ ] 写重叠：asyncWrite 存在但无对 BaM 的写重叠实验，BaM 局限 1 是否真正修复待后续工作验证
- [x] 地图§二机制线 AGILE 条目的摘要数字口径回写（2026-12-25 完成：地图条目不复述数字，逐条核对见本篇 §3.2 与 §四——1.88× 已注自比，3.12×/3.17× 已双注）

# 别让 GPU 的线程等磁盘：GPU 发起存储 I/O 六系统精读

> 本文是 GPU 发起存储 I/O 演进线上六个系统（BaM、AGILE、CAM、CoPilotIO、GORIO、uGDS，2023→2026）的精读，基于本仓两篇深拆（BaM、CoPilotIO）与四篇全文精读（AGILE、CAM、GORIO、uGDS，2026-12-25，笔记见 [references/](references/)）；谱系与引用级信息见 [研究地图](04_gpu-ssd-research-map.md)，本文则是研究地图的补充：逐系统归因、口径核对与选型。全部数字为论文口径；AGILE/CAM/GORIO/uGDS 四篇的关键数字经 pdftotext 文本层二次核对。GORIO 为 6 页 WIP 技术报告（作者自标，未定稿），其结论按此折扣。

## 结论先行

从 BaM 到 uGDS 的六个系统回答同一个问题：GPU 发起存储 I/O 之后，这条 I/O 的控制面怎么搭。任何一版设计都要回答四个正交的决策：**命令由谁发起**（发起权）、**提交后的线程怎么等**（等待策略）、**完成事件由谁处理**（完成处理）、**数据走哪条路径**（路径范围）。四个决策张成一块四维空间，六个系统各是其中一个点：读出每个点在四个维度上的坐标，它卖的是什么、真正的收益来自哪里，就都能定位。

主要判断：

1. **数据面早已触顶，六个系统的全部创新都在控制面**。CAM 裸盘吞吐与 BaM/SPDK 打平（12 盘 4KB 读约 20-21 GB/s，顶着 PCIe 实测峰值）；AGILE 连关闭异步的 sync 模式横比 BaM 都已拿 1.18-1.48×；uGDS 的大块顺序数据面与官方 GDS 等价（同步 16-MiB 直读 GDS 5.78 对 uGDS 5.54 GiB/s，0.96×）。谁也没有更快的搬运，差别全在「谁来发起、谁等、谁处理完成」。
2. **「不占计算核」是五家共识，实现分五派**：常驻服务内核（AGILE）、CPU 持久线程池（CAM）、CPU 副驾驶 + cuda::barrier 硬件挂起（CoPilotIO）、CPU 传输代理（GORIO）、用户态轮询可选 MSI-X 中断（uGDS）。BaM 的发起线程自旋是其余五家都要解决的问题。
3. **「异步化」本身的独立收益比标题小得多**：AGILE 对自身 sync 模式只拿 1.04-1.39×，且受三重资源约束（缓存小于约 64MB 时 async 反而比 BaM 慢；单 QP 时退化成同步；计算：IO 比偏离 0.9 即回落）；CAM 的 GPU 线程仍会阻塞，靠双缓冲软件流水把等待藏进计算背后，前提是下一批 LBA 可预知。
4. **摘要数字全部需要核对后再引用，四篇新精读无一例外**：AGILE 五个摘要数字只有一个是端到端应用加速（另四个是自比微基准、组件比与资源指标，且 1.88× 的基线身份摘要未披露）；CAM 摘要三个倍数无法逐图对齐；GORIO 两个倍数的对照物全部自设；uGDS 的 12.12×/30.69× 主因是 GDS 首次调用的固定开销（剔除首批后缩到 1.28-1.74×）。
5. **对照物公平性是全线弱点**：AGILE 与 CoPilotIO 都用自移植的 BaM（两套 BaM 数字相差一倍，不可混用）；CAM 对 GIDS 的 1.84× 是在关闭对方缓存主机制下测的；GORIO 的对手是作者自移植 SPDK 版 GustANN 与自构的阻塞退化路径；uGDS 对照的 GDS 1.9.0.20 是老版本。没有一篇给出上游完整公平对照。

## 一、核心问题：GPU 直发之后，等在 GPU 里

GPU kernel 直发 NVMe 命令后，数据就绪要等几十微秒，比 GPU 计算节拍慢约四个数量级。数据不到，消费它的线程就得停，这个停等来自数据依赖，躲不开；设计上能改的是等待怎么组织：谁等、怎么等、完成事件由谁处理。选法不同，GPU 留下的算力和 CPU 侧的付出就不同。

![时间尺度错配的量级示意（数字为论文口径：NVMe 随机读约 15µs、GPU 节拍约 1ns）：同一段墙钟时间里，GPU 本可打出一万五千个计算节拍，却只能等一次盘访问完成；发起线程原地自旋，SM 被占死](img/gss-04-timescale.png)

BaM 的贡献是让 GPU 绕过 CPU 直接发起存储访问：在命令地址只在 GPU kernel 内部可知的场景（图遍历的下一跳、注意力选中的 KV 块），绕 CPU 中转的延迟与带宽代价巨大。但直发把等待也带进了 GPU：发起线程原地自旋等 NVMe 完成，一个 SM 被占死，寄存器用量从 28 涨到 112（BFS）。BaM 之后这条线上的全部后续工作，都在解这个「等」字。

等待拆开来看，是四个互相独立的子问题：

**① 发起：命令谁来提交。**四个系统把发起权放进 GPU SM（BaM/AGILE/CoPilotIO/GORIO），绕开 CPU 中转的延迟；CAM 走 CPU 两级中转，GPU 把 LBA 写进共享内存、CPU 代发命令；uGDS 则全程 CPU。取舍在中转延迟与 GPU 侧队列管理成本之间。

**② 等待：提交后的线程怎么办。**BaM 让发起线程原地自旋，混合负载上自旋最多吃掉 87% 计算吞吐（CoPilotIO 的量化）；AGILE 提交即返回；CAM 用显式同步拍加双缓冲软件流水，把等待错位到计算背后；CoPilotIO 用 cuda::barrier 硬件挂起 warp；GORIO 拆成 split-phase 两段式。

**③ 完成：完成事件谁来发现与处理。**BaM 仍由发起线程自己轮询；AGILE 交给常驻服务内核；CAM 交给 CPU 持久线程池（N/4~N/2 核动态调）；CoPilotIO 交给 CPU 副驾驶加双 agent 切绑；GORIO 交给 CPU 传输代理；uGDS 用用户态轮询或 MSI-X 中断。轮询位置决定占 GPU 还是占 CPU、占多少。

**④ 落点与路径：数据走哪条路。**四家走本地 PCIe 直传（BaM/AGILE/CAM/CoPilotIO），uGDS 走本地裸块设备（无 POSIX 文件层），GORIO 上远端 NVMe-oF，代价是 PCIe 双跳对 RDMA 网络传输。

四个子问题正交，六个系统各是四维空间里的一个点，没有谁解完全部四个。研究地图问的「谁来等」是第二维；本文补全四维完整空间：第一维（发起权）决定能不能躲开 CPU 中转延迟，第三维（完成处理）决定省多少算力，第四维（路径范围）决定适用边界，GORIO 的远端化与 uGDS 的裸块设备就是后两维的独立展开。

## 二、六系统的机制与归因

![四个系统的控制面与数据面归属对照（依据各自论文源码与全文绘制）：GPU 与 CPU 的职责划分逐家不同，红色标出轮询/等待发生的位置，BaM 在 GPU 发起线程自旋、AGILE 在 GPU 服务内核、CAM 在 GPU 同步拍与 CPU 线程池两处、CoPilotIO 在 CPU 副驾驶轮询加 GPU barrier 挂起；数据面四家等价](img/gss-02-control-plane.png)

BaM 与 CoPilotIO 已有深拆，此处走查从简并指向深拆；AGILE、CAM、GORIO、uGDS 四篇按全文精读展开机制，最后以一张表收拢归因。

### 2.1 BaM：直发的起点，也是「等」的起点

机制三件套（详见[深拆](03_bam-deep-dive.md)）：GDRCopy 加 `nvidia_p2p` 把 SSD 的 PCIe BAR 暴露给 GPU；GPU 线程往显存里的 SQ 填 NVMe 命令、直接敲门铃寄存器，SSD 的 DMA 直写显存里的 CQ；HBM 软件缓存（四态缓存行、替换策略可定制）管热点数据。完成处理是发起线程自己：原地自旋轮询 CQ，命令完成才放行。

代价在直发的第二年起全部显形：自旋占住 SM（SSD 超过五块，A100 的全部 SM 都要喂盘）；寄存器用量 BFS 从 28 涨到 112，挤压 occupancy；写路径不重叠；多盘扩展到 10 盘口径出现启动开销主导的亚线性。归因：发起权进 GPU 的价值成立（绕开 CPU 中转），但等待与完成处理都留在了发起线程。

### 2.2 AGILE：把等待与完成剥离给常驻服务内核

![AGILE 系统架构（论文 Figure 2，arXiv:2504.19365）：NVMe 队列与软件缓存在 GPU HBM，AGILE CTRL 与 Service 服务内核常驻 GPU 处理完成，CPU 侧仅保留 admin 队列与 Host Code](img/paper-agile-fig2.png)

与 BaM 同源的底座（GDRCopy、显存 SQ/CQ、门铃注册），核心变化是一个常驻 GPU 的轻量服务内核：应用线程发完命令即走，完成检测与 SQ 锁释放全部由服务内核代办。服务内核用 warp 协作轮询全部 CQ：一个 warp 管一个 CQ、32 个 lane 各查窗口中的一项，只动用少量 warp 轮转全部队列，自身每线程仅 37 个寄存器（§3.2.2、§4.6）。

三件配套设计：其一，死锁消法：BaM 式纪律下 SQ 项的锁要从发令持到线程自己确认完成，队列填满即循环等待；AGILE 让队满时把锁移交给服务内核、换回一个 barrier，释放权从等待者转移到持续消费 CQ 的服务（§3.2.1，Figure 3）。其二，SQ 提交三态序列化（EMPTY/UPDATED/ISSUE'D），门铃只由持锁者更新（§3.3.1）。其三，软件缓存重构：warp 级合并前移到进缓存之前（避开缓存原子临界区）、Share Table 指针共享消重复拷贝、CRTP 编译期多态让用户自带替换策略（§3.3-3.4）。

归因拆三层（§4，数字全论文口径）：**基础设施重构**不依赖异步语义，sync 模式横比 BaM 已拿 1.18-1.48×，图应用的缓存开销降 2.11-3.17×；**异步重叠**是叠加项，对自身 sync 只有 1.04-1.39×，且受三重资源约束（缓存小于约 64MB 时 async 反而比 BaM 慢、单 QP 时退化成同步、计算：IO 比偏离 0.9 即回落）；**寄存器节省** 1.32× 是第一层的伴生收益（轮询逻辑移出应用 kernel）。五个摘要数字里只有 DLRM 的 1.75× 是端到端应用加速，且对照物是作者移植的 BaM（非上游测试床）。

### 2.3 CAM：控制面交回 CPU，数据面 GDRCopy 直传

![CAM 的 GPU 发起、CPU 托管 I/O 栈工作流（论文 Figure 5，ICDE 2025）：①GPU 算 LBA ②写共享内存 ③发信号 ④CPU（SPDK）提交 ⑤同步拍 ⑥CPU 通知完成 ⑦GPU 计算，数据面 SSD 直写显存](img/paper-cam-fig5.png)

GPU 保留「读什么」：应用 kernel 自己算 LBA，leading thread 把 LBA 数组、批参数、发起信号写进预分配的共享内存区。CPU 托管整个控制面：SPDK 用户态构造并提交 NVMe 命令（绕过块设备层、文件系统、page cache）、持久线程轮询完成、每盘一个 queue pair 且 I/O 路径无锁、管盘核数按上一批计算与 I/O 的时间比在 N/4~N/2 之间动态调整（§III.A-III.B）。数据面 SSD 的 DMA 直写显存（GDRCopy 加 `nvidia_p2p_get_pages` 预 pin），且 CAM 没有任何软件缓存层：应用指定目的缓冲，语义接近 GDS 的直写。

对程序员暴露的是同步两拍：`prefetch`（提交下一批，立即返回）与 `prefetch_synchronize`（等数据落地）。底层异步靠跨迭代软件流水：迭代 i 开头先同步上一批，随即发出下一批 prefetch，然后做本轮计算，批次 i 的读与批次 i+1 的采样、批次 i-1 的计算重叠（§III.B，Figure 6-7）。但 GPU 线程并没有被解放：`prefetch_synchronize` 里全部线程阻塞等 CPU 轮询线程写完成标志；CAM 把等待挪进计算已填满的流水线缝隙，等待本身还在，前提是下一批 LBA 可预知；读依赖上一轮计算结果的负载气泡无法消除（论文自认）。标题的「Batching」只是「一次 prefetch 传一个 LBA 数组」的 API 语义，不是调度器。

归因：微基准里裸盘吞吐与 BaM/SPDK 打平（12 盘 4KB 读约 20-21 GB/s，实测 PCIe 峰值 21），三个端到端实验的赢面论文每次都自己归到「I/O 与计算重叠」；GNN 上赢 GIDS 的 1.84× 是在双方都关闭 CPU 内存缓存的条件下测的，把 GIDS 拆到只剩同步直读骨架，量的是 I/O 栈差距而非系统差距。CAM 相对 CPU 中转路线（SPDK-class）另有一项独立收益：省主机内存带宽，中转路径喂饱 21 GB/s 的 SSD 流量要约 42 GB/s 内存带宽，CAM 直传后内存带宽随盘数增长平缓（§IV.J）。

### 2.4 CoPilotIO：SQ 留 GPU、CQ 交 CPU、硬件挂起

机制从三类停顿的量化起步：提交后忙等、完成事件忙等、粒度过细的反复介入，混合负载上 busy-waiting 最多吃掉 87% 计算吞吐（详见[深拆](05_copilotio-deep-dive.md)与 [OSDI 笔记](../../09_inference_system/osdi2026/references/06-copilotio-cpu-copilot-gpu-io.md)）。对策落在四处：NVMe SQ 留在显存保 GPU 直提交（无中转）；CQ 挪进主机内存，CPU 副驾驶轮询完成事件；等待的 warp 用 cuda::barrier 硬件挂起，让出 SM 而不空转；按 CQ 积压深度在 CPU/GPU 双 agent 间自适应切绑，切绑不迁移。

归因：轮询卸载与切绑让 24 个 SM 打满 25 GB/s，BaM 类方案要 72 个以上（§5.4）。引用前的折扣：摘要的「停顿降 55.5%」在正文找不到对应实验，「SM 减少 50%」与实测的约 3 倍对不齐；公开仓库与论文有五点机制差异（深拆有逐条）。与 AGILE 的分水岭有两处：等待语义（AGILE 的 barrier 是服务清除的软件锁且 CQ 轮询仍占显存带宽，CoPilotIO 硬件挂起且把轮询流量移出显存）与代价函数（AGILE 花 GPU 上的少量 warp，CoPilotIO 花主机核——小 IO 高速率时需要 64 核以上）。

### 2.5 GORIO：远端 NVMe-oF 的 split-phase（WIP）

![GORIO 架构（论文 Figure 1，arXiv:2607.04415）：GPU-owned graph execution（调度、缺页生成、恢复决策）、CPU transport proxy（请求队列批量、SPDK 提交与轮询）、Remote storage（RDMA NVMe-oF）三模块，页数据直达 GPU 页缓存](img/paper-gorio-fig1.png)

论文本身是 6 页自标 Technical Report 的 WIP 短文（NUDT，未定稿），正文约 4.5 页，实验完整度低：零消融、单数据集（SIFT1M 合成基准）单召回点、recall@10 数值全文缺失。机制本身可采信，性能主张按自设基线打折。

负载假设是图 ANNS：下一次访存地址在 GPU 上的图遍历里才确定，CPU 居中转发的远端路径恰好在负载最不规则的地方拿走搜索调度权。GPU 持有四件事：查询演化（常驻调度内核反复领活做图遍历，候选队列与终止判断 CPU 禁碰）、缺页生成（遍历步发现缺页时原子占一个请求描述符槽位）、pending 状态（缺页查询让出 block，调度内核去跑其他 ready 查询）、恢复决策（CPU 填页后置位 ready 表，GPU 按槽位逐个测试恢复）。CPU 传输代理消费描述符、经 SPDK 提交 RDMA NVMe-oF 读并轮询完成。NVMe-oF 的队列对由主机管理，GPU 驱动不了 QP，这是远端特有的约束。接口抽象因此从「NVMe 命令」退到「页级描述符加 ready 位」：跨网能力是用接口精细度换的。

归因：最大的单项收益（4.89×）来自 split-phase 调度层对阻塞退化路径的替换（对照物是作者自构的 BaM-over-NVMe-oF 阻塞版，原地忙等正是论文自己点名的退化模式）；底座替换只带来 1.31×（对照作者自移植 SPDK 版 GustANN）。最能打的配置 G-Gust（10,058 QPS）用的是 GustANN 式 CPU 侧异步调度器，全 GPU 调度版 G-ABaM 只有 5,650 QPS，内部差 1.79× 且正文零字讨论：「GPU 持有调度」的主张在与一个像样 CPU 调度器共享同一底座的对比中未被证实。

### 2.6 uGDS：CPU 路线的控制面优化

![uGDS 三路径架构（论文 Figure 1，arXiv:2610.30868）：setup 路径（特权内核一次性代办）、控制路径（用户态 libugds.so 全程处理 NVMe 命令）、数据路径（SSD 与 GPU 显存间 PCIe P2P DMA）](img/paper-ugds-fig1.png)

uGDS 是六系统里唯一把发起权留在 CPU 的。定位：绕开内核 NVMe 驱动的用户态 NVMe 栈，按 cuFile 风格语义提供同步、批量、流序三种接口（源码级移植：改前缀加重链接，非 ABI 级替换；BSD-3-Clause 开源）。架构拆三条路径：setup 路径由特权内核模块一次性代办（认领 NVMe 设备、映射 BAR、钉显存）；控制面在主机用户态，构造 SQE、建 PRP 表、MMIO 直敲 doorbell、轮询 CQE，预注册缓冲的 I/O 路径零系统调用；数据面 NVMe 与显存之间 PCIe P2P DMA 直传。完成机制用户态轮询为默认、MSI-X 中断可选（中断只当唤醒提示，CQE phase tag 是最终权威）。故障模型按生产场景补齐：在途引用计数、注册代币防 ABA、硬件超时后 QP 隔离。

归因四条（§4）：小 IO 低并发的主因素是消除每请求内核穿越（倍数随并发与块大小单调收窄到 1.20-1.38×，写带宽两边都贴 6.1 GiB/s 线速）；摘要倍数 12.12×/30.69× 的主因素是 GDS 首次调用与逐批初始化的固定开销（首批占总时间 87.7%/92.2%，剔除后缩到 1.28×-1.74× 与 8.8×/23.8×，论文自己做了消解）；单流异步是端到端收益的真来源（GDS 单流异步只保持同步带宽 40.8%、提交阻塞占墙钟 99.6%，uGDS 保持 98.9%，LMCache 的 2.63× goodput 与 TTFT 62.7% 降幅直接来自这里，SSD→buffer 2.80× 的分解证明收益在存储侧）；setup 快 63.3% 不是结构性优势（GDS 的 `cuFileDriverOpen` 拓扑发现按官方文档本可静态替换）。

适用边界的判定对选型最有用：读集在主机侧决定时（KV 恢复、checkpoint、预取管线）GPU 发起权的价值无从发挥，uGDS 的用户态收益全数可得；数据依赖的按需访问序列（图遍历、ANNS）仍是 GPU 发起系的生态位，CPU 侧轮询打满 GPU PCIe 要 64 核以上（CoPilotIO 口径），逐条按需发起 CPU 并行度撑不住。另有一个跨厂商增量：DMA-buf 统一抽象覆盖 AMD HIP（横比 hipFile 1.11-1.19×），是六家里唯一的非 CUDA 数据点。

### 2.7 归因收拢：标题机制 vs 实际收益主因素

| 系统                        | 标题机制            | 实际主收益因素                                                                                     | 证据                                      | 对照物判定                                      |
| --------------------------- | ------------------- | -------------------------------------------------------------------------------------------------- | ----------------------------------------- | ----------------------------------------------- |
| BaM（ASPLOS'23）            | GPU 直发 NVMe       | 发起权进 GPU 消掉 CPU 中转；代价是自旋占 SM 与寄存器膨胀                                           | [深拆](03_bam-deep-dive.md)               | 研究原型口径                                    |
| AGILE（arXiv 25.04，SC'25） | 轻量异步            | 服务内核架构重构（sync 模式已胜 BaM 1.18-1.48×）+ 缓存重设计；异步独立增益仅 1.04-1.39×            | §4.2-4.6、Figure 7-10                     | 作者移植 BaM（非上游测试床）                    |
| CAM（ICDE'25）              | Batching + CPU 托管 | 计算-I/O 重叠（裸吞吐与 BaM/SPDK 打平）；GPU 线程仍阻塞于 prefetch_synchronize                     | §IV 各实验                                | GIDS 被关缓存主机制；sort 未跑 BaM              |
| CoPilotIO（OSDI'26）        | CPU 副驾驶          | 轮询卸载 + 切绑不迁移（24 SM 达 BaM 级吞吐）                                                       | §5.4（[深拆](05_copilotio-deep-dive.md)） | BaM 自移植口径；摘要数字与正文有错位            |
| GORIO（arXiv 26.07，WIP）   | 远端 GPU 调度       | 未证实：最优配置用的是 CPU 侧调度器（全 GPU 版内部差 1.79×）；实证的是 split-phase 优于阻塞退化    | §5.2、Table 2                             | 对照物全自设（SPDK 移植 GustANN、自构阻塞路径） |
| uGDS（arXiv 26.10）         | GDS 替代            | 控制路径省钱（预注册缓冲零系统调用）；数据面与 GDS 等价；单流异步保持率 40.8%→98.9% 是端到端真来源 | §4.3、§4.6                                | GDS 1.9.0.20 老版本                             |

四处最容易引用错的口径：AGILE 的 1.88× 是自比微基准（对自身 sync 模式，基线身份摘要未披露），横比 BaM 的收益在 sync 模式就已兑现；CAM 赢 GIDS 的 1.84× 是关掉对方缓存主机制后的 I/O 栈差距；uGDS 的 12.12×/30.69× 含 GDS 首次调用开销，稳态口径是 1.28×-1.74×（大块）与 8.8×/23.8×（4-KiB）；GORIO 的两个倍数对照物全部自设。

## 三、口径存疑：需要逐条核对的四类模式

**四篇新精读的疑点清单没有一份是空的**（13/11/15/10 条），存疑点可以归类。以下每一条的事实部分（数字、对照物、出处）都经核对成立，定性按存疑处理：是口径问题还是有意为之，无法从论文本身裁决。

- **自比未标注，易读作横比**：AGILE 的 1.88×（对自身 sync 模式，基线身份摘要未披露）；GORIO 的 4.89×（对自构阻塞退化路径）与 1.31×（对作者自移植的 SPDK 版 GustANN）。
- **组件比易被当端到端**：AGILE 的 3.12×/2.85×（图应用的缓存与 I/O API 组件开销之比）；摘要 3.12× 与正文 §4.5 的 3.17× 同指标数值不一致。
- **含首次调用开销的端到端口径**：uGDS 的 12.12×/30.69× 主因是 GDS 首次映射延迟，剔除后另有稳态口径（论文自己给出）。
- **摘要与正文待对齐**：CAM 摘要三倍数无法逐图对齐（sort 1.5× 只能对上 POSIX 对照），SPDK 在 OOM 图上有标注而正文零字提及；AGILE Figure 10 文图三方矛盾；CoPilotIO 摘要 55.5% 无对应实验（深拆口径）。

再加上 GORIO 的类型降级（6 页自标 Technical Report 的 WIP，零消融、单数据集单召回点、recall@10 数值全文缺失）与 uGDS 的版本时效（对照 GDS 1.9.0.20，专文口径最新为 1.19.1），这条线要逐条核对的点比结论还多。引用任何一条性能主张前，先核对它的对照物与口径。

## 四、选型：四个决策定系统

![六个系统在发起权与完成处理两个决策维度上的落位（依据各自论文绘制）：横轴为发起权从 CPU 全程逐步移交 GPU，纵轴为完成处理归属，红虚线以下表示完成处理已迁往 CPU；六个系统各占一格](img/gss-03-positioning.png)

按第一节的四维走决策：

- **本地 PCIe、细粒度混合负载、不能占计算核**：CoPilotIO 的切绑设计（CPU 兜底核数是前提）；工程参照其「SQ 留 GPU、CQ 进主机、切绑不迁移」。
- **本地、批式可预知负载、要 CPU 可控运维**：CAM 的托管模式（SPDK 线程池动态调），接受 GPU 线程在同步拍上阻塞；其零软件缓存语义接近 GDS。
- **本地、要异步且缓存/QP/CTC 条件可控**：AGILE 的服务内核模式；部署前核对自己落在三重约束的哪一侧。
- **远端 NVMe-oF**：GORIO 给了方向（split-phase、CPU 传输代理）但 WIP 未定稿、对照自设，2026-12 为止没有可复用的完整开源。
- **只求 CPU 侧省事、大块顺序为主**：uGDS 或官方 GDS 新版（注意 GDS 首次调用的固定开销与版本时效，冷启动敏感场景先预热映射）。
- **负载可以改「读什么」**：那就不归这条线管：去看 KV 检索侧的系统（MFlashKV 的两层 lookahead 与 GPU 异步 I/O 的合流是地图标注的研究空白，2026-12 仍无完整开源栈）。

## 五、与 KV 检索侧的汇合及交叉引用

本线的下游是 KV 检索系统（KV 放 SSD 之后读什么，见[研究地图](04_gpu-ssd-research-map.md)第三节与 [MFlashKV 解析](../../09_inference_system/minimax_m4/mflashkv-paper.md)）：两边在 MFlashKV 汇合，机制上吸收 GPU 发起与异步，算法上让模型提前两层给出读集。与 [KV 容量问题空间精读](../../09_inference_system/osdi2026/kv-capacity-problem-space.md)的交叉：CoPilotIO 双重身份（既是 OSDI 推理选题，又是这条 I/O 机制演进线的共同一站）；本文拆的粒度浪费与 KV 检索侧 Tutti 的批量打包是同一问题在传输层的两种解法；uGDS 拆解的 GDS 首次调用开销对应的是 FAST '26 线的冷启动场景（PPC/modelFS 的 MaaS 冷启动）。

## 六、总评

贡献排序：**AGILE 的服务内核重构 ≈ CoPilotIO 的切绑 > CAM 的托管边界划分 > uGDS 的控制面分账 > GORIO 的方向探路**。六系统没有统一者，各自绑定了负载形状，这与地图「没有谁统一谁」的判断一致。本文新增的是判据：数据面触顶之后，控制面的四个决策（发起、等待、完成、范围）才是差异来源，四个决策怎么选由负载形状决定。

折扣清单：GORIO 是 WIP 短文，结论按探路对待；AGILE 的 Figure 10 文图矛盾需回原图核对；CAM 的摘要倍数未逐图对齐、数据集名混乱（IGB-Full 对 IGB260M）；uGDS 对照 GDS 为老版本且论文未提 cuFile 开源时间线；BaM 基线存在两套不可混用的寄存器数字；全线为研究原型，无生产部署声明。引用数字前先读各系统的[疑点清单](references/)。

## 源文件索引

| 系统      | 精读/深拆                                                                                                                        | 关键内容                               |
| --------- | -------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| BaM       | [深拆](03_bam-deep-dive.md)                                                                                                      | 直发链路、自旋代价、寄存器局限         |
| AGILE     | [01 笔记](references/01-agile-async-gpu-io.md)                                                                                   | 服务内核、异步三重约束、五摘要数字核对 |
| CAM       | [02 笔记](references/02-cam-gpu-initiated-cpu-managed.md)                                                                        | 控制面托管、阻塞与流水、对照公平性     |
| CoPilotIO | [深拆](05_copilotio-deep-dive.md)、[OSDI 笔记](../../09_inference_system/osdi2026/references/06-copilotio-cpu-copilot-gpu-io.md) | 三类停顿、切绑、仓库五点差异           |
| GORIO     | [03 笔记](references/03-gorio-remote-gpu-io.md)                                                                                  | WIP 判定、自设对照、内部 1.79×         |
| uGDS      | [04 笔记](references/04-ugds-gds-alternative.md)                                                                                 | 首用开销分解、控制/数据面分账、版本时效  |
| 谱系      | [研究地图](04_gpu-ssd-research-map.md)                                                                                           | 六系统谱系 + KV 检索应用全景与研究空白     |

## 参考资料

- 原文：[BaM arXiv:2203.04910](https://arxiv.org/abs/2203.04910)、[AGILE arXiv:2504.19365](https://arxiv.org/abs/2504.19365)、[CAM ICDE'25](https://wangzeke.github.io/doc/cam-ICDE25.pdf)、[CoPilotIO OSDI'26](https://www.usenix.org/conference/osdi26/presentation/chen-guanyi)、[GORIO arXiv:2607.04415](https://arxiv.org/abs/2607.04415)、[uGDS arXiv:2610.30868](https://arxiv.org/abs/2610.30868)
- 本仓：[研究地图](04_gpu-ssd-research-map.md)、[GPU 访问 SSD 的四种方式：CPU staging、GPUDirect Storage、BaM 与 MFlashKV](../../02_gpu_programming/02_cuda/22_gpu_storage_access.md)、[cuFile 专文](02_gpudirect-storage-cufile.md)、[KV 容量问题空间精读](../../09_inference_system/osdi2026/kv-capacity-problem-space.md)

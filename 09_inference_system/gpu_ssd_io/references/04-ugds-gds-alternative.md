# uGDS：第三方 GDS 替代实现精读

> arXiv:2610.30868（v2，2026-10-23，cs.DC），16 页，PDF 下载 2026-12-25（本目录 `pdf/ugds.pdf`）。作者 Jing Wei、Guanyi Chen（project leader）、Qi Chen、Chuyu Zhang、Zheng Zhou、Chutian Wang、Jian Zhang（通讯），机构 ScaleX-IO / 香港科技大学（广州），经费口径 HKUST（GZ）startup funding（§6）。仓库 `github.com/ScaleX-IO/uGDS`，BSD-3-Clause，2026-12-25 访问核实。全文性能数字均为作者自报：与官方 GDS 的全部对比是同一台机器上的自建对照（GDS 1.9.0.20，见第三节对版本口径的讨论），无第三方复现。

结论先行。[研究地图](../02_gpu-ssd-research-map.md)原先给 uGDS 只留一行，指向 [cuFile 专文](../../../03_ai_cluster_infra/06_gpudirect_async/02_gpudirect-storage-cufile.md)第五节。精读之后，这一行的三个限定词都有要修正的地方（对照表与条目已按本篇更新）。uGDS 的定位是「绕开内核 NVMe 驱动的用户态 NVMe 栈，按 cuFile 风格语义提供同步、批量、流序三种接口」，源码级兼容（改前缀、重链接）而非 ABI 级替换；它对官方 GDS 的全部优势来自控制面（每请求不进内核），数据面（PCIe P2P DMA）两边等价，大块顺序读 GDS 反而略快；摘要里的 12.12×/30.69× 是刻意含 GDS 首次批量调用惩罚的端到端口径，论文自己在 §4.3 做了剔除后的消解（1.28×–8.8×）。

## 一、问题与负载假设

论文给官方 GDS/cuFile 列了三条局限（摘要、§1）：

1. 控制路径每请求过内核。§1 的原话：每次 cuFile 调用穿过文件系统栈（VFS 和底层文件系统）、block 层、内核 NVMe 驱动，由 `nvidia-fs` 模块拦截请求的 DMA 映射，把每 4-KiB shadow page 翻译成缓存的 GPU bus address。大传输能摊掉这笔固定开销；KV-cache 卸载和索引查找这类小而延迟敏感的请求上，它成为主要成本。
2. 流序 I/O 强加全序，单流吞吐崩。cuFile 的 stream-ordered API 继承 CUDA/HIP stream 的 FIFO 语义，每条请求排在上一条之后（§1）；许多负载只需要批量粒度有序（LMCache 恢复 cached prefix 时按 chunk 读，chunk 之间无序，只有 attention kernel 在 batch 边界等）。单流上 GDS 只保住同步 16-MiB 读带宽的 40.8%，LMCache 里提交调用内的阻塞时间占墙钟 99.6%（§1，证据在 §4.6），应用只能自己开多流摊，等于替库做了调度。
3. 用户态引擎闭源。NVIDIA 只开源了 `nvidia-fs` 内核模块，实现批量提交、worker 线程、stream 集成、设备选择的 `libcufile` 只以二进制分发；应用看到卡顿（提交反压、首用惩罚）既无法归因也无法改调度（§1）。

负载假设有三层（§1、§2.1）。负载侧：AI 基础设施的 NVMe 做显存容量扩展（LLM KV-cache 卸载、向量检索、大规模分析），SSD 到 GPU 的直传路径在关键路径上，每多一微秒软件开销就是 GPU 空转。应用侧：LMCache、Mooncake 这类系统自己管 chunk 化分配池，EXT4/XFS 的文件锁和元数据序列化是纯负担（§2.1 Block-Device Semantics 段）。决策侧：发起权问题的立场表述在 §1 末，推理引擎、KV 缓存、卸载运行时都在主机上决定「搬什么、什么时候搬」，所以研究问题是「CPU 发起的 GPU 直存，能否拿到用户态收益、在多核主机上用多队列设计做出与 GPU 发起设计相当的性能，且不消耗 GPU 算力、不改应用管理数据的方式」。

## 二、机制拆解

### 与官方 cuFile/GDS 的架构对比

官方 GDS 的分层：应用 → `libcufile`（用户态，闭源二进制）→ `nvidia-fs` 内核模块 → 内核 NVMe 驱动；数据面走 NVMe→GPU 的 PCIe P2P DMA，控制面每请求进内核（§1）。uGDS 拆成三条路径（§2.1，Figure 1）：

1. Setup Path（特权内核代办，一次性）。应用经字符设备 `/dev/ugds_drv0`（open/mmap/ioctl）与内核模块 `ugds_drv.ko` 交互：认领 NVMe PCI 设备、映射 BAR0 控制器寄存器、开 bus mastering、配 64-bit DMA mask、钉 GPU 虚拟内存、可选建 MSI-X 到 eventfd 的桥（§2.1-2.2）。稳态 I/O 期间内核完全被动。
2. Control Path（主机用户态编排）。用户态库 `libugds.so` 完成整个 NVMe 命令生命周期：构造 SQE、建 PRP 表、直接 MMIO 敲 doorbell、轮询 CQE。预注册缓冲的 I/O 路径无系统调用（§2.1）。
3. Data Path（自治 P2P DMA）。payload 只在 NVMe 媒体与 GPU 显存之间走 PCIe P2P，绕开主机 DRAM、CPU cache、bounce buffer（§2.1）。

与官方路径的逐项差异：

| 维度         | 官方 GDS/cuFile                      | uGDS                                                                                                                   | 锚点           |
| ------------ | ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- | -------------- |
| 发起者       | CPU（每请求进内核）                  | CPU（用户态直发）                                                                                                      | §1/§2.1        |
| 设备所有权   | 内核 nvme 驱动持有                   | 把 NVMe endpoint 从内核 nvme 驱动 unbind，用户态独占                                                                   | §2.2           |
| 文件抽象     | POSIX fd、文件系统语义               | 裸块设备 + 块对齐偏移，无 POSIX fd                                                                                     | §2.1           |
| 内核模块角色 | `nvidia-fs` 每请求中转               | `ugds_drv.ko` 仅 setup                                                                                                 | §2.1/2.2       |
| GPU 内存注册 | `cuFileBufRegister` 钉页建 BAR 映射  | CUDA/HIP 统一为 controller-visible 页表；NVIDIA 走 p2p-memory API（64-KiB 粒度），AMD 走 HSA 导出 DMA-buf 后映射 SG 表 | §2.3，Figure 2 |
| 批量提交     | `libcufile` 内部 worker/批量（闭源） | 专用深 QP（512 项，2-MiB hugepage 保物理连续）+ 合并 doorbell                                                          | §3.2           |

### 「直通模式」的定义与实现

论文全文没有「直通模式」这个词；[研究地图](../02_gpu-ssd-research-map.md)对照表里 uGDS 行原先的「直通模式」一词，对应的实体是设备直通用户态：把目标 NVMe 从内核 nvme 驱动 unbind，应用经 `/dev/ugds_drv0` 拿到裸设备，MMIO 直写控制器寄存器（§2.2）。这是控制路径设计，不是完成方式。uGDS 的完成机制有两种（§3.4）：busy-polling 是默认，等待线程盯 CQE 的 phase tag，中间插暂停指令省总线争用；MSI-X 中断是可选项（`UGDS_INTERRUPT_MODE=1`），内核只做「异步通知垫片」，中断经 eventfd 唤醒 `ppoll()` 中的用户态线程，收完成仍走同一套用户态逻辑。中断只当唤醒提示用，CQE phase tag 是完成状态的最终权威，原因是 PCIe 写序在部分平台不成立（引文：Intel Meteor Lake VMD 的 MSI 可先于子设备的 DMA 数据到达 [11]）。中断模式当前只覆盖同步 QP，批量 CQ 恒为轮询（§3.4）。

### 队列与资源机制

队列分区（§2.2、§2.5）：QP 静态分两域，通用池并发服务同步与流序请求，一个专用深 QP 独占批量 I/O；批量引擎把多条逻辑请求合并成一次 doorbell 写摊 MMIO 成本（§3.2）。每个请求经原子 round-robin 计数器选 QP，并持有该 QP 的 mutex 直到最终 CQ 收割完成，于是 ring 下标和 doorbell 写不需要额外原子操作；代价是并发调用数接近异步 QP 数时会排队，作者自己承认这是「用 per-QP 深度换简单所有权模型」（§2.5）。

PRP 与在途上限（§2.4、§3.2）：≤8-KiB 传输直接内嵌 PRP1/PRP2；更大的要外挂 PRP 页。批量路径预映射 128 个控制器页（512 KiB，原子 bitmap 借还），上限 128 条并发多页命令、256 MiB 聚合在途数据；控制器不广告 MDTS 时保守按 128 KiB 切块（§2.4）。

流序实现（§3.3）：`cudaLaunchHostFunc()`/`hipLaunchHostFunc()` 往 stream 挂主机回调，上游 GPU 任务排干后由主机 worker 执行；回调解引用尺寸/偏移指针（支持前序 GPU kernel 动态算出的 late-binding 参数），调同一个 `do_io_internal()` 引擎同步执行并轮询 CQE。发起、等待、完成全在 CPU，GPU 上零介入（§2.1 明说「避免任何专用 GPU 计算开销」）。

故障模型（§2.6）：在途引用计数、注册代币防 ABA、硬件超时后句柄标记 wedged 并隔离 QP 与内存引用，直到外部控制器复位（如 PCIe Secondary Bus Reset）才允许带 force 标志释放；带在途 I/O 的释放请求直接 `-EBUSY`。对照 §1 对 `libnvm/ssd-gpu-dma` [12] 的批评（不追踪在途命令，缓冲可能在 SSD 仍在 DMA 时被解映射），这套是实打实的生产化补课。

### 部署成本与兼容性声明

部署要付出的（论文与仓库口径）：

- 一块盘整体让渡：NVMe endpoint 必须 unbind 出内核 nvme 驱动（§2.2），这块盘对操作系统的文件系统、页缓存、POSIX 锁同时消失。应用要么自己管 chunk 池，要么在 uGDS 之上垫用户态文件系统（论文建议 SPDK BlobFS，§2.1）。仓库 roadmap 把「POSIX 文件路径支持」列为未做的第 9 项。
- root 权限 + 出树内核模块：`ugds_drv.ko` 做的是 BAR 映射、bus mastering 这类特权操作（§2.1），分发形态与 `nvidia-fs.ko` 同类，每个内核版本要构建一次。
- 块对齐约束：传输参数满足 `device_offset mod B = 0`、`size mod B = 0`（§2.4 式 1），与 cuFile 的对齐要求同构。
- 预注册纪律：批量与流序接口强制预注册（异步生命周期所需），仅同步接口支持 64-KiB 对齐 CUDA 缓冲的 JIT pinning（§2.3）；热路径反复注册的问题与 cuFile 相同。
- AMD 侧前提：ROCm 7.0+、`CONFIG_HSA_AMD_P2P=y`、Large-BAR（仓库安装文档口径）；论文的 AMD 实验硬件型号未写明（§4.2）。

兼容性声明与实际口径的差距：§1 贡献 (5) 说的是「cuFile-style APIs with cuFile-like semantics」；仓库 README 说「GDS-compatible API，重链 `libugds.so`、把 cuFile 前缀改成 uGDS」。两处一致指向源码级移植，不是 ABI 级直接替换。[cuFile 专文](../../../03_ai_cluster_infra/06_gpudirect_async/02_gpudirect-storage-cufile.md)第五节的「cuFile 兼容的用户态开发库」措辞偏强，建议改「cuFile 风格语义」。论文未声称兼容 `cufile.json`、`gdscheck` 等运维面，这些工具对 uGDS 不适用（它没有 compat 模式可查，路径判定靠进程内可见性）。

## 三、实验与数字

### 测试床与对照物

微基准（Table 2）：2× Intel Xeon Platinum 8368Q；NVIDIA A100-SXM4-40GB，PCIe Gen4 ×16；Samsung 990 PRO 1TB，PCIe Gen4 ×4，IOMMU disabled；Ubuntu 22.04.4，Linux 6.8.0-101，CUDA 12.4；对照栈 GDS 1.9.0.20 + libcufile 2.12。GPU 与 NVMe 的拓扑（是否同 root complex、ACS 状态）表 2 未写。兼容回退关闭（§4.1：GDS compatibility fallback disabled）。

对照物版本口径：GDS 1.9.0.20。[cuFile 专文](../../../03_ai_cluster_infra/06_gpudirect_async/02_gpudirect-storage-cufile.md)口径下 2026-10 的最新版是 1.19.1（第三方/媒体口径），专文实测机上是 GDS 1.13.1.3 / libcufile 2.12 / 驱动 580.95.05。uGDS 论文的「CUDA 12.4 + GDS 1.9.0.20 + libcufile 2.12」组合里，libcufile 2.12 在实测机口径上是 CUDA 13/驱动 580 世代的搭配，版本搭配存疑（见第五节）。所以「对官方 GDS 的比较」同机同条件成立，但不是同版本口径下的最新官方栈。

LMCache 端到端（Table 3）：A100-SXM4-40GB；Samsung 990 PRO，PCIe Gen4 ×4，cross-root-port P2P；Qwen3-0.6B；vLLM 0.20.1+cu129；LMCache 0.5.1.dev35；PyTorch 2.11.0+cu129；CUDA 12.9。与微基准不同栈（CUDA 12.4 vs 12.9）。实验设置：关 vLLM 内存 prefix cache，只允许 SSD 命中；uGDS 以 drop-in adapter 经 LMCache 的 stream-ordered 异步后端接口集成，适配器是作者自己提交的（LMCache PR #4420，2026-08-18 合并，引文 [27]）。每点请求数与重复次数未写明。

样本量：setup 为 10 次独立进程启动取中位数；同步/流序/AMD 为 3 次正式进程运行取中位数；批量为 3 次全新进程取中位数，且刻意包含每进程批量路径的首次调用（§4.3 原话 deliberately capturing end-to-end behavior including the first invocation）。LMCache 实验样本量未说明。

### 微基准数字（横比 GDS，同机）

Setup（§4.1，Figure 3）：uGDS 中位 42.00 ms，GDS 114.56 ms，差 72.56 ms（63.3%）；10 次运行区间 uGDS 40.90–42.52 ms，GDS 114.23–114.69 ms。分解：GDS 的 `cuFileDriverOpen` 占 111.83 ms（含 PCIe 拓扑发现，官方文档自己建议换成静态拓扑，引文 [9,10]），handle 注册 2.72 ms；uGDS 的 `uGDSDriverOpen` 4.8 µs，`uGDSHandleRegister` 41.99 ms（admin 命令按 1-ms 睡眠间隔轮询，故意用少量 setup 延迟换冷启动 CPU 不空转）。

同步（§4.2，Figures 4-6，2-64 线程 × 4-64 KiB，每线程队列深度 1，图表只呈现 2-16 线程）：2 线程 4-KiB 写 1003 对 161 MiB/s（6.23×），中位每轮均值延迟 48.36 对 7.69 µs（6.29×，84.1%，全扫描最大延迟比）；2 线程 4-KiB 读 111 对 543 MiB/s（4.90×）。比值随并发与块大小单调收窄：4-KiB 读延迟比 5.38×（62.21 对 11.56 µs）收到 1.34×（79.81 对 59.43 µs，16 线程）；16 线程 64-KiB 写 6264 对 4542 MiB/s（1.38×），读 4616 对 3855 MiB/s（1.20×）；uGDS 写曲线 16 KiB 起平台在约 6.1 GiB/s，已贴 Gen4 ×4 SSD 的线速。

AMD 横比（§4.2，Figure 7，hipFile，64 线程同步写）：4-KiB 写 2596 对 2176 MiB/s（1.19×），4-KiB 平均 API 延迟 95.46 对 113.26 µs；64-KiB 6752 对 6083 MiB/s（1.11×）。AMD GPU 型号未写。

批量（§4.3，Figures 8-9，4-128 KiB × batch 1-128，每进程固定搬 64 MiB）：36 组参数全胜，读 2.12×–12.12×，写 2.33×–30.69×。4-KiB@128：uGDS 读 3302 / 写 4159 MiB/s，GDS 读 276 / 写 136 MiB/s。GDS 异常：128-KiB 写随 batch 增大崩溃，batch 16 的 2373 MiB/s 掉到 batch 128 的 502 MiB/s（64 MiB 总量下批次数从 32 降到 4），论文归因固定的逐批初始化开销。

首用惩罚（§4.3，Figure 10，128-KiB@128）：GDS 首批 90.84 ms（读）/ 117.65 ms（写），占整个 64-MiB 传输的 87.7% / 92.2%。根因的前半有实证：`nvidia-fs` 不在注册时建 GPU 缓冲与 NVMe 设备的 P2P 映射，首次触到该缓冲的 I/O 才调 `nvidia_p2p_dma_map_pages()` 并缓存（引文 [18]）；「惩罚随 batch 增大」的后半是作者自己的猜测（原话 we suspect cuFile lazily allocates per-request batch state），论文明确标注未证实。uGDS 首批与后续几乎持平：读 2.46 对 2.45 ms，写 3.61 对 2.57 ms。

稳态（§4.3，Figure 11，剔除首批的传输量与时长后重算）：128-KiB@128，GDS 回到读 3755 / 写 4855 MiB/s，uGDS 6530 / 6223 MiB/s（1.74× / 1.28×）；4-KiB@128，uGDS 读 3308 / 写 4232 MiB/s，GDS 读 374 / 写 178 MiB/s（8.8× / 23.8×）。注意这里有两套口径并存：含首用的端到端（4-KiB 读 12.0×，写 30.7×）与稳态（8.8× / 23.8×），引用时不能混。

流序（§4.4，Figure 12，串行化循环：每条异步读紧跟 `cudaStreamSynchronize`，3 次中位数）：4-KiB 110 对 27 MiB/s（4.10×），1-MiB 3770 对 823 MiB/s（4.58×）；4-KiB 每轮均值延迟 35.43 对 145.46 µs。重叠（Figure 13，16 对 1-MiB 写 + 相同 GPU 计算，三种同步调度）：uGDS 6.07 / 3.75 / 3.03 ms（顺序 / per-I/O 重叠 / 全流水线），GDS 17.20 / 17.56 / 15.35 ms；GDS 的 per-I/O 重叠无改善、全流水线只比串行基线好 10.8%；uGDS 顺序到流水线 2.00×，全流水线下比 GDS 快 5.07×。论文归因：GDS 的提交反压连带拖慢主机填计算流。

完成策略（§4.5，Figure 14，单线程单 QP）：4-KiB 轮询 8.97 µs 对中断 21.0 µs（轮询省 57.2%，吞吐 2.33×），CPU 占用 100% 对 41.5%；1-MiB 轮询 232.6 µs 对中断 245.3 µs（5.5% 罚），CPU 100% 对 4.15%（95.8% 核时节省）。结论是小 IO 用轮询、大 IO 用中断。

### LMCache 端到端（§4.6，Figures 15-16）

TTFT：prompt 3,840 到 40,704 token，中位 TTFT 降 2.45×–2.68×；32,768 token 处 1915 对 715 ms（62.7% 降幅，与摘要一致）。goodput：1,024-token prompt，并发 1 到 256，GDS 在并发 32 附近饱和于约 19 kTokens/s（存储路径排队所致），uGDS 平滑到并发 256 的 50.2 kTokens/s（2.63×）。

归因分解（并发 256 处解剖 KV 恢复流水线）：恢复一块缓存 KV 分两段，SSD 到 staging buffer 的 P2P DMA、再 scatter 进 vLLM 分页池；GPU scatter 两边一致（0.189 对 0.193 ms），SSD 到 buffer 中位延迟 56.04 对 19.98 ms（2.80×），证明收益全部出自存储子系统。提交反压：GDSContext 包内（异步队列深度 64，每 1,024-token 事务搬 112 MiB，4 个 28-MiB chunk，注册边界再切成 16-MiB 和 12-MiB）GDS 阻塞在提交调用里的时间占墙钟 99.6%，uGDS 占 1.0%（提交即刻甩给用户态 host 回调，后台 worker 线程异步格式化 SQE、轮询 CQE）。

单流验证（Figure 16 右，16-MiB 直读，绕开 wrapper）：同步单线程 uGDS 5.54 对 GDS 5.78 GiB/s（0.96×，GDS 略赢）；单异步流（LMCache 的实际运行模型）GDS 掉到 2.36 GiB/s（保持同步速度的 40.8%），uGDS 保持 5.49 GiB/s（98.9%），2.33×；GDS 开到 16 并发流恢复到 4.38 GiB/s，仍不及 uGDS 单流不开任何编排的水平。同步单线程那一格是全文对官方 GDS 数据面唯一一次正面对比，结果不支持「uGDS 数据面更快」。

## 四、归因拆解

标题机制是 user-space development kit（用户态 NVMe 全栈）。把收益拆到因素上：

1. 小 IO 低并发（同步 4-8 KiB、2 线程）的主因素是消除每请求内核穿越。论文自己的证据链：倍数随线程数与块大小单调收窄到 1.20×-1.38×（16 线程 64 KiB），写带宽两边都贴到 6.1 GiB/s 线速；同步单线程 16-MiB 直读 GDS 5.78 GiB/s 还高于 uGDS 的 5.54（§4.6）。数据面（P2P DMA）两边等价，差距全在控制面。这条是 uGDS 对官方 GDS 最扎实的差异化，且正好落在它声称的负载（KV-cache 卸载、索引查找的小 IO）上。
2. 摘要倍数（12.12×/30.69×）的主因素是 GDS 的首次调用开销与逐批初始化开销，不是稳态吞吐差。首批 90.84/117.65 ms 占总时间 87.7%/92.2%，剔除后批量倍数整体缩到 1.28×-1.74×（大块）与 8.8×/23.8×（4-KiB）。论文自己做了这个消解（Figure 11），诚实；但摘要只引端到端倍数，读者不看 §4.3 会拿 12.12× 当吞吐比。
3. 单流异步与 LMCache 端到端的主因素是 libcufile 异步路径的提交阻塞（99.6% 墙钟在提交调用内）加单流异步只保持 40.8% 同步带宽；uGDS 的 host 回调 + 用户态轮询单流保持 98.9%。这是 2.63× goodput 的直接来源，SSD 到 buffer 2.80× 的分解证明收益确实在存储侧而不在 GPU 侧。
4. Setup 快 63.3% 的主因素是 GDS 的 `cuFileDriverOpen` 拓扑发现，而官方文档本来就建议用静态拓扑替换（论文引文 [9,10]）。这部分收益按官方建议调优后 GDS 能拿回大半，不算结构性差异。

总体判断：替代理由成立，但成立的范围有明确边界。三条局限（每请求进内核、流序全序、闭源）里，前两条论文用数字坐实了，且都指向「控制面被击穿」的负载形状（小 IO、高频批量、单流异步、频繁起进程）；大块顺序 I/O 上两边打平甚至 GDS 略快。第三条（闭源）是动机而非性能主张，它成立与否有时间线问题（见第五节第 2 条）。

## 五、口径与疑点

1. 对照物版本落后。GDS 1.9.0.20（Table 2）对 2026-10 口径的最新线 1.19.1 落后约十个小版本；首次调用开销、批量初始化开销、单流 40.8% 保持率这些关键对手弱点是否在新版仍存在，论文无法回答。且 CUDA 12.4 配 libcufile 2.12 的组合与实测机口径（libcufile 2.12 与驱动 580/CUDA 13 世代同现）不符，对照栈可能新旧组件混装，正是 [cuFile 专文](../../../03_ai_cluster_infra/06_gpudirect_async/02_gpudirect-storage-cufile.md)警告的兼容模式陷阱的形态。
2. 「闭源」指控与 cuFile 开源公告的时间线。论文引用抓取至 2026-10-08（NVIDIA 文档）与 2026-10-21（hipFile），§1 仍写 libcufile 只以二进制分发，全文未提 2026-08-04 FMS 2026 的 cuFile 开源公告（[cuFile 专文](../../../03_ai_cluster_infra/06_gpudirect_async/02_gpudirect-storage-cufile.md)口径）。要么成稿早于公告未更新 v2，要么当时开源范围不含引擎实现。两种解释对第三条局限的成立度影响不同，需核 NVIDIA 开源仓库的实际内容（已核，2026-12-28：引擎仍仅二进制、公告托管组织不可达，见「疑点与待核清单」第 2 条裁定）。
3. 对 GDS 控制路径的描述有口径张力。§1 说每次 cuFile 调用穿 VFS、block 层、内核 NVMe 驱动；§4.2 又说 GDS 经 filesystem、block、kernel NVMe 三层提交。官方直连模式的口径是 libcufile 经 ioctl 进 `nvidia-fs`，不穿 VFS/block 层；论文虽然声明关了 compat fallback（§4.1），但没有给出 `gdscheck` 之类的判定证据。「每请求进内核」这一核心主张不受影响，但路径描述的精度存疑。
4. 端到端倍数含首次调用开销。摘要的 12.12×/30.69× 来自刻意含首次批量调用的口径（§4.3 明说 deliberately capturing）；稳态口径是 1.28×-1.74×（大块）与 8.8×/23.8×（4-KiB）。论文做了消解但摘要未标注，转引数字时必须带口径。
5. 测试床拓扑披露不全。Table 2 未写 GPU-NVMe 拓扑（只写 IOMMU disabled）；Table 3 写 cross-root-port P2P，未说明是否同 root complex、是否跨 socket。GDS 直连的前提（同 root complex、ACS 关，cuFile 专文口径）在这两张床上的满足情况无法从论文判定。反证是同步 16-MiB 直读 GDS 有 5.78 GiB/s，更像直连在工作，但文本无法确证；若 GDS 在 LMCache 床上落 compat，端到端对照会对 GDS 不利。
6. 两套软件栈。微基准 CUDA 12.4/GDS 1.9.0.20，LMCache 端到端 CUDA 12.9/vLLM 0.20.1+cu129/PyTorch 2.11.0+cu129/LMCache 0.5.1.dev35；LMCache 实验的每点样本量与重复次数未写明。
7. 线程扫描只呈现一半。§4.2 声称扫了 2、8、12、16、32、64 线程，Figures 4-6 只给 2-16 线程，32/64 线程数据正文与图表都没有。
8. 论文与仓库数字口径不同。仓库 README（2026-12-25 访问）称最高 5.3× 带宽、4-KiB 延迟 5.2 对 561 µs（108×）、16 线程下 2.7× 读 / 28× 写；与论文（12.12×/30.69×、6.29×/84.1%）是不同实验条件的另一套数字，README 的 561 µs 在论文里找不到对应点。API 命名也有出入（论文 Table 1 的 `uGDSPinRegister`/`uGDSBatchIoSetup` 对仓库 README 的 `uGDSBufRegister`/`uGDSBatchIOSetUp`）。引用一律以论文为准，仓库数字待核。
9. CoPilotIO 零引用。同一实验室（ScaleX Lab，港科大广州，Guanyi Chen 为 project leader、Jian Zhang 通讯）的 OSDI'26 论文在 uGDS 全文含参考文献中零提及；仓库引用块明说 uGDS 源自 CoPilotIO 的动机实验。两文的亲缘关系只能取仓库口径。
10. 256 MiB 在途上限的构成未解释。128 条多页命令 × 2 MiB/条，但 §2.4 又说无 MDTS 广告时保守按 128 KiB 切块；单命令 2 MiB 的来源（应是 SSD 的 MDTS 广告值）论文没写。

## 六、与机制线的位置

机制线的六个系统按「发起者 + 等完成的方式」排开（口径对齐 [研究地图](../02_gpu-ssd-research-map.md)§二）：

| 系统                 | 发起者              | 等完成                                            | GPU 算力消耗     | 开源                               |
| -------------------- | ------------------- | ------------------------------------------------- | ---------------- | ---------------------------------- |
| BaM（ASPLOS'23）     | GPU SM              | 发起线程自旋                                      | 轮询占 SM        | 是（研究原型）                     |
| AGILE（arXiv 25.04） | GPU                 | 异步重叠消自旋                                    | 专用轮询资源常驻 | 是                                 |
| CAM（ICDE'25）       | GPU（CPU 托管）     | CPU 侧批处理                                      | 发起在 GPU       | 是（RC4ML/CAM）                    |
| CoPilotIO（OSDI'26） | GPU（CPU 轮询）     | CPU 副驾驶收割                                    | 发起在 GPU       | 是（研究原型）                     |
| GORIO（arXiv 26.07） | GPU（CPU 传输代理） | 分阶段远端操作                                    | 发起在 GPU       | 未标注                             |
| uGDS（arXiv 26.10）  | CPU（用户态全栈）   | 用户态轮询（默认）/ MSI-X 中断（可选，仅同步 QP） | 零               | 是（BSD-3-Clause，ScaleX-IO/uGDS） |

uGDS 是机制线里唯一把发起权也留在 CPU 的。它不解决「读什么只有 GPU 的数据依赖才知道」（那是 BaM 系的存在理由，图遍历、ANNS 的按需访问），它解决「读什么由主机决定时，官方 GDS 控制面成为瓶颈」。

CPU 发起反而合理的负载（论文自述 + 机制对照）：

1. 读集在主机侧决定。§1 的立场句：推理引擎、KV 缓存、卸载运行时都在主机上决定搬什么、什么时候搬。LMCache 恢复、checkpoint 直写、预取管线都属于这类，GPU 发起权无从发挥。
2. SM 是稀缺资源。论文对 BaM 系的批评：存储轮询占 SM，应用还得围绕 I/O 重构 kernel（§1）；[CoPilotIO 精读](../../../09_inference_system/osdi2026/references/06-copilotio-cpu-copilot-gpu-io.md)口径下 AGILE 四盘场景要在 A100 的 108 个 SM 里留 32 个纯做轮询。uGDS 的 GPU 算力消耗是零（§2.1）。
3. 小 IO 高频批量。每请求内核穿越是主要成本时，用户态直发收益最大（§4.2-4.3 的数字都落在这个形状上）。
4. 跨 GPU 厂商。BaM 系全在 CUDA 生态；uGDS 经 DMA-buf 统一抽象覆盖 AMD HIP（§2.3、§4.2，横比 hipFile 1.11×-1.19×）。研究地图 §五的「跨硬件覆盖稀疏，证据不互证」研究空白被它部分填上（仍不涉昇腾，NVIDIA/AMD 实验也不能互证到昇腾）。

反向边界：[CoPilotIO 精读](../../../09_inference_system/osdi2026/references/06-copilotio-cpu-copilot-gpu-io.md)的 §3 口径，CPU 侧轮询打满 GPU PCIe 要 64 核以上，小 IO 高队列深度的按需发起 CPU 并行度撑不住。uGDS 对这类负载的答案是推向批量路径（专用深 QP + 合并 doorbell）；若负载必须逐条按需（数据依赖的访问序列），CPU 发起依然错配，GPU 发起系的生态位不被取代。uGDS 的 roadmap（§5）也承认了另一层限制：每个 handle 只管一块本地盘，多盘聚合、条带化、NVMe-oF 都还在计划里，远端化这条线它还没进。

同源关系：CoPilotIO（GPU 发起、CPU 收完成）与 uGDS（CPU 发起、CPU 收完成）是同一实验室对「完成处理放 CPU」这一共识的两个分支，分歧只在发起权。论文未引 CoPilotIO，关联取仓库引用块口径（uGDS originated from the motivation experiments in CoPilotIO）。

开源状态与许可证：已核实开源，`github.com/ScaleX-IO/uGDS`，BSD-3-Clause，完整栈（内核 helper 到用户态 I/O 引擎），2026-12-25 访问。仓库 News 口径：2026-03 CoPilotIO 中稿 OSDI'26，2026-07 AMD backend 合并（PR #1）与 LMCache backend 发布，2026-08 LMCache PR #4420 合并（论文引文 [27] 口径）。[研究地图](../02_gpu-ssd-research-map.md)对照表的 uGDS 行已按本篇更新：等完成方式改「用户态轮询 / MSI-X 中断」，读什么记「应用数据依赖（裸块设备）」，开源标「是（BSD-3-Clause）」，发起者保留 CPU 口径。条目里「属于 cuFile 开源后的生态变化」的旧说法也已改写：论文动机是三条官方栈局限，正文只字未提 cuFile 开源（2026-08-04 公告）且仍称 libcufile 仅二进制，项目时间线（CoPilotIO 中稿 2026-03）早于开源公告，「开源后的生态变化」是外部解读而非论文自述。

## 疑点与待核清单

1. 对 GDS 1.19.1（专文第三方口径的最新版）复测首次调用开销、批量初始化开销、单流 40.8% 保持率是否仍成立；libcufile 2.12 + CUDA 12.4 版本搭配复核。
2. **【已核 2026-12-28】** NVIDIA cuFile 开源仓库（2026-08-04 公告）的实际范围：公告承诺的托管组织 XIO-SIG（github.com/xio-sig，NVIDIA 官方博客两度指认）**公开不可达（404）**；`libcufile` 引擎仍以二进制 redist 分发——发行版打包 spec 的 Source 是 developer.download.nvidia.com 的二进制包（License: CUDA Toolkit，v1.20.1.14，2026-12-11 更新）；NVIDIA 9-30 博客口径：cuFile/cuObject 头文件、wire protocol 与 libxFile/xFilekernel 实现代码「待生产级栈通过一致性测试后共享」。实际公开的新增开源物只有 NVIDIA/storage-lender（NVMe 队列租借服务，依赖非主线内核分支）与 NVIDIA/scadactl（Apache-2.0）；`nvidia-fs` 内核模块（gds-nvidia-fs，约 1 万行 C，MIT）自 2020-12 起公开，非公告新增。**结论：论文 §1「libcufile 仅二进制」的指控在 2026-12 时点成立。**
3. 两张测试床上 GDS 实际运行路径的判定：微基准床（Table 2 无拓扑信息）与 LMCache 床（cross-root-port，同 root complex 与否不明）各自是直连还是 compat 回退；有条件时用 `gdscheck -p` 类证据复核。
4. 仓库 README 性能口径（5.3×/108×/2.7×/28×/561 µs）与论文（12.12×/30.69×/8.8×/23.8×/7.69 µs）的实验条件差异；以论文为引用源，README 数字待核。
5. 32/64 线程同步数据（正文声称扫描、图表未呈现）。
6. 256 MiB 在途上限中单命令 2 MiB 的来源（MDTS 广告值？）。
7. LMCache 实验的样本量与重复次数；LMCache PR #4420 的改动面复核。
8. AMD 平台实验的 GPU 型号、CPU 与存储配置（§4.2 未写明，Table 2 只列 NVIDIA 侧）。
9. 批量端到端倍数的图内值与正文值有舍入出入：正文 4-KiB@128 读为 3302 对 276 MiB/s（12.0×），摘要取的 12.12× 对应 8-KiB@128（图 8 内标注 12.1×）；转引时以摘要的「8-KiB 读 / 4-KiB 写 @128」为准。
10. 项目与 CoPilotIO 的机制复用程度：uGDS 用户态栈是否就是 CoPilotIO 的 CoPilot-CPUIOLib 演化（两文零互相引用，只能对照代码仓库核）。

## 源与参考

- 论文：`pdf/ugds.pdf`（arXiv:2610.30868v2，2026-10-23），本笔记全部 §/Figure/Table 锚点出自该 PDF
- 仓库：[ScaleX-IO/uGDS](https://github.com/ScaleX-IO/uGDS)（BSD-3-Clause；README、roadmap、News 为 2026-12-25 抓取口径）
- LMCache 集成：LMCache PR #4420（论文引文 [27]，2026-08-18 合并）
- [GPUDirect Storage 与 cuFile](../../../03_ai_cluster_infra/06_gpudirect_async/02_gpudirect-storage-cufile.md)：官方路径与 GDS 版本线口径，第五节即本篇对应的地图引用源
- [GPU 访问 SSD 研究地图](../02_gpu-ssd-research-map.md)：机制线全景与 uGDS 行的出处
- [CoPilotIO 精读](../../../09_inference_system/osdi2026/references/06-copilotio-cpu-copilot-gpu-io.md)、[CoPilotIO 深拆](../03_copilotio-deep-dive.md)：同实验室前作的机制与仓库复验
- [BaM 深拆](../01_bam-deep-dive.md)：GPU 发起路线的起点

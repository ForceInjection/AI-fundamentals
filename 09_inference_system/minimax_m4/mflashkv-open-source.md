# MFlashKV 开源解析：把 GPU 驱动的 SSD I/O 引擎拆开看

> **元信息**：基于开源仓库 [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) HEAD `d9abc9d`（2026-12-06，5 个提交，MIT，45 个文件约 3,000 行 C/C++/CUDA）与随仓论文 PDF（35 页，`docs/MFlashKV-MiniMax.pdf`，已归档至 [papers/](papers/mflashkv-minimax.pdf)）逐节核对；官方公告抓取于 2026-12-07；GitHub 元数据（stars 等）截至 2026-12-07。性能数字均为 MiniMax 厂商口径（自建测试床自测），本文未复现。前作：[MiniMax M4 技术报告精读](minimax-m4-report.md)、[MSA2 + MFlashKV 与五篇系统侧论文的路线对照](mflashkv-vs-tiering.md)。

## 结论先行

本次开源交出的是 M4 长上下文 serving 里最靠近硬件的一层：加速器直发 NVMe 的完整 I/O 引擎与 SSD 侧 target，MIT 协议、不耦合任何模型。缺的部分同样明确：模型侧索引器与规划层不在仓库里，引擎可直接使用，论文数字不能直接复现。

- **开源的是什么**：I/O 引擎单层。加速器内核直接读写 NVMe SSD 4 KiB 块的完整传输栈，MIT 协议：两条发起端（NVIDIA CUDA 走 RoCEv2/DOCA GPUNetIO 跨节点、昇腾 950 AIV 走 UDMA 打本机 CPU URMA endpoint）、一个 SSD 侧内核模块 `mflashkv_target.ko`（独占接管控制器，导出队列、门铃与暂存槽）、后端无关的批描述符与读写示例。
- **不是什么**：MSA2 lookahead 索引器、SoftmaxPool 索引压缩、缓存规划器、serving 集成全都不在仓库里。这四块是论文性能数字的另一半。
- **能不能用**：引擎本身独立可用，接口是不耦合任何模型的 4 KiB 块读写（`include/mflashkv/batch.hpp:13`，`kBlockBytes = 4096`）；但无法直接复现论文吞吐，缺模型侧两块与一次两阶段续训（详见第三节）。

公告表述的核对结果：99.4% 是介质单价推算（论文正文无此数字）；「性能一致」对应论文的 99.3%+ 与「容量变吞吐」；昇腾适配有代码无论文评估数字。逐条展开见第一节。

![开源的是哪一层：论文全栈对照。I/O 引擎与 target 内核模块开源（MIT），MSA2 索引器、缓存规划器、serving 集成不在仓库](img/open-scope.png)

## 一、官方公告核对：四句表述对到论文与源码

官方开源公告（2026-12-07 发布，链接见文末参考）四句关键表述，逐句对到论文与源码：

**「MFlashKV 利用 MSA2 提前两层选出的 KV 块……由加速器从 SSD 池中批量取回」**。与论文 §5 一致：层 ℓ 的索引分支以层 ℓ−2 的 pre-MoE 残差为输入（stop-gradient 断开，用层 ℓ 的 RMSNorm 参数重归一化），选出的 Top-k 就是注意力最终消费的读集，不存在目标层重索引与纠正读。主语要分清：**做选择的索引器没有开源**，仓库里是收下选块清单的 I/O 引擎。

**「全国产 SSD 的方案可以降低约 99.4% 的成本」（单价以 2026 年 11 月均价计算）**。论文正文没有这个数字，它由论文 Figure 1 的介质单价推出：HBM 约 $220/GB，SSD 约 $1.25/GB，1 − 1.25/220 ≈ 99.4%。这是 KV 存储介质单价对比，不含 SSD 池组网的网卡与交换成本，也隐含「性能一致」前提（见下一条）。「全国产」的落点在代码里能找到对应：target 模块的可接管控制器白名单含厂商 ID `0x19e5`（华为），见 [target/README.md](https://github.com/MiniMax-AI/MFlashKV/blob/main/target/README.md)（白名单另有 `0x1e3b`、`0x144d`，上限八控制器、NSID 固定 1）。

**「SSD 方案和全显存方案的每输出 token 耗时等性能已实现一致」**。对应论文 §8.2 的 768 并发会话场景：MFlashKV 达到全 HBM 吞吐的 99.3%（38.5K 对 38.8K tokens/s）。更完整的口径是：KV 可完整驻留 HBM 时损失 0.7%–5%；**超出 HBM 容量后反超**，全 HBM 基线在 1,152 会话失效（历史需在 CPU 侧重算、吞吐降至 2.1K），MFlashKV 在 25ms 中位 TPOT 目标下做到 53.8K tokens/s，为全 HBM 的 1.39 倍（论文 Table 3）。公告呈现的是「一致」的一面，论文的实质是容量上限转化为吞吐上限。

**「已适配华为昇腾 950DT，开源实现支持昇腾 AIV 通过 UDMA 直接发起本机 NVMe SSD 批量读写」**。代码有对应实现（见第四节），但两点需要分清：其一，昇腾路径是**本机**路径（AIV 经 UDMA 打同主机 CPU 侧 URMA endpoint），跨节点池的路径是 CUDA 侧的 RoCEv2；其二，**论文全文没有昇腾侧的评估数字**，论文对硬件型号保持中性表述，昇腾适配的证据只有仓库代码与示例。README 徽章写的是「Ascend 950 AIV」（AIV 为昇腾向量核），与公告的 950DT（整机形态）是同一硬件栈的两层称呼。

## 二、论文拆解：三个观察，四个对策

论文的骨架是把「既有 SSD offload 为什么不行」量化成三个观察，再用四个对策逐一回应。两份原文对硬件的说法分开核对：论文全文硬件中性（零厂商词，NVIDIA 仅作为 GPUDirect Storage 引文出现在相关工作中），但其评估协议与开源 CUDA 后端逐条对应（§7 的五段区域、门铃链、暂存槽均与 `rdma.cuh` 一致），据此推断测试床为 NVIDIA GPU 集群（推断口径）；M4 报告则把 MFlashKV 的实现列在「Zhenwu M890 与 Ascend 950DT 超节点」一节（§3.3），部署描述为「local or remote SSDs」，评估明确转给 companion paper，全文未提 UDMA。测试床本身：3T 级 MiniMax-M4（68 层）加 DeepSWE agentic 真实 trace 回放（429 个会话、51,225 个请求，平均 prompt 114.4K token），KV 池为 4 节点 32 块 NVMe SSD 走 RoCEv2；本节与第三节的所有数字都在论文测试床取得，昇腾生态的样子在第四节单独讲。

**观察一：跨节点 SSD 的延迟与处理器代价**。4 KiB 读中位延迟本地 32.3μs、跨节点 65.6μs（§3 Table 1）；CPU 驱动 4 KiB 随机读，8 块盘满负荷需 42.4 个等效核（Figure 3）；稀疏注意力的散射读里，每请求选 256B 却要传整个 4 KiB 页，93.8% 的字节是浪费；16 块串行完成要 802μs，打包成一批 137μs，平均每块 2.1μs。

![论文 Figure 3 原图：本地读取吞吐——(a) 每 SSD 4 作业时 1-8 盘的 4 KiB 等效 MIOPS，GPU 发起 28.2 MIOPS；(b) 8 盘时 1-8 作业，中断合并下等效 fio 核数 8.0→42.4](img/paper-fig03-local-reads.png)

_论文图源：Figure 3 · 原文第 7 页（papers/mflashkv-minimax.pdf）_

**观察二：索引器成为新瓶颈**。索引扫描复杂度 O(L²)，decode 时占每层时间的比例随批量与上下文恶化：1M 上下文、batch 128 时到 63%（Figure 4a）；索引键占每请求 HBM KV 足迹的 53%–95%（Figure 4b）；朴素 4×AvgPool 不重训会把 RULER-32K 多键检索从 81.8% 降至 28.2%。

![论文 Figure 4 原图：MiniMax-M4 上的索引器瓶颈——(a) decode 索引器占每层时间比例随批量与历史长度变化；(b) 主 KV 卸载 + FP4 索引常驻时每请求 HBM KV 足迹，索引占比 53%–95%](img/paper-fig04-indexer-bottleneck.png)

_论文图源：Figure 4 · 原文第 8 页（papers/mflashkv-minimax.pdf）_

**观察三：前瞻-精度两难**。把选择提前到更早的隐状态（Janus 方案），miss 率 12.4%–18.0%、最差层接近一半；纠正读回到关键路径；不纠正直接采用预测结果，RULER-32K 降至 70.0%–74.8%（Figure 5）。

![论文 Figure 5 原图：training-free lookahead——(a) 三个取点的选择遗漏率 CDF；(b) 不纠正不重训时 RULER-32K MK 81.8→74.8/70.2/70.0](img/paper-fig05-lookahead-dilemma.png)

_论文图源：Figure 5 · 原文第 9 页（papers/mflashkv-minimax.pdf）_

四个对策：

1. **2 层 lookahead 索引器（即 MSA2，论文 §5）**：把「预测」变成「提前算出最终答案」。索引分支从层 ℓ−2 的 pre-MoE 残差直接产出层 ℓ 的最终 Top-k，纠正读从结构上消失，取数窗口为 `A_ℓ = T^MoE_{ℓ−2} + t^layer_{ℓ−1}`，约束是 `T^sel ≤ T^MoE_{ℓ−2}`、`T^fetch ≤ t^layer_{ℓ−1}`（§4.2）。窗口只管性能不管正确性：迟到的读只是延迟，从不丢块。
2. **SoftmaxPool 索引压缩（§5.3）**：可学习 probe 对每 4 个相邻索引键做 softmax 加权池化，FP4 存储 16-token 块的索引从 4,096B 压缩至 288B（14.2×），全量索引常驻 HBM，选择过程不访问 SSD。
3. **页对齐共享 KV（§5.4）**：128 个 query 头共享一个 256 维 KV 向量（RoPE 只作用于前 64 维，其余 192 维无旋转直接复用为 value），FP8 下 16 token × 256B = 4,096B，恰好一个 SSD 页、一个 HBM 槽位。选择粒度与搬运粒度锁成同一个数。
4. **GPU 驱动 I/O 引擎与全局 LRU 规划器（§6–7）**：每 GPU 一个跨层跨请求的 exact-LRU 池（最差层命中率 85.2%→89.3%，§6.1）；prefill 尾部选块预热 decode 缓存（512-token 尾部联合将 step-1 命中率提升至 84%，§6.3）；I/O 引擎每链独占一对 NVMe 队列，submit/finish 两段分离，读在途期间不占 CPU，也不在 GPU 上驻留轮询内核（§7）。

![论文 Figure 6 原图：MFlashKV 架构与逐层 KV 读路径。serving GPU 上的 lookahead 索引器、缓存规划器与 GPU 驱动 I/O 引擎，经 NIC 跨节点访问 disaggregated SSD pool，I/O 绕过远端 CPU 核](img/paper-fig06-architecture.png)

_论文图源：Figure 6 · 原文第 10 页（papers/mflashkv-minimax.pdf）_

**端到端结果**（§8.2，均厂商口径）：对 Janus（预取式 SOTA）吞吐 1.5–1.8×、中位 TPOT 降 48–52%；对 HiSparse（host DRAM）峰值吞吐高 25.3%；1,920 会话时读停滞降至 0.2%–0.3%；8 盘聚合带宽 7.92×（线性效率 99%，§8.5）；520 万次实测调用零 I/O 错误。

## 三、质量代价：模型必须跟着改

这是公告完全没提、论文花了整节（§8.4）讲的部分。训练自由（不重训）直接叠加 2-M lookahead 与 SoftmaxPool，RULER-32K 多键检索降至 **32.8%**（Table 4）：检索类任务显著退化，PPL 与 SWE-bench 基本不变。

论文的解法是两阶段续训：先开 2-M lookahead（KL 蒸馏对齐注意力分布，索引分支梯度与主干隔离），再开 4× SoftmaxPool（窗口级 KL 蒸馏 + 查询均值探针初始化），中途切换不打断优化器状态与学习率日程，LM loss 连续（lookahead 开启时 batch loss 仅升高 0.002）。恢复结果（Table 5）：RULER-32K MK 100%、128K MK 99.8%、256K 平均 79.9%、LongBio-512K 72.1%。post-SFT 后（Table 6）：AIME 88.52（基线 87.39）、DeepSWE **43.48（基线 40.22，+3.26pp，三个变体里最高）**。

含义：MFlashKV 不是即插即用组件。它要求模型本身带 2 层 lookahead 与池化索引（M4 从中期 checkpoint 续训而来），存储栈与模型在训练期就要绑定设计。对已有标准注意力模型，能直接复用的只有第四节走读的 I/O 引擎。

## 四、代码走读：从论文功能到代码实现

方法：从论文的关键功能与流程出发，逐项在仓库里找对应实现，状态分三档：已实现（机制可逐行对上）、接口级（只有协议/接口，机制在别处）、缺失（论文有、仓库无）。总表如下；「缺失」三行的收束见第五节。

| 论文功能/流程（节）                              | 代码锚点                                       | 档                   |
| ------------------------------------------------ | ---------------------------------------------- | -------------------- |
| §7.1 五段 RDMA 区域、控制器独占接管              | `target/mflashkv_target.c`、`target_uapi.h`    | 已实现               |
| §7.2 issue：64B 命令、写 SQ→读回→栅栏门铃        | `batch_kernels.cu:6`、`rdma.cuh:61/:105`       | 已实现               |
| §7.2 finish：CQE 校验、搬页入 HBM、门铃回收      | `batch_kernels.cu:24`                          | 已实现               |
| §7.2 I/O 进执行图、零主机回调                    | `batch.hpp`（设备侧计数）、README graph replay | 已实现               |
| §7.2 写路径：FUA、载荷在链头                     | `examples/cuda/write.cc`、`Operation::Write`   | 已实现（示例级）     |
| 昇腾 UDMA 本机路径（论文未覆盖）                 | `queue_udma.cpp:8`                             | 已实现（论文外增量） |
| target HBM 暂存变体                              | `target_hbm.c`、`make target-hbm`              | 已实现（论文外增量） |
| §6 缓存规划器（Resolve/Access/Emit、全局 LRU）   | 无                                             | 缺失                 |
| §5 MSA2 索引器 + SoftmaxPool                     | 无                                             | 缺失（模型侧）       |
| §4.1 serving 生命周期（PD 分离、预热、暂停恢复） | 无                                             | 缺失                 |

**target：表第 1 行**（`target/mflashkv_target.c`，619 行内核模块）。启动时从原生 nvme 驱动手里**独占接管**控制器（白名单厂商 ID、上限 8 控制器、每控制器 1–160 对 I/O 队列、深度 256–2048、支持 WRR 优先级仲裁与 HBM 暂存模式），向发起端导出五段 RDMA 区域（SQ、CQ、暂存缓冲、两个门铃），此后 Linux 块层失去该控制器。`target_hbm.c` 提供暂存落在存储节点 GPU HBM 的变体（`make target-hbm`，表第 7 行）。接管不清数据，但 write 示例绕过文件系统直写 4 KiB 块，README 用整节警告该操作可能破坏文件系统元数据。运行前提苛刻：目标盘必须先 umount、停 swap、解绑驱动；CUDA 路径要求 Hopper 或更新、DOCA 3.4 GPUNetIO、GPUDirect RDMA peer-memory。

**CUDA 生态：跨节点，one-sided RDMA（表第 2–5 行）**。两段式内核在 `src/cuda/batch_kernels.cu`：

![CUDA 跨节点路径：issue 内核发布命令与门铃后即返回，命令与数据经 one-sided RDMA 跨节点传输，SSD 独立执行，层 ℓ−1 计算与读重叠，finish 校验 CQE 并搬运入 HBM，attention 消费](img/cuda-rdma-path.png)

![论文 Figure 12 原图：serving GPU 与远端 SSD 的异步 I/O 时序：issue 写命令与 SQ-tail 门铃，SSD 独立执行且无驻留 I/O 轮询器，finish 一条 RDMA 链取完成与数据页，attention 使用 HBM 中的 KV；与上手绘图互为对照](img/paper-fig12-rdma-sequence.png)

两张图各有侧重。手绘图突出的是调度思想：一层读取被拆成发布、计算、完成三段，虚线窗口标出 SSD 读与层 ℓ−1 计算的重叠，荧光条点出预算语义：晚到的读只会拖慢执行，不会丢块。论文原图保留的是协议的权威形态：七列泳道按物理位置排布（HBM、本地与远端 NIC、SQ、CQ、暂存、SSD），区分 RDMA 与 PCIe DMA/MMIO 两类传输，①–⑧ 步序、五段注册缓冲和「One RDMA chain」等术语均按原文呈现。

`issue` 内核（`batch_kernels.cu:6`）每个 batch 一个 32 线程 warp，采样设备侧计数、按队列深度切 wave、构造 64B NVMe 命令，用「写 SQ → 读回确认 → 栅栏写门铃」的 RDMA 链发布命令后立即返回；`finish` 内核（`batch_kernels.cu:24`）在校验 CQE 后把页从暂存槽搬进预留 HBM 槽，并补发剩余 wave。两个内核都进 CUDA graph，重放时只更新设备侧的请求数组与计数，主机全程不进每层路径。RDMA 在这条路径上是字面意义的：`rdma.cuh:61` 用 DOCA GPUNetIO 的设备侧 verbs 构造 `MLX5_OPCODE_RDMA_WRITE` WQE，`rdma.cuh:105` 在写命令与读回之间切换 RDMA WRITE/READ 操作码，命令、读回确认、门铃与暂存页到 HBM 的搬运全部是 GPU 线程投递的 one-sided RDMA 操作（对应论文 §7.1 的五段 RDMA 区域）。失败语义清晰：一个 wave 失败标 `TransportError` 并置链路 fault，未提交的请求保留 `NotCompleted`。写路径由 `examples/cuda/write.cc` 示例覆盖（表第 5 行）：与读共用提交链，载荷在链头、FUA 落盘。

**昇腾生态：本机，UDMA（表第 6 行，论文外增量）**。发起端在 `src/ascend/queue_udma.cpp:8` 起：`UdmaTransfers` 在 AIV 核内手工构造 64B WQE（读/写由 dw1 区分），`st_dev` 写门铃 + `dcci` 刷缓存行保证可见性，CQE 有界轮询（上限 100 万次重试）；「只有最后一个 WQE 请求完成」的打包方式把一组传输折成一次完成等待。这是 AIV 直发本机 NVMe 的底层通道，依赖 HCCP jetty 与 ACLSHMEM 设备侧 UDMA。仓库未提供跨主机的昇腾发起端，昇腾能否走网络路径在仓库内无证据（URMA/UBCORE 是昇腾侧的内存访问接口族，target 的两种传输之一）。

![昇腾本机路径：AIV 构造 64B WQE 写 SQ 门铃，经 UDMA 专用队列（HCCP jetty）交本机 CPU URMA endpoint，由其从 NVMe 取页写入导出段；同主机无网络往返，CQE 有界轮询](img/ascend-udma-path.png)

**贯穿两态的接口：批描述符（接口级）**（`include/mflashkv/batch.hpp`）：`IoRequest` 24 字节（块号 + 设备页绝对地址 + CUDA lkey），`IoStatus` 64 字节对齐（一条 AIV 缓存行一个结果），五态错误模型 `Pending / Success / NvmeError / TransportError / NotCompleted`（`batch.hpp:14`），`static_assert` 把布局钉死（`batch.hpp:37`）。同一份描述符数组可交由任一后端处理，host 侧代码不需要为后端分叉。它同时是缺失档规划器与引擎之间的交接面：miss 清单的设备侧格式已定，接入方补上规划逻辑即可直接对接引擎。

**工程边界**：45 个文件、约 3,000 行、5 个提交（首提交 12-06，同日连发至 `d9abc9d`）；无测试目录、无 CI；两个 README 与 API 文档（`API_IOLINK.md`）内容较为详尽，错误语义与所有权规则都有明确条款。

## 五、边界与生态位置

两条生态各自的证据并排放：

| 维度          | NVIDIA 生态                                                             | 昇腾生态                                                                    |
| ------------- | ----------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| 开源发起端    | 跨节点：CUDA/RoCEv2（DOCA GPUNetIO、GPUDirect RDMA、Hopper+）           | 本机：AIV → UDMA → CPU URMA endpoint；跨主机发起端无代码                    |
| 论文中的存在  | 评估协议与 CUDA 后端逐条对应，测试床硬件未标注（推断 NVIDIA，推断口径） | 全文未提及                                                                  |
| M4 报告的存在 | 未单独提及                                                              | 实现列于 §3.3「Zhenwu M890 与 Ascend 950DT 超节点」，评估转 companion paper |
| 数字          | §二全套评估（厂商口径）                                                 | 无                                                                          |

**对照篇开源问题清单的答案**。[MSA2 + MFlashKV 与五篇系统侧论文的路线对照](mflashkv-vs-tiering.md) 曾问：权重附带的推理栈包含哪些。本次回答了一半：I/O 引擎与 target ✅（MIT）；MSA2 kernel、SoftmaxPool、缓存规划器、Fast MegaEngine ❌。「低成本复现报告吞吐」的答案依然是不能，但比预期多给了最通用的一层：这个 4 KiB 块引擎不耦合任何模型，任何「内核发起批量块 I/O、不希望引入 CPU 中介」的场景都能单独使用。

**vLLM 缺口未闭合**。对照篇指出 vLLM 现有 offload 抽象是请求级前缀粒度，容纳不了块级逐层预取语义；本次开源不改变这一点，引擎暴露的是原始块 I/O，规划层的去重、命中解析、槽位预留都需接入方自行实现。

**论文自己声明的边界**：层 0–1 没有取数来源、层 2–5 只有部分窗口（小批量有读停滞）；冷启动命中爬坡靠 prefill 预热缓解但首步仍低于稳态；配额降至 4K token 时读量涨 3.8–5.6 倍（§8.3）；讨论节还向硬件提了建议：把 SSD 挂到配对 NIC 的 PCIe switch 下，绕开 CPU root complex（§9，现有八 GPU 服务器上 SSD 只有 GPU 聚合带宽的四分之一）。

## 六、适用边界

引用本文结论时，请注意以下适用边界：

1. 全部性能数字为 MiniMax 厂商口径，产自论文测试床（硬件未标注，推断为 NVIDIA，推断口径），本文未复现；昇腾侧只有代码与公告表述，无论文数字，M4 报告也仅将其实现列于超节点一节而未给数字。
2. 「99.4% 成本降低」是 KV 存储介质单价对比（论文 Figure 1 单价 × 2026-11 均价推算），不是端到端 serving 成本。
3. 开源范围不含 MSA2 索引器、SoftmaxPool、规划器与 serving 集成；复现论文吞吐需补齐模型侧两块并完成两阶段续训。
4. 训练自由叠加索引改动会使检索精度降至 32.8%，模型侧改动必须配套续训；本文引用的恢复数字同样为厂商口径。
5. target 独占接管 NVMe 控制器、write 示例绕过文件系统直写盘上块，实验环境需要专用离线盘；仓库无测试与 CI，生产行为以论文口径为准、代码未经本文验证。

## 参考

- 开源仓库：[MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)（HEAD `d9abc9d`，2026-12-06；本文 file:line 锚点均指向此版本）
- 论文：_MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving_，35 页，[papers/mflashkv-minimax.pdf](papers/mflashkv-minimax.pdf)（随仓 `docs/` 归档）
- 官方公告：[MiniMax 开源 MFlashKV：用国产 SSD 将 KV Cache 成本降低约 99%](https://mp.weixin.qq.com/s/CZPsRTL-NxZDkKAEw8kMEw)，抓取 2026-12-07
- 前作与本系列：[MiniMax M4 技术报告精读](minimax-m4-report.md)（MSA2 机制逐条核对）· [MSA2 + MFlashKV 与五篇系统侧论文的路线对照](mflashkv-vs-tiering.md)（第六条路线「计划暴露」与开源问题清单出处）· [本目录门户](README.md)

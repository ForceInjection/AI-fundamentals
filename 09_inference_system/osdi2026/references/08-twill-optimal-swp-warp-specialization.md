# 08 · Twill：软件流水与 warp specialization 的联合最优调度

> OSDI '26 论文精读笔记。来源：`../papers/08_twill-optimal-swp-warp-specialization.pdf`（USENIX 官方 proceedings，2026-12-22 下载）。文中数字均为论文口径（作者实测或论文引用）。

作者来自 Stanford（Rupanshu Soi、Rohan Yadav、Fredrik Kjolstad、Alex Aiken）与 NVIDIA（Maryam Mehri Dehnavi、Michael Garland、Michael Bauer），Soi 与 Yadav 共同一作，工作在 NVIDIA 期间完成（标题页，p.1875）。Twill 本意是一种经纬线斜纹交织的织物，warp 与 weft 各取一半，名字对得很准（脚注 1，p.1876）。论文用的缩写 ZLP 指 integer linear programming，这个缩写由 Benjamin Driscoll 建议而定（致谢，p.1887）。

## 一句话

Twill 把软件流水（SWP）的 initiation interval 求解与 warp specialization（WS）的 warp 划分合成一个约束满足问题，交给现成 ZLP/SMT 求解器，对单层嵌套的 tile 循环给出可证明最优的联合调度；在 Hopper 与 Blackwell 上，它从 FlashAttention 的高层描述出发，自动复原了 FA3 和 FA4 专家花数月手工摸索出的调度（Abstract、§1，p.1875-1876；§6.2，p.1883）。

## 问题与背景

Tensor Core GPU 每换一代，数据搬运与 FLOPS 的相对比例、固定功能单元的接口（数据放哪、多少线程协同发射、异步执行模型）都在变，同一程序在每代架构上的最优调度都不同（§1，p.1875）。SWP 本该是标准答案：程序员写朴素循环，编译器跨迭代提 ILP，按机器约束定制调度。Hopper 引入 TMA，Blackwell 又加了 Tensor Memory 并要求显式搬运 accumulator，两者都异步操作大 tile，单条指令动辄执行上千个周期（§2，p.1876）。

真正卡住的是代码生成。Modulo scheduling 算出的多数调度，在 Hopper/Blackwell 上没法写成单线程 SIMT 程序，论文 §3.2 列了四个障碍（p.1878-1879）：

1. TC 规模大到一条 GEMM 要多 warp 协同发射，主流编译器建在 LLVM/PTX 这类顺序 IR 上，生成不了协同 warp 代码（p.1878）。
2. 流水线要在片上同时保住多个迭代的活跃变量，每线程 255 个寄存器的硬上限让 spill 代价显著，很多单线程实现的性能就毁在这里（p.1878）。
3. TMA 这类访存操作的同种传输，最快与最慢可差一个数量级以上。传统做法取上界，隐含假设是上界与其他操作同量级，这里不成立（p.1878-1879）。
4. 异步接口要 blocking 同步，GPU 线程按序发射，同步一阻塞，同 warp 上并行的其他操作全部停摆。Figure 2 给了实例：加法要等 GEMM 结果，同一 warp 上的独立 EXP 被打断（Figure 2，p.1879）。

WS 恰好逐条化解这四个障碍，这是本文的关键观察（§3.3，p.1879）。但 WS 不是免费的，跨 warp 通信与同步本身有代价；现有的自动方法全靠 ad-hoc 启发式拍板，典型做法是套 loader/compute 这类固定 warp 角色，或把 warp 当 agent 派活，没有判断最优性的技术框架（§3.3，p.1879）。更麻烦的是两件事不能分开做：即便 warp 铺到最多，工作集仍可能放不进寄存器文件，所以 WS 的约束必须直接进优化过程（§3.3，p.1879）。

代价看得见。FA3 的 Hopper 定制调度在 Hopper 发布一年后才问世，中间关键推理负载白白浪费算力（§1，p.1876）；论文还补了一句，两个架构的 SWP/WS 策略都是人肉在硬件发布数月后才找到的（§6.2，p.1883）。

## 核心设计

### 两步求解

第一步把 SWP 归约为经典 modulo scheduling（§1，p.1876；§3.1，p.1877）。输入是依赖图 G=(V,E)，每条边 (u,v,d,δ) 带 cycle 延迟 d 与迭代距离 δ，每条指令带资源预约表 RRT；输出是最小 initiation interval I 和 modulo schedule M。求最优 I 的算法已有用 Integer Linear Programming 的先例（§3.1，p.1878）。论文用简化版 FlashAttention 走了一遍完整推导，modulo scheduling 直接复原出 FA3 的流水线（Figure 1，p.1877），这一步给了全文信心。

第二步是本文的增量。以 M 和 I 为种子构造 straight-line program Q：prologue、恰好执行一次的 steady state、epilogue。steady state 各次执行完全相同，假设只跑一次既 sound 又 complete，还免掉了所有循环分析（§4，p.1879-1880）。在这段直线代码上布置 SMT 约束，求同一个 I 下真正可实现的调度 `M*` 与 warp 划分 `A*`（§4，p.1879）。注意第一步的 M 只是种子，`Q*` 可以是不同的 modulo schedule，只要 I 不变。

### 三组约束

调度约束（Figure 4，p.1880）：布尔数组 op[v,i,t] 表示第 i 个实例的 v 在第 t 拍发射，配 UNIQUENESS（每操作恰发射一次）、CONSISTENCY（`Q*` 确实可从某个 modulo schedule 导出）、COMPLETION（T 拍内跑完）、DEPENDENCE、CAPACITY 五条。

内存约束（Figure 5，p.1880）：布尔数组 live[v,i,t] 在 SSA 形式上按经典反向 dataflow liveness 写传播规则（LIVE PROP 与 DEAD PROP 各两条），MEMORY CAPACITY 把每时刻每内存的 footprint 压在容量内。liveness 必须写进约束系统而不是调外部分析，因为 `Q*` 一变，各值的活跃区间跟着变（§4.2，p.1880）。

warp 划分约束（Figure 6，p.1881）：布尔数组 opw[v,w] 直接定义 `A*`。VARIABLE LATENCY 把延迟静态未知的操作钉到专用 warp Wvl；REGISTER LIMIT 按 warp 求和压寄存器预算；CROSS-WARP SPILLS 给跨 warp 经共享内存的传输计入 spillcost 延迟（成本由 G 上的标注提供）；CONCURRENCY 刻画 blocking 同步：v 若等一个 blocking 依赖，v 所在 warp 在 v 开始时不得有其他操作在跑，并发的活要么挪去别的 warp，要么错开时间（§4.3，p.1881）。

### 求解器与工程细节

分工（§5，p.1881）：初始 modulo schedule 是 ZLP，丢给 CBC；联合约束是 SMT，丢给 Yices2 的 QFLIA 理论；cost normalization 又是一个 ZLP，用 SCIP，作者实测它在这类问题上远快于 CBC（§5.2，p.1882）。

搜索过程（§5.1，Algorithm 1，p.1882）：I 从最小值起单调加一，约束不可满足就换下一个 I；I 不变时还能在不改变 ⌈L/I⌉ 的前提下拉长 L。从最小的 I 搜起，保证最后拿到的是最高吞吐的可行联合调度。

cost normalization（§5.2，p.1882）是让这套方法跑得动的隐藏关键。调度问题的复杂度不只指数于 |G|，还指数于全部边的延迟之和，直接拿文档里的 cycle 数（Hopper 上 128×128×128 GEMM 约 1000 拍）建模型问题根本不可解。出路是观察到全体 cycle 数乘同一正整数得到同构问题，真正要紧的是比值。于是把「找一组小整数、比值尽量贴近原比值」本身表述为最小化比值偏差的 ZLP，U=300 时 SCIP 在所有案例 500ms 内找到全局最优。早期按固定整数除再 rounding 的做法，连同一程序在不同 GPU 上的模型一致性都保不住，这是作者踩过的坑。

变延迟处理（§5.3，p.1882）：无入依赖的变延迟操作（典型是输入 tile 的 TMA load）称为 streaming operations，零延迟建模，让依赖它的定延迟操作可以精确排程；pipeline depth 则作为参数暴露给外部 auto-tuner，这在现有 TC GPU 编程系统里是通行做法。

集成方式与边界（§5、§6.1，p.1881、1883）：Twill 从 Triton 的中间层 TTGIR 抽依赖图，输出带 warp 注释的软件流水 IR，下游可以交给实现指定 WS 策略的编译器（Tawa、Cypress），也可以当人工实现的参考图纸。原计划让 Triton 直接生成最终代码，实际不行：Triton 在内存分配、数据布局转换、同步放置上接连做错决定，要么编不过要么性能差，最终所有评估都是把 Twill 的调度 hand-compile 成 CUDA C++（§6.1，p.1883）。

## 效果与代价

设置（§6.1，p.1883）：H100 SXM5 80 GB 与 B200 180 GB，CUDA 13.0，搜索计时在 Intel Xeon Platinum 8570 单核上。内核选 FMHA forward 与 backward，backward 循环结构差异大，用来检验方法不挑循环形状。起点是 Triton tutorial 版 FA，按目标硬件 TC 指令尺寸 sub-tile，好让 Twill 在正确的粒度上排程。

Hopper forward（§6.2.1，Figure 7，p.1884）：只用 modulo scheduling 加 Triton 默认 WS（全局内存 load 单独放一个 warp）的 Twill-SWP，在 16384 序列长已到官方 FA3 的 1% 以内。联合版的表现更有意思：功能单元容量约束自动逼出了 FA3 的 ping-pong——TC 同一时刻只容一个操作，求解器把 warp 组错开，一组算指数时另一组用 TC，并且判定流水线只铺到一个 warp group 就足以饱和功能单元。但联合版的最终实现反而比 Twill-SWP 略差：两者起初都在约 645 TFLOPS，TMA multicasting 这个正交优化偏向帮了 modulo-scheduled 版本。作者说，要是 modulo scheduling 早就在 Triton 这类系统里，FA3 的这一环就不用人去发现了（§6.2.1，p.1884）。

Blackwell forward（§6.2.2，Figure 8、9，p.1884-1885）：联合求解发现的策略与 FA4 论文提出的完全相同。变延迟操作与 TC GEMM 各占独立 warp，两个 sub-tile 的 softmax 分两组 warp，accumulator rescale 放第三组。rescale 单独成组的理由是 TMEM 读要 blocking 同步，放在发指数的 warp 上会打断流水线；代价是引入跨 warp 通信，求解器把这段延迟与同步也排进了日程。实现到 FA4 的 2% 以内（16384 序列长）。对照组证明 joint 不可省：Triton 有启发式复刻 FA4 的 rescale 拆分，套到纯流水版本或默认翻译上都没有收益（§6.2.2，p.1884-1885）。

反向构造的不可满足案例（§6.2.2，p.1885）：减少 warp 数、取消 sub-tile、禁止跨 warp 通信，三者都能让最小 I 不可满足，迫使搜索更大的 I 与 L。作者用它们展示搜索空间的复杂度，也侧面说明没有技术框架时人工导航有多难。

Hopper backward（§6.3.1，Figure 10，p.1885）：这个内核寄存器受限。FA3 没做跨迭代 ILP 的流水线，Twill 同样只找到迭代内 ILP，跨迭代被寄存器容量挡死，据此确认 FA3 开发者没有漏掉性能。参考 FA3 实现仍比 Twill 的快 11%（16384 序列长），原因是 FA3 用了 80×128 的非 2 幂 tile 配更大的 GEMM；Triton 只支持 2 幂 tile size，Twill 本身没有这个限制（§6.3.1，p.1885）。

Blackwell backward（§6.3.2，Figure 11，p.1886）：Triton 目前无法为 Blackwell 生成代码，它构造不了含 aliasing 的 Tensor Memory 分配。Twill 先找到只用两组 warp 的 ping-pong 策略，与 FA4 的三组不同；人工检查寄存器放得下，ptxas 却因主循环大量 spill 打掉了性能。收紧每线程寄存器预算、允许三组 warp 之后再跑，Twill 找到与 FA4 实质相同的策略（Twill-LR），ptxas 分配成功，还拿到更小的 initiation interval。作者以此说明寄存器与 warp 用量没法分开推理，这种联合判断交给求解器最合适。整体差距不大则是另一个信号：Blackwell TC 吞吐高到 single-pass backward 已成带宽受限，卡点在每迭代的 atomic reduction（§6.3.2，p.1886）。

搜索时间（§6.4，Table 1，p.1886-1887）：五组实验总计 18 到 242 秒，其中 ZLP 阶段 1-41 秒、SMT 阶段 17-201 秒。最有信息量的是 Bwd B100：最小 I=15 联合不可行，最终落到 I=20。这样的内核与机器组合确实存在，纯 modulo scheduling 预言的 initiation interval 根本没有可实现的 WS 策略，等于给「必须联合求解」的主张做了实证。对照 PipeThreader（OSDI '25）：它搜出同一 Hopper forward 策略要 315 秒，Twill 只要 28 秒，快一个数量级；而且 PipeThreader 依赖 profile、给不出最优性保证，其 producer/consumer 式启发式 WS 推不出 Blackwell 策略（§6.4、§7.2，p.1886-1887）。

## 总评

这篇论文的最大贡献不是某个具体调度，而是把「SWP 与 WS 必须联合决策」从口号变成带约束清单的技术框架：§3.2 的四个代码生成障碍逐一落进 §4 的三组约束（Figure 4、5、6），FA3 与 FA4 的专家调度被求解器从零复原，等于给两代 GPU 上的注意力内核调度做了最优性公证。对刚拿到新架构、专家调度还没孵化出来的窗口期，这种「从高层描述直接搜出最优策略」的能力正对 FA3 迟到一年那类问题（§1，p.1876）。

工程实用性是另一回事，作者自己也不遮掩。分钟级求解时间是明确的非目标，拿它换最优性保证，定位是部署前的离线工具或开发辅助（§5.4，p.1883）。Triton 集成没有走通，最终代码靠 hand-compile（§6.1，p.1883）。内存分配、布局转换、同步放置、ptxas 寄存器分配这些正交环节都在联合问题之外，却足以决定一个理论最优调度的生死：Blackwell backward 的两 warp 策略被 ptxas spill 打败就是现成的例子（§6.3.2，p.1886），Hopper forward 上联合版反而不及纯 SWP 版也是（§6.2.1，p.1884）。所以 Twill 现阶段更像调度设计工具加最优性证明器，不是一个能直接接进生产编译管线的 pass。

不能外推之处要说清楚。结论绑在 FMHA 一个算法族上，其他 compute-bound 内核没有验证；只支持单层嵌套循环无额外控制流，多层循环要用 SWP 文献的 hierarchical reduction，论文留给未来工作（§5.4，p.1883）；tile size 是外生输入，要人工或 auto-tuner 定（§5.4，p.1883）；所谓最优是相对于约束模型的，成本表与归一化参数决定保证的含金量（见疑点 3）。

仓内关联：与 [MPK](07-mpk-mega-kernel-compiler.md) 同属 OSDI '26 GPU 编译线，一个把多 GPU 推理程序 mega-kernel 化跑在运行时里，一个在单内核内求最优调度，正好是编译栈相邻的两层；mega-kernel 的工程综述见 [kernel 编译器与 megakernel](../../../02_gpu_programming/05_compiler/01_kernel-compiler-megakernel.md)。与仓内 GPU 编程的 warp 级内容互补：[warp 级编程](../../../02_gpu_programming/02_cuda/14_warp_level_programming.md)讲 WS 的手工写法，[异步拷贝流水线](../../../02_gpu_programming/02_cuda/16_async_copy_pipeline.md)讲单线程视角的软件流水，[FlashAttention forward CUDA 实现](../../../02_gpu_programming/02_cuda/23_flash_attention_forward_cuda.md)与 [backward 实现](../../../02_gpu_programming/02_cuda/26_flash_attention_backward.md)正是本文复现目标的手工版本，Triton 侧可对照 [Triton 入门与 CUDA 对比](../../../02_gpu_programming/02_cuda/27_triton_intro_vs_cuda.md)看 Triton 为什么在本文场景里接不住最后一棒。

## 疑点与待核

1. 「within 1%」的口径只在 Hopper forward 的 16384 序列长一处成立（§6.2.1，p.1884），Blackwell forward 是 2% 以内（§6.2.2，p.1885）；引言概括为「与 cuDNN、Flash Attention 等手工实现差距 1% 以内」（§1，p.1876），但 backward 侧没有对应的百分比，Hopper backward 还落后参考 FA3 达 11%（§6.3.1，p.1885）。引用时按内核逐条给数，不要用引言的 1% 概括全部。
2. 联合版在 Hopper forward 的最终实现不如只做 SWP 的 Twill-SWP（§6.2.1，p.1884），论文只说最初两者相当（约 645 TFLOPS）、差距来自 TMA multicasting 的正交收益，没有给出最终落点差多少。「约束模型下最优」与「端到端最快」之间的缝隙，这是最直接的一个证据，值得在复现时量化。
3. 最优性是相对于 cost model 的。成本来自公开文档（CUDA C++ Best Practices Guide）或直接测量（§5，p.1881），论文没有逐项列出所用 cycle 数及来源精度；cost normalization 的 U=300 本身就以放大比值为代价换求解速度（§5.2，p.1882），它对最终调度选择的灵敏度没有单独评估。换一份成本表，「最优」可能换一个样子。
4. 性能数据全部只在 Figure 7、8、10、11 的柱状图里，正文除约 645 TFLOPS 一处外没有 TFLOPS 数字清单；1%、2%、11% 的对比点都落在 16384 序列长一处，其余序列长的差距需要读图估计。另外 Table 1 注明 I、L 因 cost normalization 而跨程序不可比（Table 1 注，p.1887），归一化参数的选择会影响搜索过程本身，复现实验时这两个变量要固定下来。

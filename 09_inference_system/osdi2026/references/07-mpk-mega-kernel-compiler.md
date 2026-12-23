# 07 · MPK：把 multi-GPU 推理编译成一个 mega-kernel

> OSDI '26 论文精读笔记。来源：`../papers/07_mpk-mega-kernel-compiler.pdf`（USENIX 官方 proceedings，2026-12-22 下载）。文中数字均为论文口径（作者实测或论文引用）。

## 一句话

MPK（Mirage Persistent Kernel）把多 GPU 模型推理的整张计算图编译成单个 persistent megakernel：算子拆到 SM 粒度的 task，依赖收成 event，运行时在 kernel 内部用去中心化调度跑完整个模型，kernel 边界不复存在，计算与通信的细粒度重叠变成图调度的自然结果（Abstract，p.1909；§1，p.1910）。

## 问题与背景

kernel-per-operator 执行模型有三条结构性限制（§1，p.1909-1910）。第一，同一 stream 上前后两个 kernel 之间存在隐式 barrier：上一个 kernel 的全部线程结束，下一个才能开始。这保证了正确性，也堵死了跨算子软件流水。NVIDIA 的 PDL（programmatic dependent launch）允许同 stream 前后 kernel 部分重叠，但论文指出采用 PDL 需要大改 kernel 结构与控制流，工程代价高（§1，p.1909）。第二，依赖只在算子粒度上表达，通信必须等整个前置算子算完：MatMul 后接 AllReduce 时，AllReduce 的每个分片其实只依赖 MatMul 输出的一小块，却要等全部完成（§1，p.1909；§2.1 Figure 3，p.1911）。第三，一次推理要发射成百上千个 kernel；CUDA Graph 能压发射成本，但它是静态的，控制流、张量形状、依赖关系一变就要重建（§1，p.1910）。

自动生成 megakernel 的路此前走不通，原因在生态：PyTorch、Triton、TVM 都不支持端到端 megakernel 生成，通信归 NCCL/NVSHMEM、attention 归 FlashInfer/FlashAttention、自定义计算归 Triton，碎片化的库难以收进一个 kernel（§1，p.1910）。已有的 megakernel 全是手工作品：FlashDMoE 把 MoE 计算与跨卡通信融进单个 kernel，Spector 等人手工实现了 LLaMA-1B 低延迟 megakernel，都要求深度 GPU 专业知识且不跨模型、不跨 GPU（§2.2，p.1912）。MPK 的定位是把这件事交给编译器。

## 核心设计

### SM 级任务图 tGraph

MPK 的表示层把粒度从算子降到 SM：tGraph 的节点要么是 task（在单个 SM 上执行的计算或通信单元），要么是 event（跨 task 的同步点）。task 对触发 event 只有出边、对依赖 event 只有入边；event 收齐所有关联 task 的通知后激活（§3，p.1912，Figure 4）。依赖分析的做法是枚举共享张量的两个算子的全部 task 对，只在其输出区域与输入区域重叠时插入 event（§4.1，p.1913）。MatMul→AllReduce 因此可以拆成 task 对级别的依赖，计算密集与通信密集的 task 在不同 SM 上并行（§3，p.1912）。论文把 tGraph 定位为 CUDA Graphs 的下层扩展：同样是静态实例化，但 CUDA Graphs 的同步被 stream 语义锁在 kernel 边界，tGraph 显式建模算子内与算子间的依赖（§3，p.1912）。

### 编译器：从算子图到可执行图

编译管线五步（§4，Figure 5，p.1913-1914）。算子分解按输出张量切分，默认生成与 SM 数成比例的 task 数以均衡负载，用户可指定各维并行度（§4.1，p.1913）。事件融合有两个互补规则：successor-set fusion 合并消费集相同的事件，predecessor-set fusion 合并生产集相同的事件，各自给出形式化定义（Definition 4.1/4.2，p.1913-1914）。tGraph normalization 在 task 的 fan-in/fan-out 超过一处时插入空 task 与新 event，把每个 task 的事件数压到至多一，换取无间接索引的定长描述；实测开销小于 1%，因为真实模型「深而不宽」，几乎不含 fork/join（§4.1，p.1914；§6.7，p.1921）。tGraph linearization 用 BFS 把同一 event 触发的 task 排成连续区段，event 的 fan-out 只需首尾两个索引编码，不再存显式列表（Algorithm 1，p.1914）。task 的 CUDA 实现复用 Mirage 超优器在 thread block 层搜索，生成含软件流水、寄存器复用、layout 优化的 device function（§4.2，p.1915）。

### 运行时：kernel 内的去中心化调度

GPU 的 SM 被划成 worker 和 scheduler 两类角色，kernel 启动时固定，无运行时切换开销。每个 worker 占一个物理 SM，维护独立 FIFO task 队列；scheduler 以 warp 粒度组织，每 SM 至多 4 个 scheduler warp，轮询 event queue，把激活 event 对应的 task 派给 worker（§5，p.1915，Figure 7）。论文原文的术语是 decentralized scheduling：每个 scheduler 用本地状态派任务，避免全局协调的通信与同步开销（§6.1，p.1918）。评估配置固定留 4 个 SM 做调度，A100/H100/B200 分别有 104/128/144 个 worker（Table 1，p.1918）。

事件驱动模型让调度对互联拓扑无感：通信与计算统一表示为同一个 tGraph 里的 task，由同一批 scheduler 派发，链路快只是更早触发 event、更早释放下游，慢则只延迟依赖它的 task，scheduler 不需要知道链路带宽或拓扑距离，同一张图可直接跑在 NVLink 域内和跨节点网络上（§5.1，p.1915-1916）。collective 通信被编译拆成 NVSHMEM 数据传输 task（基于 `nvshmem_signal_wait_until`）加本地 reduction task，从同步集体操作变成异步 task（§6.5，p.1920）。MoE 的 all-to-all 同样落进 dispatch/combine 通信 task，重叠靠 event 触发，不依赖 CUDA stream 或 host 同步（§6.4，p.1919）。

task 派发分 JIT 与 AOT 两种（§5.2，p.1916）。执行时长数据相关的算子（如 attention）标 JIT，event 激活后 scheduler 才派，先做完的 worker 自然多干，扛负载不均，代价是 worker 与 scheduler 之间两跳同步；全局 barrier 之后的不均衡已被抹平，剩余算子标 AOT，启动前按 round-robin 预放进 worker 队列，worker 只需本地等 event，一跳同步。worker 优先执行 JIT 队列，JIT 空了才看 AOT 队列首任务的依赖是否就绪。

### 让流水线跨 task 跑起来

共享内存本是 thread block 私有、kernel 生命周期内独占的，跨 task 流水要求两个 task 同时持有。MPK 把共享内存改成页式抽象：定长页按需 acquire、用完 release，且一旦释放过就不得再申请，这个单调使用模式简化了调度（§5.3，p.1917）。评估配置页大小 32 KB，A100/H100/B200 每 SM 分别有 5/7/7 页（§6.2，p.1918）。在此之上，task 被拆成 pre-load 与 compute 两阶段，前一个 task 发完自己的传输指令、且页数够用时，后一个 task 的预取就开工，中间靠 SM 内屏障保证不冲突（§5.3，p.1917）。

### 动态负载

LLM serving 需要的机制被搬进 kernel：continuous batching 与 paged attention 做成单个 task，scheduler 处理 start event 时清理上一轮、接纳新请求、更新 KV cache 元数据（§5.3，p.1918）。batch size 用 2 的幂（直到上限）各编译一张 tGraph，运行时按当前 batch size 选图（§5.3，p.1918）。

## 效果与代价

评估环境（§6.2，p.1918）：五个模型（Qwen3-0.6B、Llama-3.2-1B-Instruct、Qwen3-1.7B、Qwen3-8B、Qwen3-30B-A3B），三代 NVIDIA GPU（A100/H100/B200），bfloat16，offline batched inference，prompt 64 tokens、生成 1024 tokens，batch size 1 到 16，每点取五次运行的中位数（Appendix，p.1926）。基线 vLLM 与 SGLang 配齐了 paged attention、continuous batching 和 FlashInfer/cuBLAS 等专用库（§6.3，p.1918）。

单卡结果（§6.3，p.1918，Figure 9 p.1919）：单 batch 下 MPK 对 vLLM/SGLang 提升 1.0–1.7 倍，小模型与新 GPU 上收益最大；Qwen3-8B 在 A100 上单 token 解码延迟从 14.5 ms 降到 12.5 ms，逼近论文估算的硬件下界 10 ms（16 GB 权重按 1.6 TB/s 带宽）；对 native PyTorch 加速超过 10 倍。多卡（§6.5，p.1920）：Qwen3-1.7B 张量并行扩到 8 张 H100，对 SGLang/vLLM 1.1–1.4 倍，对 PyTorch 至多 10 倍。MoE case study（§6.4，p.1919-1920）：混合负载均衡器拿 topk-softmax 产出的 meta-tensor 在运行时细化分配，对 SGLang-MoE 1.07–1.18 倍（Figure 10 p.1919）；gather 融进 GEMM 的数据加载阶段，省掉独立 gather task，SGLang 上这一预处理在 Qwen3-30B-A3B batch 1 时占 MoE 总时间至多 11%。

消融（§6.6，p.1920-1921）：跨 task 流水使 Qwen3-8B 最后一层线性层快 1.2–1.3 倍，且胜过 cuBLAS 编译核；计算-通信重叠降单轮延迟 1.1 倍。launch 开销是对照最悬殊的一项：Qwen3-8B 每 token 发射 293 个 kernel，eager 模式单次 3.8 µs、合计 1.1 ms/token，CUDA Graphs 单次 0.8 µs、仍剩 0.2 ms/token；MPK 的 kernel 内调度器只占总运行时间 0.28%。编译器各阶段（§6.7，p.1921，Table 2）：Qwen3-8B 的 293 个算子分解出 13,867 个 task；事件融合把 69,000–162,000 条生产者-消费者依赖压到 1,142–2,366 个 event，压缩比 37–118 倍（MoE 模型最高）；linearization 把依赖元数据的显存占用降 4.4–15.0 倍。

代价主要三处（§7，p.1921）。寄存器按所有 task 类型中的最大需求固定，无法按 task 回收；每卡要交出 4 个 SM 给调度；task 描述 352 字节一条，靠预取进共享内存来摊访问成本（§5.3，p.1917）。工程规模约 44K 行 C++、42K 行 CUDA、10K 行 Python，用法是 `torch.compile(backend=MPK)`（§6.1，p.1917）。开源在 github.com/mirage-project/mirage，artifact 冻结在 `tgx-osdi26-ae` 分支（commit 8b981a4），Zenodo 存档 DOI 10.5281/zenodo.20563064，依赖 CUDA 12.8、PyTorch 2.7、transformers 4.57.1，单卡复现需 A100/H100/B200，Qwen3-30B-A3B 至少 80 GB 显存（Appendix，p.1926）。

## 总评

这篇论文把 Mirage 系（TASO、Mirage、MPK）的优化边界一路推到了执行模型本身。TVM 与 Mirage 改写的是「kernel 怎么生成」，MPK 的问题是「kernel 之间的边界还要不要存在」，tGraph 加 in-kernel runtime 的组合是对 CUDA Graphs 与 PDL 的正面替代，§6.6 的消融给了这组主张逐条的数据支撑。「first automatically transformed multi-GPU inference into a megakernel」的首创声明要打一点折扣：related work 自己承认 TileRT 也把算子拆成 tile 级 task 跑单个 persistent kernel，论文以「TileRT 是 runtime 而非 compiler」划界（§8，p.1922），两者的能力边界值得对照源码确认。

不能外推之处很明确。收益集中在中小模型、单 batch、新硬件：Qwen3-30B-A3B 在 B200 的 batch 16 上只剩 1.0 倍（Figure 9，p.1919），计算量越大、基线越成熟，launch 与边界的占比越小。全部评估是 offline、64 token 短 prompt、batch 上限 16 的设定，在线服务、长上下文、chunked prefill、投机解码均未出现。还有一部分收益与 megakernel 无关：论文明说 page allocation 与 request scheduling 搬进 kernel 是三大收益来源之一（§6.3，p.1918），这属于 CPU 侧调度实现水平的差距，kernel-per-operator 系统同样可以优化。

仓内关联：本笔记与《[launch、occupancy、overlap：什么时候手写 kernel，什么时候交给编译器](../../../02_gpu_programming/05_compiler/01_kernel-compiler-megakernel.md)》构成学术对位。工程文章从 overhead-bound regime 出发回答「边界什么时候值得消除、由谁来消除」，把 MPK 放在 TVM（算子级 schedule）→ Mirage（三层联合搜索）→ MPK（执行模型）的三级接管终点上，并用单卡微基准自测了 launch-bound 的量级；本笔记补齐论文的完整编译管线、运行时机制与评估口径，两者对 293 个 kernel、eager 1.1 ms/token 这组核心数字的引用一致。差异在核对基准：工程文章核对的是 arXiv 2512.22219 v2 与 mirage-project `mpk` 分支 `d90383d`，论文定稿 artifact 在 `tgx-osdi26-ae` 分支 commit 8b981a4（Appendix，p.1926），分支与提交号不同，对照代码时需先对齐版本。

## 疑点与待核

1. 「接近硬件极限」的下界口径偏宽：10 ms 只按权重搬运估算（16 GB @ 1.6 TB/s），不含 KV cache 读写、激活与通信（§6.3，p.1918）。12.5 ms 距这个放宽后的下界还有 25%，论文的「逼近」表述依赖这个单一项估算。
2. 非 2 的幂 batch size 如何选图未说明：论文只为 2 的幂 batch size 生成 tGraph，运行时「selects the appropriate tGraph based on the current batch size」，BS=5、BS=7 映射到哪张图、是 pad 还是低效执行，论文未说明（§5.3，p.1918）。
3. 编译期开销未报告：Table 2（p.1921）只给图规模统计，没有编译时长；动态 batch 是否触发重编译也只有间接线索，编译成本是否影响可用性待查源码。
4. 多卡评估范围窄：Figure 11（p.1920）只有 Qwen3-1.7B 张量并行在单机 8 张 H100 上的结果，MoE 只在单张 B200 上测过（§6.4），expert-parallel 跨节点的端到端数字缺失，「multi-GPU」主张的外推受限。

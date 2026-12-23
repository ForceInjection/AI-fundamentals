# 03 · DirectKV：NVLink-C2C 上的零拷贝 KV 卸载

> OSDI '26 论文精读笔记。来源：`../papers/03_directkv-zero-copy-kv-offloading.pdf`（USENIX 官方 proceedings，2026-12-22 下载）。文中数字均为论文口径（作者实测或论文引用）。

## 一句话

DirectKV 是作者自称（to our knowledge）首个面向 GH200/GB200 这类 NVLink-C2C 平台的零拷贝 KV 卸载系统：KV 全程留在 CPU pinned memory，attention kernel 拿 device-visible 指针直接读，不再设 GPU staging buffer；用 CPU-memory-aware tiling 把带宽压力从互联挪到 HBM，warp 级流水盖住取数停顿，KV 投影与注意力融合成单个 kernel 消掉往返搬运。GH200 上 GPU 显存用量降 43%，CPU–GPU 传输量对 naive zero-copy 至多减 50%，端到端对现有卸载系统平均 1.2×（Abstract, p.39；§7.3–7.4, p.48–50）。

## 问题与背景

作者 Shutian Luo 与 Haiying Shen，弗吉尼亚大学，正文 13 页（proceedings pp.39–51），参考文献 pp.51–54；代码开源在 `github.com/shutianluo/DirectKV`（脚注 1，p.40）。

KV cache 随序列长度与模型维度线性增长，128K 上下文的十亿级参数模型光 cache 就要几百 GB（§1，p.39，引 [28]），卸载是常规动作。论文把现有做法归成几条线，并指出一个共同死结：attention kernel 默认所有操作数都在 HBM 里，所以不管 KV 存在哪，用之前都得先 stage 进 GPU 显存，critical path 上始终压着额外传输和一块 GPU 常驻 buffer（§1，p.39–40）。

swap 路线（FlexGen、Pie 等）的代价在 §2.2.1（p.41，Fig 1 红色路径）讲得最全。KV 先放 CPU 内存，用前经 copy engine 拷进大块 GPU staging buffer；PCIe 64 GB/s 对 HBM 4 TB/s，搬运本身是瓶颈，buffer 要大到能藏住传输延迟，白占 HBM；逐层 swap-in 再 swap-out 让互联流量翻倍。还有一个工程细节：swap 的 `cudaMemcpyAsync` 地址随每步选中的 KV block 变化，会逼 CUDA Graph 更新甚至重捕获，graph replay 的收益被吃掉（§2.2.1，p.41）。把注意力整个搬上 CPU 的路线（FastDecode 等）换来了零 PCIe 传输，代价是弃用 GPU 算力（§1，p.39）。

零拷贝路线（Fig 1 绿色路径，§2.2.2，p.41）是 GPU kernel 直接读 CPU 侧 KV：没有显式拷贝，没有 staging buffer；KV block 的动态选择只改 kernel 输入，不改 graph 拓扑，天然兼容 CUDA Graph。但 naive 版本性能不能看。作者用 n=10240 的方阵乘法做案例研究（每矩阵 400 MB，B 放 CPU 内存直接读）：PCIe 上慢 20× 以上（1122 ms 对 56 ms），NVLink-C2C 上仍慢 2×（106 ms 对 52 ms）；省显存倒是真的，比 Baseline 少 50%（§2.3，p.41–42，Fig 2）。归因两条：O(n³) 计算反复从 CPU 内存取 B，互联带宽差被完全暴露；L2 命中率从约 77% 掉到 32.3%，跌幅 58%（§2.3，p.42，Fig 3）。

机会在硬件与访问模式两端。GH200 的 NVLink-C2C 提供至多 900 GB/s 双向带宽，是 PCIe Gen5 的 7×（§1，p.39）；长上下文注意力的 KV 访问天然粗粒度，每个 SM 取约 100 KB 的 KV tile，100 多个 SM 并发取，聚合流量到 MB 级，这种负载吃持续带宽、不吃访问时延（§2.2.2，p.41）。带宽仍只有 HBM 的四分之一左右，于是问题变成：能不能设计 kernel，让 CPU–GPU 互联对同一份数据只承压一次，把重复访问转移给 HBM。

## 核心设计

总体结构四个组件（§3，p.44，Fig 8）：Kernel Generator 离线按 `<T, Dim, N>`（精度、KV head 维度、tile 尺寸）做 C++ 模板实例化，预编译候选 kernel 池（§4.2，Listing 1，p.45）；Kernel Adaptor 运行时按精度与 phase 匹配最近的实例（§4.3，p.45）；Attention Fusion Engine 把 KV 投影与注意力合成一次 launch；KV Cache Manager 用 `cudaHostAlloc` 分配 pinned 内存存 KV，prefill 写入各层初始 KV，decode 只追加最新 token 的新 KV，驻留复用（§6，p.47）。SMEM 是硬约束：每 SM 的 L1/SMEM 池（GH200 上 256 KB）按 α=80% 划给 SMEM，逻辑上分投影区（X、Wk、Wv tile）与注意力区（K、V、Q、O），K 复用 Wk 的 buffer、V 复用 Wv 的 buffer；默认两段流水使缓冲需求加倍，容量约束写成 α·P ≥ 3·m·size(T)·(Dim·N)（式 1，§4.1，p.44），由它反推合法配置集交给离线编译。

### CPU-memory-aware tiling

这是全文的核心想法，先用 GEMM 案例讲透，再搬进 attention（Algorithm 1，§5.1，p.45）。NativeTiling 对每个 (i,j,k) 三元组都要重取 B tile，B 的流量随 O(n³) 放大；CpuAwareTiling 把 B 设为 stationary，每对 (k,j) 只取一次、跨所有 i 复用，B 流量降到 O(n²)。代价是 C 每步都要从 HBM 读出累加再写回，流量从 2·O(n³) 涨到 3·O(n³)。本质是把带宽压力从互联挪到 HBM：微基准里 B 的 CPU→GPU 流量从 33.5 GB 压到 0.4 GB，HBM 侧流量涨到 61.8+33.9 GB，延迟 106→54 ms，L2 命中率 32.3%→75.1%（§2.4.1，p.42–43，Fig 4–5）。

搬进 attention 时迭代对象按 phase 选（§5.1，p.45–46）。prefill 遍历 Q：KV 在 CPU 侧，取一次很贵，Q 在 HBM 里反复读便宜，对应 CpuAwareTiling。decode 每步只有一个新 token，Q 长度为 1，改成遍历全部缓存 (K,V)，每对只走一遍，中间输出 ot 留在寄存器不反复读 HBM，对应 NativeTiling。

### KV 生成与注意力融合

常规实现里投影与注意力是两个 kernel，生成的 K/V 必须先写回 CPU 内存更新 cache，再被注意力 kernel 读回来，一来一回都是互联流量（§2.4.3，p.43）。DirectKV 把两者合成一个 kernel：投影产出的 K/V tile 留在 SMEM 里立即被注意力消费，CPU 内存只承担一份写回，即 cache 更新本身（Fig 9，p.46）。微基准显示 separate kernel 的 HBM 吞吐比 fused 低 15.8%，融合后 1.9 TB/s，延迟 85→57 ms（§2.4.3，p.43，Fig 7）。

fused prefill kernel（Algorithm 2，§5.3，p.46）起三个 warp group：producer 从 HBM 取 tile，consumer 做投影与注意力计算，storer 把 K/V 零拷贝写回 CPU 内存。RoPE 在 kernel 内联完成，K tile 之间无依赖，可跨 SM 并行。注意力按 Q 迭代，streaming softmax 的中间量（m、ℓ）逐 tile 更新；为避免不同 SM 之间对 O 的写读冲突，按 head×batch 维度切分 SM，8 个 head 乘 32 的 batch 超过 GH200 的 132 个 SM，保证没有两个 SM 同时处理同一 head–batch 对的不同 KV tile（§5.3，p.46–47）。fused decode kernel（Algorithm 3，§5.4，p.47）只要两个 warp group：每步只有一个新 (K,V) 对要写回，storer 的活由 consumer 兼任。

### warp 级流水

Hopper 的 SM 内多个 warp group 可并行执行不同任务，producer 取下一块 tile 时 consumer 正在算当前块，TMA 硬件拷贝引擎承担异步搬运（§5.2，p.46）。微基准对比不开流水的版本：传输数据量几乎相同，HBM 吞吐 0.3→1.3 TB/s（4.3×），延迟 54→48 ms，降 11%（§2.4.2，p.43，Fig 6）。论文对这组优化的定位是藏停顿：CPU 内存访问造成的 stall 被重叠进计算，而不是靠更大的 buffer 藏延迟（Abstract，p.39）。

## 效果与代价

评估环境（§7.1–7.2，p.47–48）：单卡 NVIDIA GH200（Hopper GPU，96 GB HBM3，CPU 侧 LPDDR5X，容量论文未写明），CUDA 12.4、PyTorch 2.3、CUTLASS 3.0+ CuTe；原型在 FlashAttention-3 上扩展，约 5300 行 CUDA/C++，Python 绑定接 PyTorch 2.2。互联对照用 H100（PCIe Gen5），与 GH200 同款 GPU 架构（§7.4.3）。模型 Llama-3.1-8B 与 OPT-13B/30B；负载 ShareGPT 与 Alpaca，Poisson 到达，主实验请求率至多 30 req/s、上下文 1k–32k，另有更高压力的 stress case（只描述行为，未给图）。基线四个：SGLang（HBM 常驻，上限参照）、Pie（NVLink-C2C staging swap）、FlexGen（多层卸载加 4-bit 压缩）、Neo（部分注意力与 KV 卸载到 CPU）。

主要数字（作者实测）：

- 端到端延迟（§7.3.1，p.48–49，Fig 10）：Llama-8B 在 30 req/s 下 DirectKV 0.75 s，其余卸载系统 1.55–2.95 s；OPT-13B 30 req/s 下 0.75 s 对 1.55–3.95 s，SGLang 在最高速率 OOM；OPT-30B 下 SGLang 只撑低速率，DirectKV 到 30 req/s。SGLang 装得下时仍然最快，DirectKV 的定位是装不下时的性能与容量折中。
- 上下文扩展性（§7.3.2，p.49，Fig 11a）：各序列长度下平均 1.2× 加速；16k 时对 Neo/Pie 约 1.3×、对 FlexGen 约 1.7×；32k 时 Neo、Pie、SGLang 全部 OOM，FlexGen 延迟高企。
- 显存（§7.3.3，p.49，Fig 11b）：平均 GPU 占用 SGLang 92 GB、Neo 86 GB、Pie 88 GB、FlexGen 74 GB、DirectKV 47 GB，比卸载基线平均省 35 GB，即 43%。
- 消融（§7.4，p.49–50）：CPU-aware 对 naive zero-copy，CPU–GPU 传输量至多降 50%（Fig 12a）、推理延迟至多降 70%（Fig 12b）；fused 对 separate kernel，HBM 吞吐至多 3.5×、延迟 2.5–3.0×（Fig 13）；NVLink-C2C 对 PCIe，attention 延迟至多 4.2×（Fig 14，该实验在 512 序列长度下测）。
- 论文自述边界（§8，p.50）：PCIe 平台上 DirectKV 主要当容量扩展手段，吞吐收益受互联带宽限制；不用 GH200 的统一页表（UPT）也不依赖硬件一致性，理由是 KV 不会被 CPU 并发更新，普通 pinned memory 加 device-visible 指针就能跑到相当的 NVLink-C2C 带宽（作者口径），因此可推广到 UPT 之外的平台；定位为 vLLM/SGLang 的执行层补充，不改调度、组批与驱逐策略，接入点是给 KV allocator 加 CPU-pinned 支持；跨机 context-parallel、host 内存压力、回落到 pageable 或磁盘层时收益缩水，均留作未来工作（§8.3）。

## 总评

这是一篇 kernel 层贡献为主的论文，价值在于把「零拷贝」从直觉变成带量化归因的工程设计。作者先测出 naive zero-copy 输在哪里：CPU 侧流量被 O(n³) 放大到 33.5 GB，L2 命中率掉 58%（Fig 3–4，p.42）；再给出「互联承压一次、HBM 承压多次」的 tiling 反转。每一步优化都有独立微基准背书（Fig 5、6、7），主张与证据的对应关系在这批 KV 论文里算干净的。摘要里 1.2× 的端到端加速是全部主张中最不起眼的数字，也是最诚实的：作者没有拿它去跟 HBM 常驻的 SGLang 比吞吐，而是明说 SGLang 装得下时仍然最快，DirectKV 卖的是装不下时的容量与性能折中（§7.3.1，p.48–49）。

不能外推的数字要拆开看。43% 显存节省的分母是三个卸载基线的平均值（各自 74–88 GB 不等），换成只对 FlexGen（74 GB）算就缩到约 36%；「传输量至多降 50%」是 CPU-aware 对 naive zero-copy 的自比口径（详见疑点 1）；4.2× 出自 512 序列长度的实验。所有数据都在 GH200 单卡，TP/PP 只有 §8.3 的定性讨论，没有实测。更深一层的适用前提是 KV 足够大、传输在端到端里占比足够高。三个模型的 KV 尺寸差异很大（Llama-3.1-8B 用 GQA，OPT-13B/30B 用 MHA，此为论文外公开事实），论文把三模型并排给区间却不做分模型归因；端到端只有 1.2× 而传输量减半，说明传输在这些负载里并非主导，这个落差论文没有解释。

仓内关联：本篇与 [Strata](01-strata-hierarchical-context-caching.md)、[ECHO](02-echo-kv-offloading-lossless-prefetching.md) 同属 KV 分层光谱的三档，Strata 管静态分层的搬运与调度，ECHO 做动态卸载加稀疏预取，DirectKV 走零拷贝（KV 根本不进 HBM）。平台差异是关键：DirectKV 绑定 GH200/GB200 的 NVLink-C2C（900 GB/s），Strata 与 ECHO 的测试床都是 PCIe Gen5（64 GB/s）；论文 §2.3 自己测过 PCIe 上零拷贝慢 20×，这条路线在 PCIe 平台上不成立。三者互补而非竞争：DirectKV 在 §8.1 明确不接管调度与分层缓存，恰好是 Strata（已在 SGLang 生产）之外的那块，即 KV 已经在 CPU 内存上时 attention 怎么算。可对照读的是两篇论文各自的 GH200 实验：Strata-IO 把持续传输带宽拉到 150.50 GB/s，走的仍是 staging 路径（见 Strata 笔记 §5.4，p.12），DirectKV 用零拷贝给出同一问题的另一种解；两篇都没有做「Strata 调度加 DirectKV 执行」的组合实验，这是仓内可以持续跟踪的空白。

## 疑点与待核

1. 「传输量降 50%」的对比对象前后不一。摘要与引言写「Compared to prior offloading approaches [34, 46, 53] … reduces CPU–GPU transfer volume by up to 50%」（p.39–40），但全文唯一给出 50% 传输对比的是 §7.4.1 里 CPU-aware 对 naive zero-copy 的自比（Fig 12a，p.49）；对 Neo/Pie/FlexGen 的传输量对比图没有出现。引用这条数字只能按自比口径，不能当作对现有系统的实测优势。
2. 互联对照实验的负载偏短。Fig 14 的 PCIe 与 NVLink-C2C 对比在 512 序列长度下进行（Fig 14 标题，p.50），与论文 long-context 定位不符；「attention 延迟至多 4.2×」不能当长上下文口径引用。加上作者自述 PCIe 上 DirectKV 只是容量扩展（§7.4.3，p.50），全部性能主张实质依赖 NVLink-C2C 平台。
3. host 内存容量与驱逐机制是空白。GH200 的 LPDDR5X 容量未写明，KV pinned pool 设多大、满了之后如何驱逐或回落，论文没有实验，§8.3 只承认 host-memory pressure 是 limitation。对比 ECHO 明确给了 1.8M token host pool 与驱逐设计，这一块在 DirectKV 里没有对应物，复现或落地时需要自己补。
4. 微基准与端到端之间的收益落差未解释。§2.3–2.4 的案例研究是 n=10240 的 GEMM 代理，106→54 ms 等数字属 GEMM 口径，不能直接当 attention kernel 收益引用；端到端 1.2× 与传输量减半并存，论文没有给延迟分解来定位剩余瓶颈。模型侧 OPT 与 Llama 的 KV 结构差异对收益的影响被区间数字掩盖，分模型归因缺失。

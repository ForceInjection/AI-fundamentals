# 02 · ECHO：原生稀疏注意力的无损 KV 预取卸载

> OSDI '26 论文精读笔记。来源：`../papers/02_echo-kv-offloading-lossless-prefetching.pdf`（USENIX 官方 proceedings，2026-12-22 下载）。文中数字均为论文口径（作者实测或论文引用）。

## 一句话

ECHO 在 SGLang 之上为 native sparse attention（DSA）LLM 做 host memory KV 卸载：cache 管理全部改写成可进 CUDA graph 的定长张量运算，预取利用 indexer 分数逐步数值可预测的性质融合进 indexer kernel，没预取到的 token 由 guaranteed recall 兜底，精度无损。8×H20 上 DeepSeek-V3.2 长上下文生成吞吐对 SGLang 最高 2.15×（§6.2, Figure 12a）。

## 问题与背景

作者来自上海交通大学、华为与贵州大学，正文 14 页（proceedings pp.17–30），代码开源在 `github.com/sjtu-zhao-lab/ECHO`，带 Artifact Evaluated 标识（论文首页）。

训练时稀疏注意力目前唯一在大规模模型上验证过的方案是 DeepSeek 的 sparse attention（DSA，论文引文 [13]）：一个 MQA 风格的 indexer 模块给每个 token 打 index score，取 top-k 做稀疏 MLA 计算，DeepSeek-V3.2 用 H_index=64、d_index=128，q′/k′ 用 FP8，ReLU 替代 softmax（§2.2）；GLM-5 系列也已采用（引文 [20]）。但稀疏只省计算不省显存，KV cache 照样随上下文线性增长，indexer 自己还多出一份 K cache，两个缓存加起来线性爬升（§1, §2.4）。论文 Figure 1 给了作者实测的账：DeepSeek-V3.2 在 8×H200 上，模型参数吃掉 60% 以上 HBM，AWQ 口径总共剩 4.1M token（单 DP worker 517K），FP8 口径 5.2M token（单 worker 655K）。MLA 的 latent cache 没法按张量并行切，SGLang 用 TP8+DP8 部署 MLA 时每个 DP worker 只装得下约 380K token，100K token 的请求只能并发 3 到 4 条（§2.4）。

更麻烦的是算力利用不起来。作者测了 sparse FlashLA 解码 kernel 在 H20 上的 TFLOPS 利用率：batch 8、64k 上下文下 dense kernel 97%、sparse kernel 只有 53%（Figure 2），原因是稀疏选择的显存访问不连续，要靠更大的 batch 才能喂饱硬件，而 batch 恰恰被 HBM 容量按住了。容量瓶颈就这样变成吞吐瓶颈（§2.4, Motivation 1）。

KV offloading 是直觉解法，作者指出现有系统的三条短板（§2.3, §2.4, Table 1）：

1. 不支持 graph 执行。动态 eviction/recall 依赖 CPU 侧控制流和变长张量切片，放进 CUDA graph 就断。而稀疏模型比 dense 更需要 graph：作者实测 DeepSeek-V3.2（sparse）开 graph 后吞吐 1.5×，DeepSeek-V3.1（dense）只有 1.2×（Figure 3a）；量化管理开销本身，SGLang allocator 一次 allocate+free 要 12 μs，作者实现的 graph-friendly allocator 压到 6–8 μs，延迟低 1.6–1.9×（Figure 3b）。Table 1 里 InfiniGen、FreeKV、CLO、ArkVale 等动态卸载系统全部不支持 graph 执行。
2. 预取有损。InfiniGen（引文 [26]）、FreeKV（引文 [30]）、CLO（引文 [62]）用层间或步间相似度预选重要 token 提前搬运，预测不准就引入精度退化，这类方法在复杂任务上的可靠性正是 DSA 这类训练时稀疏方案要绕开的问题（§1, §2.3）。
3. 预取时机错位。top-k 选择要等 indexer 对全部 L 个 token 算完分数才知道（解码每步 indexer 复杂度 O(L²)），recall 只能串行排在 indexer 之后，PCIe 带宽先闲着后打满（§2.4, Challenge 2）。作者用 DeepSeek-V3.2 在 H20 上实测：上下文接近 100K、命中率 90% 时，indexer 计算的延迟甚至能超过 recall 本身（Figure 4）。host-GPU 互联带宽比 HBM 低一到两个量级，这条路径不重叠起来，代价承受不起（§2.4）。

静态的 request-level 卸载（Strata 一类）推理时不降 HBM 占用也不改善并发，Table 1 归为 static 一档（§2.3）。

## 核心设计

总体结构是一个 DP attention worker 配 GPU 和 host 两个 KV pool：indexer 的 K cache 常驻 GPU pool，生成的 MLA latent cache 双写 GPU 和 host，GPU pool 服务被选中 token 的稀疏注意力，host pool 扩容量（§3, Figure 5）。设计分三块。

### 图内友好的 cache manager

关键约束是 graph 执行不允许动态创建或变长张量，所以全套元数据做成静态预分配的定长整数张量：`GPUTokenFree`（空闲位图）、`GPUTokenPriority`（逐 slot 驱逐优先级，空 slot 初始化 -1）、`GPUIndicesBuffer`、`GPUTokenToHost`、`HostTokenToGPU`（两个方向映射，∞ 表示未驻留）（§4.1）。GPU pool 的元数据按层维护，因为每层稀疏选择不同、缓存状态逐层发散；host pool 按模型维护（§4.1）。开销为 `4N_H + 13N_G` 字节，取 `N_H`=2M、`N_G`=200K 时每层约 10MB，DeepSeek-V3.2 共 610MB（§4.1）。

allocate/free/recall 三个操作全部改写成并行 GPU 张量运算，capture 进解码 graph（§4.2）：

- allocate：GPU 线程并行读 `GPUTokenFree` 的空闲 slot，对全局计数器做 `atomAdd`，返回值决定哪个线程占用哪个 slot，随后并行更新优先级、建立 GPU slot 与 host slot 的双向映射，全程不产生变长张量（§4.2, Figure 6）。
- free：先进入保护阶段，把当前稀疏 indexer 选中的 slot 标记为 protected，再并行 `argtopk` 取出优先级最低的 slot 写入 `GPUIndicesBuffer`，最后并行 scatter 更新 `GPUTokenFree` 和 `GPUTokenToHost`，整体等价 LRU 驱逐（§4.2）。驱逐只改元数据不搬 KV，因为每个 token 的 KV 在生成时就已同步备份到 host pool，这是整套方案成立的前提（§4.2）。
- recall：对 `HostTokenToGPU` 做并行 scatter 找出未驻留 GPU 的缺失 token，allocate 分配 slot 后，在 GPU kernel 内经 unified virtual memory 直接从 host 内存读取 KV，不经 CPU 侧转发，论文称这样消除了 host 干扰、提高了 PCIe 带宽利用率且保住 graph 执行（§4.2，引文 [59,72]）。

实现在 SGLang 上，元数据用 PyTorch 维护，操作写成自定义 Triton kernel（§4.3）。

### 无损预取

解码侧的 intra-query prefetching 建立在一个数值观察上：解码第 t 步第 k 高的 index score 强可预测，用指数移动平均就能跟住，预测式 `ŝ_{t+1} = α·ŝ_t + (1−α)·s_t`，Figure 7 给出 layers 3 和 50 上 α=0.5 的拟合效果（§5.1）。有了阈值预测，indexer 边算分边把超过预测阈值的 token 的 KV 从 host 拉进 GPU，相当于把 top-k 选择改写成 top-p 选择，作者强调这样不违反 top-k 语义（§5.1）。Figure 8 显示候选 token 数在绝大多数解码步贴着 k=2048；个别步预测低估导致候选超编，系统用全局计数器封顶（§5.1）。

prefill 侧的 inter-query prefetching 利用了 Q 分块的串行性：indexer 把输入 Q 切成多个 block 依次算分，block i 的分数一出就预取它的选择，与 block i+1 的分数计算重叠（§5.2）。精确 top-k 会明显拖慢 indexer，于是改用一轮直方图 radix select（引文 [46]）的近似 top-k 挑预取候选：分数按高 8 bit 映进 256 个 bin，从高分端累计选 bin，边界 bin（threshold bin）的尺寸决定选中数偏离精确 k 的程度；用上一 chunk 末尾 token 的 EMA 预测值平移分数再建直方图，Figure 9 显示平移后 threshold bin 尺寸显著缩小，近似精度提高（§5.2）。

「无损」靠三层保证叠出来。第一层，预取触发依据是当前步 indexer 算出的真实分数（解码）或当前 chunk 自己的直方图（prefill），不是历史相似度外推，与 InfiniGen/FreeKV/CLO 的近似预测有本质区别（§1, §5.1, Table 1）。第二层，indexer 算完后对不在 GPU pool 里的被选 token 发 guaranteed recall，把该进的 token 补齐；预取只决定「提前搬多少」，不改变最终进入注意力的 token 集合（§3, Figure 5）。第三层，驱逐只丢元数据状态，KV 数据本体早在生成时就双写进了 host pool，没有任何精度意义上的丢弃（§4.2）。

### 融合 kernel 与软件流水线

预取操作直接融合进基于 DeepGEMM 的 indexer kernel（引文 [12]），CTA 内做 warp specialization，TMA warps 负责装载、GEMM warps 负责算分、prefetch warps 负责预取（引文 [3,5]）（§5.3）。

解码 kernel 按 indexer 的 K cache 切分到各 SM，三段流水：TMA warps 迭代装 K block 进 shared memory，GEMM warps 算 index score，prefetch warps 把分数与预测阈值比对并即刻发起预取；为了不让预取阻塞算分，给 prefetch 分配更多流水级，并用全局计数器限制预取上限，上限与上下文长度成比例（Figure 10）。prefill kernel 改按 Q 切分，每个 SM 负责若干 Q block 对全部 K block 的分数；prefetch warps 消费 GEMM 输出的分数块、用估计的 top-k 分数做偏移后扫建直方图，当前 Q block 算完即查直方图装载超过阈值的 token，TMA 与 GEMM warps 转入下一个 Q block，计算与预取形成流水（Figure 11）（§5.3）。

## 效果与代价

评估环境（§6.1）：单机 8×NVIDIA H20（96GB），PCIe Gen5 64GB/s 连主机，224 核 Xeon Platinum 8480+，1.5TB DRAM。模型是 4-bit 量化的 DeepSeek-V3.2-Exp，indexer 与 layers 0/1/2/60 保留不量化（原 FP8 权重放不进 8×H20 的 HBM）。基线 SGLang v0.5.4（attention DP8 + MoE TP8）与 vLLM v0.11.1（全 TP8，因不支持 DP+TP，EP 部署在该节点上起不来）。ECHO 的 host pool 设 1.8M token，约占 1000GB 主存。长上下文负载取 InfiniteBench（引文 [67]）318 条 80K–100K token 请求，短上下文取 ShareGPT（引文 [42]）。吞吐实验在 PD 分离部署下进行，解码节点直接加载预计算的 KV（§6.1, §6.2）。

作者实测的主要数字：

- 吞吐：满配 HBM、输出截 256 时，inf 请求率下对 SGLang 2.15×、对 vLLM 4.1×（Figure 12a）；SGLang 的 325K token GPU pool 只能维持约 30 的有效 batch，vLLM 因 MLA cache 在 TP 下重复、8 卡总 pool 只有 180K token，有效 batch 约 1.5（§6.2）。不截输出时对 SGLang 优势缩到 2.08×（Figure 12b），长尾生成造成 DP worker 负载不均，且长尾请求端到端吞吐被 ITL 主导（§6.2）。
- HBM 越紧优势越大：GPU pool 压到 200K token 时对 SGLang 3.10×（Figure 13a），压到 110K token 时 4.12×，此时 SGLang 和 vLLM 的有效 batch 被 GPU pool 封死（§6.2, Figure 13b）。
- 分任务不均匀：Code.Debug +27.07%、En.MC +2.83%、En.QA +7.11%、Code.Run −1.74%（Figure 14），后两类任务请求量只有 31 到 160 条，填不满 DP worker，输出长度偏斜又让长尾请求主导任务时长（§6.2）。
- 延迟代价（ShareGPT 短上下文混部）：TTFT 至多 +7.9%，来自 prefill 期间往 host 备份 KV；ITL +2.7% 到 +27.8%，轻载最差，请求率 0.3 以上回落到 2.7–7.7%；端到端延迟在请求率 0.1–0.2 时高 15.9–19.2%，0.3 以上至多 7.2%，0.5 以上低于 4.6%（§6.3, Figure 15）。论文自己定性：这是吞吐换延迟，ECHO 适合吞吐导向的长上下文 serving（§6.3）。
- 开销分解：prefill 每层延迟 6.82 到 7.42 ms，+8.8%（Figure 16a）；解码全层延迟 ECHO 只比 SGLang 高 2.8%，MoE 占全层约 70%，graph replay 增加 5.9 ms，offloading 四项操作 allocate/free/recall/KV offload 每步合计 1.15 ms，只占解码全层的 0.28%（Figure 16b, 16c）。allocate/free 平均每步处理 37 个召回 token，KV offload 平均每 DP worker 写 13 个 token（§6.3）。
- 命中率与预取收益：GPU pool 命中率多数层 0.97–0.99，layer 12 为 0.95、layer 17 为 0.88（Figure 17）。微基准里 intra-query 预取把 indexer 加 recall 的总延迟在命中率 0.5/0.9 时降到 1.29×/1.51×，命中率 0.9 时 recall 几乎被完全盖住（Figure 18）；但端到端吞吐只提升至多 4%（Figure 19），作者解释是 InfiniteBench 负载命中率本来就高，加上 MoE 占解码时间大头，压低了预取的存在感（§6.4.2）。inter-query 预取微基准至多 1.1×（Figure 20），且没有做端到端消融，PD 分离的吞吐实验用的是预计算 KV（§6.4.3）。

论文自述边界（§7）：DSA 是目前唯一公开验证的大规模 native sparse attention，ECHO 的两条预取机制绑定 DSA indexer 的性质（跨解码步数值可预测的选择边界、prefill 阶段先于精确选择暴露候选 KV）；graph-friendly cache manager 则与训练时/训练自由稀疏注意力都兼容，改元数据粒度和 kernel 参数就能支持 block-wise 稀疏与 GQA。另外作者坦承 offloading 有延迟代价，今天更适合吞吐敏感而非延迟敏感的部署，NVLink-C2C（900GB/s）和 Grace 世代 Vera（1.78TB/s，引文 [36]）会压缩传输开销。

## 总评

这篇论文的价值排序，我认为图内 cache manager 在前、无损预取在后。把 per-layer 动态驱逐与 recall 全部改写成定长张量运算、塞进单一完整 graph 的做法，不依赖 DSA 的任何特性（§7 作者也这么定位），对一切带动态稀疏选择的 serving 系统可迁移，是这篇最扎实的工程资产。Figure 16c 里 offloading 全套操作只占解码延迟 0.28%，与 Figure 3b 里 allocator 12 μs 对 6–8 μs 的对照合起来看，说明「卸载破坏 graph 执行」这个工程死结被真正解开了；吞吐收益的来源是有效 batch 抬升，而不是预取本身。预取部分的分层也很诚实：微基准 1.51×，端到端只有 4%，作者把原因（命中率高、MoE 吃大头）写在正文而不是藏起来（§6.4.2）。

这些数字不能直接外推。2.15×/4.1× 依赖四个前提：4-bit 量化模型（原 FP8 上不了测试床）、1.8M token 约 1TB 主存的 host pool、80K–100K 长上下文、DP8 部署；主存预算缩水或上下文变短，host pool 与 HBM 的容量比变化，收益随之变。GPU pool 命中率 0.97–0.99 是 InfiniteBench 负载给的，命中率更低的负载会让预取收益上升，但论文没有这样的实测，只能算未验证的推断。延迟数字要整段看：短上下文轻载下端到端最高 +19.2%，延迟敏感场景不能只引用吞吐结论。测试床是 H20 加 PCIe Gen5，互联更快的机器上 recall 与 indexer 的重叠关系会重排，Figure 18 的比例不通用（§6.3, §7）。

仓内关联：本篇对应 GPU 访问 SSD 研究地图（`../../../03_ai_cluster_ops/06_gpudirect_async/04_gpu-ssd-research-map.md`）应用线「检索加速一代」的 ECHO 条目。地图的题眼「为原生稀疏注意力做无损预取」与论文机制一致；精读后地图已将该条目升为全文精读口径（2026-12-22），并在正文注明一处口径差异：地图是 GPU 访问 SSD 主题，而 ECHO 的卸载层是 host DRAM（1.8M token 约 1000GB 主存，PCIe Gen5 上走 UVM 由 GPU kernel 直接读），全文评估没有任何 SSD 路径，也不经过 cuFile/GDS；归入应用线是按「KV 检索」问题线划分，不代表它用了 SSD。对照总表的 ECHO 行已按精读口径更新：ECHO 是 Table 1 中唯一同时支持 graph 执行与无损预取的系统，评估模型也是全表唯一的 MoE 口径（671B）；它与 FreeKV 的分界在预取是否有损，而非是否有预取。

## 疑点与待核

1. 预取封顶的代价未量化。解码 kernel 用全局计数器限制预取数、上限与上下文长度成比例（§5.3），预测低估的步候选数会超过 2048（§5.1, Figure 8），但封顶触发后被挤出的 token 落回 guaranteed recall 的频率与延迟后果，论文没有给数据。
2. 可预测性的验证场景偏窄。Figure 7/8 的 EMA 拟合用的是 ShareGPT 单条 20K token 请求的 layers 3 和 50（§5.1），DP 并发混布多请求、其他层、更长上下文下的预测精度没有单独呈现，只有端到端 Figure 19 的 +4% 间接覆盖。
3. Figure 16b 的增量分解对不拢。正文称解码全层延迟增加 2.8%（§6.3），图中 SGLang 约 398.6 ms、ECHO 约 409.9 ms，与 2.8% 一致；但 graph replay +5.9 ms 加「剩余 6.8 ms 来自 ReduceScatter」合计 12.7 ms，超出总增量约 1.4 ms，差额论文未解释，推测落在其他 kernel 分段，需回读原图核对分段读数。
4. 「无损」是系统级口径而非模型级口径。ECHO 保证的是注意力 token 集合与不卸载时一致，但评估模型本身是 4-bit 量化版且仅 4 层不量化（§6.1），量化对精度的影响是模型侧决定，论文没有给量化与 FP8 的精度对比；引用 ECHO 的精度结论时应注明这一层。

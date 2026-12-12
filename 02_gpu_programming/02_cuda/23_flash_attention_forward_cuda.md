# 手搓 FlashAttention Forward：从 numpy 到 CUDA 的实测差距

> 基于 NVIDIA H100 80GB HBM3 + CUDA 12.8 实测，2026-12-12。fp32 单头（B=H=1）、`head_dim` = 128、非 causal；对照基线为 torch 2.5.1 SDPA（fp32 math 与 fp16 flash 两个后端）。本文所有数字来自配套程序 [23_flash_attention_forward.cu](code/23_flash_attention_forward.cu) 的一次完整运行，未复跑确认波动区间。

[手搓 Attention 系列](21_write_attention_from_scratch.md)的上一篇文章停在 numpy：四个版本从「S 矩阵完整落显存」走到「online softmax 单遍」，结尾说显存里永远只有一块 S。那篇的量纲是毫秒和 e 指数；这篇把同一组版本翻译成 CUDA，量纲换成 TFLOPS，然后回答一个问题：**手搓的 attention 距离生产实现有多远，差距具体在哪。**

答案先给出来：四个版本的 CUDA 实现，最好成绩 **5.54 TFLOPS**（S=8192）；同尺寸 torch fp16 flash 后端 **115.49 TFLOPS**。差距约 20 倍。但按倍数讲完故事会漏掉最有趣的部分：第三个版本 cp.async 双缓冲**比第二个版本还慢**，这是实测给出的反面教材。

## 一、基准设置

统一参数：fp32、B=H=1（batch 和 head 维折叠进网格）、D = `head_dim` = 128 固定、非 causal。正确性基准是 CPU double 参考实现，逐元素对比 max abs err；性能基准是 cudaEvent 计时（100 次迭代均值）。

TFLOPS 按两次矩阵乘的浮点量计算：FLOP = 4·S²·D（QK^T 一次、PV 一次，各 2 FLOP/MAC）。

对照基线（torch SDPA，同参数同卡）：

| S    | fp32 math 后端 | fp16 flash 后端 |
|------|----------------|-----------------|
| 1024 | 5.24 TFLOPS    | 44.04 TFLOPS    |
| 2048 | 6.52 TFLOPS    | 30.84 TFLOPS    |
| 4096 | 10.81 TFLOPS   | 90.40 TFLOPS    |
| 8192 | 20.07 TFLOPS   | 115.49 TFLOPS   |

注意 fp16 flash 在 S=2048 有个下凹（30.84，低于 1024 的 44.04）：小尺寸下 flash kernel 的网格并行度不足，这本身也是注意力 kernel 的调优要点之一。

## 二、v0：三 kernel 朴素——S 落显存

对应 21 篇 v1 的思路原样翻译：score 矩阵 S = QK^T 完整写进显存（kernel A，S×S 个线程各算一个点积），然后行内 softmax（kernel B，一行一个线程），最后 O = PV（kernel C）。

三个 kernel 的代码都是十行内的直白实现，全文见[配套程序](code/23_flash_attention_forward.cu)。实测：

| S    | v0 耗时  | TFLOPS |
|------|----------|--------|
| 1024 | 1.47 ms  | 0.36   |
| 2048 | 4.10 ms  | 0.52   |
| 4096 | 12.71 ms | 0.68   |
| 8192 | 44.12 ms | 0.78   |

三个问题在这版全部可见。其一，S 矩阵写一次读两次，O(S²) 的显存流量主导耗时：S=8192 时 S 矩阵 256 MB，每个字节的写入与两次读取都走 HBM。其二，kernel B 一行一个线程，S=8192 时只有 8192 个线程各自串行循环 8192 次，GPU 的并行度完全没用上。其三，kernel A 的线程按 (i, j) 线性映射，相邻线程访问 Q 的行主序元素时步长为 D=128，coalescing 打折。

这三条正是 21 篇 v1 在 CPU 上的问题在 GPU 上的投影，只是 GPU 把它们放大成了数量级。

## 三、v1：warp-per-row + 两遍法

第二个版本引入本系列的第一个结构决定：**一个 warp 负责一个 query row**。256 线程 = 8 warp，一个 block 覆盖 8 行；warp 内 32 线程，每线程持有该行 128 维中的 4 维。K/V 以 64 行的 tile 装进 shared memory（全块按线性下标合并装载，一次拷完）。

softmax 拆两遍：第一遍扫全行求行 max（warp 内用 5 次 shuffle 蝶形归约），第二遍再扫一次做 exp 和加权求和。两遍意味着 K 要读两遍，这是相对 v0 的第一笔账。

```c
/* 每个分数：线程内 4 维部分点积，warp 归约成全量分数 */
float p = 0.0f;
for (int c = 0; c < 4; c++) p += q4[c] * Ks[kk * D_DIM + lane + c * 32];
p = warp_sum(p) * scale;
if (p > m) m = p;
```

第二个结构决定是**每线程持有 4 维**带来的归约税：每算一个分数都要付 5 次 shuffle 把 32 个线程的部分和收拢成全量。64 个 key 的 tile 就是 320 次 shuffle。这个「归约税」是 warp-per-row 布局的固有成本，后面 v2 也躲不开。

实测：1M 1.60、2M 3.03、4M 2.77、8M 3.79 TFLOPS。相比 v0 提升明显（不再落 S 矩阵），但 K 的双倍流量在 4M/8M 尺寸上开始拖后腿（4M 时反而低于 2M，tile 边界与 cache 行为叠加）。

## 四、v2：online softmax 单遍法

这是 FlashAttention 的核心技巧，对应 21 篇 v4：不再预先求行 max，而是维护 running max 和 running sum，每处理一个 key 就重标定一次累加器：

```c
float m_new = fmaxf(m, s);
float corr = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
float p = (s == -INFINITY) ? 0.0f : __expf(s - m_new);
l = l * corr + p;
for (int c = 0; c < 4; c++) o4[c] = o4[c] * corr + p * Vs[kk * D_DIM + lane + c * 32];
m = m_new;
```

两个防御分支值得说明：`corr` 在 m = -inf 时置 0（首批 key 到来前 l = 0，重标定无意义）；`p` 在 s = -inf 时置 0（越界 key 由零填充的 tile 产生，exp(-inf − -inf) 是 NaN，必须显式短路）。这两处边界是 21 篇 v3 分块 bug 的 GPU 版翻版：分块累加的数值边界在 CUDA 上一个都不能少。

实测：1M 2.52、2M 4.51、4M 4.61、8M 5.54 TFLOPS。单遍化消掉了 K 的双倍流量，全尺寸成为最优；相对 v0 的提升约 7 倍（四个尺寸一致）。

## 五、v3：cp.async 双缓冲的教训

第三个版本把 16 篇的 cp.async 双缓冲套上来：K/V tile 各双份，计算 tile t 时后台预取 tile t+1。结构上这是标准的生产者-消费者流水线，逻辑也验证正确（max err 与 v2 一致）。

实测却全面慢于 v2：2M 2.61 vs 4.51，8M 2.63 vs 5.54。

原因在 shared memory 的容量账上。v3 双缓冲 K/V 各两份，4 × 64 keys × 128 dims × 4B = **128 KB**；v2 单缓冲只要 **64 KB**。A100 每 SM 的 shared memory 上限 164 KB，H100 是 228 KB，128 KB 的块每 SM 只能驻留 **1 个**，64 KB 的能驻留 2-3 个。occupancy 直接差 2-3 倍，warp 切换掩盖延迟的能力同步缩水，搬运重叠的收益盖不住。

这是一条诚实的实测教训：**cp.async 不是免费的**。双缓冲省的是搬运等待，花的是 shared memory 容量与 occupancy。生产实现的解法是加大 `BLOCK_M`（每块覆盖更多 query 行，让每字节 tile 承载更多计算）并换用 Tensor Core（每字节 tile 的算术强度翻几倍），把这笔账赚回来。手搓 fp32 版本没有这些杠杆，v3 就只能净亏。16 篇演示的 pipeline 收益建立在「计算足够长、搬运足够短」的前提上；本篇的 tile 太小、计算太轻，前提不成立。

## 六、与生产的差距

汇总四个版本与两条基线（S=8192）：

| 实现                 | TFLOPS   | 相对 v2 |
|----------------------|----------|---------|
| v0（S 落显存）       | 0.78     | 0.14×   |
| v1（两遍法）         | 3.79     | 0.68×   |
| v2（online softmax） | **5.54** | 1×      |
| v3（v2+cp.async）    | 2.63     | 0.47×   |
| torch fp32 math      | 20.07    | 3.6×    |
| torch fp16 flash     | 115.49   | 20.8×   |

差距拆成三层。**第一层：访存布局**。torch fp32 math 达到 20 TFLOPS，是 v2 的 3.6 倍：它用的是调优过的 tile 尺寸与 swizzle（13 篇的 `fa_swizzle` 思路）、每个线程处理更多行的排布，把 HBM 带宽吃到接近极限。**第二层：Tensor Core**。fp16 flash 的 115 TFLOPS 建立在 H100 的 FP16 Tensor Core 上（dense 峰值约 989 TFLOPS），矩阵乘从 CUDA core 的逐元素 FMA 换成 mma.sync 指令，同时 warp-per-row 的归约税随之消失，QK^T 在 tensor core fragment 里完成，不再需要每 key 5 次 shuffle。**第三层：精度**。fp16 的减半流量与翻倍算术密度是 115 对 20 的另一次放大。

## 七、两篇的映射与编程启示

21 篇的四版与本篇的四版一一对应，但每一步在 GPU 上都有 CPU 没有的额外维度：

| 21 篇（numpy）          | 本篇（CUDA）                      | GPU 上新增的维度                               |
|-------------------------|-----------------------------------|------------------------------------------------|
| v1：S 完整落内存        | v0：S 完整落显存 + 三 kernel 分离 | O(S²) 流量撞 HBM 带宽墙；kernel 分离的调度开销 |
| —                       | v1：warp-per-row 两遍法           | 归约税（每 key 5 shuffle）；K 读两遍           |
| v4：online softmax 分块 | v2：online softmax 单遍           | warp 归约税仍在；shared memory tile 复用       |
| —                       | v3：+ cp.async 双缓冲             | occupancy 反噬：容量换重叠，小 tile 净亏       |

编程启示四条：

- **数值边界在 GPU 上一个都不能少**。m = -inf 的 corr 短路、s = -inf 的 p 短路，漏一个就是 NaN；21 篇 v3 的分块 bug 在 GPU 上换了个形式重演。
- **归约税是布局税**。每 key 5 次 shuffle 不是算法要求，是「每线程 4 维」布局的代价；换 Tensor Core 布局后这笔税消失。布局决定优化空间的上限。
- **shared memory 容量是 occupancy 的账**。128 KB 的双缓冲把每 SM 压到 1 block，搬运重叠收益盖不住；性能判断要落在 occupancy 数字上，不能只看「有没有用上高级特性」。
- **20 倍差距不是侮辱，是路线图**。v2 的 5.5 TFLOPS 说明 online softmax 在 GPU 上真实有效；差距的三层（访存布局 / Tensor Core / 精度）每一层都有明确的技术对应，这正是 21 篇结尾说的「手搓的价值在于理解生产实现在做什么」。

## 适用边界

1. 本篇全部数字为 fp32 单头（B=H=1）、D=128、非 causal；B/H 折叠进网格的扩展是机械的，但数字会随并行度变化。causal 的加入方式（满块跳过 + 对角块掩码）在 21 篇 v3 已演示，kernel 内实现为对角 tile 的分数掩码，本文未实测。
2. 主表为单次运行的 cudaEvent 均值（100 次迭代），未复跑确认波动区间；SDPA 基线同卡同日测得。
3. v3 慢于 v2 的结论限于本篇的 tile 参数（BN=64、8 行/块）；加大 `BLOCK_M` 或改 warp 职责划分可能反转，未实测。
4. torch 基线的 fp32 math 后端不含 Tensor Core，fp16 flash 后端含；两者的差距（20×）不能解读为「Tensor Core 的全部收益」，flash kernel 的布局与流水线贡献同样计入。

## 源文件索引

| 文件                                                                                                  | 内容                                                          |
|-------------------------------------------------------------------------------------------------------|---------------------------------------------------------------|
| [23_flash_attention_forward.cu](code/23_flash_attention_forward.cu)                                   | 四版本实现 + CPU double 参考 + 逐元素验证 + cudaEvent 计时    |
| [21_write_attention_from_scratch.md](21_write_attention_from_scratch.md)                              | numpy 四版（本篇的算法前身），数值边界（fp16 11.1/fp32 88.9） |
| [FlashAttention 深度解析](../../09_inference_system/vllm/module_analysis/flashattention_deep_dive.md) | 生产 kernel 的 IO-aware tiling 与 Hopper 异步                 |

## 参考

- FlashAttention: Tao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*（arXiv:2205.14135）
- Online softmax: Milakov & Gimelshein, *Online normalizer calculation for softmax*（arXiv:1805.02867）
- NVIDIA cuda-samples `reduction` / `simpleCudaGraphs`：本系列惯例的验证与计时结构来源

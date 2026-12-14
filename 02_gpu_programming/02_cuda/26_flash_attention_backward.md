# 手搓 FlashAttention Backward：dQ、dK、dV 与重算

> **元信息**：基于 A100（CUDA 12.8）实测，2026-12-14。fp32 单头，D=128；S=256/512 对 CPU double 参考做全量验证（6 个输出相对误差 ≤1.4e-6），S=1024 计时。本文是 [23 篇手搓 FA forward](23_flash_attention_forward_cuda.md) 的下半场；所有数字来自配套程序 [26_fa_backward.cu](code/26_fa_backward.cu)。本机未装 CUDA 版 PyTorch，SDPA 对照基线不在本文口径内（23 篇的 H100 SDPA 数字可供参照）。

## 一、backward 要算什么

forward（23 篇）算的是 O = softmax(QKᵀ/√d)·V；backward 拿着梯度 dO，反推出 Q、K、V 各自的梯度。把 softmax 记作 P = exp(S − m)/l（m 为行最大、l 为行指数和，forward 已存下 m 和 l），backward 要产出的量一共五个：

| 量    | 公式                                 | 直觉                            |
| ----- | ------------------------------------ | ------------------------------- |
| delta | δ_i = Σ_d dO\[i\]\[d\] · O\[i\]\[d\] | 预处理：dO 与 O 的逐行内积      |
| dP    | dP_ij = dO_i · V_j                   | 价值加权后的中间梯度            |
| dS    | dS_ij = P_ij · (dP_ij − δ_i)         | softmax 反传：减去 δ 是关键一步 |
| dV    | dV_j[d] = Σ_i P_ij · dO_i[d]         | P 的转置乘 dO                   |
| dQ    | dQ_i[d] = Σ_j dS_ij · K_j[d]         |                                 |
| dK    | dK_j[d] = Σ_i dS_ij · Q_i[d]         |                                 |

softmax 反传最反直觉的一步是 `dS = P ∘ (dP − δ)`：每一行的梯度都要减去该行的 δ 加权和。没有这个减法，梯度会把 softmax 的平移不变性当成误差处理，结果整体偏移。这也是为什么 forward 只需要存 m 和 l 两个 O(S) 的量——backward 用它们重建 P。

## 二、存什么、重算什么

backward 的核心工程决策是「P 矩阵要不要存」：

- **存**：S² × 4B（fp32 单头）。S=4096 时一个头就是 64 MB，加上 dP 再翻倍——这正是 FlashAttention 论文要解决的显存问题；
- **重算**：backward 时用 Q·Kᵀ 与存的 m/l 现场重建 P，显存 O(S)，代价是重算一遍 QKᵀ。

本文是教学实现，采用折中：**P 与 dP 都物化**（S=1024 时两块矩阵共 8 MB），让每个 kernel 的职责单一、便于逐个验证；「重算 + fused」的生产路线在第五节讨论。forward 存下的 m、l、O 与 backward 预处理的 δ 是重算的全部输入。

## 三、6 kernel 流水线

| kernel  | 职责                                         | 并行方式                  | 要点                                |
| ------- | -------------------------------------------- | ------------------------- | ----------------------------------- |
| forward | 前向参考：产出 O、m、l                       | 每 block 一行，128 线程   | 两遍法：先扫 max 再扫 exp 与 O 累加 |
| delta   | δ_i = Σ dO·O                                 | 每 block 一行             | block 内 shfl + SMEM 归约           |
| dp      | dP\[i\]\[j\] = dO_i·V_j                      | 每 block 一行，逐 j 点积  | block-wide 归约后 thread 0 写出     |
| pmat    | P\[i\]\[j\] = exp(S_ij−m_i)/l_i（S_ij 重算） | 同上                      | m/l 来自 forward                    |
| dv      | dV\[j\]\[d\] = Σ_i P·dO                      | 每 block 一列，寄存器累加 | 直接读物化矩阵，无重算              |
| dqdk    | dQ 寄存器累加；dK `atomicAdd`                | 每 block 一行             | dK 跨 i-block 累加走全局原子操作    |

128 线程的 block 求和用「warp 内 `__shfl_down_sync` + 跨 warp SMEM」两级归约；dK 是整条流水线里唯一的原子操作——每个 i-block 对全量 dK 的贡献需要跨 block 累加，教学版直接 `atomicAdd`，生产实现用按 j 并行的独立 kernel 或 split 方式消除原子。

## 四、实测

S=256 与 S=512 全量验证（CPU double 参考，逐元素相对误差）：

| 输出  | S=256   | S=512   |
| ----- | ------- | ------- |
| O     | 9.0e-07 | 1.3e-06 |
| delta | 5.1e-07 | 7.4e-07 |
| dP    | 1.3e-07 | 1.0e-07 |
| dV    | 6.4e-07 | 1.1e-06 |
| dQ    | 8.3e-07 | 1.2e-06 |
| dK    | 5.1e-07 | 1.1e-06 |

S=1024、D=128 计时（warmup 3 + 10 iter 均值）：

| kernel            | 耗时 (ms) | 占 backward 总时间 |
| ----------------- | --------- | ------------------ |
| delta             | 0.005     | 0.2%               |
| dP                | 0.660     | 27.9%              |
| P（重算）         | 0.838     | 35.5%              |
| dV                | 0.134     | 5.7%               |
| dQ+dK             | 0.725     | 30.7%              |
| **backward 合计** | **2.362** | 100%               |
| forward（对照）   | 1.781     | —                  |

按 FLOPs 口径 backward 是 forward 的 2 倍（4 个 S²D 矩阵积对 2 个），实测 wall 只有一次的 **1.33×**——原因不是 backward 特别高效，而是 forward 参考实现走了两遍法（每 j 一次 block 归约），起点本身就低。重算 P 与 dP 两个 kernel 占了 backward 的 63%：这就是「物化换简单」的代价形态。

## 五、与 forward 的账，以及生产差距

FLOPs 账：forward = 4S²D（QKᵀ 与 PV 各 2S²D），backward = 8S²D（dV、dP、dQ、dK 四个矩阵积），比值恒为 2。实装层面的 wall 倍数取决于流水线质量：本文 6 kernel、每 kernel 一次 block 归约、P/dP 走显存，2.36 ms 对 1.78 ms；生产实现（FA2/FA3 系）把 6 个 kernel 融合成 1-2 个、用重算消掉 S² 物化、dK 的原子累加换成并行扫描，backward 与 forward 的墙钟比通常能压到 2-3 倍量级。

三条最值钱的生产路线，对应本文实现的三个明确短板：

1. **消掉 P/dP 物化**：dV 与 dQ/dK 各自重算 P（dS 现场算），S² 显存归零，代价是多一遍 QKᵀ；
2. **消掉 dK 的原子累加**：把 dK 的计算从「按 i 遍历 + 原子加」换成「按 j 切块 + 遍历 i」（KV owner 并行），或者 FA2 式的「一个 atom 一次原子写一个部分和再归约」；
3. **kernel 融合**：delta 并入前向尾部、dP 并入 P 重算、dQ/dK/dV 融成一个 kernel（FA2 的做法）——kernel 数从 6 降到 2，中间量不再落显存。

## 六、两个真实的对拍陷阱

第一版 CPU 参考让 4 个输出全 FAIL，排查后是两个教科书级错误，值得记录：

1. **double 缓冲按 `sizeof(float)` 分配**：dPr/Pm 两个 double 矩阵按 S²×4B 分配、以 double 写入（S²×8B），越界写把紧邻的 Pm 打穿——症状是 P、dV、dQ、dK 的「CPU 参考」集体错误加退出时堆损坏报警。对拍失败时，参考实现本身要先过一遍尺寸与类型审计。
2. **P 归一化下标**：softmax 按行 i 归一，dV 的 CPU 参考却在累加后除以 `lOut[j]`（列下标）。错一个下标，相对误差只有 0.44——「量级对、数值错」，比全错更难一眼看出来。

## 适用边界

1. 本文全部数字为 fp32 单头、D=128、非 causal；backward 的 FLOPs 口径为 8S²D（4 个矩阵积），不含 softmax 指数与物化访存。
2. dK 走全局 `atomicAdd`，S 更大时原子开销随 i-block 数线性上升；生产实现见第五节路线 2。
3. 本机无 CUDA 版 PyTorch，未与 torch SDPA 的 backward 对照；23 篇的 H100 SDPA forward 口径可作为性能参照系。
4. P/dP 物化使显存占用为 O(S²)（S=1024 时 8 MB），仅适用于本文的教学尺寸；生产尺寸（S≥4096）必须走重算路线。

## 源文件索引

| 文件                                        | 内容                                                                                          |
| ------------------------------------------- | --------------------------------------------------------------------------------------------- |
| [26_fa_backward.cu](code/26_fa_backward.cu) | 6 kernel（forward/delta/dp/pmat/dv/dqdk）+ CPU double 全量参考 + S=256/512 验证 + S=1024 计时 |

## 参考

- FlashAttention: Dao et al., _FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness_（arXiv:2205.14135）；backward 的 delta 技巧与重算策略源头
- 本系列：[23 篇手搓 FA forward](23_flash_attention_forward_cuda.md)（m/l/O 的产生端）、[24 篇 cooperative reduction](24_cooperative_reduction.md)（dK 原子累加的替代方案：grid 级归约）
- 量化与低精度视角的 FA 变体题库：[LeetCUDA](https://github.com/xlite-dev/LeetCUDA) Hard 系 6 种 FlashAttention 变体（学习路径 Stage 3）

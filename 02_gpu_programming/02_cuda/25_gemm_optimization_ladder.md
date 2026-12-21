# 手搓 GEMM 优化阶梯：6 级从 naive 到 82.7% cuBLAS

> **元信息**：基于 A100（CUDA 12.8）实测，2026-12-14。M=N=K=4096，fp32 row-major，不使用 Tensor Core；cuBLAS 同尺寸作 100% 基线（17.3-17.6 TFLOPS，两次运行）。阶梯结构参考 [siboehm 的 11 级阶梯](https://siboehm.com/articles/22/CUDA-MMM)（A6000 口径），kernel 为本文重写实现。全部数字来自配套程序 [25_gemm_ladder.cu](code/25_gemm_ladder.cu)（20 iter cudaEvent 均值），两次运行稳定（±0.7 个百分点）。

[手搓 FA forward](23_flash_attention_forward_cuda.md) 是这个系列的 attention 半场；这篇补上 GEMM 半场——按学习路径 Stage 2 的核心实战，把一个朴素 kernel 沿优化阶梯逐级推高，每一级只引入一个机制，用 A100 实测数字说清「这一级为什么快了」。

## 一、阶梯设计

6 级 kernel，每级一个明确机制：

| 级 | 名称                     | 引入的机制                                            | 声明的 SMEM          |
| -- | ------------------------ | ----------------------------------------------------- | -------------------- |
| K0 | naive                    | （基线）每线程一个输出，直读全局内存                  | 无                   |
| K1 | smem_tiled               | 32×32 tile 装入 Shared Memory，K 维复用               | 2×4 KB               |
| K2 | smem_padded              | K1 的 As 加 1 列 padding，消除 32 路 bank conflict     | 2×4 KB + 128 B       |
| K3 | 1d_tiling                | 64×64 tile，每线程沿 M 的 4 个输出共享一次 Bs 读取    | As 2 KB + Bs 2 KB    |
| K4 | 2d_tiling                | 每线程 4×4 寄存器块，A/B 双侧寄存器复用               | 同 K3                |
| K5 | 2d_vec                   | tile 扩到 128×128（8×8 寄存器块），float4 向量化装载  | 2×4 KB               |
| K6 | double_buf               | K5 + 双缓冲：计算当前 tile 时预取下一 tile             | 2×(2×4 KB)           |

siboehm 的 11 级里，本文的 K1/K2 对应他的 3 与 7/8（bank conflict 处理）的合体，K3-K5 对应他的 4/5/6，K6 对应他的 11（double buffering，博客列为 future work、仓库有码）。他的 1/2（GMEM 合并访存）、9（autotuning）、10（warptiling）未复刻，延伸见第六节。

## 二、实测总表

A100 实测（M=N=K=4096，cuBLAS = 7.954 ms / 17.28 TFLOPS 为 100%）：

| 级  | 名称       | 耗时 (ms) | TFLOPS | 相对 cuBLAS | 相对上一级         |
| --- | ---------- | --------- | ------ | ----------- | ------------------ |
| K0  | naive      | 56.814    | 2.42   | 14.0%       | —                  |
| K1  | smem_tiled | 26.273    | 5.23   | 30.3%       | +16.3 pt           |
| K2  | smem_padded | 33.863   | 4.06   | 23.5%       | **−6.8 pt（变慢）** |
| K3  | 1d_tiling  | 24.667    | 5.57   | 32.2%       | +8.7 pt            |
| K4  | 2d_tiling  | 9.933     | 13.84  | 80.1%       | **+47.9 pt（最大）** |
| K5  | 2d_vec     | 11.090    | 12.39  | 71.7%       | −8.4 pt（变慢）    |
| K6  | double_buf | 9.616     | 14.29  | 82.7%       | +11.0 pt           |

全部 kernel 的输出与 cuBLAS 对拍逐位一致（max diff = 0）——这本身值得一提：cuBLAS 对该尺寸未启用 split-k 时，每个输出元素的累加顺序都是 k 升序 FMA，与 tile 形状无关，fp32 结果逐位确定。一旦启用 split-k（k 段间并行求和再归约），顺序改变，差异就会出现。

## 三、逐级拆解

### K0 naive（14.0%）

```cuda
for (int k = 0; k < K; k++)
    s += A[row * K + k] * B[k * N + col];
```

每线程一个输出，A 的行按 warp 内 broadcast 读，B 的列合并读——访存模式本身没有「错」，错在没有复用：每个输出都从显存重新读整行 A 和整列 B，全局流量是 O(M·N·K·8B) 量级，全靠缓存层级兜底。

### K1 smem_tiled（30.3%）

经典 tile：每个 block 把 32×32 的 A/B 子块装进 Shared Memory，K 维逐 tile 推进，输出在 tile 内做 32 次 FMA。B 的全局装载按列合并，A 的全局装载按行合并；SMEM 读侧 `As[ty][k]`（k 固定、ty 变化，步长 32）正好踩 32 路 bank conflict。

### K2 smem_padded（23.5%，反直觉）

教科书说 bank conflict 要用 padding 修：`As[32][32+1]` 让列读跨 bank。实测**反而慢了 6.8 个百分点**——A100 的硬件对 conflict 的处理比预期宽容，而 padding 打散了装载写入的 SMEM 地址形态。详见第四节发现①。

### K3 1d_tiling（32.2%）

tile 扩到 64×64，每线程固定一列、沿 M 算 4 个输出：Bs 的每个值被 4 个寄存器输出共享，全局读流量降为 K3 之前的一半；As 装入 SMEM 供 4 行复用。寄存器复用开始生效，但 A 侧读取仍有 conflict 形态，收益有限。

### K4 2d_tiling（80.1%，最大单级跳变）

每线程从「4 行×1 列」升级为「4×4 寄存器块」：

```cuda
for (int k = 0; k < BK; k++) {
    float a[TM], b[TN];
    for (int i = 0; i < TM; i++) a[i] = As[ty * TM + i][k];
    for (int j = 0; j < TN; j++) b[j] = Bs[k][tx * TN + j];
    for (int i = 0; i < TM; i++)
        for (int j = 0; j < TN; j++)
            out[i][j] += a[i] * b[j];
}
```

一次 SMEM 读取喂 4×4=16 个 FMA，A/B 双侧的 SMEM 访问都摊薄到每输出 1/4 次；同时每线程 16 个寄存器输出让计算强度大幅上升，SMEM 带宽从瓶颈位置上让开。**+47.9 个百分点，全阶梯最大单级跳变**——与 siboehm 在 A6000 上的结论同向（他的 1D→2D 是 +32.2 pt）。

### K5 2d_vec（71.7%，反直觉）

tile 翻倍到 128×128，每线程 8×8 寄存器块，装载换 float4：每线程每 tile 恰好装 1 个 A float4 + 1 个 B float4。实测**反而比 K4 慢 8.4 个百分点**。机制：64 个寄存器输出 + 16 个装载暂存把每线程寄存器推到 90+，occupancy 掉下来了；「tile 更大、装载更宽」的收益被并行度损失吃掉。详见第四节发现②。

### K6 double_buf（82.7%）

K5 的 tile/寄存器结构不动，加双缓冲：全局 tile 先读进寄存器，计算当前缓冲的同时把寄存器写入另一组 SMEM（两段 `__syncthreads()` 隔离读写），装载延迟被计算掩盖。相对 K5 **+11.0 个百分点**，也小幅超过 K4——双缓冲把「更大 tile」的代价赎回来了一部分。

## 四、三个反直觉发现

**① padding 修 bank conflict，在 A100 上反而变慢（K1→K2，30.3%→23.5%）。** 教科书口径是 32 路 conflict 要付 32 倍 SMEM 访问代价，padding 是标准修法。实测方向相反。假设：A100 的 SMEM 硬件对同 bank 连续访问的合并处理 + 该 kernel 的 SMEM 读占比不足以让 conflict 成为瓶颈，而 padding 后的 33 列布局拖累了装载阶段的 SMEM 写形态。验证手段是用 ncu 对比两版的 `l1tex__data_bank_conflicts_pipe_lsu_mem_shared` 计数（见 [Roofline 调优方法论](17_roofline_optimization.md) §2），本文留作延伸实验。

**② tile 更大 + 向量化 ≠ 更快（K4→K5，80.1%→71.7%）。** 128×128 tile 让每线程背 64 个寄存器输出，寄存器压力直接压 occupancy——每个 SM 能驻留的 block 数减少，warp 切换掩盖延迟的能力同步缩水。这与 [手搓 FA forward](23_flash_attention_forward_cuda.md) 的 v3 教训同构：128 KB 双缓冲 SMEM 压掉 occupancy 的账，在这里换成了寄存器版本。资源账要落在 occupancy 数字上，不能只看「tile 更大复用更多」。

**③ naive 并没有惨烈到 1%（14.0%）。** siboehm 在 A6000 上测到 1.3%，本仓 A100 是 14.0%。差异来自缓存层级：A100 的 40 MB L2 能装下大部分工作集，无复用 kernel 的重复读很多落在 L2 而不是显存。「naive 有多惨」取决于缓存层级，不是常数——跨架构引用这类基线数字时要带口径。

## 五、与 siboehm 阶梯的对照

| 级（语义）        | siboehm（A6000，4096²） | 本文（A100，4096²） |
| ----------------- | ------------------------ | ------------------- |
| naive             | 1.3%                     | 14.0%               |
| SMEM tiling       | 12.8%（3 级）            | 30.3%               |
| +bank conflict 修 | （7/8 级）69.7-70.8%     | 23.5%（反直觉，变慢）|
| 2D blocktiling    | 68.7%（5 级）            | 80.1%               |
| double buffering  | 未列（仓库有码）         | 82.7%               |
| warptiling 终点   | **93.7%（10 级）**       | 未实现（延伸）      |

结构性结论一致：**最大单级跳变都出现在 1D→2D blocktiling**。绝对值随架构（A6000 vs A100）、编译器版本与 kernel 细节漂移——引用任何一家的百分比都要带硬件与尺寸口径。

## 六、没走到的台阶

- **warptiling**：在 block tile 内再按 warp 划分子块、每线程微块，siboehm 的 10 级达到 93.7%；配合 **autotuning**（9 级，枚举 TM/TN/WN 组合选最优）。这两级是「从 80% 到 93%+」的主路径，工程量大，留作本系列的下一篇候选。
- **Tensor Core**：全程刻意 FP32 FFMA。换 WMMA/MMA 的对照见 [Tensor Core GEMM](11_tensor_core_gemm.md) 实测（A100 FP16 52.5 TFLOPS）。

## 适用边界

1. 本篇全部数字为 fp32、row-major、M=N=K=4096、A100（CUDA 12.8）、nvcc -O3；换尺寸/架构/精度，各级百分比会漂移（参见第五节 siboehm 对照的漂移幅度）。
2. cuBLAS 基线为同一程序内 cublasSgemm 的 20 iter 均值，不做人工调优（cublasLt heuristics 未介入）。
3. K2/K5 的两个反直觉结论基于本仓实测与机制假设，ncu 计数器级别的验证留作延伸。
4. 对拍为逐位一致（无 split-k 时的确定性累加），不构成「cuBLAS 与手搓实现数值等价」的普遍结论——split-k 或 TF32 路径下会有差异。

## 源文件索引

| 文件                                          | 内容                                                                |
| --------------------------------------------- | ------------------------------------------------------------------- |
| [25_gemm_ladder.cu](code/25_gemm_ladder.cu)   | 7 级 kernel（K0-K6）+ cuBLAS 基线 + N=512 CPU 逐元素验证 + N=4096 对拍与计时 |

## 参考

- siboehm, [CUDA MMM: How to optimize a SGEMM?](https://siboehm.com/articles/22/CUDA-MMM) 与 [siboehm/SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA)（阶梯结构与 11 级口径来源）
- PMPP: Hwu, Kirk, El Hajj, _Programming Massively Parallel Processors_（第 5 版，矩阵乘优化章）
- 本系列：[Roofline 调优方法论](17_roofline_optimization.md)（ncu 归因）、[手搓 FA forward](23_flash_attention_forward_cuda.md)（姊妹篇）、[Tensor Core GEMM](11_tensor_core_gemm.md)（TC 对照）
- 学习路径：[99_courses/cuda-learning-path.md](../99_courses/cuda-learning-path.md) Stage 2（本篇是其自研实战部分）

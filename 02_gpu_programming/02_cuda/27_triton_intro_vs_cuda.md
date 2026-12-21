# Triton 入门：从 CUDA 视角看 block-level 编程

> **元信息**：基于 A100 实测，2026-12-14。运行环境为 vLLM 0.34 镜像（torch 2.14.0+cu130，triton 3.8.0）；对照基线为同环境 PyTorch 原生算子（softmax/matmul 走 cuBLAS 系）。全部数字来自配套脚本 [27_triton_vs_cuda.py](code/27_triton_vs_cuda.py)（warmup 10 + 50 iter 均值）。

[Triton](https://github.com/triton-lang/triton) 是 OpenAI 开源的 GPU kernel 语言：程序员以 **block** 为单位描述计算（一次加载/计算一整块数据），coalescing、Shared Memory 管理、同步、bank conflict 这些 CUDA 里要亲手处理的事，交给了编译器。[手搓 GEMM 阶梯](25_gemm_optimization_ladder.md)里手写的 6 级阶梯，在 Triton 里大多是「编译器帮你做了」。这篇用 4 个例子从 CUDA 视角过一遍 Triton，每个例子给 PyTorch 基线实测。

## 一、编程模型的差别：thread-level vs block-level

CUDA 的单位是 thread：每线程算一个（或一小块寄存器块的）输出，程序员负责 warp 组织、SMEM 装载、`__syncthreads()`、bank conflict。Triton 的单位是 block：kernel 函数里写「这一块数据怎么算」，`tl.arange(0, BLOCK)` 生成块内下标，`tl.load/tl.store` 整块读写，`tl.sum/tl.max` 块内归约——编译器决定块内怎么并行、怎么放 SMEM。

与 [SIMT vs Tile-Based](04_simt_vs_tile_based.md)的 cuTile、[TileLang](../03_tilelang/01_tilelang_quick_start.md) 同属 block-level 家族；与 [launch、occupancy、overlap](../05_compiler/01_kernel-compiler-megakernel.md)的 kernel 编译器决策问题互为参照。

## 二、例 1：vector add——grid / BLOCK / mask 三件套

```python
@triton.jit
def vecadd_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)      # 本 block 覆盖的下标
    mask = offs < n                               # 越界掩码
    x = tl.load(x_ptr + offs, mask=mask)          # 整块装载
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(o_ptr + offs, x + y, mask=mask)
```

对应 CUDA 的 32 线程 warp + 手工越界判断：Triton 里换成 `BLOCK=1024` 的块 + `mask`。实测 n=16M fp32：**1714.7 GB/s**，PyTorch `torch.add` 1722.8 GB/s——两者都贴着 A100 的 HBM 带宽屋顶（2039 GB/s 的 ~85%），最简单的例子里 Triton 与手写 CUDA 打平。

## 三、例 2：两阶段归约——`tl.sum` 对比 warp shuffle

```python
@triton.jit
def sum_kernel(x_ptr, part_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
    tl.store(part_ptr + pid, tl.sum(x, axis=0))   # 块内求和，输出部分和
```

[Reduction](10_reduction.md)里 CUDA 归约的核心是 warp shuffle 逐级折半 + SMEM 跨 warp；Triton 里这一整套是 `tl.sum(x, axis=0)` 一个原语。部分和数组需要第二阶段归并（宿主或第二次 kernel）——与 CUDA 的两阶段归约结构相同。实测 n=16M：**1342.4 GB/s**，`torch.sum` 1286.5 GB/s。

## 四、例 3：fused softmax——Triton 真正的价值所在

```python
@triton.jit
def softmax_kernel(x_ptr, o_ptr, stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row * stride + cols, mask=cols < n_cols, other=-float("inf"))
    mx = tl.max(x, axis=0)
    e = tl.exp(x - mx)
    denom = tl.sum(e, axis=0)
    tl.store(o_ptr + row * stride + cols, e / denom, mask=mask)
```

4096×1024 的一行装进一个 BLOCK（2048 容量 + `-inf` 填充），max/exp/sum/div 在**一个 kernel 里完成**——中间量不出 SMEM。CUDA 写同款逻辑需要逐行 block + 手工归约（本文 [手搓 FA Backward](26_flash_attention_backward.md)的 `blockSum128` 那一套），或者拆成多个 kernel 各付一遍显存流量。实测：**1499.0 GB/s**，`torch.softmax` 1253.6 GB/s——**Triton 快了约 20%**，赢在融合：torch 的 softmax 是多个 kernel 串联，中间张量多走一遍显存。

## 五、例 4：matmul——`tl.dot` 与 25 篇阶梯的对照

```python
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = a_ptr + rm[:, None] * K + rk[None, :]
    b_ptrs = b_ptr + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)                       # 块矩阵乘，fp16 进 tensor core
        a_ptrs += BK
        b_ptrs += BK * N
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16))
```

4096³ fp16，BM=BN=128、BK=64：**213.3 TFLOPS**，cuBLAS（`torch.matmul`）218.3 TFLOPS——**98%**。对照 [手搓 GEMM 阶梯](25_gemm_optimization_ladder.md)：手搓 CUDA 阶梯写了 6 级才到 fp32 的 82.7%（14.29 TFLOPS，CUDA core 单元），这里十几行 Triton 直上 fp16 tensor core 的 213 TFLOPS——精度与硬件单元不同不能直接比数字，但代码量的对比是真实的：SMEM 装载、流水线预取、`tl.dot` 到 MMA 指令的映射全部由编译器完成。对拍与 cuBLAS 逐位一致（同 k 序 fp32 累加的确定性，见 25 篇第二节的机制说明）。

## 六、实测总表与选型

| 例子              | Triton          | PyTorch 基线      | 差异    |
| ----------------- | --------------- | ----------------- | ------- |
| vecadd (GB/s)     | 1714.7          | 1722.8            | ≈持平   |
| sum (GB/s)        | 1342.4          | 1286.5            | +4%     |
| softmax fused (GB/s) | 1499.0       | 1253.6            | **+20%** |
| matmul fp16 (TFLOPS) | 213.3        | 218.3 (cuBLAS)    | -2%     |

选型口径：**融合算子、快速迭代、无 SM 细节需求的场景选 Triton**（softmax 的 +20% 就是融合收益的直接体现）；**需要极致调度控制（warp specialization、寄存器级调优、TMA）的场景留 CUDA**——[手搓 GEMM 阶梯](25_gemm_optimization_ladder.md)的 warptiling 那两级，Triton 目前由编译器自动近似，无法手工干预。中间地带（TileLang、CUTLASS）的位置见 [03_tilelang](../03_tilelang/01_tilelang_quick_start.md) 与 [launch、occupancy、overlap](../05_compiler/01_kernel-compiler-megakernel.md)。

## 适用边界

1. 本文 matmul 为 fp16（进 tensor core），与 25 篇 fp32 CUDA core 阶梯不可直接比数字；Triton 侧未做 autotune 与高级流水线配置，213 TFLOPS 是「naive 但编译器管事」的口径。
2. softmax 例的 BLOCK=2048 为 1024 列的 2 倍容量填充（`-inf`），列数变化时需同步调整；BLOCK 必须是 2 的幂。
3. 环境（torch 2.14.0+cu130 / triton 3.8.0）来自 vLLM 0.34 镜像，跨 triton 版本的编译行为可能有差异。
4. 例 2 的第二阶段归并在宿主完成，严格口径下应计入总时延（实测部分和规模小，影响可忽略）。

## 源文件索引

| 文件                                        | 内容                                                                     |
| ------------------------------------------- | ------------------------------------------------------------------------ |
| [27_triton_vs_cuda.py](code/27_triton_vs_cuda.py) | 4 个 Triton kernel（vecadd/sum/softmax/matmul）+ PyTorch 基线 + 计时与正确性断言 |

## 参考

- Triton 官方教程：[triton-lang/triton tutorials](https://triton-lang.org/main/getting-started/tutorials/)（fused softmax 与 matmul 的原始版本）
- 本系列对照：[手搓 GEMM 阶梯](25_gemm_optimization_ladder.md)、[Reduction](10_reduction.md)、[cuTile](04_simt_vs_tile_based.md)、[03_tilelang](../03_tilelang/01_tilelang_quick_start.md)
- 学习路径：[99_courses/cuda-learning-path.md](../99_courses/cuda-learning-path.md) Stage 3（Triton-Puzzles、gpu-mode L14/L29）

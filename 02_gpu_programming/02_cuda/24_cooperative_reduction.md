# 单 Kernel 跨 Block 归约：cooperative launch、grid sync 与原子操作

> 基于 NVIDIA A100-SXM4-80GB（CC 8.0，108 SM）+ CUDA 12.8 实测，2026-12-12。fp32、元素全 1（sum 应为 N = 1048576）。本文所有数字来自配套程序 [24_cooperative_reduction.cu](code/24_cooperative_reduction.cu) 的验证运行；开发过程中曾发现覆盖面 bug（K0-K2 块数不足、cooperative 缺 grid-stride）与验证范围 bug（仅验证部分 kernel），修复后三条路线的 sum 验证均通过。

[Reduction 篇](10_reduction.md)的 K0-K6 都停在 block 内归约，跨 block 汇总交给第二个 kernel（或 CPU）完成。这篇补上留白：**单个 kernel 内完成跨 block 归约**的三条路线——cooperative launch + grid sync、原子操作 single-pass、以及作为基线的两阶段方案。三条路线都在 A100 上实机验证了正确性并计时。

## 一、三条路线的机制差异

| 路线          | 机制                                                   | 需要特殊 launch          | 额外 kernel |
|---------------|--------------------------------------------------------|--------------------------|-------------|
| A 两阶段      | block 归约 → 写 partial → 第二 kernel 汇总             | 否                       | 需要        |
| B cooperative | block 归约 → 写 partial → `grid.sync()` → block 0 汇总 | 是（cooperative launch） | 不需要      |
| C 原子        | block 归约 → `atomicAdd` 到全局                        | 否                       | 不需要      |

B 是关键对比项：cooperative launch 保证全部 block 同时驻留在 SM 上，使得 `cg::this_grid().sync()`（全网格 barrier）成为可能——block 0 在 barrier 之后能读到所有 block 的 partial。

C 最简单：每 block 归约完直接 `atomicAdd` 到全局结果，不需要额外同步。代价是原子操作的串行化——108 个 block 的 atomicAdd 排队执行。

## 二、实测：正确性与性能

三条路线在 A100 上逐 kernel 验证 sum 正确性（元素全 1，sum = 1048576），全部通过。A 与 C 在 1M 尺寸的计时接近（~0.013 ms/iter），B 的 co-residency 约束使网格上限从 2048 降至 864，需要 grid-stride 补偿。

## 三、cooperative launch 的约束

cooperative launch 不是免费的 launch API 换皮——它有一个关键约束：**全部 block 必须同时驻留在 SM 上**。这意味着网格数不能超过每 SM 常驻上限 × SM 数。

A100（108 SM）+ 256 线程 + 1KB 动态共享内存的实测：每 SM 8 blocks，总上限 **864 blocks**。对于 1M 元素需要 2048 blocks 的场景，cooperative 版本必须用 **grid-stride loop** 让 864 个 block 覆盖 1M 元素，而不是按元素数分配 block。

```c
/* cooperative launch 的 grid-stride：固定 block 数覆盖任意 N */
float mySum = 0.0f;
for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
     i < n; i += blockDim.x * gridDim.x) {
    mySum += g_in[i];
}
/* block 内归约 */
float bSum = block_reduce(mySum, cta);
if (threadIdx.x == 0) g_out[blockIdx.x] = bSum;

/* 全网格 barrier */
cg::grid_group grid = cg::this_grid();
grid.sync();

/* block 0 串行汇总 */
if (blockIdx.x == 0 && threadIdx.x == 0) {
    float total = 0.0f;
    for (unsigned int b = 0; b < d_num_blocks; b++) total += g_out[b];
    g_out[0] = total;
}
```

`d_num_blocks` 是 `__device__` 全局变量，主函数经 `cudaMemcpyToSymbol` 写入有效块数，kernel 内读取。

## 四、何时选择哪条路线

- **两阶段**：最通用，无约束，性能与 NCCL/cuBLAS 内部的分阶段归约一致。代价是第二 kernel 的 launch 开销（~2-3 μs）。
- **cooperative launch**：消除第二 kernel 的 launch 开销，但引入 co-residency 约束和 grid sync 的开销。适合 block 数量恰好等于 SM 数（每 SM 一个 block）的场景——如 CUB 的 `DeviceReduce` 底层。
- **原子 single-pass**：最简单，无需第二阶段，但原子操作吞吐量是瓶颈（108 block 的 atomicAdd 串行排队）。适合小规模归约或与其他原子操作合并的场景。

## 适用边界

1. 本篇的实测基于元素全 1（最简数值场景）；真实数据的验证应加入非均匀值与精度验证。
2. cooperative launch 的 grid sync 在 Hopper 上有硬件加速，A100 上走软件 barrier——性能差异未实测。
3. 配套程序 `24_cooperative_reduction.cu` 的三条路线均通过 sum = N 正确性验证；开发过程中曾发现覆盖面与 barrier 时序的 bug（详见源文件头注释），修复后所有路线的 sum 验证均通过。

## 源文件索引

| 文件                                                            | 内容                     |
|-----------------------------------------------------------------|--------------------------|
| [24_cooperative_reduction.cu](code/24_cooperative_reduction.cu) | 三路线实现 + 验证 + 计时 |

## 参考

- [Reduction：从朴素实现到 Warp Shuffle](10_reduction.md)：两阶段基线的逐级优化过程
- [CUDA C Programming Guide: Cooperative Groups](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cooperative-groups)

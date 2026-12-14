# CUDA 示例代码

本目录包含 02_gpu_programming/02_cuda/ 下各文章的配套可运行代码。每个 `.cu` 文件对应一篇文章，均可独立编译运行；两个 Python 脚本中，`21_attention_versions.py` 为 numpy 教学脚本（CPU 即可运行），`27_triton_vs_cuda.py` 为 Triton/PyTorch 对照脚本（需 CUDA 版 PyTorch + Triton）。

## 前置要求

- **CUDA Toolkit** ≥ 11.0（推荐 12.x）
- **GPU**：CC 8.0+（A100/H100/RTX 30xx+）。部分 demo 可在更低 CC 上运行，但实测数据以 A100 (CC 8.0) 为基准
- **系统**：Linux（05_numa_demo 需 `numactl`）
- **21_attention_versions.py**：仅需 Python ≥ 3.8 与 numpy，无需 GPU

## 快速编译全部

```bash
# 在 A100 (CC 8.0) 上
for f in *.cu; do
    name=$(basename "$f" .cu)
    echo "=== $name ==="
    nvcc -arch=sm_80 -O3 -o "$name" "$f"
done
```

如需适配其他 GPU，将 `-arch=sm_80` 替换为你的 Compute Capability（如 RTX 4090 用 `sm_89`，H100 用 `sm_90`）。

## 文件清单

| 文件                              | 配套文章                          | 用途                                                                                | 编译                                                                               | 运行                                                                                              |
| --------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| `05_cuda_numa_demo.cu`            | 05_cuda_numa_api.md               | NUMA 亲和性、Managed Memory API 演示                                                | `nvcc -arch=sm_80 -O3 -o numa_demo 05_cuda_numa_demo.cu`                           | `./numa_demo`（双路系统用 `numactl --cpunodebind=0 ./numa_demo` 和 `--cpunodebind=1` 分别跑对比） |
| `06_device_attributes.cu`         | 06_device_attributes.md           | 查询 20+ 种 GPU 硬件能力（原子操作、Managed Memory、P2P 等）                        | `nvcc -arch=sm_80 -O3 -o device_attrs 06_device_attributes.cu`                     | `./device_attrs`                                                                                  |
| `07_streams_concurrency_bench.cu` | 07_cuda_streams_concurrency.md    | 4 stream 串行 vs 并发对比（H2D + Kernel + D2H 重叠）                                | `nvcc -arch=sm_80 -O3 -o streams_bench 07_streams_concurrency_bench.cu`            | `./streams_bench`                                                                                 |
| `08_kernel_launch_latency.cu`     | 08_kernel_launch_latency.md       | 空 kernel launch 延迟测量 + CPU/GPU 决策边界                                        | `nvcc -arch=sm_80 -O3 -o launch_latency 08_kernel_launch_latency.cu`               | `./launch_latency`                                                                                |
| `09_cuda_graphs_demo.cu`          | 09_cuda_graphs.md                 | CUDA Graph：Stream Capture → Instantiate → Re-launch 全生命周期                     | `nvcc -arch=sm_80 -O3 -o cuda_graphs_demo 09_cuda_graphs_demo.cu`                  | `./cuda_graphs_demo`                                                                              |
| `10_reduction_bench.cu`           | 10_reduction.md                   | Reduction 7 个 kernel 变体（K0 Interleaved → K6 CG+Grid）                           | `nvcc -arch=sm_80 -O3 -o reduction_bench 10_reduction_bench.cu`                    | `./reduction_bench [--n 1048576]`                                                                 |
| `11_tensor_core_gemm_bench.cu`    | 11_tensor_core_gemm.md            | WMMA API FP16 GEMM + TFLOPS 测量                                                    | `nvcc -arch=sm_80 -O3 -o gemm_bench 11_tensor_core_gemm_bench.cu`                  | `./gemm_bench`                                                                                    |
| `13_bank_conflict_bench.cu`       | 13_shared_memory_bank_conflict.md | Bank Conflict 三项测试：Stride 带宽退化、Transpose Padding 加速、Reduction 寻址方式 | `nvcc -arch=sm_80 -O3 -o bank_conflict_bench 13_bank_conflict_bench.cu`            | `./bank_conflict_bench`                                                                           |
| `14_warp_level_bench.cu`          | 14_warp_level_programming.md      | Warp 原语四项测试：Shuffle/SMEM Reduce、Prefix Sum Scan、Ballot Filter、Match Dedup | `nvcc -arch=sm_80 -O3 -o warp_bench 14_warp_level_bench.cu`                        | `./warp_bench`                                                                                    |
| `15_multi_gpu_bench.cu`           | 15_multi_gpu_programming.md       | 多 GPU 四项测试：Peer Access、P2P 带宽、跨 GPU 同步、NCCL AllReduce                 | `nvcc -arch=sm_80 -O3 -DWITH_NCCL -o multi_gpu_bench 15_multi_gpu_bench.cu -lnccl` | `./multi_gpu_bench`                                                                               |
| `16_async_copy_bench.cu`          | 16_async_copy_pipeline.md         | Async Copy 对比：1-stage sync vs 2-stage double buffer tile 处理                    | `nvcc -arch=sm_80 -O3 -o async_copy_bench 16_async_copy_bench.cu`                  | `./async_copy_bench`                                                                              |
| `18_debug_demo.cu`                | 18_cuda_debugging.md              | 5 种故意 Bug（SMEM 越界/Race/未初始化/NaN/NullPtr），练习 compute-sanitizer 各模式  | `nvcc -lineinfo -arch=sm_80 -o debug_demo 18_debug_demo.cu`                        | `compute-sanitizer ./debug_demo` / `compute-sanitizer --tool racecheck ./debug_demo`              |
| `21_attention_versions.py`        | 21_write_attention_from_scratch.md | attention 四版实现（三重循环/矩阵化/减 max/分块/online softmax）与一致性、溢出验证 | 无需编译（`pip install numpy`）                                                    | `python 21_attention_versions.py`                                                                 |
| `22_storage_access_verify.cu`     | 22_gpu_storage_access.md           | SSD→GPU 四路径对比（buffered/pageable/O_DIRECT/cuFile）+ cuFile compat 回落探测 + GDS 可用性探测 | `nvcc -O2 -o storage_verify 22_storage_access_verify.cu -lcufile` | 先 `dd if=/dev/zero of=test.bin bs=4M count=512` 生成测试文件，再 `sudo ./storage_verify ./test.bin`（drop_caches 需 root） |
| `22b_gds_direct_test.cu`          | 22_gpu_storage_access.md           | GDS 直通模式实测（归档）：22 篇第三节未测项的配套探测，含 cuFile 生态检查 | `nvcc -arch=sm_80 -O3 -o gds_direct_test 22b_gds_direct_test.cu -lcufile` | `CUDA_VISIBLE_DEVICES=<空闲卡> ./gds_direct_test <NVMe 上的测试文件>`（drop cache 需 root；直通需已加载 `nvidia_fs`） |
| `23_flash_attention_forward.cu`   | 23_flash_attention_forward_cuda.md | FA forward 四版：S 落显存三 kernel / 两遍法 / online softmax / +cp.async 双缓冲，逐 kernel sum 验证 | `nvcc -arch=sm_80 -O3 -o fa_fwd 23_flash_attention_forward.cu` | `./fa_fwd` |
| `24_cooperative_reduction.cu`     | 24_cooperative_reduction.md        | 跨 block 归约三路线：两阶段 / cooperative launch + grid sync / 原子 single-pass | `nvcc -arch=sm_80 -O3 -o coop_reduce 24_cooperative_reduction.cu` | `./coop_reduce` |
| `25_gemm_ladder.cu`               | 25_gemm_optimization_ladder.md     | GEMM 优化阶梯 6 级（naive → 双缓冲）+ cuBLAS 基线；N=512 CPU 验证 + N=4096 对拍 | `nvcc -arch=sm_80 -O3 -o gemm_ladder 25_gemm_ladder.cu -lcublas` | `./gemm_ladder` |
| `26_fa_backward.cu`               | 26_flash_attention_backward.md     | FA backward 6 kernel 流水线（forward/delta/dP/P 物化/dV/dQ+dK 原子），S=256/512 验证 + S=1024 计时 | `nvcc -arch=sm_80 -O3 -o fa_backward 26_fa_backward.cu` | `./fa_backward` |
| `27_triton_vs_cuda.py`            | 27_triton_intro_vs_cuda.md         | Triton 4 例（vecadd/归约/fused softmax/matmul）与 PyTorch 基线对照（带宽 GB/s 与 TFLOPS 口径） | 无需编译（需 CUDA 版 PyTorch + Triton，如 vLLM 镜像） | `python 27_triton_vs_cuda.py` |

## 使用 Nsight Compute 分析

部分 benchmark 支持用 `ncu` 查看底层指标：

```bash
# 查看 Shared Memory Bank Conflict
ncu --set memory --section MemoryWorkloadAnalysis_Tables ./bank_conflict_bench

# 查看 Occupancy
ncu --section Occupancy ./reduction_bench

# 查看完整 Compute + Memory 分析
ncu --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis ./gemm_bench
```

## 特殊说明

- **05_numa_demo**：单路系统也可运行，但看不到 NUMA 带宽差异。双路系统上需安装 `numactl`（`apt install numactl`），分别绑到不同 NUMA 节点比较 H2D/D2H 带宽。
- **09_cuda_graphs_demo**：capture stream 和 launch stream **建议分开**（capture 期间对同一 stream 的操作会使 capture 失效）。
- **10_reduction_bench**：默认 1M elements。用 `--n 2097152` 指定更大规模。数据量越大，各 kernel 之间的差异越显著。
- **11_tensor_core_gemm_bench**：使用 WMMA API（教学级），仅能达到 ~6% 峰值。cuBLAS 可达 ~58%。不要用这个数字评估 GPU 性能。
- **22_storage_access_verify**：需要 Linux + NVMe 数据盘与 libcufile（CUDA 11.4+ 自带）；drop_caches 需 root，会短暂清空整机 page cache，共享机器上先知会其他用户。文章的实测环境未装 `nvidia-fs.ko`，cuFile 走 compat 回落路径；GDS 直通模式需另装内核模块。CUDA 12.x 自带的 cufile.h 是旧式 API（`cuFileRead` 返回 `ssize_t`），较新头文件改返回 `CUfileError_t`，移植时注意判断方式。
- **22b_gds_direct_test**：22 篇 GDS 直通未测项的归档探测，编号沿用撰写期（25 已分配给 GEMM 阶梯）。直通模式需已加载 `nvidia_fs` 内核模块并具备 NVMe P2P 条件。
- **25_gemm_ladder**：链接 cuBLAS（`-lcublas`）。运行自动先做 N=512 的 CPU double 逐元素验证（任一 FAIL 即中止），再做 N=4096 计时与 cuBLAS 对拍；各 kernel 与 cuBLAS 逐位一致（无 split-k 时 k 升序 FMA 的确定性）。
- **26_fa_backward**：无外部依赖。自动先做 S=256/512 六输出（O/delta/dP/dV/dQ/dK）的 CPU double 验证，再做 S=1024 分 kernel 计时。
- **27_triton_vs_cuda**：需要 CUDA 版 PyTorch 与 Triton（本文口径：vLLM 0.34 镜像，torch 2.14.0+cu130 / triton 3.8.0）；matmul 例为 fp16 进 tensor core。

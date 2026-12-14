#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
27_triton_vs_cuda.py — Triton 入门：与 CUDA/PyTorch 逐例对照

配套文章: 27_triton_intro_vs_cuda.md
四个例子（每个给出 Triton 实现 + PyTorch 基线 + 实测）：
  1. vecadd   —— 最小 Triton kernel：grid / BLOCK / mask 三件套（带宽口径 GB/s）
  2. sum      —— 两阶段归约：tl.sum 块内求和 + 宿主归并（对照 CUDA 10 篇的 warp shuffle 版）
  3. softmax  —— fused：max/exp/sum/div 一个 kernel 完成（CUDA 需要 2-3 个 kernel 或融合代码）
  4. matmul   —— tl.dot 的 acc + 指针推进模式（fp16，对照 25 篇手搓 CUDA 阶梯）

运行环境: CUDA 版 PyTorch + Triton（本文口径：vLLM 0.34 镜像，torch 2.14.0+cu130，triton 3.8.0，A100）
运行: python3 27_triton_vs_cuda.py
"""

import torch
import triton
import triton.language as tl

# ---------------- 例 1：vector add ----------------

@triton.jit
def vecadd_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(o_ptr + offs, x + y, mask=mask)

def vecadd_triton(x, y, BLOCK=1024):
    o = torch.empty_like(x)
    n = x.numel()
    vecadd_kernel[(triton.cdiv(n, BLOCK),)](x, y, o, n, BLOCK=BLOCK)
    return o

# ---------------- 例 2：两阶段归约 ----------------

@triton.jit
def sum_kernel(x_ptr, part_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
    tl.store(part_ptr + pid, tl.sum(x, axis=0))

def sum_triton(x, BLOCK=4096):
    n = x.numel()
    nblocks = triton.cdiv(n, BLOCK)
    part = torch.empty(nblocks, dtype=x.dtype, device=x.device)
    sum_kernel[(nblocks,)](x, part, n, BLOCK=BLOCK)
    return part.sum()                       # 第二阶段：宿主/第二次 kernel 归并部分和

# ---------------- 例 3：fused softmax（一行一个 program） ----------------

@triton.jit
def softmax_kernel(x_ptr, o_ptr, stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=-float("inf"))
    mx = tl.max(x, axis=0)
    e = tl.exp(x - mx)
    denom = tl.sum(e, axis=0)
    tl.store(o_ptr + row * stride + cols, e / denom, mask=mask)

def softmax_triton(x, BLOCK=2048):
    rows, cols = x.shape
    o = torch.empty_like(x)
    softmax_kernel[(rows,)](x, o, x.stride(0), cols, BLOCK=BLOCK)
    return o

# ---------------- 例 4：matmul（tl.dot，fp16 进 tensor core） ----------------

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
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * N
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16))

def matmul_triton(a, b, BM=128, BN=128, BK=64):
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), dtype=a.dtype, device=a.device)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    matmul_kernel[grid](a, b, c, M, N, K, BM=BM, BN=BN, BK=BK)
    return c

# ---------------- 计时与对照 ----------------

def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    stop.record()
    torch.cuda.synchronize()
    return start.elapsed_time(stop) / iters          # ms

def main():
    print(f"env: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | triton {triton.__version__}")

    # 例 1: vecadd，n = 16M fp32（读 2 写 1 = 12 B/元素）
    n = 16 * 1024 * 1024
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    assert torch.allclose(vecadd_triton(x, y), x + y)
    t_tri = bench(lambda: vecadd_triton(x, y))
    t_base = bench(lambda: torch.add(x, y))
    gbs = lambda ms: n * 12 / (ms * 1e6)
    print(f"\n[1] vecadd n={n}:")
    print(f"    triton  {t_tri:8.3f} ms  {gbs(t_tri):7.1f} GB/s")
    print(f"    torch   {t_base:8.3f} ms  {gbs(t_base):7.1f} GB/s  (基线)")

    # 例 2: sum，n = 16M（读 4 B/元素）
    assert torch.allclose(sum_triton(x), x.sum(), atol=1e-2)
    t_tri = bench(lambda: sum_triton(x))
    t_base = bench(lambda: torch.sum(x))
    gbs = lambda ms: n * 4 / (ms * 1e6)
    print(f"\n[2] sum n={n}:")
    print(f"    triton  {t_tri:8.3f} ms  {gbs(t_tri):7.1f} GB/s")
    print(f"    torch   {t_base:8.3f} ms  {gbs(t_base):7.1f} GB/s  (基线)")

    # 例 3: softmax，4096×1024 fp32（读 1 写 1 = 8 B/元素）
    xs = torch.randn(4096, 1024, device="cuda")
    ref = torch.softmax(xs, dim=1)
    got = softmax_triton(xs)
    assert torch.allclose(got, ref, atol=1e-6)
    t_tri = bench(lambda: softmax_triton(xs))
    t_base = bench(lambda: torch.softmax(xs, dim=1))
    gbs = lambda ms: xs.numel() * 8 / (ms * 1e6)
    print(f"\n[3] softmax 4096x1024 (fused):")
    print(f"    triton  {t_tri:8.3f} ms  {gbs(t_tri):7.1f} GB/s")
    print(f"    torch   {t_base:8.3f} ms  {gbs(t_base):7.1f} GB/s  (基线)")

    # 例 4: matmul 4096³ fp16（2·N³ FLOP）
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    got = matmul_triton(a, b)
    ref = a @ b
    rel = (got.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
    assert rel < 5e-3, rel
    t_tri = bench(lambda: matmul_triton(a, b))
    t_base = bench(lambda: a @ b)
    tf = lambda ms: 2 * 4096**3 / (ms * 1e9)
    print(f"\n[4] matmul 4096^3 fp16 (rel_err={rel:.1e}):")
    print(f"    triton  {t_tri:8.3f} ms  {tf(t_tri):7.1f} TFLOPS")
    print(f"    torch   {t_base:8.3f} ms  {tf(t_base):7.1f} TFLOPS  (cuBLAS 基线)")

if __name__ == "__main__":
    main()

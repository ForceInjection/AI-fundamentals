/**
 * 单 Kernel 跨 Block 归约 — cooperative launch / grid sync / 原子操作 三条路线
 *
 * 补 10_reduction.md「单 Kernel 全局归约」一节的未实测留白。三条路线对比：
 *   A  两阶段基线：block 内归约 + 第二个 kernel 汇总（10 篇 K2 的结构）
 *   B  cooperative launch：grid-stride + cg::this_grid().sync() 单 kernel 全局归约
 *   C  原子操作 single-pass：atomicAdd 无需 cooperative launch
 *
 * 正确性：每条路线与 CPU double 参考对比（元素全 1，sum 应为 N）
 * 基准：cudaEvent 计时
 *
 * 编译: nvcc -arch=sm_80 -O3 -o coop_reduce 24_cooperative_reduction.cu
 * 运行: ./coop_reduce [--n 1048576]
 *
 * 注意: 路线 B 需要 CC ≥ 6.0 且设备支持 cooperativeLaunch（A100/H100 均支持）；
 *       cooperative launch 的网格数受 co-residency 约束——必须用 grid-stride
 *       让固定数量的 block 覆盖任意 N，这也是 cooperative launch 的标准写法。
 */

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

namespace cg = cooperative_groups;

#define checkCuda(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s %s %d\n", cudaGetErrorString(code), file, line);
        exit(code);
    }
}

#define BLOCK_SIZE 256

/* ---------------------------------------------------------- */
/* 共用：block 内树形归约（sequential addressing，10 篇 K2）      */
/* ---------------------------------------------------------- */
__device__ float block_reduce(float val, cg::thread_block cta) {
    extern __shared__ float sdata[];
    sdata[threadIdx.x] = val;
    cg::sync(cta);

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        cg::sync(cta);
    }
    return sdata[0];
}

/* ---------------------------------------------------------- */
/* A: 两阶段基线                                                */
/* ---------------------------------------------------------- */

/* stage1: 每线程 2 元素 → block 内树形归约 → 写 partial */
__global__ void reduce_stage1(const float *g_in, float *g_out, int n) {
    cg::thread_block cta = cg::this_thread_block();
    unsigned int i = blockIdx.x * (blockDim.x * 2) + threadIdx.x;
    float mySum = 0.0f;
    if (i < n) {
        mySum = g_in[i];
        if (i + blockDim.x < n) mySum += g_in[i + blockDim.x];
    }
    float bSum = block_reduce(mySum, cta);
    if (threadIdx.x == 0) g_out[blockIdx.x] = bSum;
}

/* stage2: grid-stride 汇总全部 partial（修复：原版只加 blockDim 个 partial） */
__global__ void reduce_stage2(const float *g_in, float *g_out, int n) {
    cg::thread_block cta = cg::this_thread_block();
    float mySum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) mySum += g_in[i];
    float bSum = block_reduce(mySum, cta);
    if (threadIdx.x == 0) g_out[0] = bSum;
}

/* ---------------------------------------------------------- */
/* B: cooperative launch + grid sync 单 kernel                  */
/*    grid-stride 覆盖任意 N；网格数受 co-residency 约束         */
/* ---------------------------------------------------------- */

/* 有效块数的设备侧副本（main 经 cudaMemcpyToSymbol 写入） */
__device__ unsigned int d_num_blocks;

__global__ void reduce_cooperative(const float *g_in, float *g_out, int n) {
    cg::thread_block cta = cg::this_thread_block();
    cg::grid_group grid = cg::this_grid();

    /* grid-stride：固定网格覆盖任意 N */
    float mySum = 0.0f;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += blockDim.x * gridDim.x) {
        mySum += g_in[i];
    }

    /* block 内归约 → partial 写全局 */
    float bSum = block_reduce(mySum, cta);
    if (threadIdx.x == 0) g_out[blockIdx.x] = bSum;

    /* grid sync：全网格 barrier，确保所有 block 的 partial 可见 */
    grid.sync();

    /* block 0 串行汇总全部 block 的 partial */
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        float total = 0.0f;
        for (unsigned int b = 0; b < d_num_blocks; b++) total += g_out[b];
        g_out[0] = total;
    }
}

/* ---------------------------------------------------------- */
/* C: 原子操作 single-pass（无需 cooperative launch）            */
/* ---------------------------------------------------------- */
__global__ void reduce_atomic(const float *g_in, float *g_out, int n) {
    cg::thread_block cta = cg::this_thread_block();
    unsigned int i = blockIdx.x * (blockDim.x * 2) + threadIdx.x;
    float mySum = 0.0f;
    if (i < n) {
        mySum = g_in[i];
        if (i + blockDim.x < n) mySum += g_in[i + blockDim.x];
    }
    float bSum = block_reduce(mySum, cta);
    if (threadIdx.x == 0) atomicAdd(g_out, bSum);
}

/* ---------------------------------------------------------- */
/* 计时与验证                                                    */
/* ---------------------------------------------------------- */

static double cpu_sum_ref(const float *h, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += h[i];
    return s;
}

int main(int argc, char **argv) {
    int device; checkCuda(cudaGetDevice(&device));
    cudaDeviceProp prop; checkCuda(cudaGetDeviceProperties(&prop, device));

    printf("╔══════════════════════════════════════════════════════╗\n");
    printf("║  单 Kernel 跨 Block 归约 — %s\n", prop.name);
    printf("║  CC %d.%d, %d SM, cooperativeLaunch = %d\n",
           prop.major, prop.minor, prop.multiProcessorCount,
           prop.cooperativeLaunch);
    printf("╚══════════════════════════════════════════════════════╝\n\n");

    if (!prop.cooperativeLaunch) {
        printf("设备不支持 cooperative launch，路线 B 不可用。\n");
        return 1;
    }

    int N = (1 << 20);  /* default 1M */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) N = atoi(argv[++i]);
    }

    /* 元素全 1 → sum 应为 N（验证正确性的哨兵值） */
    float *h_in = (float *)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) h_in[i] = 1.0f;
    double ref = cpu_sum_ref(h_in, N);
    printf("[dbg] after cpu_ref: ref=%f N=%d h_in[0]=%f\n", ref, N, h_in[0]);

    float *d_in, *d_partial, *d_result;
    checkCuda(cudaMalloc(&d_in, N * sizeof(float)));
    int maxBlocks = (N + BLOCK_SIZE * 2 - 1) / (BLOCK_SIZE * 2);
    checkCuda(cudaMalloc(&d_partial, maxBlocks * sizeof(float)));
    checkCuda(cudaMalloc(&d_result, sizeof(float)));

    checkCuda(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));

    /* cooperative launch 的最大块数（co-residency 约束） */
    int numBlocksPerSm = 0;
    checkCuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &numBlocksPerSm, reduce_cooperative, BLOCK_SIZE, BLOCK_SIZE * sizeof(float)));
    int maxCoopBlocks = numBlocksPerSm * prop.multiProcessorCount;
    /* cooperative 版用 grid-stride 覆盖全量 N，网格取 co-residency 上限 */
    int coopGrid = (maxCoopBlocks < maxBlocks) ? maxCoopBlocks : maxBlocks;
    printf("cooperative launch: 每 SM %d blocks × %d SM = 最多 %d blocks\n\n",
           numBlocksPerSm, prop.multiProcessorCount, maxCoopBlocks);

    /* 初始化设备侧有效块数（cooperative kernel 的第二阶段读） */
    unsigned int h_nb = (unsigned int)coopGrid;
    checkCuda(cudaMemcpyToSymbol(d_num_blocks, &h_nb, sizeof(h_nb)));

    cudaEvent_t e0, e1;
    checkCuda(cudaEventCreate(&e0));
    checkCuda(cudaEventCreate(&e1));
    const int ITERS = 100;

    /* ---- A: 两阶段基线 ---- */
    {
        int blocks = maxBlocks;
        reduce_stage1<<<blocks, BLOCK_SIZE, BLOCK_SIZE * sizeof(float)>>>(d_in, d_partial, N);
        reduce_stage2<<<1, BLOCK_SIZE, BLOCK_SIZE * sizeof(float)>>>(d_partial, d_result, blocks);

        float h_result;
        checkCuda(cudaMemcpy(&h_result, d_result, sizeof(float), cudaMemcpyDeviceToHost));
        printf("[dbg] after stage1+2: cudaGetLastError=%s\n", cudaGetErrorString(cudaGetLastError()));
        printf("A 两阶段基线   : sum = %.0f (ref %.0f) %s\n",
               h_result, ref, fabsf(h_result - (float)ref) < 0.5f ? "[ok]" : "[FAIL]");

        checkCuda(cudaEventRecord(e0));
        for (int i = 0; i < ITERS; i++) {
            reduce_stage1<<<blocks, BLOCK_SIZE, BLOCK_SIZE * sizeof(float)>>>(d_in, d_partial, N);
            reduce_stage2<<<1, BLOCK_SIZE, BLOCK_SIZE * sizeof(float)>>>(d_partial, d_result, blocks);
        }
        checkCuda(cudaEventRecord(e1));
        checkCuda(cudaEventSynchronize(e1));
        float ms; checkCuda(cudaEventElapsedTime(&ms, e0, e1));
        printf("  %.4f ms/iter\n\n", ms / ITERS);
    }

    /* ---- B: cooperative launch + grid-stride ---- */
    if (maxCoopBlocks > 0) {
        int blocks = (maxCoopBlocks < maxBlocks) ? maxCoopBlocks : maxBlocks;
        void *args[] = {(void *)&d_in, (void *)&d_partial, (void *)&N};

        checkCuda(cudaMemset(d_partial, 0, blocks * sizeof(float)));
        checkCuda(cudaMemset(d_result, 0, sizeof(float)));
        checkCuda(cudaLaunchCooperativeKernel(
            (void *)reduce_cooperative, dim3(blocks), dim3(BLOCK_SIZE), args,
            BLOCK_SIZE * sizeof(float), nullptr));

        float h_result;
        checkCuda(cudaMemcpy(&h_result, d_partial, sizeof(float), cudaMemcpyDeviceToHost));
        printf("B cooperative  : sum = %.0f (ref %.0f) %s\n",
               h_result, ref, fabsf(h_result - (float)ref) < 0.5f ? "[ok]" : "[FAIL]");

        checkCuda(cudaEventRecord(e0));
        for (int i = 0; i < ITERS; i++) {
            checkCuda(cudaLaunchCooperativeKernel(
                (void *)reduce_cooperative, dim3(blocks), dim3(BLOCK_SIZE), args,
                BLOCK_SIZE * sizeof(float), nullptr));
        }
        checkCuda(cudaEventRecord(e1));
        checkCuda(cudaEventSynchronize(e1));
        float ms; checkCuda(cudaEventElapsedTime(&ms, e0, e1));
        printf("  %.4f ms/iter\n\n", ms / ITERS);
    } else {
        printf("B cooperative  : 设备不支持 cooperative launch，跳过\n\n");
    }

    /* ---- C: 原子操作 single-pass ---- */
    {
        int blocks = maxBlocks;
        checkCuda(cudaMemset(d_result, 0, sizeof(float)));
        reduce_atomic<<<blocks, BLOCK_SIZE, BLOCK_SIZE * sizeof(float)>>>(d_in, d_result, N);

        float h_result;
        checkCuda(cudaMemcpy(&h_result, d_result, sizeof(float), cudaMemcpyDeviceToHost));
        printf("C 原子 single-pass: sum = %.0f (ref %.0f) %s\n",
               h_result, ref, fabsf(h_result - (float)ref) < 0.5f ? "[ok]" : "[FAIL]");

        checkCuda(cudaEventRecord(e0));
        for (int i = 0; i < ITERS; i++) {
            checkCuda(cudaMemset(d_result, 0, sizeof(float)));
            reduce_atomic<<<blocks, BLOCK_SIZE, BLOCK_SIZE * sizeof(float)>>>(d_in, d_result, N);
        }
        checkCuda(cudaEventRecord(e1));
        checkCuda(cudaEventSynchronize(e1));
        float ms; checkCuda(cudaEventElapsedTime(&ms, e0, e1));
        printf("  %.4f ms/iter\n\n", ms / ITERS);
    }

    free(h_in);
    cudaFree(d_in); cudaFree(d_partial); cudaFree(d_result);
    return 0;
}

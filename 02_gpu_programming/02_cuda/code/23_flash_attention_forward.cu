/**
 * 手搓 FlashAttention Forward — 从朴素实现到 Online Softmax + cp.async
 *
 * 配套文章: 23_flash_attention_forward_cuda.md
 *
 * 四个版本（head_dim = 128 固定，B=H=1，布局 (S, D) 行主序）:
 *   v0  三 kernel 朴素：S 矩阵完整落显存 + 行 softmax + 加权和（O(S²) 显存流量）
 *   v1  单 kernel 两遍法：warp/row + K/V tile 进 shared memory（K 读两遍）
 *   v2  online softmax：单遍 K/V，running max/sum 重标定（FA 核心技巧）
 *   v3  v2 + cp.async 双缓冲 K/V tile（搬运与计算重叠）
 *
 * 正确性：每个版本与 CPU double 参考逐元素对比（max abs err）
 * 基准：cudaEvent 计时，TFLOPS = 4·S²·D / t（QK^T 与 PV 两次矩阵乘）
 *
 * 编译: nvcc -arch=sm_90 -O3 -o fa_forward 23_flash_attention_forward.cu
 * 运行: ./fa_forward [--s 2048] [--iters 100]
 *       （无 --s 时跑 1024/2048/4096/8192 四个尺寸的完整对比表）
 *
 * 基于 NVIDIA cuda-samples reduction 改写的系列惯例：每个版本都做 sum/逐元素验证。
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define checkCuda(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s %s %d\n", cudaGetErrorString(code), file, line);
        exit(code);
    }
}

#define D_DIM 128          /* head_dim 固定 128 */
#define WARPS_PER_BLOCK 8  /* 256 线程 = 8 warp，每 warp 负责一个 query row */
#define THREADS (WARPS_PER_BLOCK * 32)
#define ROWS_PER_BLOCK WARPS_PER_BLOCK
#define BN 64              /* K/V tile 的 key 维度 */

/* warp 内求和（XOR 蝶形归约）：返回后所有 lane 都持有全量部分和 */
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off /= 2) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

/* ------------------------------------------------------------------ */
/* CPU double 参考（正确性基准）                                        */
/* ------------------------------------------------------------------ */
static void cpu_reference(int S, const float *Q, const float *K, const float *V,
                          float scale, double *O_ref) {
    double *row = (double*)malloc(S * sizeof(double));
    for (int i = 0; i < S; i++) {
        double m = -1e300;
        for (int j = 0; j < S; j++) {
            double s = 0.0;
            for (int d = 0; d < D_DIM; d++) s += (double)Q[i * D_DIM + d] * K[j * D_DIM + d];
            row[j] = s * scale;
            if (row[j] > m) m = row[j];
        }
        double l = 0.0;
        for (int j = 0; j < S; j++) { row[j] = exp(row[j] - m); l += row[j]; }
        for (int d = 0; d < D_DIM; d++) {
            double acc = 0.0;
            for (int j = 0; j < S; j++) acc += row[j] * V[j * D_DIM + d];
            O_ref[i * D_DIM + d] = acc / l;
        }
    }
    free(row);
}

/* ------------------------------------------------------------------ */
/* v0：三 kernel 朴素——S 矩阵完整落显存（O(S²) 显存流量的反面教材）      */
/* ------------------------------------------------------------------ */

/* kernel A: S[i][j] = scale * dot(Q[i], K[j]) */
__global__ void v0_scores(const float *Q, const float *K, float *Sbuf, int S, float scale) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (unsigned int)S * S) return;
    unsigned int i = id / S, j = id % S;
    float acc = 0.0f;
    for (int d = 0; d < D_DIM; d++) acc += Q[i * D_DIM + d] * K[j * D_DIM + d];
    Sbuf[id] = acc * scale;
}

/* kernel B: 每行一个线程的朴素 softmax（一行一线程，S 大时这是瓶颈） */
__global__ void v0_row_softmax(float *Sbuf, int S) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S) return;
    float *row = Sbuf + (size_t)i * S;
    float m = row[0];
    for (int j = 1; j < S; j++) if (row[j] > m) m = row[j];
    float l = 0.0f;
    for (int j = 0; j < S; j++) { row[j] = __expf(row[j] - m); l += row[j]; }
    float inv = 1.0f / l;
    for (int j = 0; j < S; j++) row[j] *= inv;
}

/* kernel C: O[i][d] = sum_j P[i][j] * V[j][d] */
__global__ void v0_weighted_sum(const float *P, const float *V, float *O, int S) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (unsigned int)S * D_DIM) return;
    unsigned int i = id / D_DIM, d = id % D_DIM;
    float acc = 0.0f;
    for (int j = 0; j < S; j++) acc += P[(size_t)i * S + j] * V[j * D_DIM + d];
    O[id] = acc;
}

static void run_v0(int S, float scale, const float *dQ, const float *dK, const float *dV,
                   float *dS, float *dO) {
    unsigned int ss = (unsigned int)S * S;
    unsigned int sd = (unsigned int)S * D_DIM;
    int threads = 256;
    v0_scores<<<(ss + threads - 1) / threads, threads>>>(dQ, dK, dS, S, scale);
    v0_row_softmax<<<(S + threads - 1) / threads, threads>>>(dS, S);
    v0_weighted_sum<<<(sd + threads - 1) / threads, threads>>>(dS, dV, dO, S);
    checkCuda(cudaDeviceSynchronize());
    checkCuda(cudaGetLastError());
}

/* ------------------------------------------------------------------ */
/* v1/v2/v3 共用：warp-per-row 结构                                     */
/*   一个 block 256 线程 = 8 warp，每 warp 负责一个 query row；          */
/*   thread t 持有该 row 的维度切片 [4t, 4t+4)，共 4 个 float。          */
/*   K/V tile 以 (BN, D) 进 shared memory，全块按线性下标合并装载。      */
/* ------------------------------------------------------------------ */

/* v1：两遍法——第一遍求行 max，第二遍 exp + 加权求和（K/V 各读两遍） */
__global__ void fa_v1(const float *Q, const float *K, const float *V, float *O,
                      int S, float scale) {
    extern __shared__ float sdata[];          /* 64KB：Ks 32KB + Vs 32KB，需 opt-in */
    float *Ks = sdata;
    float *Vs = sdata + BN * D_DIM;

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * ROWS_PER_BLOCK + warp;
    if (row >= S) return;

    /* Q row 预载进寄存器：thread lane 持有维度 [4*lane, 4*lane+4) */
    float q4[4];
#pragma unroll
    for (int c = 0; c < 4; c++) q4[c] = Q[(size_t)row * D_DIM + lane + c * 32];

    float m = -INFINITY;
    float l = 0.0f;
    float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int nTiles = (S + BN - 1) / BN;

    /* 第一遍：求行 max（K tile 读第一遍） */
    for (int t = 0; t < nTiles; t++) {
        for (int idx = threadIdx.x; idx < BN * D_DIM; idx += THREADS)
            Ks[idx] = K[(size_t)(t * BN) * D_DIM + idx];
        __syncthreads();

        for (int kk = 0; kk < BN; kk++) {
            int k = t * BN + kk;
            if (k >= S) break;
            float p = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; c++) p += q4[c] * Ks[kk * D_DIM + lane + c * 32];
            p = warp_sum(p) * scale;
            if (p > m) m = p;
        }
        __syncthreads();
    }

    /* 第二遍：exp + 加权和（K/V tile 读第二遍） */
    for (int t = 0; t < nTiles; t++) {
        for (int idx = threadIdx.x; idx < BN * D_DIM; idx += THREADS) {
            Ks[idx] = K[(size_t)(t * BN) * D_DIM + idx];
            Vs[idx] = V[(size_t)(t * BN) * D_DIM + idx];
        }
        __syncthreads();

        for (int kk = 0; kk < BN; kk++) {
            int k = t * BN + kk;
            if (k >= S) break;
            float p = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; c++) p += q4[c] * Ks[kk * D_DIM + lane + c * 32];
            p = __expf(warp_sum(p) * scale - m);
            l += p;
#pragma unroll
            for (int c = 0; c < 4; c++) o4[c] += p * Vs[kk * D_DIM + lane + c * 32];
        }
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < 4; c++)
        O[(size_t)row * D_DIM + lane + c * 32] = o4[c] / l;
    (void)m; (void)l;
}

/* v2：online softmax——单遍 K/V，running max/sum 重标定（FA 核心技巧） */
__global__ void fa_v2(const float *Q, const float *K, const float *V, float *O,
                      int S, float scale) {
    extern __shared__ float sdata[];          /* 64KB，同 v1 */
    float *Ks = sdata;
    float *Vs = sdata + BN * D_DIM;

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * ROWS_PER_BLOCK + warp;
    if (row >= S) return;

    float q4[4];
#pragma unroll
    for (int c = 0; c < 4; c++) q4[c] = Q[(size_t)row * D_DIM + lane + c * 32];

    float m = -INFINITY;
    float l = 0.0f;
    float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int nTiles = (S + BN - 1) / BN;

    for (int t = 0; t < nTiles; t++) {
        for (int idx = threadIdx.x; idx < BN * D_DIM; idx += THREADS) {
            Ks[idx] = K[(size_t)(t * BN) * D_DIM + idx];
            Vs[idx] = V[(size_t)(t * BN) * D_DIM + idx];
        }
        __syncthreads();

        for (int kk = 0; kk < BN; kk++) {
            int k = t * BN + kk;
            float s = -INFINITY;               /* 越界 key 恒置 -inf，p = 0 */
            if (k < S) {
                float p = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; c++) p += q4[c] * Ks[kk * D_DIM + lane + c * 32];
                s = warp_sum(p) * scale;
            }

            /* online softmax：新 max 出现时整体重标定 O 与 l */
            float m_new = fmaxf(m, s);
            float corr = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
            float p = (s == -INFINITY) ? 0.0f : __expf(s - m_new);
            l = l * corr + p;
#pragma unroll
            for (int c = 0; c < 4; c++) o4[c] = o4[c] * corr + p * Vs[kk * D_DIM + lane + c * 32];
            m = m_new;
        }
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < 4; c++)
        O[(size_t)row * D_DIM + lane + c * 32] = o4[c] / l;
}

/* v3：v2 + cp.async 双缓冲 K/V tile（搬运与计算重叠） */
__device__ __forceinline__ void cp_async_16(void *smem_dst, const void *gmem_src) {
    unsigned int s = (unsigned int)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
/* wait_group N 的 N 必须是编译期常量（PTX "n" 约束），因此不封装成函数，直接内联两种字面量 */

/* 把第 tile 批 K/V tile（越界行零填充）经 cp.async 装入 buffer buf */
__device__ __forceinline__ void load_tiles_async(const float *K, const float *V,
                                                 float *Ks, float *Vs, int tile, int S,
                                                 int tid) {
    /* BN*D floats 的 tile = BN 行 × D_DIM 列；一行 512B = 32 lane × 16B，
       256 线程各拷 8 段 16B；越界行 src_size=0 零填充 */
    const float *Kg = K + (size_t)tile * BN * D_DIM;
    const float *Vg = V + (size_t)tile * BN * D_DIM;
    int row0 = tile * BN;
#pragma unroll
    for (int c = 0; c < 8; c++) {
        int idx = tid + c * THREADS;              /* 0 .. BN*D/4-1，按 4-float 段 */
        int r = idx / (D_DIM / 4);                /* tile 内行号 */
        int c4 = idx % (D_DIM / 4);               /* 行内 4-float 段号 */
        int krow = row0 + r;
        int valid = (krow < S) && (r < BN);
        size_t smem_off = ((size_t)r * D_DIM + c4 * 4) * sizeof(float);
        if (valid) {
            cp_async_16((char*)Ks + smem_off, Kg + (size_t)r * D_DIM + c4 * 4);
            cp_async_16((char*)Vs + smem_off, Vg + (size_t)r * D_DIM + c4 * 4);
        } else {
            /* src_size=0 → 目标 16B 零填充 */
            unsigned int sK = (unsigned int)__cvta_generic_to_shared((char*)Ks + smem_off);
            unsigned int sV = (unsigned int)__cvta_generic_to_shared((char*)Vs + smem_off);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(sK), "l"(Kg));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(sV), "l"(Vg));
        }
    }
    cp_async_commit();
}

__global__ void fa_v3(const float *Q, const float *K, const float *V, float *O,
                      int S, float scale) {
    /* 双缓冲：K/V 各 2 份，共 4 × BN × D × 4B = 128KB（动态 smem + opt-in） */
    extern __shared__ float sdata[];
    float *Kbuf[2] = {sdata, sdata + BN * D_DIM};
    float *Vbuf[2] = {sdata + 2 * BN * D_DIM, sdata + 3 * BN * D_DIM};

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * ROWS_PER_BLOCK + warp;
    if (row >= S) return;

    float q4[4];
#pragma unroll
    for (int c = 0; c < 4; c++) q4[c] = Q[(size_t)row * D_DIM + lane + c * 32];

    float m = -INFINITY;
    float l = 0.0f;
    float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int nTiles = (S + BN - 1) / BN;

    load_tiles_async(K, V, Kbuf[0], Vbuf[0], 0, S, threadIdx.x);
    cp_async_commit();

    for (int t = 0; t < nTiles; t++) {
        int cur = t % 2, nxt = (t + 1) % 2;
        if (t + 1 < nTiles) {
            load_tiles_async(K, V, Kbuf[nxt], Vbuf[nxt], t + 1, S, threadIdx.x);
            cp_async_commit();
            asm volatile("cp.async.wait_group 1;\n");   /* 等 tile t 就绪（tile t+1 在途） */
        } else {
            asm volatile("cp.async.wait_group 0;\n");   /* 最后一批全等 */
        }
        __syncthreads();

        for (int kk = 0; kk < BN; kk++) {
            int k = t * BN + kk;
            float s = -INFINITY;
            if (k < S) {
                float p = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; c++) p += q4[c] * Kbuf[cur][kk * D_DIM + lane + c * 32];
                s = warp_sum(p) * scale;
            }
            float m_new = fmaxf(m, s);
            float corr = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
            float p = (s == -INFINITY) ? 0.0f : __expf(s - m_new);
            l = l * corr + p;
#pragma unroll
            for (int c = 0; c < 4; c++) o4[c] = o4[c] * corr + p * Vbuf[cur][kk * D_DIM + lane + c * 32];
            m = m_new;
        }
        __syncthreads();   /* 全块消费完当前 buffer 再让下一轮覆盖 */
    }

#pragma unroll
    for (int c = 0; c < 4; c++)
        O[(size_t)row * D_DIM + lane + c * 32] = o4[c] / l;
}

/* ------------------------------------------------------------------ */
/* 计时与驱动                                                           */
/* ------------------------------------------------------------------ */

typedef void (*fa_fn)(const float*, const float*, const float*, float*, int, float);

static float time_fn(fa_fn fn, const float *Q, const float *K, const float *V,
                     float *O, int S, float scale, int iters, int smem_bytes) {
    int grid = (S + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    cudaEvent_t start, stop;
    checkCuda(cudaEventCreate(&start));
    checkCuda(cudaEventCreate(&stop));
    fn<<<grid, THREADS, smem_bytes>>>(Q, K, V, O, S, scale);   /* warmup */
    checkCuda(cudaDeviceSynchronize());
    checkCuda(cudaEventRecord(start));
    for (int i = 0; i < iters; i++) fn<<<grid, THREADS, smem_bytes>>>(Q, K, V, O, S, scale);
    checkCuda(cudaEventRecord(stop));
    checkCuda(cudaEventSynchronize(stop));
    float ms;
    checkCuda(cudaEventElapsedTime(&ms, start, stop));
    checkCuda(cudaEventDestroy(start));
    checkCuda(cudaEventDestroy(stop));
    return ms / iters;
}

int main(int argc, char **argv) {
    int device; checkCuda(cudaGetDevice(&device));
    cudaDeviceProp prop; checkCuda(cudaGetDeviceProperties(&prop, device));
    int S_fixed = 0, iters = 100;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--s") == 0 && i + 1 < argc) S_fixed = atoi(argv[++i]);
        if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
    }
    float scale = 1.0f / sqrtf((float)D_DIM);

    int sizes[4] = {1024, 2048, 4096, 8192};
    int nSizes = 4;
    if (S_fixed > 0) { sizes[0] = S_fixed; nSizes = 1; }

    /* warp-per-row 结构要求 S 是 ROWS_PER_BLOCK(=8) 的倍数（block 内 barrier 安全） */
    for (int si = 0; si < nSizes; si++)
        if (sizes[si] % ROWS_PER_BLOCK != 0) {
            fprintf(stderr, "S=%d 需为 %d 的倍数（warp-per-row 的 block 内 barrier 约束）\n",
                    sizes[si], ROWS_PER_BLOCK);
            return 1;
        }

    printf("╔══════════════════════════════════════════════════════╗\n");
    printf("║  手搓 FlashAttention Forward — %s\n", prop.name);
    printf("║  D=%d, %d 线程/block（8 warp，每 warp 一个 query row），BN=%d\n",
           D_DIM, THREADS, BN);
    printf("╚══════════════════════════════════════════════════════╝\n\n");

    /* v1/v2 需 64KB、v3 需 128KB 动态共享内存——均超 48KB 静态上限，必须 opt-in */
    int smem_v12 = 2 * BN * D_DIM * (int)sizeof(float);
    int smem_v3  = 4 * BN * D_DIM * (int)sizeof(float);
    checkCuda(cudaFuncSetAttribute(fa_v1, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_v12));
    checkCuda(cudaFuncSetAttribute(fa_v2, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_v12));
    checkCuda(cudaFuncSetAttribute(fa_v3, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_v3));

    for (int si = 0; si < nSizes; si++) {
        int S = sizes[si];
        size_t bytes_s2 = (size_t)S * S * sizeof(float);

        float *hQ = (float*)malloc((size_t)S * D_DIM * sizeof(float));
        float *hK = (float*)malloc((size_t)S * D_DIM * sizeof(float));
        float *hV = (float*)malloc((size_t)S * D_DIM * sizeof(float));
        float *hO = (float*)malloc((size_t)S * D_DIM * sizeof(float));
        float *h_ref = (float*)malloc((size_t)S * D_DIM * sizeof(double));
        double *dref = (double*)malloc((size_t)S * D_DIM * sizeof(double));
        srand(42);
        for (int i = 0; i < S * D_DIM; i++) {
            hQ[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
            hK[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
            hV[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
        }

        float *dQ, *dK, *dV, *dO, *dS;
        checkCuda(cudaMalloc(&dQ, (size_t)S * D_DIM * sizeof(float)));
        checkCuda(cudaMalloc(&dK, (size_t)S * D_DIM * sizeof(float)));
        checkCuda(cudaMalloc(&dV, (size_t)S * D_DIM * sizeof(float)));
        checkCuda(cudaMalloc(&dO, (size_t)S * D_DIM * sizeof(float)));
        checkCuda(cudaMalloc(&dS, bytes_s2));
        checkCuda(cudaMemcpy(dQ, hQ, (size_t)S * D_DIM * sizeof(float), cudaMemcpyHostToDevice));
        checkCuda(cudaMemcpy(dK, hK, (size_t)S * D_DIM * sizeof(float), cudaMemcpyHostToDevice));
        checkCuda(cudaMemcpy(dV, hV, (size_t)S * D_DIM * sizeof(float), cudaMemcpyHostToDevice));

        printf("════ S = %d ══=", S);
        printf("  S²矩阵 = %.1f MB（v0 需要落显存）\n\n", bytes_s2 / 1048576.0);

        /* CPU double 参考（正确性基准） */
        cpu_reference(S, hQ, hK, hV, scale, dref);
        for (int i = 0; i < S * D_DIM; i++) h_ref[i] = (float)dref[i];

        /* 正确性验证 + 计时（v0 三个 kernel 签名不同，单独计时） */
        cudaEvent_t e0, e1;
        checkCuda(cudaEventCreate(&e0));
        checkCuda(cudaEventCreate(&e1));
        struct { const char *name; float ms; float maxerr; } vs[4] = {
            {"v0 (S 落显存)", 0, 0}, {"v1 (两遍法 K读两遍)", 0, 0},
            {"v2 (online softmax)", 0, 0}, {"v3 (v2+cp.async)", 0, 0}};

        {
            int it0 = (S <= 2048) ? iters : 10;   /* v0 在大 S 下慢一个量级，降迭代数 */
            run_v0(S, scale, dQ, dK, dV, dS, dO);   /* warmup */
            checkCuda(cudaDeviceSynchronize());
            checkCuda(cudaEventRecord(e0));
            for (int r = 0; r < it0; r++) run_v0(S, scale, dQ, dK, dV, dS, dO);
            checkCuda(cudaEventRecord(e1));
            checkCuda(cudaEventSynchronize(e1));
            checkCuda(cudaEventElapsedTime(&vs[0].ms, e0, e1));
            vs[0].ms /= it0;
            checkCuda(cudaMemcpy(hO, dO, (size_t)S * D_DIM * sizeof(float), cudaMemcpyDeviceToHost));
            vs[0].maxerr = 0;
            for (int i = 0; i < S * D_DIM; i++) {
                float e = fabsf(hO[i] - h_ref[i]);
                if (e > vs[0].maxerr) vs[0].maxerr = e;
            }
        }
        checkCuda(cudaEventDestroy(e0));
        checkCuda(cudaEventDestroy(e1));

        printf("  %-24s | %9.4f ms | %7.2f TFLOPS | max err %.2e %s\n",
               vs[0].name, vs[0].ms, 4.0 * S * S * D_DIM / (vs[0].ms / 1000.0) / 1e12,
               vs[0].maxerr, vs[0].maxerr < 1e-3 ? "[ok]" : "[FAIL]");

        /* v1-v3（fa_fn 签名一致，走 time_fn） */
        fa_fn fns[3] = {fa_v1, fa_v2, fa_v3};
        const char *names13[3] = {vs[1].name, vs[2].name, vs[3].name};
        for (int k = 0; k < 3; k++) {
            checkCuda(cudaMemset(dO, 0, (size_t)S * D_DIM * sizeof(float)));
            vs[k + 1].ms = time_fn(fns[k], dQ, dK, dV, dO, S, scale, iters,
                                   (k < 2) ? smem_v12 : smem_v3);
            checkCuda(cudaMemcpy(hO, dO, (size_t)S * D_DIM * sizeof(float), cudaMemcpyDeviceToHost));
            vs[k + 1].maxerr = 0;
            for (int i = 0; i < S * D_DIM; i++) {
                float e = fabsf(hO[i] - h_ref[i]);
                if (e > vs[k + 1].maxerr) vs[k + 1].maxerr = e;
            }
            printf("  %-24s | %9.4f ms | %7.2f TFLOPS | max err %.2e %s\n",
                   names13[k], vs[k + 1].ms, 4.0 * S * S * D_DIM / (vs[k + 1].ms / 1000.0) / 1e12,
                   vs[k + 1].maxerr, vs[k + 1].maxerr < 1e-3 ? "[ok]" : "[FAIL]");
        }
        printf("\n");

        free(hQ); free(hK); free(hV); free(hO); free(h_ref); free(dref);
        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO); cudaFree(dS);
    }
    return 0;
}

/**
 * 25_gemm_ladder.cu — 手搓 GEMM 优化阶梯：6 级 kernel + cuBLAS 基线
 *
 * 配套文章: 25_gemm_optimization_ladder.md
 * 结构参考 siboehm/SGEMM_CUDA 的 11 级阶梯（博客详讲 1-6、9、10），本仓逐级重写并在 A100 实测：
 *   K0 naive        —— 朴素映射，无数据复用
 *   K1 smem_tiled   —— 32×32 tile 装入 Shared Memory（As 列读取含 bank conflict）
 *   K2 smem_padded  —— As 加 1 列 padding，消除 bank conflict
 *   K3 1d_tiling    —— 64×64 tile，每线程沿 M 复用 4 个寄存器
 *   K4 2d_tiling    —— 64×64 tile，每线程 4×4 寄存器块
 *   K5 2d_vec       —— 128×128 tile，8×8 寄存器块 + float4 向量化装载
 *   K6 double_buf   —— K5 + 双缓冲预取（隐藏装载延迟）
 *
 * 编译: nvcc -O3 -lineinfo -arch=sm_80 -o gemm_ladder 25_gemm_ladder.cu -lcublas
 * 运行: ./gemm_ladder            （N=4096 计时；N=512 内部先做 CPU 逐元素正确性验证）
 */

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define CHECK(call) do {                                                     \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                __FILE__, __LINE__, cudaGetErrorString(err));                \
        exit(EXIT_FAILURE);                                                  \
    }                                                                        \
} while (0)

#define CUBLAS_CHECK(call) do {                                              \
    cublasStatus_t st = (call);                                              \
    if (st != CUBLAS_STATUS_SUCCESS) {                                       \
        fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__,   \
                (int)st);                                                    \
        exit(EXIT_FAILURE);                                                  \
    }                                                                        \
} while (0)

// ---------------- K0: naive ----------------
__global__ void k0_naive(const float *A, const float *B, float *C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float s = 0.0f;
        for (int k = 0; k < K; k++)
            s += A[row * K + k] * B[k * N + col];
        C[row * N + col] = s;
    }
}

// ---------------- K1: 32×32 SMEM tile（As 列读取含 bank conflict） ----------------
__global__ void k1_smem(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[32][32], Bs[32][32];
    int row = blockIdx.y * 32 + threadIdx.y;
    int col = blockIdx.x * 32 + threadIdx.x;
    float s = 0.0f;
    for (int t = 0; t < K; t += 32) {
        As[threadIdx.y][threadIdx.x] = (row < M && t + threadIdx.x < K) ? A[row * K + t + threadIdx.x] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (t + threadIdx.y < K && col < N) ? B[(t + threadIdx.y) * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < 32; k++)
            s += As[threadIdx.y][k] * Bs[k][threadIdx.x];   // As 列读：32 路 bank conflict
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = s;
}

// ---------------- K2: K1 + As padding 消 bank conflict ----------------
__global__ void k2_smem_padded(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[32][32 + 1], Bs[32][32];            // padding 1 列
    int row = blockIdx.y * 32 + threadIdx.y;
    int col = blockIdx.x * 32 + threadIdx.x;
    float s = 0.0f;
    for (int t = 0; t < K; t += 32) {
        As[threadIdx.y][threadIdx.x] = (row < M && t + threadIdx.x < K) ? A[row * K + t + threadIdx.x] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (t + threadIdx.y < K && col < N) ? B[(t + threadIdx.y) * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < 32; k++)
            s += As[threadIdx.y][k] * Bs[k][threadIdx.x];   // padding 后 conflict-free
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = s;
}

// ---------------- K3: 1D blocktiling（64×64 tile，每线程 TM=4 行寄存器复用） ----------------
#define BM 64
#define BN 64
#define BK 8
#define TM 4

__global__ void k3_1d(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[BM][BK], Bs[BK][BN];
    float out[TM] = {0.0f};
    int tx = threadIdx.x, ty = threadIdx.y;                  // block 64×16 = 1024 线程
    int col = blockIdx.x * BN + tx;
    int rowBase = blockIdx.y * BM + ty * TM;

    for (int t = 0; t < K; t += BK) {
        int idx = ty * BN + tx;                              // 0..1023，每线程装 1 个元素
        if (idx < BM * BK) {                                 // 装载 As（64×8 = 512 个）
            int ar = idx / BK, ac = idx % BK;
            int gr = blockIdx.y * BM + ar, gc = t + ac;
            As[ar][ac] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0f;
        }
        if (idx < BK * BN) {                                 // 装载 Bs（8×64 = 512 个）
            int br = idx / BN, bc = idx % BN;
            int gr = t + br, gc = blockIdx.x * BN + bc;
            Bs[br][bc] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0f;
        }
        __syncthreads();
        for (int k = 0; k < BK; k++) {
            float b = Bs[k][tx];
            for (int i = 0; i < TM; i++)
                out[i] += As[ty * TM + i][k] * b;
        }
        __syncthreads();
    }
    for (int i = 0; i < TM; i++) {
        int r = rowBase + i;
        if (r < M && col < N) C[r * N + col] = out[i];
    }
}

// ---------------- K4: 2D blocktiling（64×64 tile，每线程 4×4 寄存器块） ----------------
#define TM4 4
#define TN4 4

__global__ void k4_2d(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[BM][BK], Bs[BK][BN];
    float out[TM4][TN4] = {0.0f};
    int tx = threadIdx.x, ty = threadIdx.y;                  // block 16×16
    int colBase = blockIdx.x * BN + tx * TN4;
    int rowBase = blockIdx.y * BM + ty * TM4;

    for (int t = 0; t < K; t += BK) {
        for (int i = 0; i < BM * BK / 256; i++) {
            int idx = ty * 16 + tx + i * 256;
            int r = idx / BK, c = idx % BK;
            int gr = blockIdx.y * BM + r, gc = t + c;
            As[r][c] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0f;
        }
        for (int i = 0; i < BK * BN / 256; i++) {
            int idx = ty * 16 + tx + i * 256;
            int r = idx / BN, c = idx % BN;
            int gr = t + r, gc = blockIdx.x * BN + c;
            Bs[r][c] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0f;
        }
        __syncthreads();
        for (int k = 0; k < BK; k++) {
            float a[TM4], b[TN4];
            for (int i = 0; i < TM4; i++) a[i] = As[ty * TM4 + i][k];
            for (int j = 0; j < TN4; j++) b[j] = Bs[k][tx * TN4 + j];
            for (int i = 0; i < TM4; i++)
                for (int j = 0; j < TN4; j++)
                    out[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < TM4; i++)
        for (int j = 0; j < TN4; j++) {
            int r = rowBase + i, c = colBase + j;
            if (r < M && c < N) C[r * N + c] = out[i][j];
        }
}

// ---------------- K5: 128×128 tile，8×8 寄存器块 + float4 装载 ----------------
#define BM2 128
#define BN2 128
#define BK2 8
#define TM8 8
#define TN8 8

__global__ void k5_vec(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[BK2][BM2], Bs[BK2][BN2];             // 转置存 As：装载合并，计算无 conflict
    float out[TM8][TN8] = {0.0f};
    int tx = threadIdx.x, ty = threadIdx.y;                  // block 16×16 = 256 线程
    int colBase = blockIdx.x * BN2 + tx * TN8;
    int rowBase = blockIdx.y * BM2 + ty * TM8;

    for (int t = 0; t < K; t += BK2) {
        // 装载 As（128×8 = 256 个 float4，每线程 1 个），按 BK 主序转置存放
        int lin = ty * 16 + tx;
        int aRow = blockIdx.y * BM2 + lin / 2;
        int aF4 = lin % 2;
        if (aRow < M)
            for (int j = 0; j < 4; j++) {
                int gc = t + aF4 * 4 + j;
                As[aF4 * 4 + j][lin / 2] = (gc < K) ? A[aRow * K + gc] : 0.0f;
            }
        // 装载 Bs（8×128 = 256 个 float4，每线程 1 个）
        int bRow = t + lin / 32;
        int bF4 = lin % 32;
        int gc0 = blockIdx.x * BN2 + bF4 * 4;
        if (bRow < K)
            for (int j = 0; j < 4; j++) {
                int gc = gc0 + j;
                Bs[lin / 32][bF4 * 4 + j] = (gc < N) ? B[bRow * N + gc] : 0.0f;
            }
        __syncthreads();
        for (int k = 0; k < BK2; k++) {
            float a[TM8], b[TN8];
            for (int i = 0; i < TM8; i++) a[i] = As[k][ty * TM8 + i];
            for (int j = 0; j < TN8; j++) b[j] = Bs[k][tx * TN8 + j];
            for (int i = 0; i < TM8; i++)
                for (int j = 0; j < TN8; j++)
                    out[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < TM8; i++)
        for (int j = 0; j < TN8; j++) {
            int r = rowBase + i, c = colBase + j;
            if (r < M && c < N) C[r * N + c] = out[i][j];
        }
}

// ---------------- K6: K5 + 双缓冲预取 ----------------
__global__ void k6_dbuf(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[2][BK2][BM2], Bs[2][BK2][BN2];
    float out[TM8][TN8] = {0.0f};
    int tx = threadIdx.x, ty = threadIdx.y;
    int colBase = blockIdx.x * BN2 + tx * TN8;
    int rowBase = blockIdx.y * BM2 + ty * TM8;

    int lin = ty * 16 + tx;
    int aRow = blockIdx.y * BM2 + lin / 2;
    int aF4 = lin % 2;
    int bRowBase = lin / 32, bF4 = lin % 32;
    int gc0 = blockIdx.x * BN2 + bF4 * 4;

    auto loadRegs = [&](int t, float *aReg, float *bReg) {
        if (aRow < M)
            for (int j = 0; j < 4; j++) {
                int gc = t + aF4 * 4 + j;
                aReg[j] = (gc < K) ? A[aRow * K + gc] : 0.0f;
            }
        else
            for (int j = 0; j < 4; j++) aReg[j] = 0.0f;
        int bRow = t + bRowBase;
        if (bRow < K)
            for (int j = 0; j < 4; j++) {
                int gc = gc0 + j;
                bReg[j] = (gc < N) ? B[bRow * N + gc] : 0.0f;
            }
        else
            for (int j = 0; j < 4; j++) bReg[j] = 0.0f;
    };

    float aReg[4], bReg[4];
    loadRegs(0, aReg, bReg);
    for (int j = 0; j < 4; j++) { As[0][aF4 * 4 + j][lin / 2] = aReg[j]; Bs[0][lin / 32][bF4 * 4 + j] = bReg[j]; }
    __syncthreads();

    int numTiles = K / BK2;
    for (int t = 0; t < numTiles; t++) {
        if (t + 1 < numTiles) loadRegs((t + 1) * BK2, aReg, bReg);
        int cur = t % 2;
        for (int k = 0; k < BK2; k++) {
            float a[TM8], b[TN8];
            for (int i = 0; i < TM8; i++) a[i] = As[cur][k][ty * TM8 + i];
            for (int j = 0; j < TN8; j++) b[j] = Bs[cur][k][tx * TN8 + j];
            for (int i = 0; i < TM8; i++)
                for (int j = 0; j < TN8; j++)
                    out[i][j] += a[i] * b[j];
        }
        __syncthreads();
        if (t + 1 < numTiles) {
            int nxt = (t + 1) % 2;
            for (int j = 0; j < 4; j++) {
                As[nxt][aF4 * 4 + j][lin / 2] = aReg[j];
                Bs[nxt][lin / 32][bF4 * 4 + j] = bReg[j];
            }
            __syncthreads();
        }
    }
    for (int i = 0; i < TM8; i++)
        for (int j = 0; j < TN8; j++) {
            int r = rowBase + i, c = colBase + j;
            if (r < M && c < N) C[r * N + c] = out[i][j];
        }
}

// ---------------- 计时与验证框架 ----------------

typedef void (*kernel_fn)(const float *, const float *, float *, int, int, int);

static double tflops(int M, int N, int K, float ms) {
    double flop = 2.0 * M * N * K;
    return flop / (ms * 1e-3) / 1e12;
}

static float time_kernel(kernel_fn fn, const float *A, const float *B, float *C,
                         int M, int N, int K, int gridX, int gridY, int bx, int by, int iters) {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    dim3 grid(gridX, gridY), block(bx, by);
    for (int i = 0; i < 3; i++) fn<<<grid, block>>>(A, B, C, M, N, K);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; i++) fn<<<grid, block>>>(A, B, C, M, N, K);
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return ms / iters;
}

static double maxRelDiff(const float *c, const double *ref, int n) {
    double maxAbs = 1e-12, maxDiff = 0.0;
    for (int i = 0; i < n; i++) {
        double a = fabs((double)ref[i]);
        if (a > maxAbs) maxAbs = a;
        double d = fabs((double)c[i] - ref[i]);
        if (d > maxDiff) maxDiff = d;
    }
    return maxDiff / maxAbs;
}

static double maxRelDiffPair(const float *c, const float *ref, int n) {
    double maxAbs = 1e-12, maxDiff = 0.0;
    for (int i = 0; i < n; i++) {
        double a = fabs((double)ref[i]);
        if (a > maxAbs) maxAbs = a;
        double d = fabs((double)c[i] - (double)ref[i]);
        if (d > maxDiff) maxDiff = d;
    }
    return maxDiff / maxAbs;
}

int main() {
    // ---- 第一步：N=512，全部 kernel 对 CPU double 参考做逐元素验证 ----
    const int V = 512;
    float *h_a = (float *)malloc(V * V * sizeof(float));
    float *h_b = (float *)malloc(V * V * sizeof(float));
    srand(42);
    for (int i = 0; i < V * V; i++) {
        h_a[i] = (float)(rand() % 200 - 100) / 100.0f;
        h_b[i] = (float)(rand() % 200 - 100) / 100.0f;
    }
    double *h_ref = (double *)malloc(V * V * sizeof(double));
    for (int i = 0; i < V; i++)
        for (int j = 0; j < V; j++) {
            double s = 0.0;
            for (int k = 0; k < V; k++) s += (double)h_a[i * V + k] * (double)h_b[k * V + j];
            h_ref[i * V + j] = s;
        }

    float *d_A, *d_B, *d_C;
    CHECK(cudaMalloc(&d_A, V * V * sizeof(float)));
    CHECK(cudaMalloc(&d_B, V * V * sizeof(float)));
    CHECK(cudaMalloc(&d_C, V * V * sizeof(float)));
    CHECK(cudaMemcpy(d_A, h_a, V * V * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, h_b, V * V * sizeof(float), cudaMemcpyHostToDevice));
    float *h_c = (float *)malloc(V * V * sizeof(float));

    kernel_fn kernels[7] = {k0_naive, k1_smem, k2_smem_padded, k3_1d, k4_2d, k5_vec, k6_dbuf};
    const char *names[7] = {"K0 naive", "K1 smem_tiled", "K2 smem_padded", "K3 1d_tiling",
                            "K4 2d_tiling", "K5 2d_vec", "K6 double_buf"};
    int vgX[7] = {V / 16, V / 32, V / 32, V / BN, V / BN, V / BN2, V / BN2};
    int vgY[7] = {V / 16, V / 32, V / 32, V / BM, V / BM, V / BM2, V / BM2};
    int bx[7] = {16, 32, 32, 64, 16, 16, 16};
    int by[7] = {16, 32, 32, 16, 16, 16, 16};

    printf("== 正确性验证 (N=%d, CPU double 参考) ==\n", V);
    int allOk = 1;
    for (int k = 0; k < 7; k++) {
        CHECK(cudaMemset(d_C, 0, V * V * sizeof(float)));
        kernels[k]<<<dim3(vgX[k], vgY[k]), dim3(bx[k], by[k])>>>(d_A, d_B, d_C, V, V, V);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(h_c, d_C, V * V * sizeof(float), cudaMemcpyDeviceToHost));
        double rel = maxRelDiff(h_c, h_ref, V * V);
        printf("  %-14s rel_err = %.2e  %s\n", names[k], rel, (rel < 5e-3 ? "[ok]" : "[FAIL]"));
        if (rel >= 5e-3) allOk = 0;
    }
    if (!allOk) { fprintf(stderr, "correctness failed, abort\n"); return EXIT_FAILURE; }
    free(h_ref);
    CHECK(cudaFree(d_A)); CHECK(cudaFree(d_B)); CHECK(cudaFree(d_C));
    free(h_a); free(h_b); free(h_c);

    // ---- 第二步：N=4096 计时，cuBLAS 为 100% 基线 ----
    const int M40 = 4096, K40 = 4096, N40 = 4096;
    size_t bytes = (size_t)M40 * K40 * sizeof(float);
    float *d_A2, *d_B2, *d_C2, *d_Cref;
    CHECK(cudaMalloc(&d_A2, bytes)); CHECK(cudaMalloc(&d_B2, bytes));
    CHECK(cudaMalloc(&d_C2, bytes)); CHECK(cudaMalloc(&d_Cref, bytes));
    float *h_a2 = (float *)malloc(bytes), *h_b2 = (float *)malloc(bytes);
    for (size_t i = 0; i < (size_t)M40 * K40; i++) {
        h_a2[i] = (float)(rand() % 200 - 100) / 100.0f;
        h_b2[i] = (float)(rand() % 200 - 100) / 100.0f;
    }
    CHECK(cudaMemcpy(d_A2, h_a2, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B2, h_b2, bytes, cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    float alpha = 1.0f, beta = 0.0f;
    // 行主 C[M×N]=A[M×K]·B[K×N] → 列主等价：C' = B'·A'
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N40, M40, K40,
                             &alpha, d_B2, N40, d_A2, K40, &beta, d_Cref, N40));

    // cuBLAS 单独计时（不能走 kernel_fn 指针）
    float cublasMs = 0.0f;
    {
        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
        for (int i = 0; i < 3; i++)
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N40, M40, K40,
                                     &alpha, d_B2, N40, d_A2, K40, &beta, d_Cref, N40));
        CHECK(cudaEventRecord(start));
        for (int i = 0; i < 20; i++)
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N40, M40, K40,
                                     &alpha, d_B2, N40, d_A2, K40, &beta, d_Cref, N40));
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
        cublasMs = ms / 20;
    }
    printf("\n== 计时 (M=N=K=%d, 20 iter 均值) ==\n", N40);
    float *h_c2 = (float *)malloc(bytes);   // 4096 对拍用独立缓冲（h_c 已在验证阶段释放）
    printf("  %-14s %10.3f ms  %7.2f TFLOPS  %6.1f%% cuBLAS\n",
           "cuBLAS", cublasMs, tflops(M40, N40, K40, cublasMs), 100.0);

    int tgX[7] = {M40 / 16, M40 / 32, M40 / 32, M40 / BN, M40 / BN, M40 / BN2, M40 / BN2};
    int tgY[7] = {N40 / 16, N40 / 32, N40 / 32, N40 / BM, N40 / BM, N40 / BM2, N40 / BM2};

    for (int k = 0; k < 7; k++) {
        CHECK(cudaMemset(d_C2, 0, bytes));
        float ms = time_kernel(kernels[k], d_A2, d_B2, d_C2, M40, N40, K40, tgX[k], tgY[k], bx[k], by[k], 20);
        // 对拍 cuBLAS 结果
        CHECK(cudaMemcpy(h_c2, d_C2, bytes, cudaMemcpyDeviceToHost));
        float *h_cref = (float *)malloc(bytes);
        CHECK(cudaMemcpy(h_cref, d_Cref, bytes, cudaMemcpyDeviceToHost));
        double rel = maxRelDiffPair(h_c2, h_cref, M40 * N40);
        free(h_cref);
        printf("  %-14s %10.3f ms  %7.2f TFLOPS  %6.1f%% cuBLAS  rel_diff_vs_cublas=%.1e %s\n",
               names[k], ms, tflops(M40, N40, K40, ms),
               tflops(M40, N40, K40, ms) / tflops(M40, N40, K40, cublasMs) * 100.0,
               rel, (rel < 1e-2 ? "[ok]" : "[FAIL]"));
    }

    CUBLAS_CHECK(cublasDestroy(handle));
    CHECK(cudaFree(d_A2)); CHECK(cudaFree(d_B2)); CHECK(cudaFree(d_C2)); CHECK(cudaFree(d_Cref));
    free(h_a2); free(h_b2); free(h_c2);
    return 0;
}

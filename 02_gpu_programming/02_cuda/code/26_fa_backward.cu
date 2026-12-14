/**
 * 26_fa_backward.cu — 手搓 FlashAttention Backward：dQ、dK、dV 与重算
 *
 * 配套文章: 26_flash_attention_backward.md
 *
 * 流水线（fp32 单头，D=128，6 个 kernel）：
 *   fa_forward —— 前向参考：产出 O、行最大 m、行和 l（两遍法，每 block 一行）
 *   delta      —— 预处理：delta_i = sum_d dO[i][d] * O[i][d]
 *   dp         —— 物化 dP[i][j] = dO_i · V_j
 *   pmat       —— 物化 P[i][j] = exp(S_ij - m_i) / l_i（S_ij = Q_i · K_j 重算）
 *   dv         —— dV[j][d] = sum_i P[i][j] * dO[i][d]（直接读物化矩阵）
 *   dqdk       —— dS_ij = P_ij * (dP_ij - delta_i)
 *                 dQ_i[d] = sum_j dS_ij * K_j[d]（寄存器累加）
 *                 dK_j[d] += dS_ij * Q_i[d]（atomicAdd，跨 i-block 累加）
 *
 * 教学要点：P/dP 物化是 S² 额外显存——生产实现用重算 + fused 消掉它（见文章第四节）。
 *
 * 编译: nvcc -O3 -lineinfo -arch=sm_80 -o fa_backward 26_fa_backward.cu
 * 运行: ./fa_backward    （S=256/512 对 CPU double 全量验证；S=1024 计时）
 */

#include <cuda_runtime.h>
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

#define D 128

// ---------------- block 内 128 线程求和（4 warp：shfl + smem 跨 warp） ----------------
__device__ float blockSum128(float v, float *smem) {
    __syncthreads();                                        // 保护 smem 复用
    for (int off = 16; off > 0; off /= 2)
        v += __shfl_down_sync(0xffffffff, v, off);
    if (threadIdx.x % 32 == 0) smem[threadIdx.x / 32] = v;
    __syncthreads();
    v = smem[0] + smem[1] + smem[2] + smem[3];
    __syncthreads();                                        // 读完成后再放开
    return v;
}

// ---------------- 前向参考：两遍法，产出 O、m、l ----------------
__global__ void fa_forward(const float *Q, const float *K, const float *V,
                           float *O, float *mOut, float *lOut, int S) {
    int i = blockIdx.x, d = threadIdx.x;
    __shared__ float smem[4];
    const float *Qi = Q + i * D;

    float mx = -INFINITY;
    for (int j = 0; j < S; j++) {                           // 第一遍：行最大
        float s = 0.0f;
        for (int dd = d; dd < D; dd += blockDim.x) s += Qi[dd] * K[j * D + dd];
        s = blockSum128(s, smem) / sqrtf((float)D);
        if (threadIdx.x == 0) smem[0 + 3] = s;              // 用 smem[3] 广播 S_ij
        __syncthreads();
        mx = fmaxf(mx, smem[3]);
    }
    float l = 0.0f;
    for (int j = 0; j < S; j++) {                           // 第二遍：指数和 + O 累加
        float s = 0.0f;
        for (int dd = d; dd < D; dd += blockDim.x) s += Qi[dd] * K[j * D + dd];
        s = blockSum128(s, smem) / sqrtf((float)D);
        if (threadIdx.x == 0) smem[3] = s;
        __syncthreads();
        float p = __expf(smem[3] - mx);
        l += p;
        O[i * D + d] += p * V[j * D + d];
    }
    O[i * D + d] /= l;                                      // 归一化（累加用的是未归一 p）
    if (threadIdx.x == 0) { mOut[i] = mx; lOut[i] = l; }
}

// ---------------- 前置声明（run_pipeline 在定义之前调用它们） ----------------
__global__ void delta_kernel(const float *dO, const float *O, float *delta, int S);
__global__ void dp_kernel(const float *dO, const float *V, float *dP, int S);
__global__ void pmat_kernel(const float *Q, const float *K, const float *mOut, const float *lOut,
                            float *P, int S);
__global__ void dv_kernel(const float *P, const float *dO, float *dV, int S);
__global__ void dqdk_kernel(const float *Q, const float *K, const float *dO,
                            const float *P, const float *dP, const float *delta,
                            float *dQ, float *dK, int S);

// ---------------- 运行整条流水线（S 为行数），返回各输出 vs CPU 的相对误差 ----------------
static void run_pipeline(int S, const float *d_Q, const float *d_K, const float *d_V,
                         const float *d_dO, float *d_O, float *d_m, float *d_l,
                         float *d_delta, float *d_dP, float *d_P,
                         float *d_dV, float *d_dQ, float *d_dK) {
    CHECK(cudaMemset(d_O, 0, (size_t)S * D * sizeof(float)));
    CHECK(cudaMemset(d_dK, 0, (size_t)S * D * sizeof(float)));
    fa_forward<<<S, 128>>>(d_Q, d_K, d_V, d_O, d_m, d_l, S);
    CHECK(cudaGetLastError());
    delta_kernel<<<S, 128>>>(d_dO, d_O, d_delta, S);
    CHECK(cudaGetLastError());
    dp_kernel<<<S, 128>>>(d_dO, d_V, d_dP, S);
    CHECK(cudaGetLastError());
    pmat_kernel<<<S, 128>>>(d_Q, d_K, d_m, d_l, d_P, S);
    CHECK(cudaGetLastError());
    dv_kernel<<<S, 128>>>(d_P, d_dO, d_dV, S);
    CHECK(cudaGetLastError());
    dqdk_kernel<<<S, 128>>>(d_Q, d_K, d_dO, d_P, d_dP, d_delta, d_dQ, d_dK, S);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
}

// ---------------- 预处理：delta_i = sum_d dO * O ----------------
__global__ void delta_kernel(const float *dO, const float *O, float *delta, int S) {
    int i = blockIdx.x, d = threadIdx.x;
    __shared__ float smem[4];
    delta[i] = blockSum128(dO[i * D + d] * O[i * D + d], smem);
}

// ---------------- 物化 dP[i][j] = dO_i · V_j ----------------
__global__ void dp_kernel(const float *dO, const float *V, float *dP, int S) {
    int i = blockIdx.x, d = threadIdx.x;
    __shared__ float smem[4];
    const float *dOi = dO + i * D;
    for (int j = 0; j < S; j++) {
        float v = 0.0f;
        for (int dd = d; dd < D; dd += blockDim.x) v += dOi[dd] * V[j * D + dd];
        v = blockSum128(v, smem);
        if (threadIdx.x == 0) dP[i * S + j] = v;
    }
}

// ---------------- 物化 P[i][j]（S_ij 重算 + m/l 归一） ----------------
__global__ void pmat_kernel(const float *Q, const float *K, const float *mOut, const float *lOut,
                            float *P, int S) {
    int i = blockIdx.x, d = threadIdx.x;
    __shared__ float smem[4];
    const float *Qi = Q + i * D;
    float mx = mOut[i], l = lOut[i];
    for (int j = 0; j < S; j++) {
        float s = 0.0f;
        for (int dd = d; dd < D; dd += blockDim.x) s += Qi[dd] * K[j * D + dd];
        s = blockSum128(s, smem) / sqrtf((float)D);
        if (threadIdx.x == 0) P[i * S + j] = __expf(s - mx) / l;
    }
}

// ---------------- dV[j][d] = sum_i P[i][j] * dO[i][d] ----------------
__global__ void dv_kernel(const float *P, const float *dO, float *dV, int S) {
    int j = blockIdx.x, d = threadIdx.x;
    float acc = 0.0f;
    for (int i = 0; i < S; i++)
        acc += P[i * S + j] * dO[i * D + d];
    dV[j * D + d] = acc;
}

// ---------------- dQ（寄存器累加）+ dK（atomicAdd） ----------------
__global__ void dqdk_kernel(const float *Q, const float *K, const float *dO,
                            const float *P, const float *dP, const float *delta,
                            float *dQ, float *dK, int S) {
    int i = blockIdx.x, d = threadIdx.x;
    float dq = 0.0f;
    for (int j = 0; j < S; j++) {
        float p = P[i * S + j];
        float ds = p * (dP[i * S + j] - delta[i]);
        dq += ds * K[j * D + d];
        atomicAdd(&dK[j * D + d], ds * Q[i * D + d]);
    }
    dQ[i * D + d] = dq;
}

// ---------------- CPU double 全量参考 ----------------
static void cpu_reference(const float *Q, const float *K, const float *V, const float *dO,
                          int S, float scale,
                          double *O, double *delta, double *dP, double *Pm, double *dV,
                          double *dQ, double *dK, double *mOut, double *lOut) {
    for (int i = 0; i < S; i++) {
        double mx = -1e300;
        for (int j = 0; j < S; j++) {
            double s = 0.0;
            for (int d = 0; d < D; d++) s += (double)Q[i * D + d] * K[j * D + d];
            Pm[i * S + j] = s * scale;
            if (Pm[i * S + j] > mx) mx = Pm[i * S + j];
        }
        mOut[i] = mx;
        double l = 0.0;
        for (int j = 0; j < S; j++) { Pm[i * S + j] = exp(Pm[i * S + j] - mx); l += Pm[i * S + j]; }
        lOut[i] = l;
        for (int d = 0; d < D; d++) {
            double o = 0.0;
            for (int j = 0; j < S; j++) o += Pm[i * S + j] * V[j * D + d];
            O[i * D + d] = o / l;
        }
    }
    for (int i = 0; i < S; i++) {
        double dl = 0.0;
        for (int d = 0; d < D; d++) dl += (double)dO[i * D + d] * O[i * D + d];
        delta[i] = dl;
    }
    for (int i = 0; i < S; i++)
        for (int j = 0; j < S; j++) {
            double s = 0.0;
            for (int d = 0; d < D; d++) s += (double)dO[i * D + d] * V[j * D + d];
            dP[i * S + j] = s;
        }
    for (int j = 0; j < S; j++)
        for (int d = 0; d < D; d++) {
            double s = 0.0;
            for (int i = 0; i < S; i++)
                s += (Pm[i * S + j] / lOut[i]) * (double)dO[i * D + d];   // P 按行 i 归一
            dV[j * D + d] = s;
        }
    for (int i = 0; i < S; i++)
        for (int j = 0; j < S; j++) {
            double p = Pm[i * S + j] / lOut[i];
            double ds = p * (dP[i * S + j] - delta[i]);
            for (int d = 0; d < D; d++) {
                dQ[i * D + d] += ds * (double)K[j * D + d];
                dK[j * D + d] += ds * (double)Q[i * D + d];
            }
        }
}

// ---------------- 验证：某 S 下整条流水线 vs CPU double ----------------
static double relErr(const float *a, const double *b, size_t n) {
    double maxAbs = 1e-12, maxDiff = 0.0;
    for (size_t i = 0; i < n; i++) {
        double x = fabs(b[i]);
        if (x > maxAbs) maxAbs = x;
        double d = fabs((double)a[i] - b[i]);
        if (d > maxDiff) maxDiff = d;
    }
    return maxDiff / maxAbs;
}

static int verify_at(int S) {
    size_t mat = (size_t)S * S * sizeof(float);
    size_t vec = (size_t)S * D * sizeof(float);
    float *h_Q = (float *)malloc(vec), *h_K = (float *)malloc(vec);
    float *h_V = (float *)malloc(vec), *h_dO = (float *)malloc(vec);
    srand(7 + S);
    auto fill = [&](float *p, size_t n) { for (size_t i = 0; i < n; i++) p[i] = (float)(rand() % 200 - 100) / 100.0f; };
    fill(h_Q, S * D); fill(h_K, S * D); fill(h_V, S * D); fill(h_dO, S * D);

    double *O = (double *)calloc((size_t)S * D, sizeof(double));
    double *dV = (double *)calloc((size_t)S * D, sizeof(double));
    double *dQ = (double *)calloc((size_t)S * D, sizeof(double));
    double *dK = (double *)calloc((size_t)S * D, sizeof(double));
    double *delta = (double *)calloc(S, sizeof(double));
    double *mOut = (double *)malloc(S * sizeof(double));
    double *lOut = (double *)malloc(S * sizeof(double));
    double *dPr = (double *)malloc((size_t)S * S * sizeof(double));   // double 需 8B/元素
    double *Pm = (double *)malloc((size_t)S * S * sizeof(double));    // （原 sizeof(mat) 按 float 分配 → 越界）

    cpu_reference(h_Q, h_K, h_V, h_dO, S, 1.0 / sqrtf((float)D),
                  O, delta, dPr, Pm, dV, dQ, dK, mOut, lOut);

    float *d_Q, *d_K, *d_V, *d_dO, *d_O, *d_m, *d_l, *d_delta, *d_dP, *d_P, *d_dV, *d_dQ, *d_dK;
    CHECK(cudaMalloc(&d_Q, vec)); CHECK(cudaMalloc(&d_K, vec)); CHECK(cudaMalloc(&d_V, vec));
    CHECK(cudaMalloc(&d_dO, vec)); CHECK(cudaMalloc(&d_O, vec)); CHECK(cudaMalloc(&d_m, S * sizeof(float)));
    CHECK(cudaMalloc(&d_l, S * sizeof(float))); CHECK(cudaMalloc(&d_delta, S * sizeof(float)));
    CHECK(cudaMalloc(&d_dP, mat)); CHECK(cudaMalloc(&d_P, mat));
    CHECK(cudaMalloc(&d_dV, vec)); CHECK(cudaMalloc(&d_dQ, vec)); CHECK(cudaMalloc(&d_dK, vec));
    CHECK(cudaMemcpy(d_Q, h_Q, vec, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_K, h_K, vec, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_V, h_V, vec, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_dO, h_dO, vec, cudaMemcpyHostToDevice));

    run_pipeline(S, d_Q, d_K, d_V, d_dO, d_O, d_m, d_l, d_delta, d_dP, d_P, d_dV, d_dQ, d_dK);

    float *h_O = (float *)malloc(vec), *h_dV = (float *)malloc(vec);
    float *h_dQ = (float *)malloc(vec), *h_dK = (float *)malloc(vec);
    float *h_delta = (float *)malloc(S * sizeof(float)), *h_dP = (float *)malloc(mat), *h_P = (float *)malloc(mat);
    CHECK(cudaMemcpy(h_O, d_O, vec, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_delta, d_delta, S * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_dP, d_dP, mat, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_P, d_P, mat, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_dV, d_dV, vec, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_dQ, d_dQ, vec, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_dK, d_dK, vec, cudaMemcpyDeviceToHost));

    int ok = 1;
    double e;
    printf("  S=%d:\n", S);
    e = relErr(h_O, O, (size_t)S * D);          printf("    %-6s rel_err = %.2e %s\n", "O", e, (e < 5e-3 ? "[ok]" : "[FAIL]")); if (e >= 5e-3) ok = 0;
    e = relErr(h_delta, delta, S);              printf("    %-6s rel_err = %.2e %s\n", "delta", e, (e < 5e-3 ? "[ok]" : "[FAIL]")); if (e >= 5e-3) ok = 0;
    e = relErr(h_dP, dPr, (size_t)S * S);       printf("    %-6s rel_err = %.2e %s\n", "dP", e, (e < 5e-3 ? "[ok]" : "[FAIL]")); if (e >= 5e-3) ok = 0;
    e = relErr(h_dV, dV, (size_t)S * D);        printf("    %-6s rel_err = %.2e %s\n", "dV", e, (e < 5e-3 ? "[ok]" : "[FAIL]")); if (e >= 5e-3) ok = 0;
    e = relErr(h_dQ, dQ, (size_t)S * D);        printf("    %-6s rel_err = %.2e %s\n", "dQ", e, (e < 5e-3 ? "[ok]" : "[FAIL]")); if (e >= 5e-3) ok = 0;
    e = relErr(h_dK, dK, (size_t)S * D);        printf("    %-6s rel_err = %.2e %s\n", "dK", e, (e < 5e-3 ? "[ok]" : "[FAIL]")); if (e >= 5e-3) ok = 0;

    free(h_Q); free(h_K); free(h_V); free(h_dO);
    free(O); free(dV); free(dQ); free(dK); free(delta); free(mOut); free(lOut); free(dPr); free(Pm);
    free(h_O); free(h_dV); free(h_dQ); free(h_dK); free(h_delta); free(h_dP); free(h_P);
    CHECK(cudaFree(d_Q)); CHECK(cudaFree(d_K)); CHECK(cudaFree(d_V)); CHECK(cudaFree(d_dO));
    CHECK(cudaFree(d_O)); CHECK(cudaFree(d_m)); CHECK(cudaFree(d_l)); CHECK(cudaFree(d_delta));
    CHECK(cudaFree(d_dP)); CHECK(cudaFree(d_P)); CHECK(cudaFree(d_dV)); CHECK(cudaFree(d_dQ)); CHECK(cudaFree(d_dK));
    return ok;
}

int main() {
    printf("== 正确性验证 (CPU double 参考) ==\n");
    int ok = verify_at(256) && verify_at(512);
    if (!ok) { fprintf(stderr, "correctness failed, abort\n"); return EXIT_FAILURE; }

    // ---- 计时：S=1024，D=128 ----
    const int S = 1024;
    size_t mat = (size_t)S * S * sizeof(float);
    size_t vec = (size_t)S * D * sizeof(float);
    float *d_Q, *d_K, *d_V, *d_dO, *d_O, *d_m, *d_l, *d_delta, *d_dP, *d_P, *d_dV, *d_dQ, *d_dK;
    CHECK(cudaMalloc(&d_Q, vec)); CHECK(cudaMalloc(&d_K, vec)); CHECK(cudaMalloc(&d_V, vec));
    CHECK(cudaMalloc(&d_dO, vec)); CHECK(cudaMalloc(&d_O, vec)); CHECK(cudaMalloc(&d_m, S * sizeof(float)));
    CHECK(cudaMalloc(&d_l, S * sizeof(float))); CHECK(cudaMalloc(&d_delta, S * sizeof(float)));
    CHECK(cudaMalloc(&d_dP, mat)); CHECK(cudaMalloc(&d_P, mat));
    CHECK(cudaMalloc(&d_dV, vec)); CHECK(cudaMalloc(&d_dQ, vec)); CHECK(cudaMalloc(&d_dK, vec));
    float *h_Q = (float *)malloc(vec), *h_K = (float *)malloc(vec);
    float *h_V = (float *)malloc(vec), *h_dO = (float *)malloc(vec);
    for (int i = 0; i < S * D; i++) {
        h_Q[i] = (float)(rand() % 200 - 100) / 100.0f;
        h_K[i] = (float)(rand() % 200 - 100) / 100.0f;
        h_V[i] = (float)(rand() % 200 - 100) / 100.0f;
        h_dO[i] = (float)(rand() % 200 - 100) / 100.0f;
    }
    CHECK(cudaMemcpy(d_Q, h_Q, vec, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_K, h_K, vec, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_V, h_V, vec, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_dO, h_dO, vec, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));

    // 逐 kernel 计时（lambda 简写宏）
    #define TIME_KERNEL(expr, iters) do {                                     \
        for (int i = 0; i < 3; i++) { expr; }                                 \
        CHECK(cudaGetLastError());                                            \
        CHECK(cudaEventRecord(start));                                        \
        for (int i = 0; i < (iters); i++) { expr; }                           \
        CHECK(cudaEventRecord(stop));                                         \
        CHECK(cudaEventSynchronize(stop));                                    \
        float ms; CHECK(cudaEventElapsedTime(&ms, start, stop));              \
        printf("    %-10s %8.3f ms\n", name, ms / (iters));                   \
    } while (0)

    CHECK(cudaMemset(d_O, 0, vec));
    printf("\n== 计时 (S=%d, D=%d, warmup 3 + 10 iter) ==\n", S, D);
    const char *name;
    name = "forward";  TIME_KERNEL((fa_forward<<<S, 128>>>(d_Q, d_K, d_V, d_O, d_m, d_l, S)), 10);
    name = "delta";    TIME_KERNEL((delta_kernel<<<S, 128>>>(d_dO, d_O, d_delta, S)), 10);
    name = "dP";       TIME_KERNEL((dp_kernel<<<S, 128>>>(d_dO, d_V, d_dP, S)), 10);
    name = "P";        TIME_KERNEL((pmat_kernel<<<S, 128>>>(d_Q, d_K, d_m, d_l, d_P, S)), 10);
    name = "dV";       TIME_KERNEL((dv_kernel<<<S, 128>>>(d_P, d_dO, d_dV, S)), 10);
    name = "dQ+dK";    TIME_KERNEL((dqdk_kernel<<<S, 128>>>(d_Q, d_K, d_dO, d_P, d_dP, d_delta, d_dQ, d_dK, S)), 10);

    CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
    return 0;
}

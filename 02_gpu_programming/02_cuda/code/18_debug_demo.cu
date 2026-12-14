/**
 * CUDA Debug Demo — 故意引入 5 种常见 Bug，用于验证调试工具
 *
 * 配套文章: 18_cuda_debugging.md（文中引用的 sanitizer 输出即本程序的实机运行结果）
 *
 * Bug 清单:
 *   1. smem_oob       越界写 Shared Memory（memcheck 窗口内可能漏报，见文章 §2.2）
 *   2. race_condition 缺 __syncthreads 的 SMEM race（racecheck 检测）
 *   3. uninit_smem    读未初始化 SMEM（initcheck 盲区，见文章 §2.4）
 *   4. produce_nan    0/0 → NaN（CUDA 不报错，靠 cuda-gdb 断点定位）
 *   5. null_ptr       写 null 指针（memcheck 抓非法地址；放最后——会终结 context）
 *
 * 编译:
 *   nvcc -lineinfo -arch=sm_80 -o debug_demo 18_debug_demo.cu   # compute-sanitizer 用
 *   nvcc -G -g -arch=sm_80 -o debug_demo 18_debug_demo.cu       # cuda-gdb 用
 * 运行:
 *   compute-sanitizer ./debug_demo
 *   compute-sanitizer --tool racecheck ./debug_demo
 *   cuda-gdb ./debug_demo
 */

#include <cuda_runtime.h>
#include <stdio.h>

// 与文章 §3.2 相同的生产环境错误检查宏
#define CUDA_CHECK(call) do {                                          \
    cudaError_t err = (call);                                          \
    if (err != cudaSuccess) {                                          \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                   \
                __FILE__, __LINE__, cudaGetErrorString(err));          \
        exit(EXIT_FAILURE);                                            \
    }                                                                  \
} while (0)

// ---- Bug 1: 越界写 Shared Memory（tid>=16 时写 sdata[32..62]，越过声明窗口）----
__global__ void smem_oob(float *d) {
    __shared__ float sdata[32];
    int tid = threadIdx.x;
    sdata[tid * 2] = d[tid];  // tid=31 → sdata[62]，越界!
    __syncthreads();
    d[tid] = sdata[tid];
}

// ---- Bug 2: Race Condition（写后立即读邻居，缺 __syncthreads）----
__global__ void race_condition(float *d) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    sdata[tid] = d[tid];
    // 缺少 __syncthreads()!
    float val = sdata[(tid + 1) % 256];  // 线程 0 读 sdata[1] 可能未就绪
    d[tid] = val;
}

// ---- Bug 3: 未初始化 Shared Memory 读（initcheck 不覆盖 SMEM，见文章 §2.4）----
__global__ void uninit_smem(float *d) {
    __shared__ float sdata[32];
    int tid = threadIdx.x;
    d[tid] = sdata[tid];  // sdata 从未写入!
}

// ---- Bug 4: 除零 → NaN（0/0，CUDA 对浮点异常不报错）----
__global__ void produce_nan(float *d, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;
    float x = 0.0f, y = 0.0f;
    d[tid] = x / y;  // 0/0 = NaN
}

// ---- Bug 5: 非法地址（写 null 指针，memcheck 可定位）----
__global__ void null_ptr() {
    float *bad = (float*)0;
    *bad = 1.0f;  // 写 null 指针
}

int main() {
    float *d;
    CUDA_CHECK(cudaMalloc(&d, 256 * sizeof(float)));

    // ---- 场景 1: SMEM 越界（memcheck 窗口内可能漏报 → 靠代码审查）----
    printf("=== 1. Shared Memory OOB ===\n");
    smem_oob<<<1, 32>>>(d);
    cudaDeviceSynchronize();
    printf("   cudaError: %s\n", cudaGetErrorString(cudaGetLastError()));
    printf("   工具提示: SMEM 数组级越界若仍在分配窗口内，memcheck 可能不报（文章 §2.2）\n\n");

    // ---- 场景 2: Race（不触发同步错误，racecheck 才能抓到）----
    printf("=== 2. Race Condition ===\n");
    race_condition<<<1, 256>>>(d);
    cudaDeviceSynchronize();
    printf("   (race 不触发同步错误，但结果可能不正确；用 --tool racecheck 检测)\n\n");

    // ---- 场景 3: 未初始化 SMEM 读（initcheck 盲区 → 靠显式初始化）----
    printf("=== 3. Uninit Shared Memory ===\n");
    uninit_smem<<<1, 32>>>(d);
    cudaDeviceSynchronize();
    printf("   (读未初始化数据不触发同步错误；initcheck 只覆盖 global 内存)\n\n");

    // ---- 场景 4: NaN（结果错但无 error code → cuda-gdb 断点定位）----
    printf("=== 4. NaN ===\n");
    produce_nan<<<1, 64>>>(d, 4);
    cudaDeviceSynchronize();
    float h[4];
    CUDA_CHECK(cudaMemcpy(h, d, 4 * sizeof(float), cudaMemcpyDeviceToHost));
    printf("   result[0]=%f, isnan=%d\n\n", h[0], isnan(h[0]));

    // ---- 场景 5: Null Pointer（预期报错；这里故意不用 CUDA_CHECK——先打印再退出）----
    printf("=== 5. Null Pointer (expected error) ===\n");
    null_ptr<<<1, 1>>>();
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    printf("   cudaError: %s (%s)\n\n",
           cudaGetErrorName(err), cudaGetErrorString(err));

    // context 已被 Bug 5 终结：后续 CUDA 调用都会失败，cudaFree 的错误直接忽略
    cudaFree(d);
    return 0;
}

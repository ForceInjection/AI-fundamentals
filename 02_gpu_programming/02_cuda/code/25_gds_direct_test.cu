/**
 * GDS 直通模式实测 — 补 22_gpu_storage_access.md 第三节的未测项
 *
 * 四条路径同盘同文件对比：
 *   a) buffered read → pageable → cudaMemcpy     （两跳，pageable）
 *   b) buffered read → pinned → cudaMemcpy       （两跳，pinned）
 *   c) O_DIRECT read → pinned → cudaMemcpy       （两跳最优）
 *   d) cuFileRead（O_DIRECT fd）                  ← GDS 直通模式（nvidia_fs 已加载）
 *   e) cuFileRead（无 O_DIRECT fd）               ← compat 回落路径
 *
 * GDS 生态检查：cuFileDriverGetProperties 的 NVMe 直通位与 compat 允许位
 *
 * 编译: nvcc -arch=sm_80 -O3 -I<cuda>/include -o gds_direct_test gds_direct_test.cu -lcufile
 * 运行: CUDA_VISIBLE_DEVICES=<空闲卡> ./gds_direct_test <NVMe 上的测试文件>
 * 注意: 每次迭代前 drop cache 需 root（共享机先知会其他用户）
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include <cufile.h>

#define checkCuda(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA error: %s @%d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

static double now_ms() {
    timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void drop_cache() {
    int rc = system("sync && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null");
    (void)rc;
}

/* 合并读：循环 read 直到读满或 EOF */
static size_t read_full(int fd, void *buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t r = read(fd, (char *)buf + off, n - off);
        if (r < 0) { if (errno == EINTR) continue; return (size_t)-1; }
        if (r == 0) break;
        off += r;
    }
    return off;
}

int main(int argc, char **argv) {
    if (argc < 2) { printf("用法: %s <测试文件>\n", argv[0]); return 1; }
    const char *path = argv[1];
    const size_t N = (size_t)2 << 30;  /* 2 GiB */
    const int ITER = 3;

    /* buffers */
    float *dQ = nullptr, *dO = nullptr;
    checkCuda(cudaMalloc(&dQ, N));
    checkCuda(cudaMalloc(&dO, N));
    float *h_page = (float *)malloc(N);
    float *h_pin = nullptr;
    checkCuda(cudaMallocHost(&h_pin, N));

    /* ---- GDS 生态检查（22 篇的 nvfs 位标志） ---- */
    CUfileError_t st = cuFileDriverOpen();
    printf("== GDS 环境 ==\n");
    printf("cuFileDriverOpen err = %d\n", st.err);
    if (st.err == CU_FILE_SUCCESS) {
        CUfileDrvProps props;
        memset(&props, 0, sizeof(props));
        cuFileDriverGetProperties(&props);
        int nvme_ok   = !!(props.nvfs.dstatusflags  & (1 << CU_FILE_NVME_SUPPORTED));
        int compat_ok = !!(props.nvfs.dcontrolflags & (1 << CU_FILE_ALLOW_COMPAT_MODE));
        printf("NVMe 直通位 = %d, compat 允许位 = %d, libcufile %u.%u\n",
               nvme_ok, compat_ok, props.nvfs.major_version, props.nvfs.minor_version);
    }

    /* ---- 四条路径计时 ---- */
    printf("\n== 各路径（%zu MiB，冷缓存，%d 次均值） ==\n", N >> 20, ITER);
    cudaEvent_t e0, e1;
    checkCuda(cudaEventCreate(&e0));
    checkCuda(cudaEventCreate(&e1));

    /* a) buffered read → pageable → cudaMemcpy */
    for (int i = 0; i < ITER; i++) {
        drop_cache();
        int fd = open(path, O_RDONLY);
        cudaEventRecord(e0);
        size_t got = read_full(fd, h_page, N);
        checkCuda(cudaMemcpy(dO, h_page, N, cudaMemcpyHostToDevice));
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        printf("[a] buffered→pageable→GPU : %7.2f GB/s  (%zu MiB)\n", got / ms / 1e3, got >> 20);
        close(fd);
    }

    /* b) buffered read → pinned → cudaMemcpy */
    for (int i = 0; i < ITER; i++) {
        drop_cache();
        int fd = open(path, O_RDONLY);
        cudaEventRecord(e0);
        size_t got = read_full(fd, h_pin, N);
        checkCuda(cudaMemcpy(dO, h_pin, N, cudaMemcpyHostToDevice));
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        printf("[b] buffered→pinned→GPU   : %7.2f GB/s\n", got / ms / 1e3);
        close(fd);
    }

    /* c) O_DIRECT read → pinned → cudaMemcpy */
    for (int i = 0; i < ITER; i++) {
        int fd = open(path, O_RDONLY | O_DIRECT);
        if (fd < 0) { printf("[c] O_DIRECT open 失败: %s\n", strerror(errno)); break; }
        cudaEventRecord(e0);
        size_t got = read_full(fd, h_pin, N);
        checkCuda(cudaMemcpy(dO, h_pin, N, cudaMemcpyHostToDevice));
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        printf("[c] O_DIRECT→pinned→GPU   : %7.2f GB/s\n", got / ms / 1e3);
        close(fd);
    }

    /* d/e) cuFileRead */
    if (st.err == CU_FILE_SUCCESS) {
        /* d1) O_DIRECT fd → 直通模式（若 NVMe 直通位 = 1） */
        {
            CUfileDescr_t descr;
            CUfileHandle_t fh;
            memset(&descr, 0, sizeof(descr));
            descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
            int gfd = open(path, O_RDONLY | O_DIRECT);
            descr.handle.fd = gfd;
            CUfileError_t e2 = cuFileHandleRegister(&fh, &descr);
            printf("[d2] cuFile O_DIRECT: HandleRegister err = %d\n", e2.err);
            if (e2.err == CU_FILE_SUCCESS) {
                cuFileBufRegister(dO, N, 0);
                for (int i = 0; i < ITER; i++) {
                    cudaEventRecord(e0);
                    ssize_t rd = cuFileRead(fh, dO, N, 0, 0);
                    cudaEventRecord(e1);
                    cudaEventSynchronize(e1);
                    float ms; cudaEventElapsedTime(&ms, e0, e1);
                    if (rd < 0)
                        printf("[d2] cuFileRead 失败: errno=%d (%s)\n", errno, strerror(errno));
                    else
                        printf("[d2] cuFileRead(O_DIRECT) : %7.2f GB/s  (读 %zu MiB)\n",
                               rd / ms / 1e3, (size_t)rd >> 20);
                }
                cuFileBufDeregister(dO);
                cuFileHandleDeregister(fh);
            }
            close(gfd);
        }
        /* d1') 无 O_DIRECT fd → compat 回落路径 */
        {
            CUfileDescr_t descr;
            CUfileHandle_t fh;
            memset(&descr, 0, sizeof(descr));
            descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
            int gfd = open(path, O_RDONLY);
            descr.handle.fd = gfd;
            CUfileError_t e1r = cuFileHandleRegister(&fh, &descr);
            printf("[d1] cuFile 无O_DIRECT: HandleRegister err = %d\n", e1r.err);
            if (e1r.err == CU_FILE_SUCCESS) {
                cuFileBufRegister(dO, N, 0);
                for (int i = 0; i < ITER; i++) {
                    drop_cache();
                    cudaEventRecord(e0);
                    ssize_t rd = cuFileRead(fh, dO, N, 0, 0);
                    cudaEventRecord(e1);
                    cudaEventSynchronize(e1);
                    float ms; cudaEventElapsedTime(&ms, e0, e1);
                    if (rd < 0)
                        printf("[d1] cuFileRead 失败: errno=%d (%s)\n", errno, strerror(errno));
                    else
                        printf("[d1] cuFileRead(无O_DIRECT) : %6.2f GB/s  (读 %zu MiB)\n",
                               rd / ms / 1e3, (size_t)rd >> 20);
                }
                cuFileBufDeregister(dO);
                cuFileHandleDeregister(fh);
            }
            close(gfd);
        }
    }

    /* GPU 显存清零验证（确保数据真的进了 GPU） */
    float *check = (float *)malloc(N);
    checkCuda(cudaMemcpy(check, dO, N, cudaMemcpyDeviceToHost));
    float last = check[N / (int)sizeof(float) - 1];
    printf("\n[verify] dO 末元素 = %f（非零即数据已入 GPU）\n", last);

    free(h_page);
    checkCuda(cudaFreeHost(h_pin));
    checkCuda(cudaFree(dQ));
    checkCuda(cudaFree(dO));
    free(check);
    return 0;
}

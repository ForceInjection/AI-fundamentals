/*
 * 22_storage_access_verify.cu —— 《GPU 访问 SSD 的四种方式》一文实测验证程序
 * H2D pinned/pageable 微基准 + SSD→GPU 四条路径对比 + cuFile compat 回落探测
 *
 * 编译: nvcc -O2 -Wno-deprecated-gpu-targets -o storage_verify 22_storage_access_verify.cu -lcufile
 * 准备: dd if=/dev/zero of=test.bin bs=4M count=512          # 2 GiB 测试文件，放 NVMe 数据盘
 * 运行: CUDA_VISIBLE_DEVICES=<空闲卡> ./storage_verify ./test.bin
 * 注意: 每次迭代前的 drop_caches 需 root（会短暂清空整机 page cache，共享机器先知会其他用户）；
 *       CUDA 12.x 自带的 cufile.h 是旧式 API（cuFileRead 返回 ssize_t，出错 -1 + errno），
 *       较新的 cuFile 头文件改返回 CUfileError_t，移植时注意判断方式要跟着改
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <sys/time.h>
#include <cuda_runtime.h>
#include <cufile.h>

#define CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
    printf("CUDA err %s @%d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while(0)

static double now_us() {
    timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}
static void drop_cache() {
    system("sync && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null");
}
static size_t read_full(int fd, void* buf, size_t N) {
    size_t off = 0;
    while (off < N) {
        ssize_t r = read(fd, (char*)buf + off, N - off);
        if (r < 0) { if (errno == EINTR) continue; return (size_t)-1; }
        if (r == 0) break;
        off += r;
    }
    return off;
}

int main(int argc, char** argv) {
    if (argc < 2) { printf("用法: %s <测试文件>\n", argv[0]); return 1; }
    const char* path = argv[1];
    const size_t N = (size_t)2 << 30;   /* 2 GiB */
    const int ITER = 3;

    void* h_page = malloc(N);
    void* h_pin = nullptr;  CHECK(cudaMallocHost(&h_pin, N));
    void* d = nullptr;      CHECK(cudaMalloc(&d, N));
    printf("== 测试规模: %zu MiB × %d 次 ==\n", N >> 20, ITER);

    /* ---------- 1) H2D 微基准: pinned vs pageable ---------- */
    CHECK(cudaMemcpy(d, h_pin, N, cudaMemcpyHostToDevice));   /* 预热 */
    double t0 = now_us();
    for (int i = 0; i < ITER; i++) CHECK(cudaMemcpy(d, h_pin, N, cudaMemcpyHostToDevice));
    double t1 = now_us();
    printf("[H2D] pinned          : %7.2f GB/s\n", N * ITER / (t1 - t0) / 1e3);
    for (int i = 0; i < ITER; i++) CHECK(cudaMemcpy(d, h_page, N, cudaMemcpyHostToDevice));
    t0 = now_us();
    for (int i = 0; i < ITER; i++) CHECK(cudaMemcpy(d, h_page, N, cudaMemcpyHostToDevice));
    t1 = now_us();
    printf("[H2D] pageable        : %7.2f GB/s (含驱动内部 staging)\n", N * ITER / (t1 - t0) / 1e3);

    /* ---------- 2) GDS 可用性探测 ---------- */
    printf("[GDS] cuFileDriverOpen ...\n");
    CUfileError_t st = cuFileDriverOpen();
    printf("[GDS]   err=%d\n", st.err);
    int gds_ok = (st.err == CU_FILE_SUCCESS);
    if (gds_ok) {
        CUfileDrvProps props; memset(&props, 0, sizeof(props));
        cuFileDriverGetProperties(&props);
        int nvme_ok  = !!(props.nvfs.dstatusflags  & (1 << CU_FILE_NVME_SUPPORTED));
        int compat_ok= !!(props.nvfs.dcontrolflags & (1 << CU_FILE_ALLOW_COMPAT_MODE));
        printf("[GDS]   driver v%u.%u  NVMe直通=%d  compat允许=%d  max_direct_io=%zu MiB\n",
               props.nvfs.major_version, props.nvfs.minor_version,
               nvme_ok, compat_ok, props.nvfs.max_direct_io_size >> 20);
    }

    /* ---------- 3) SSD→GPU 四条路径 ---------- */
    /* a) buffered read → pageable → cudaMemcpy */
    for (int i = 0; i < ITER; i++) {
        drop_cache();
        int fd = open(path, O_RDONLY);
        t0 = now_us();
        size_t got = read_full(fd, h_page, N);
        CHECK(cudaMemcpy(d, h_page, N, cudaMemcpyHostToDevice));
        t1 = now_us(); close(fd);
        printf("[a] read→pageable→GPU : %7.2f GB/s  (read %zu MiB)\n", got / (t1 - t0) / 1e3, got >> 20);
    }
    /* b) buffered read → pinned → cudaMemcpy */
    for (int i = 0; i < ITER; i++) {
        drop_cache();
        int fd = open(path, O_RDONLY);
        t0 = now_us();
        size_t got = read_full(fd, h_pin, N);
        CHECK(cudaMemcpy(d, h_pin, N, cudaMemcpyHostToDevice));
        t1 = now_us(); close(fd);
        printf("[b] read→pinned→GPU   : %7.2f GB/s\n", got / (t1 - t0) / 1e3);
    }
    /* c) O_DIRECT read → pinned → cudaMemcpy */
    for (int i = 0; i < ITER; i++) {
        int fd = open(path, O_RDONLY | O_DIRECT);
        if (fd < 0) { printf("[c] O_DIRECT open 失败: %s\n", strerror(errno)); break; }
        t0 = now_us();
        size_t got = read_full(fd, h_pin, N);
        CHECK(cudaMemcpy(d, h_pin, N, cudaMemcpyHostToDevice));
        t1 = now_us(); close(fd);
        printf("[c] O_DIRECT→pinned→GPU: %6.2f GB/s\n", got / (t1 - t0) / 1e3);
    }
    /* d1) cuFileRead, 普通只读 fd —— 预期触发 compat 回落 */
    if (gds_ok) {
        CUfileDescr_t descr; memset(&descr, 0, sizeof(descr));
        CUfileHandle_t fh;
        descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
        int gfd = open(path, O_RDONLY);   /* 无 O_DIRECT */
        descr.handle.fd = gfd;
        printf("[d1] cuFile 普通fd: HandleRegister ...\n");
        CUfileError_t e1 = cuFileHandleRegister(&fh, &descr);
        printf("[d1]   err=%d\n", e1.err);
        if (e1.err == CU_FILE_SUCCESS) {
            CUfileError_t eb = cuFileBufRegister(d, N, 0);
            printf("[d1] BufRegister err=%d\n", eb.err);
            for (int i = 0; i < ITER; i++) {
                drop_cache();
                t0 = now_us();
                ssize_t rd = cuFileRead(fh, d, N, 0, 0);
                t1 = now_us();
                if (rd < 0)
                    printf("[d1] cuFileRead 失败: errno=%d (%s)\n", errno, strerror(errno));
                else
                    printf("[d1] cuFileRead(无O_DIRECT) : %6.2f GB/s  (读 %zu MiB)\n", rd / (t1 - t0) / 1e3, (size_t)rd >> 20);
            }
            cuFileBufDeregister(d);
            cuFileHandleDeregister(fh);
        }
        close(gfd);
    }
    /* d2) cuFile, O_DIRECT fd —— 直通模式不可用时的行为观察 */
    if (gds_ok) {
        CUfileDescr_t descr; memset(&descr, 0, sizeof(descr));
        CUfileHandle_t fh;
        descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
        int gfd = open(path, O_RDONLY | O_DIRECT);
        descr.handle.fd = gfd;
        printf("[d2] cuFile O_DIRECT fd: HandleRegister ...\n");
        CUfileError_t e2 = cuFileHandleRegister(&fh, &descr);
        printf("[d2]   err=%d\n", e2.err);
        if (e2.err == CU_FILE_SUCCESS) {
            CUfileError_t eb = cuFileBufRegister(d, N, 0);
            double ts0 = now_us();
            ssize_t rd = cuFileRead(fh, d, N, 0, 0);
            double ts1 = now_us();
            if (rd < 0)
                printf("[d2] cuFileRead 失败: errno=%d (%s)\n", errno, strerror(errno));
            else
                printf("[d2] cuFileRead(O_DIRECT)   : %6.2f GB/s\n", rd / (ts1 - ts0) / 1e3);
            cuFileBufDeregister(d);
            cuFileHandleDeregister(fh);
        }
        close(gfd);
    }

    free(h_page);
    CHECK(cudaFreeHost(h_pin));
    CHECK(cudaFree(d));
    printf("== 完成 ==\n");
    return 0;
}

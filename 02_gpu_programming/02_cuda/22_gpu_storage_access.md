# GPU 访问 SSD 的四种方式：CPU staging、GPUDirect Storage、BaM 与 MFlashKV

> 写作日期 2026-12-10。GDS 侧按 NVIDIA GPUDirect Storage 文档套件与 cuFile API（CUDA 12.8 头文件）核对；BaM 按 arXiv:2203.04910（ASPLOS 2023）与开源仓库核对；MFlashKV 按 MFlashKV 论文（M4 报告的 companion paper，35 页）与开源仓库 HEAD `d9abc9d` 核对。CPU staging 各路径与 cuFile compat 回落为单机实测（Hopper 代际单卡 + 一块 NVMe 数据盘，CUDA 12.8，未装 `nvidia-fs.ko`，2 GiB 顺序读，冷缓存）；GDS 直通模式、BaM、MFlashKV 未实测，MFlashKV 的性能数字均为 MiniMax 厂商口径（自建测试床自测，论文未标注测试床硬件）。

先看三段代码。它们都在做同一件事：把 SSD 上的数据搬进 GPU 显存。

```c
// A：CPU staging
read(fd, buf, N);                                   /* ① SSD → CPU 内存 */
cudaMemcpy(d, buf, N, cudaMemcpyHostToDevice);      /* ② CPU 内存 → GPU 显存 */

// B：GPUDirect Storage（初始化与注册省略，见第三节）
cuFileRead(fh, d, N, file_off, 0);                  /* SSD → GPU 显存，一次 DMA */

// C：BaM
__global__ void kernel(bafs_ptr<float> kv) {
    float x = kv[tid];                              /* miss 时 GPU 自己发起 NVMe 读 */
}
```

A 是大多数程序的第一版写法；B 把数据路径压成一次 PCIe 穿越；C 把「发起读」这件事也挪进了 GPU。MFlashKV 走的也是 GPU 发起的路径，多出来的一层是：读哪些块，由模型提前两层给出。

把四种方案区分开的是三个问题：谁发起读，数据经过谁，谁决定读什么。本文按这三个问题过一遍，最后给一份选型建议。前置的地址机制（GPU 如何建立对系统内存的 DMA 视图）见[《GPU 访问系统内存》](19_gpu_system_memory_access.md)，本文不重复。

## 一、四个方案不在一个层次

四个方案经常被并列提及，但它们各自接管了 I/O 栈的不同段：

| 方案              | 谁发起读              | 数据路径                    | 谁决定读什么            | 状态                   |
|-------------------|-----------------------|-----------------------------|-------------------------|------------------------|
| CPU staging       | CPU                   | SSD → CPU 内存 → GPU 显存   | 应用（顺序文件接口）    | 通用                   |
| GPUDirect Storage | CPU 提交，NVMe 执行   | SSD → GPU 显存（一条 PCIe） | 应用（文件偏移 + 长度） | 生产可用（CUDA 11.4+） |
| BaM               | GPU SM                | SSD → GPU 显存（一条 PCIe） | kernel（数组下标）      | 研究原型（ASPLOS'23）  |
| MFlashKV          | GPU issue/finish 内核 | SSD →（RDMA）→ GPU 显存     | 模型（提前两层选块）    | 厂商开源（I/O 引擎层） |

![四种方案总览：四条泳道对照数据路径（蓝实线）与控制路径（红虚线），标出各方案的发起者、读集决策者与 PCIe 穿越次数，底部为演进线](assets/storage-00-overview.png)

从上往下看是一条演进线：CPU 控制一切，NVIDIA 运行时接管数据路径，GPU 接管控制路径，最后模型把「读什么」这件事也接管过来。每往下走一步，前提条件就多一条，适用面就窄一圈。

## 二、CPU staging：两跳路径

![CPU staging：SSD 经 DMA 进入 CPU 内存的 staging buffer（pinned），再经第二次 DMA 进入 GPU 显存，每个字节穿越 PCIe 两次，CPU 全程经手](assets/storage-01-cpu-staging.png)

最直接的路径是两跳：先 `read()` 把数据搬进 CPU 内存，再 `cudaMemcpy` 搬进显存。这条路径的取舍藏在缓冲区类型里：

```c
float *h = malloc(N);                          /* ① CPU 可读缓冲：read() 的目的地 */
float *pinned;
cudaMallocHost(&pinned, N);                    /* ② pinned staging：驱动可直接对它做 DMA */
float *gpu;
cudaMalloc(&gpu, N);                           /* ③ GPU 显存 */

read(fd, h, N);                                /* ④ SSD → CPU 内存 */
cudaMemcpy(pinned, h, N, cudaMemcpyHostToHost);/* ⑤ 拷进 pinned（可省，见下） */
cudaMemcpy(gpu, pinned, N, cudaMemcpyHostToDevice); /* ⑥ pinned → GPU：一次 DMA */
```

pinned 内存（`cudaMallocHost` 分配的页锁定内存）的作用在第二跳：GPU 的 DMA 引擎只能访问被锁页且注册过的物理页，第二跳要成为一次 DMA，源缓冲就得是 pinned。如果 `read()` 一开始就写进 pinned 缓冲，第 ⑤ 步可以省掉；它的存在是因为 `read()` 的目的地常常是普通堆缓冲。当 `cudaMemcpy` 的源是 pageable 内存时，驱动会先在内部把它拷进一块隐藏的 pinned 中转区再发起 DMA，整条 SSD 到显存的路径上，每个字节仍穿越 PCIe 两次，中间还多一次 CPU memcpy。

单看第二跳，本机实测（Hopper 代际单卡，2 GiB 单次 H2D）：pinned 18.0 GB/s，pageable 16.7 GB/s。2 GiB 粒度下那次隐藏拷贝被摊薄，差距只剩约 7%；拷贝块越小、频率越高，这层开销的占比越大。

两跳路径的成本在 CPU 侧：CPU 内存带宽被数据流占用，提交和搬运占用 CPU 核，小随机读还要支付系统调用与中断的开销。MFlashKV 论文给了一个量化观察（论文口径，自建测试床）：CPU 驱动 4 KiB 随机读，8 块 NVMe 打满带宽需要 42.4 个等效 fio 核，之后吞吐不再上涨。CPU staging 的上限就是 CPU 本身。

一次性加载模型文件、频次低且不在关键路径上的读，两跳完全够用；它是四种方案里唯一没有环境要求的，也是其余三种的对照基线。

## 三、GPUDirect Storage：一条 PCIe 穿越

![GPUDirect Storage：NVMe 控制器按命令里的 GPU 物理地址直接 DMA 到显存，数据绕过 CPU 内存，CPU 只提交命令；前提为 O_DIRECT、nvidia-fs.ko、IOMMU passthrough（CUDA 11.4+）](assets/storage-02-gds.png)

GPUDirect Storage（下称 GDS）随 CUDA 11.4 引入，由两块组成：用户态的 `libcufile` 和内核模块 `nvidia-fs.ko`。机制上它做了一件事：把 GPU 显存注册成 NVMe 控制器可以直接 DMA 的目标。`cuFileBufRegister` 钉住一段 GPU 虚拟地址并建立对 PCIe 可见的 DMA 映射，之后 `cuFileRead` 提交的 NVMe 命令里带的直接是 GPU 物理地址，NVMe 控制器把数据写进显存，CPU 内存不在路径上。

完整生命周期五步，清理按注册的逆序：

```c
CUfileDescr_t descr;
CUfileHandle_t fh;
void *d;

cuFileDriverOpen();                                 /* ① 打开 GDS 驱动 */
cudaMalloc(&d, N);
cuFileBufRegister(d, N, 0);                         /* ② 钉住显存，建立 DMA 映射 */

memset(&descr, 0, sizeof(descr));
descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
descr.handle.fd = fd;                               /* ③ fd = open(path, O_RDONLY | O_DIRECT) */
cuFileHandleRegister(&fh, &descr);

cuFileRead(fh, d, N, file_off, 0);                  /* ④ SSD → GPU 显存 */

cuFileHandleDeregister(fh);                         /* ⑤ 逆序清理 */
cuFileBufDeregister(d);
cuFileDriverClose();
```

GDS 有三个容易踩的前置条件。第一，文件必须以 `O_DIRECT` 打开，否则不走直读路径。第二，GPU 缓冲区要 4 KB 对齐。第三，GPU 与 NVMe 要在 PCIe 拓扑上可达成 P2P（同一 root complex、ACS 关闭）。

最大的坑是 **compat mode 静默回落**：前置条件不满足时，cuFile 不会报错，而是退回「NVMe → CPU 内存 → GPU」的两跳路径，用 CPU 内存做 bounce buffer。代码行为完全一致，性能退回 CPU staging 一档，不加验证基本发现不了。验证手段是初始化时查 `cuFileDriverGetProperties()` 返回的 `nvfs.dstatusflags`（`CU_FILE_NVME_SUPPORTED` 位）与 `nvfs.dcontrolflags`（`CU_FILE_ALLOW_COMPAT_MODE` 位），或命令行跑 `gdscheck`；开发期可以把 `/etc/cufile.json` 的 `enable_compat_mode` 关掉，让回落变成显式报错。

这条警告在单机实测里可以直接验证（Hopper 代际单卡 + 一块 NVMe 数据盘，CUDA 12.8，`nvidia-fs.ko` 未安装，2 GiB 顺序读，冷缓存）：`cuFileDriverGetProperties` 返回 NVMe 直通位 = 0、compat 允许位 = 1；用不带 `O_DIRECT` 的 fd 注册后，`cuFileRead` 照常成功执行，测得 1.78 GB/s，与手工两跳（buffered `read()` 进 pinned 再 `cudaMemcpy`）的 1.95 GB/s 同档。回落发生了，报错没有发生，性能也确实退回 staging 一档。同一段数据改 `O_DIRECT` 直读进 pinned 再拷显存是 4.80 GB/s；而带 `O_DIRECT` 打开的 cuFileRead 也照样成功执行（直通位为 0，同样只能走 compat），2.20 GB/s，两条 compat 路径都没追上手工最优路径。实测程序与编译运行方法归档在 [code/22_storage_access_verify.cu](code/22_storage_access_verify.cu)。

GDS 的接口仍是「文件偏移 + 长度」的块级传输，读什么由应用在提交时静态决定。checkpoint 加载、训练数据流式喂入这类大块顺序读是它的主场（vLLM 里的兑现是 `fastsafetensors`/`instanttensor` 两个加载出口，见[权重加载路径拆解](../../09_inference_system/vllm/module_analysis/05_weight_loading_deep_dive.md)）；至于「先算出该读哪几块、再去读」的场景，它接不住，这正是后两个方案的空间。GDS 在 GPUDirect 家族里的位置见[《GPUDirect RDMA 与 Storage 技术详解》](../../01_hardware_architecture/gpudirect/01_gpudirect_technology.md)。

## 四、BaM：GPU 自己提交 NVMe 命令

![BaM：GPU SM 经 bafs_ptr 解引用 SSD 上的数组，GPU 软件缓存层合并细粒度请求后由 GPU 直接提交 NVMe 队列命令，CPU 完全退出控制路径；前提为 IOMMU 关闭、Tesla 级 GPU、Above 4G Decoding（ASPLOS'23）](assets/storage-03-bam.png)

GDS 把数据路径上的 CPU 拿掉了，但命令仍由 CPU 提交，读请求仍要经过一次 CPU 核的往返。BaM（ASPLOS 2023，arXiv:2203.04910）再进一步：把 NVMe 队列对建在 GPU 显存里，GPU SM 通过 BAR 映射的门铃寄存器直接提交命令。CPU 在控制路径上也退出了。

BaM 对程序员暴露的形态是一个指针类型。kernel 里把 SSD 上的数组当成显存指针解引用：

```cuda
/* 简化示意，对应 BaM v2 的 bafs_ptr API */
__global__ void scan(bafs_ptr<uint64_t> adj, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        uint64_t x = adj[tid];   /* 缓存 miss → GPU 提交 NVMe 读，SSD 直达显存 */
        process(x);
    }
}
```

`bafs_ptr` 的解引用先经过一层 GPU 软件缓存（仓库里的 `page_cache`）：miss 时由 GPU 线程把细粒度请求合并成 NVMe 命令提交，数据从 SSD 直达显存再填进缓存。数千个线程各自解引用各自的偏移，天然形成线程级的随机访问模式。这与 GDS 的分工由此清晰：GDS 是 CPU 提交的块级顺序传输，BaM 是 GPU 提交的细粒度数据依赖访问。

代价分两层。环境上，BaM 依赖 P2P 物理地址直通，开源仓库的运行前提是 Tesla/Datacenter 级 GPU（Volta+ 代际，依赖 Volta 起的内存同步原语；T4 因 BAR 空间仅 256M 不可用）、BIOS 开 Above 4G Decoding，CUDA P2P 路径下 IOMMU 需关闭（Linux 对 P2P 的 IOMMU 支持尚不稳定），这排除了相当一部分生产环境。算法上，BaM 的同步接口让发起读的线程在整次读期间自旋等待，SM 在等待期间不干活。MFlashKV 论文测过这条路线的上限（论文口径）：GPU 发起可达 28.2 MIOPS，但同步自旋让线程占住算力。后续工作（AGILE、CAM 等）围绕异步化与算力释放继续改进（谱系见[GPU 访问 SSD 研究地图](../../03_ai_cluster_ops/06_gpudirect_async/04_gpu-ssd-research-map.md)），BaM 本体仍是研究原型。

## 五、MFlashKV：模型提前两层预告读什么

![MFlashKV：lookahead 索引器在层 ℓ−2 选出层 ℓ 的读集，缓存规划器去重并分配槽位，GPU I/O 引擎以 issue/finish 两段式内核执行；底部为四种方案的对照与演进线](assets/storage-04-mflashkv.png)

长上下文稀疏注意力把 KV 卸载到 SSD 后，出现了前三种方案都不覆盖的访问模式：读什么由注意力索引决定，每个 token 只需要 256 B 的 KV 条目，而 SSD 的最小传输单元是 4 KiB 页；读集散布在整份 KV 里，整块顺序读会把大量不需要的块也读进来，而下一层马上就要用。MFlashKV 论文把粒度损失量化过（论文口径）：每 token 256 B 条目传整个 4 KiB 页，93.8% 的字节是浪费的；把散块打包成页对齐批量后，每块延迟从 50.1 μs 降到 2.1 μs。

GDS 和 BaM 都不缺 DMA 通道，缺的是「提前知道读哪些块」这个信息。它只存在于模型内部：注意力索引要在层 ℓ 算分数，才知道层 ℓ 要读哪 128 个块，而等算完再去读，读延迟就全部暴露在关键路径上。MFlashKV 的解法是改模型：索引器做两层 lookahead，在层 ℓ−2 就用该层的 pre-MoE 残差（重归一化后）选出层 ℓ 的 Top-k 读集，把「算出读什么」提前了两层。调度预算随之成立：

`A_ℓ = T^MoE_{ℓ−2} + T^layer_{ℓ−1}`（层 ℓ 的可用隐藏窗口），索引选择塞进层 ℓ−2 的 MoE all-to-all 空隙，KV 读取与层 ℓ−1 重叠，注意力在层 ℓ 开始前拿到数据。

落到实现是三个咬合的模块，开源仓库给了接口层的形状（简化示意，HEAD `d9abc9d`）：

```cpp
/* 接口层批描述符，对应开源仓库 include/mflashkv/batch.hpp */
struct IoRequest {              /* 24 字节：块号 + 设备页绝对地址 + CUDA lkey */
    ...
};
struct IoStatus {               /* 64 字节对齐：五态结果 */
    /* Pending / Success / NvmeError / TransportError / NotCompleted */
};

/* host：把规划器产出的 miss 清单填进 IoRequest 数组 */
/* issue 内核：构造 64 B NVMe 命令，写 SQ → 读回确认 → 栅栏写门铃，随即返回 */
/* finish 内核：校验 CQE，把页从暂存槽搬进预留 HBM 槽 */
```

I/O 引擎与 BaM 的关键差异在读的等待方式上：BaM 的线程原地自旋，MFlashKV 的 issue 内核发完命令立即返回，GPU 上不驻留轮询内核，等数据的算力还给了计算；finish 内核再回来校验完成、搬运数据页。存储端可以是本地盘也可以是远端 SSD 池，两者统一走 RDMA（本机经 RNIC loopback），host DRAM 不在数据路径上。

效果（以下全部为 MiniMax 厂商口径，自建测试床，本文未复现）：KV 尚可完整驻留 HBM 时（768 会话），MFlashKV 达到全 HBM 吞吐的 99.3%，读停滞占 1.7%；KV 超出 HBM 后（1,152 会话），TPOT 仅上升 20.3%，吞吐 47.6K tok/s；只有 SSD 能承载时（1,920 会话），53.8K tok/s、读停滞 0.2%。代价在模型侧：不续训直接叠加，RULER-32K 多键检索从 81.8% 崩到 32.8%，需要两阶段中期续训才恢复（恢复后 32K 多键检索 100.0%）；开源仓库只含 I/O 引擎与存储端 target，规划器与索引器不在其中。机制细节见[MFlashKV 论文解读](../../09_inference_system/minimax_m4/mflashkv-paper.md)与[开源解析](../../09_inference_system/minimax_m4/mflashkv-open-source.md)。

## 六、怎么选

按三个维度收窄：访问模式（大块顺序还是细粒度随机）、谁在何时知道读什么（应用静态决定、运行时才算出来、模型能提前两层预告）、环境约束（能否装内核模块、IOMMU 能否关闭）。

- 一次性加载或频次低的读取：CPU staging，没有任何环境要求。
- 大块顺序读为主（checkpoint、训练数据），且能装 GDS 内核模块：GDS，把 PCIe 穿越压成一次。上线前务必验证 GDS 真的在跑，compat mode 的静默回落会让优化悄悄失效。
- 细粒度随机读、kernel 内数据依赖访问，且环境能接受 IOMMU 关闭：BaM 路线，接受其研究原型状态与自旋成本。
- 读集由模型决定、且模型能提前预告：模型-存储协同设计（MFlashKV 路线）。它要求改模型并续训，换的是把读延迟整体藏进计算窗口。

### 适用边界

1. 本文的性能对比引用了 MFlashKV 论文的测试床数字，全部为厂商口径且未复现；论文未标注测试床硬件，按开源 CUDA 后端推断为 NVIDIA 生态，昇腾路径无公开数字，两侧证据不互证。
2. GDS 的生产可用性以 NVIDIA 文档为准；BaM 的前提（Tesla/Datacenter 级 GPU，Volta+ 代际；Above 4G Decoding；CUDA P2P 下 IOMMU 需关闭）与自旋语义按其开源仓库口径。
3. MFlashKV 的吞吐数字是特定负载口径（如 768 会话 99.3%），不是任意负载承诺；其模型质量依赖续训，开源范围只有 I/O 引擎层，复现完整栈需要自补规划器与索引器。
4. 四个方案都在快速演进，MFlashKV 开源与论文均为 2026 年 12 月的状态，引用前建议复核上游仓库。
5. 第二、三节的实测是单卡单盘一次性测量（Hopper 代际，单块 NVMe 数据盘）：H2D 上限、多盘并发、更高端 NVMe 的数字会随硬件变化。GDS 直通模式因实测环境未装 `nvidia-fs.ko` 未测，第三节对比的 GDS 数字是 compat 回落路径。
6. **GDS 直通需要 PCIe P2PDMA 硬件支持**，软件栈只是必要条件。实测另一台装有 nvidia-fs 2.17 + libcufile 2.12 的 Ampere 系统：gdscheck 报告 NVMe P2PDMA Unsupported（GPU 与 NVMe 间无 P2P DMA 通路），cuFile 操作在此系统上挂起。GDS 的部署前提不只是软件栈，还包括 GPU 与 NVMe 之间的 PCIe 拓扑与 P2P DMA 能力——选型时需确认硬件支持，不能仅凭软件包安装成功判定可用。

## 参考资料

仓内：

- [GPU 访问系统内存：MMU、IOMMU、MMIO、mmap、ioremap 五种机制对照](19_gpu_system_memory_access.md)：本文的地址机制前置篇。
- [GPUDirect RDMA 与 Storage 技术详解](../../01_hardware_architecture/gpudirect/01_gpudirect_technology.md)、[GPUDirect P2P 技术详解](../../01_hardware_architecture/gpudirect/02_gpudirect_p2p.md)、[GDS 基础](../../01_hardware_architecture/gpudirect/03_gds_basics.md)：GDS 在 GPUDirect 家族中的位置。
- [GPUDirect Storage 与 cuFile：NVMe 直达显存的数据面](../../03_ai_cluster_ops/06_gpudirect_async/02_gpudirect-storage-cufile.md)：本文第三节 cuFile 部分的展开篇（生命周期、运维清单、cuFile 开源生态）；同目录的 [GPUDirect Async 深拆](../../03_ai_cluster_ops/06_gpudirect_async/01_gpudirect-async-deep-dive.md)是同一家族网络侧控制面的对称拆解。
- [MFlashKV 论文解读](../../09_inference_system/minimax_m4/mflashkv-paper.md)、[MFlashKV 开源解析](../../09_inference_system/minimax_m4/mflashkv-open-source.md)：第五节的事实来源，含代码走读与数字复核。
- [MSA2 + MFlashKV 与 memory tiering 的路线对照](../../09_inference_system/minimax_m4/mflashkv-vs-tiering.md)、[KV 分层缓存学术系列](../../09_inference_system/kv_cache/04_memory_tiering/01_memory-tiering-overview.md)：系统侧对照面。

外部：

- GPUDirect Storage 文档套件：<https://docs.nvidia.com/gpudirect-storage/>
- BaM 论文（ASPLOS 2023）：<https://arxiv.org/abs/2203.04910>；开源仓库：<https://github.com/ZaidQureshi/bam>
- MFlashKV 开源仓库：<https://github.com/MiniMax-AI/MFlashKV>（HEAD `d9abc9d`，2026-12-06）

# BaM 深拆：GPU 主动发起 NVMe 访问的完整链路

> 写作日期 2026-12-11。源码按 [ZaidQureshi/bam](https://github.com/ZaidQureshi/bam) HEAD `315fadf`（2025-11-23）逐行核对；论文按 arXiv:2203.04910（ASPLOS 2023）文本层核对。全部性能数字为论文口径（A100-80GB + Intel Optane P5800X 测试床，§4.2 Table 1/2），本文未复现；文中标注「仓库口径」的表述以 README/源码为准。

[前一篇四路径对照](../../02_gpu_programming/02_cuda/22_gpu_storage_access.md)里，BaM 只有一行代码：`bafs_ptr` 解引用一下，SSD 上的数据就像显存一样到手。这篇把它展开。BaM（Big accelerator Memory，论文 §1 原文）把自己定位为 GPUDirect Async 家族的新变体：此前的 GDA/IBGDA/GIN 解决的是通信发起权（见[姊妹篇](../../03_ai_cluster_infra/06_gpudirect_async/01_gpudirect-async-deep-dive.md)），BaM 把同样的「kernel 自治」思路搬到存储上，论文称之为 GPUDirect Async KI（kernel initiated）Storage。

两段代码定住全文的问题：

```cuda
// GPU kernel：像读显存一样读 SSD（benchmarks/ 的 array 基准形态）
__global__ void kernel(array_d_t<uint64_t>* arr) {
    uint64_t x = (*arr)[tid];        // ① 解引用发生在 SM 里
}

// 主机侧：一次性配置，之后 CPU 不再参与 IO
// 打开 /dev/libnvm0 → admin 队列（主机内存）→ BAR 注册进 CUDA 地址空间
// → NVMe 队列对建进 GPU 显存（include/queue.h:121-124 原注释与代码）：
//   "qmem->vaddr will be already a device pointer after the following call"
//   this->sq_mem = createDma(ctrl, NVM_PAGE_ALIGN(sq_mem_size, 1UL << 16), cudaDevice);
```

① 在 SM 里怎么走到 NVMe 控制器？②③ 建立的前提是什么？读完应该能回答：BaM 的运行时为什么可以完全不过内核，以及这个「不过」付出了什么代价。

![BaM 启动与运行时：上半为一次性启动路径（解绑 NVMe → /dev/libnvm* → admin 队列 → BAR 注册 → 队列对与缓存进显存），下半为每 IO 的 GPU 侧运行时链（解引用 → 查缓存 → miss 发命令 → st.mmio 门铃 → 轮询 CQ）](img/bam-01-boot-runtime.png)

## 〇、先正名：三层 libnvm

仓里「libnvm」出现了三次，指的不是同一个东西。理清它们，后面所有路径才讲得清：

| 名字               | 是什么                                                            | 位置                                    |
|--------------------|-------------------------------------------------------------------|-----------------------------------------|
| libnvm 宿主库      | v1 用户态管理面（Identify、建队列、DMA 映射的 C++/CUDA 封装）     | `src/`、`include/nvm_*.h`               |
| libnvm helper 模块 | 自有内核模块，只做 BAR mmap 与 GPU 内存 P2P 映射                  | `module/`，产出 `/dev/libnvm*`          |
| BaM v2             | GPU 侧可编程层（`bafs_ptr`、`page_cache`、并行队列），header-only | `include/bafs_ptr.h`、`page_cache.h` 等 |

v2 建立在 v1 之上：`bafs_ptr.h:14` include `page_cache.h`，`page_cache.h:20` include `ctrl.h`，而 `ctrl.h:13-17` include 的全是 v1 的 `nvm_*.h`；建队列直接调 v1 管理 API（`queue.h:181` 的 `nvm_admin_cq_create`、`queue.h:199` 的 `nvm_admin_sq_create`）。工程名至今叫 libnvm（`CMakeLists.txt:2`），模块、库、设备文件三处沿用同一命名，血统是 Jonas Markussen 的 ssd-gpu-dma 项目的直系延续（README Acknowledgement 一节明说，`README.md:253-269`），BaM 在其上叠加的是：任意 GPU 线程独立访问、高吞吐并发队列、多 SSD、array/cache 抽象。`deprecated/` 里放的只是旧示例和 fio 插件，v1 主线代码仍在使用中。

一个值得知道的包袱：`include/nvm_io.h` 只剩 170 字节的 include guard，内容已清空。头文件布局带着历史痕迹，读源码时遇到空壳头文件不要找半天。

## 一、硬件前提与部署

**GPU 侧三条硬要求（仓库口径，README.md:24-26）**：Tesla/Datacenter 级（能把全部显存暴露给 PCIe P2P；T4 只有 256M BAR，不可用）；Volta 或更新代际（依赖三样 Volta 起的同步原语，源码里都能指认：`nvm_parallel_queue.h:195-200` 自旋等待套 `__CUDA_ARCH__ >= 700` 的 `__nanosleep` 指数退避、device-scope 的 simt::atomic、warp 级 `__match_any_sync`）；BIOS 开 Above 4G Decoding（给 PCIe 设备寻址 4GB 以上的 GPU 内存，README.md:27-29）。

**IOMMU 的三层口径（README.md:34、:48-53）**：仅为便于调试建议关闭；走 IOMMU 会降性能；而用 CUDA 做自家设备支持时需要显式关闭，因为 Linux 对 P2P 的 IOMMU 支持尚不稳定。不依赖 P2P 的用户反而被建议开着 IOMMU 防误写。[四路径对照篇](../../02_gpu_programming/02_cuda/22_gpu_storage_access.md)里写「CUDA P2P 路径需关闭」就是这层意思。

**两条容易忽略的警告**：其一，README.md:22-23 明说「系统可能直接向 SSD 写数据」，挂上去的盘不要放有用数据；其二，高吞吐部署建议 GPU 与 SSD 接同一个 PCIe switch，「Going over IOMMU degrades performance」（README.md:30）。论文原型走得更远：Supermicro AS-4124 每插槽只有 5 个 Gen4 ×16，跨 socket 会明显劣化，于是用 H3 Platform Falcon-4016 扩展箱，每抽屉 1 块 A100 配 10 块 U.2 SSD（论文 §4.2，p.7）；`scripts/fw_show_route` 里还留着 PCIe switch 固件路由表的 dump，自定义拓扑要人工配路由。

**部署动作**（README.md:106-139）：dmesg 找 NVMe 的 PCI 地址 → `echo -n "0000:65:00.0" > .../driver/unbind` 从内核 nvme 驱动解绑 → `make load` 加载模块（`insmod libnvm.ko max_num_ctrls=64`）→ 每个解绑的控制器出现一个 `/dev/libnvm*`。没有 uio/vfio 路线，模块自己干这两件事：BAR0 映射进用户态（`module/pci.c:66-81`，`vm_iomap_memory` + noncached），GPU 内存映射成 SSD 可见的 IO 地址（`module/map.c:341` `nvidia_p2p_get_pages` + `:357` `nvidia_p2p_dma_map_pages`，走 NVIDIA 的 nv-p2p 接口）。

## 二、启动路径：主机侧一次性做完的事

应用启动时按 `ctrl.h` 的顺序把环境一次配齐，之后内核模块退场：

1. 打开 `/dev/libnvm*`，mmap NVMe BAR0（`src/linux/device.cpp:146`），拿到 `ctrl->mm_ptr`（`src/ctrl.cpp:162`）；
2. 建管理队列做 Identify：**admin 队列是全系统唯一驻留主机内存的队列**（`ctrl.h:167`，两参版 `createDma` 走 `posix_memalign`，`buffer.h:162-167`），顺便读 CAP.MQES 得知设备支持的最大队列深度（`queue.h:95-107`，深度超了会自适应下调，README.md:203）；
3. 把 BAR 注册进 CUDA 地址空间：`ctrl.h:170` `cudaHostRegister(mm_ptr, NVM_CTRL_MEM_MINSIZE, cudaHostRegisterIoMemory)`，再用 `cudaHostGetDevicePointer` 换出 GPU 侧可用的门铃指针（`queue.h:188-195`，注释原话「Get a valid device pointer for CQ doorbell」）；
4. 预留最多 1024 个 IO 队列对（`ctrl.h:36`），每个 QueuePair 的 SQ/CQ 内存用带 cudaDevice 参数的 `createDma` 分配：**队列本体 cudaMalloc 在 GPU 显存**（`buffer.h:54-92`），再经 ioctl `NVM_MAP_DEVICE_MEMORY`（`src/linux/device.cpp:79`）走进模块的 `nvidia_p2p` 映射（`module/pci.c:129` → `module/map.c:307-393`）。`queue.h:121-124` 的注释一句话定性：「qmem->vaddr will be already a device pointer after the following call」。
5. 构造 `page_cache_t`：cudaMalloc 一大块缓存数据区并同样走 P2P 映射（`page_cache.h:769-771`），挂元数据与 PRP 表。

此后 SSD 眼里的 SQ/CQ/数据目的地全在 GPU 内存上，论文 §4.1（p.7）的表述是「GPUDirect RDMA APIs to pin and map NVMe queues and I/O buffers in the GPU memory」。

## 三、运行时：一次 `bafs_ptr` 解引用的完整旅程

![bafs_ptr 解引用旅程：①②③ 公共路径到 acquire_page 状态机，hit 走右缘短线直落结果条；miss 下沉第二排走 find_slot → NVMe 命令 → 门铃 → 轮询二次读，与 hit 在缓存页汇合](img/bam-02-deref-journey.png)

`bafs_ptr.h:81-83` 的 `operator[]` 把下标转给 `array_d_t`（`page_cache.h:1612-1614`），进入 `seq_read`（`:1541-1574`）。下面按 miss 全程走一遍，行号都指向 HEAD `315fadf`：

**③ warp 合并**。同一 warp 的线程常访问同一缓存页，`coalesce_page`（`:1332-1366`）用 `__match_any_sync(mask, gaddr)` 把同页成员合并成一次 IO，选出一个 `base_master` 代办，其余线程原地等结果。细粒度随机访问的第一层放大治理在这一步完成。

**④ 页状态机**。`range_d_t::acquire_page`（`:1122-1224`）管理每页一个 32 位状态字（VALID/BUSY/DIRTY/引用计数打包在 `data_page_t`，`:57-66` 定义、`:96-102` 结构）：`fetch_add` 抬引用计数（`:1132`），发现页无效且无人在取时 `fetch_or` 置 BUSY 抢下取数权（`:1138-1184` 的 `NV_NB` 分支），然后调 `cache.find_slot`（`:1143`）。

**⑤ 找 slot：ticket 轮换，不是 LRU**。`find_slot`（`:1786-1927`）用全局 ticket 原子自增取模轮转（`:1802` `page_ticket->fetch_add(1, relaxed) % n_pages`），轮到谁就驱逐谁，条件是被驱逐页引用计数为 0 且不在 BUSY（`:1844-1848`）；脏页先回写再占用（`:1849-1873`）。没有每页元数据的 LRU 链，代价是策略完全无局部性。论文图 10 显示 1GB 缓存也不掉性能，作者赌的就是「下层够快，替换策略不重要」。

**⑥ 构造 NVMe 命令**。`read_data`（`:2009-2054`）组装 64B 命令，PRP1/PRP2 直接填缓存页自己的 IO 地址（`:2023` 附近，`pc->prp1[pc_entry]`）。这是整篇设计的关键一环：DMA 的目的地不是请求线程的缓冲，而是软件缓存页，之后任何线程再访问该页都是显存内读取。

**⑦ 提交与门铃**。`sq_enqueue` 拿 ticket 排队写 SQ（`nvm_parallel_queue.h:168-330`），然后一行 PTX 敲门铃（`:303`）：

```cuda
asm volatile ("st.mmio.relaxed.sys.global.u32 [%0], %1;"
              :: "l"(sq->db), "r"(new_db) : "memory");
// 旧写法 *(sq->db) = new_db; 留在 :302 作对比
```

`st.mmio.relaxed.sys` 是对 MMIO 空间的系统级写：绕过 L2、保证到达设备。普通 volatile store 在多线程竞争下不保序，这就是两行代码的差别。

**⑧ 完成与一致性屏障**。`cq_poll` 按 phase 位 + cid 匹配等 CQE（`:379-422`），自旋里就是那个 `__nanosleep` 退避。数据落进缓存页后，请求线程从 `get_cache_page_addr + subindex` 读回（`:1566`）。但 BaM 还要补发一次同样的读（`enqueue_second`，`:1961-2007`）：GPUDirect RDMA 的写序对 NVMe 完成事件不保证，靠第二次 IO 做排序屏障。论文 §4.4（p.7-8）承认裸做法有 100% 开销，缓解手段是共享全局虚拟队列合并第二读（`:1991` 的 `extra_reads->fetch_add` 与共享 `q_head`/`q_tail`/`q_lock`）。这是 BaM 为「数据依赖访问」付的一致性代价。

hit 路径在 ④ 直接返回缓存 slot（miss/hit 计数在 `:1167`/`:1194`）。range 上挂着 access/miss/hit/`read_io` 四个 device-scope 原子计数器（`:904-907`），`array_t::print_reset_stats`（`:1731-1752`）一行打印全部并清零，`asplosaoe/` 里 AOE 日志中「Miss Rate 0.468」那类输出就是这个函数打印的。写路径对称（`write_data` `:2057-2096`）：写只置 DIRTY（`:1114-1116`），驱逐时或显式 `flush_cache` 才回写。

## 四、设计取舍清单

把散在源码里的取舍集中一次：

- **替换策略赌下层**：ticket 轮换零元数据，局部性交给 4KB cache-line 与下层带宽兜底。
- **无锁换内存**：CID 管理用 65536 个 32B padded 锁数组（`queue.h:62`）+ ticket 分配（`nvm_parallel_queue.h:36-52`），内存换无锁化。
- **队列按 SM 分**：`get_smid() % n_qps` 选队列（`page_cache.h:1456`、`:1341`），多 SSD 时 REPLICATE 模式用 `ctrl_counter` 原子轮转选盘（`:1151-1152`）。
- **缓存页大小三档**：ps ≤ 控制器页（多缓存页拼一 NVMe 页）、ps ≤ 2× 控制器页（PRP1+PRP2）、更大走 PRP list（`:777-867`），下限是 LBA 大小（`:775-776` 的构造期约束检查）。
- **元数据极简**：每缓存页元数据就是一个 32B 对齐的 {atomic 锁, 翻译项}（`cache_page_t`，`:487-493`）。

## 五、评估复核：数字与口径分开

论文口径，A100-80GB + Optane P5800X 测试床（§4.2 Table 1/2），本文未复现：

| 断言              | 数字                                                                | 出处        | 口径备注                         |
|-------------------|---------------------------------------------------------------------|-------------|----------------------------------|
| 原始 IOPS         | 10 盘 45.8M 读 / 10.6M 写（512B），22.9 GB/s 为 Gen4 ×16 峰值的 90% | §4.3 p.7    | 微基准；单盘 16K-64K 线程近峰值  |
| vs GDS            | BaM 4 盘 25 GB/s；GDS 4KB 块仅达 PCIe 峰值的 23.6%                  | §5.1 p.9    | fio 顺序读对照                   |
| vs ActivePointers | miss 处理 17 MIOPs = 20.7×；有效带宽 430 GBps = 11.2×               | §5.1 p.9    | 4 盘 Optane                      |
| 图计算 BFS/CC     | 四盘**含加载时间**端到端 1.00×/1.49×；单盘 1.43×/1.27× 更慢         | §5.2 p.9-10 | 基线是「先加载再算」的目标系统 T |
| 数据分析          | NYC Taxi 六查询最高 5.3×（vs RAPIDS）                               | §5.3 p.11   | 4 盘                             |
| 成本              | 硬件成本省至 1/21.7                                                 | 摘要        | 对应实验未开源                   |

第三行是最容易被误读的：摘要里的 1.0×/1.49× 是「存储 IO + 文件加载」的端到端对比，排除加载时间后，单盘 BaM 反而比基线慢 1.43×/1.27×。两个口径都要引用，只引摘要会夸大收益。图基准移植自 EMOGI，数据集 GAP-kron/Friendster/uk-2007-05 等（Table 3）；`benchmarks/` 开源了 14 个基准（array/block/cache/pattern/readwrite/vectoradd/scan/reduction + bfs/cc/sssp/pagerank 等），数据分析与成本实验是专有代码，AOE 日志（`asplosaoe/`）可作官方机器的输出样例。

## 六、与 MFlashKV I/O 引擎：同族不同路线

[MiniMax 的 MFlashKV](../minimax_m4/mflashkv-open-source.md)是 BaM 之后、同一个「GPU 提交 NVMe 命令」族谱里的工程化改型，源码级对照三处：

| 维度     | BaM                                          | MFlashKV I/O 引擎                                                        |
|----------|----------------------------------------------|--------------------------------------------------------------------------|
| 等待方式 | 发起线程原地自旋（`cq_poll`），整次读占住 SM | issue 内核发完即返回，finish 内核回来校验 CQE 搬页，GPU 不驻留轮询       |
| 门铃路径 | 本地 BAR mmap，`st.mmio` 系统写              | 每队列对五段 RDMA 区域，门铃是 RDMA WRITE WQE（本机与远端统一走 RoCEv2） |
| 读什么   | 应用/kernel 数据依赖探查，通用框架           | 模型提前两层预告读集，读的粒度/批量围绕选块设计                          |

MFlashKV 论文对 BaM 的批评正是第一行：同步自旋让线程整次读占住算力（MFlashKV 论文观察一，厂商口径；其 GPU 发起实测 28.2 MIOPS 是它自己的测试床数字，不是 BaM 论文的）。BaM 的自旋换来的则是通用性：不改模型、不限数据类型，任何 kernel 拿到 `bafs_ptr` 就能用。

## 七、局限与适用边界

论文自己列的账（引用原文处见对应节）：

1. **写路径不重叠**：读 miss 处理与写回不能并行，「BaM is 1.51× slower than the baseline implementation」，vectorAdd 写密集场景暴露全部写延迟，异步写回留作未来工作（§5.4 p.11-12）。
2. **一致性开销**：second-read 屏障经共享虚拟队列合并后仍有开销（§4.4）。
3. **多盘亚线性**：盘越多，启动期 pin/mapping 开销占比越大（§5.3 p.11）。
4. **负载形状敏感**：BFS 在短邻接表数据集（uk-2007-05）上 frontier 太小、迭代深度 >100，并发 IO 不足以容忍时延（§5.2 p.10）。
5. **寄存器占用**：BFS 每线程寄存器 28→112，存储 IO-bound 下不致瓶颈，但计算密集 kernel 里要计账（§5.5 p.12）。

**边界之外的判断**：BaM 是研究原型，环境前提（解绑盘、IOMMU、PCIe 拓扑）排除了多数生产部署；它教的是「GPU 自治 IO」的完整参考实现：队列进显存、门铃进 CUDA 地址空间、缓存放 SM 手边、一致性自己兜。MFlashKV 的引擎证明这套思路可以产品化，但前提是有人愿意为它改模型。

## 源文件索引

| 文件                                  | 内容                    | 关键行                                                                                                                                            |
|---------------------------------------|-------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------|
| `include/bafs_ptr.h`                  | 解引用语法糖            | `:57-59` operator*、`:81-83` operator[]                                                                                                           |
| `include/page_cache.h`                | 软件缓存全链（2143 行） | `seq_read` `:1541`、`coalesce` `:1332`、`acquire_page` `:1122`、`find_slot` `:1786`、`read_data` `:2009`、`enqueue_second` `:1961`、四原子 `:904` |
| `include/nvm_parallel_queue.h`        | GPU 侧并行队列          | st.mmio `:303`/`:481`、`__nanosleep` 退避 `:195`、CID ticket `:36`、`cq_poll` `:379`                                                              |
| `include/queue.h`                     | QueuePair 构造          | SQ/CQ 进显存 `:121-124`、admin API `:181`/`:199`、CID 锁数组 `:62`                                                                                |
| `include/ctrl.h` / `include/buffer.h` | 控制器与 DMA 分配       | BAR 注册 `ctrl.h:170`、1024 队列上限 `:36`、cudaMalloc 分配 `buffer.h:54-92`                                                                      |
| `src/`、`src/linux/`                  | v1 宿主库（管理面）     | BAR mmap `device.cpp:146`、ioctl `device.cpp:79`                                                                                                  |
| `module/pci.c`、`module/map.c`        | 内核模块                | 设备匹配 `pci.c:27`、BAR mmap `:66-81`、`nvidia_p2p` `map.c:341`/`:357`                                                                           |
| `benchmarks/`（14 个）、`asplosaoe/`  | 评估                    | 论文 §5 对应；AOE 日志为官方输出样例                                                                                                              |

## 参考资料

- [GPU 访问 SSD 的四种方式](../../02_gpu_programming/02_cuda/22_gpu_storage_access.md)：四路径对照与 compat 回落实测，本篇是其中 BaM 一条的展开。
- [GPUDirect Async 深拆：把通信的控制权从 CPU 手里拿回来](../../03_ai_cluster_infra/06_gpudirect_async/01_gpudirect-async-deep-dive.md)：同家族网络侧控制面，BaM 在论文里的族谱定位出自它的前三代演进。
- [GPUDirect Storage 与 cuFile：NVMe 直达显存的数据面](../../03_ai_cluster_infra/06_gpudirect_async/02_gpudirect-storage-cufile.md)：CPU 提交命令的那条路径，与 BaM 互为对照。
- [GPU 访问 SSD 研究地图](02_gpu-ssd-research-map.md)：BaM 之后的学术演进（AGILE/CAM/CoPilotIO/GORIO/uGDS 与 LLM KV-SSD 应用线），本篇所在的谱系位置。
- [MFlashKV 开源解析](../minimax_m4/mflashkv-open-source.md)：BaM 源码级对照的另一方，含 CUDA/昇腾两套后端走读。
- BaM 论文：[arXiv:2203.04910](https://arxiv.org/abs/2203.04910)（ASPLOS 2023，DOI 10.1145/3575693.3575748）；开源仓库：[ZaidQureshi/bam](https://github.com/ZaidQureshi/bam)（HEAD `315fadf`）；论文完整版附录（局限的深入分析）见论文 §1 引用 [50]。

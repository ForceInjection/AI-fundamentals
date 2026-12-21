# CPU 直接访问 GPU 显存——GDRCopy、BAR1 与写合并映射

> **元信息**：核对日期 2026-12-21。GDRCopy 基线：`NVIDIA/gdrcopy` HEAD `0d85ee3`（2026-11-17，本地克隆逐文件核对，断言带 `file:line`）。实测环境：Ampere 架构 80GB GPU、驱动 580.178.04、内核 6.2.0-1015-nvidia、BAR1 128 GiB（nvidia-smi 口径）；gdrdrv 内核模块装载 + 官方 tests 五件套 + cudaMemcpy 对照均为 2026-12-21 本机实测（第六节），README 数字单独标注口径。姊妹篇：[GPU 访问系统内存](19_gpu_system_memory_access.md)、[GPU 间访问](20_gpu_peer_memory_access.md)、[GPU 访问 SSD](22_gpu_storage_access.md)。本篇补上方向相反的一格：CPU 作发起方。

## 结论先行

cudaMemcpy 搬数据要付微秒级的软件开销（本机 Ampere GPU 实测：读写 4 字节也要 9.3 微秒，GDRCopy 仓库 README 的参考口径为 6-7 微秒），当 CPU 只想读写 GPU 显存里的几十个字节时，这笔开销比数据本身还贵。

GDRCopy 的做法是绕开拷贝：把 `cudaMalloc` 的显存经 PCIe BAR1 映射进 CPU 用户态地址空间，CPU 用普通 load/store 指令直接访问，Pin 一次、反复用。

方向上并不对称：写合并（WC）映射让 CPU 到 GPU 的写吞吐能上到数十 GB/s（本机 Ampere GPU 实测写 14864 MB/s；README 的 B200 实测写 22360 MB/s），而反向读只有 633 MB/s（B200 为 890 MB/s）。BAR 区域不可预取，PCIe 不产生 burst read，二十余倍的差距写在硬件行为里。这也决定了它的适用边界，两端都有本机数字：128 KiB 写 GDRCopy 比 cudaMemcpy 快约 4 倍，128 KiB 读 cudaMemcpy 反超 4 倍；CPU↔GPU 标志位往返一圈只要 2.4 微秒。与 `nvidia-peermem` 同根、方向相反（分工详见第七节）：peermem 服务 GPU↔NIC，GDRCopy 服务 CPU↔GPU。

![CPU 直接访问 GPU 显存的 BAR1 通道：应用 cudaMalloc 得到 device pointer → gdr_pin_buffer 钉住页表 → gdrdrv 内核模块经 BAR1（128 GiB，整段显存可映射）建立映射 → gdr_map mmap 到 CPU 用户态（WC 写合并）→ CPU 指针直读直写；写路径 NT store + sfence 收尾，读路径无预取慢 25 倍；GPU 侧用 cuda::atomic_ref system scope 与 CPU 侧 volatile+mfence 配对保证可见性](assets/bar1-cpu-gpu-access.png)

## 一、BAR1：显存在 CPU 地址空间里的窗口

PCIe 设备通过 BAR（Base Address Register）向主机声明自己的地址空间。GPU 的 BAR0 挂寄存器与 MMIO，BAR1 才是显存的 aperture，即 CPU 地址空间里一段能直接对应显存的窗口（GPUDirect RDMA 文档口径，非 GDRCopy 文档内容）。BAR1 大小是设备能力：早期 GPU 的 BAR1 远小于显存容量，CPU 只能透过一个滑动窗口访问部分显存；Ampere 代际起 BAR1 达到 128 GiB（nvidia-smi 实查：`BAR1 Memory Usage Total: 131072 MiB`），整段 80 GB 显存全部落在 CPU 可直接寻址的窗口里。

GDRCopy 的全部魔法都建立在这个窗口上。它的定位写在自己 README 的第一句话里：GPUDirect RDMA 本是为第三方设备（网卡等）直接访问 GPU 显存设计的，但同一套 API 也能创建合法的 CPU mappings of GPU memory：把给网卡用的通路转给 CPU 用。

## 二、GDRCopy 怎么用：API 生命周期

真实生命周期是六个动作（`include/gdrapi.h`，行号为 v2 变体定义处）：

```c
gdr_t g = gdr_open();                          // 打开 /dev/gdrdrv（:74）
gdr_mh_t mh;
gdr_pin_buffer(g, (unsigned long)dev_ptr, size, 0, 0, &mh);   // 钉住显存页表（:87）
gdr_map(g, mh, &bar1_ptr, size);               // mmap BAR1 窗口到用户态（:152）
// 此后 bar1_ptr 可由 CPU 直接 load/store
gdr_copy_to_mapping(g, mh, bar1_ptr, src, size);   // WC 安全写（:175）
gdr_copy_from_mapping(g, mh, dst, bar1_ptr, size); // 读（:177）
gdr_copy_fence(g, mh);                          // 显式栅栏（:184）
gdr_unmap(g, mh, bar1_ptr, size);               // （:167）
gdr_unpin_buffer(g, mh);                        // （:110）
gdr_close(g);                                   // （:78）
```

![GDRCopy 的 API 生命周期：gdr_open 打开 /dev/gdrdrv → gdr_pin_buffer 钉住显存页表（失败常见于非 cudaMalloc 内存）→ gdr_map mmap BAR1 窗口（BAR1 offset 耗尽时报错）→ gdr_copy_to_mapping / from_mapping 循环读写（NT store + 默认 WRITE_FENCE）→ gdr_get_info 随时查询映射状态 → 用完 gdr_unmap → gdr_unpin_buffer → gdr_close；pin 与 map 是一次性成本，之后 CPU 直访零 API 开销](assets/gdrcopy-api-lifecycle.png)

四条前置约束：

- **只接受 cudaMalloc 家族的显存**。README 限制节原话：「works with regular CUDA device memory, as returned by cudaMalloc」，VMM 系的 `cuMemAlloc`/`cuMemCreate` 也在接受范围（tests/copybw.cpp:86），managed memory 明确不支持（README.md:482-483）。
- **对齐责任在用户**：`gdr_map` 不代做对齐（README FAQ）。
- **非 root 可用**：root 只在装载内核模块时需要，`/dev/gdrdrv` 设备节点权限 0666（scripts/gdrdrv_devnode.sh:14-16）。
- **不需要先建 CUDA context**：gdrdrv 后端的 open/pin 路径不调用任何 CUDA API，CUDA 库仅在 dmabuf 后备路径加载（gdrapi.c:171-194）。

生命周期之外还有两件实操上必须知道的事。**查询**：`gdr_get_info`（gdrapi.h:142）返回的 `gdr_info_v2_t` 带六个字段（gdrapi.h:130-140）：`va`、`mapped_size`、`page_size`、`mapped`、`wc_mapping`、`mapping_type`。最常查的两个是 `wc_mapping` 与 `page_size`：确认映射是不是 WC、页粒度是不是 64 KiB（内核固定的 GPU 页大小），可以直接核对第六节实测拿到的值。

**失败形态**：pin 非 cudaMalloc 内存（managed、host pinned）会在 `gdr_pin_buffer` 处失败，这是最常见的误用；`gdr_map` 失败于 BAR1 aperture 的 offset 空间耗尽，内核报错原话「No address space left for BAR1 mapping」（gdrdrv.c:952），多见于反复 pin 不释放的场景（部分驱动上重复 pin 额外消耗 BAR1，见第七节限制清单）。API 与内核 ioctl 的对应也有一个反直觉点：open 触发 `GET_VERSION`、pin 触发 `PIN_BUFFER(_V2)`、get_info 触发 `GET_INFO(_V2)`，唯独 `gdr_map` **不走 ioctl**：映射本体由应用发起的 mmap 完成（见第三节）。

此外，环境属性可经 `gdr_get_attribute`（gdrapi.h:211-230）查询：`USE_PERSISTENT_MAPPING`、`SUPPORT_PIN_FLAG_FORCE_PCIE`（需 r570+ 驱动）、`USING_DMA_BUF_MMAP`、`VMA_INHERITED_ON_FORK`（6.15+ fork 行为检测）。

## 三、内核里发生了什么：gdrdrv 的 mmap 链路

gdrdrv 内核模块（src/gdrdrv/gdrdrv.c，2016 行）对用户态暴露 9 个 ioctl：`PIN_BUFFER`、`UNPIN_BUFFER`、`GET_INFO(_V2)`、`GET_CB_FLAG`、`GET_ATTR`、`PIN_BUFFER_V2`、`REQ_MAPPING_TYPE`、`GET_VERSION`（gdrdrv.h:75-185，ioctl 基数 0xDA）。注意映射的建立不在其中：**pin 拿到的是 BAR1 内的偏移，真正的 CPU 地址要靠应用自己对 `gdr_map` 发起 mmap**，内核在 `gdrdrv_mmap`（gdrdrv.c:1586）里调 `gdrdrv_remap_gpu_mem`（:1536）把 BAR1 物理区间重映射到用户态：开源驱动 flavor 用 `io_remap_pfn_range`（:1483），proprietary 驱动加 x86 的 SEV-ES 场景退到 `remap_pfn_range` + `__sme_clr`（:1490）。

三个值得注意的内核细节：

- **映射类型按平台一致性自动判定**（gdrdrv.c:1662-1671）：非一致（I/O 一致性缺失）平台默认 write-combining，一致平台默认 CACHED；可用 `GDR_MAP_FLAG_REQ_WC`/`REQ_CACHE`/`REQ_DEVICE_MAPPING` 显式指定（include/gdrapi.h:154-159）。x86 + Ampere GPU 属于非一致平台，默认 WC。
- **VM_DONTCOPY**（:1562）：mmap 区不随 fork 复制。Linux 6.15 起 proprietary 驱动下该标志的行为变化由 `GDR_ATTR_VMA_INHERITED_ON_FORK` 属性暴露（gdrapi.h:211-230；本文环境内核 6.2，不涉及）。
- **v5.13+ 的 PAT 逐页 WAR 检查**（:1499-1524）：映射前逐页校验页属性冲突，避免 WC/CACHED 混用同页。

## 四、拷贝路径：SIMD 派发与 NT store

`gdr_copy_to_mapping` 不是 memcpy 的简单包装。运行时用 CPUID + xgetbv 检测指令集（gdrapi.c:904-962），按对齐与宽度派发（:1121-1142）：16 字节走 SSE4.1、32 字节走 AVX2、64 字节走 MOVDIR64B 或 AVX512。AVX512 分支仅 GenuineIntel 启用（:945，注释明确是为绕开 AMD 上的问题）。

这些指令的选择由 BAR1 的物理特性决定：WC 区域的写要凑写合并缓冲，普通带缓存的 store 会把数据滞留 CPU cache 延迟落到 PCIe 上。所以拷贝实现用 non-temporal store（`_mm512_stream_si512`，memcpy_avx512.c:123；或 `movdir64b`，memcpy_movdir64b.c:39）绕过 cache 直写内存，再以 fence 收尾（gdrapi.c:1234-1249；注释原话：x86 上 fence 负责把 WC 缓冲刷下去，:1242-1244）。库默认在每次 copy 后自动附 WRITE_FENCE（include/gdrapi.h:201，实现 gdrapi.c:813），显式控制则用 `gdr_copy_fence`。

## 五、非对称与可见性：一快一慢一对栅栏

**CPU→GPU 写快**：WC 把多个写合并成大事务，README 的 B200 实测写带宽 22360 MB/s（README.md:248-250）。**GPU→CPU 读慢**：BAR 区域不可预取，CPU 的读不会产生 PCIe burst read，同页实测只有 890 MB/s（README.md:33-35 给了机制解释）。25 倍的差距是硬件行为，不是实现问题。

这个不对称划出了使用模式：**写多读少**（CPU 往 GPU 推配置、推任务描述符、推标志位）适合 GDRCopy；需要 CPU 大量读取 GPU 数据的场景应该交给 cudaMemcpy/DMA（22 篇的 GDS 与 staging 路径）。本机 Ampere GPU 实测印证了同一规律：128 KiB 单块，GDRCopy 写 8.9 微秒对 cudaMemcpy H2D 39 微秒（快约 4 倍），GDRCopy 读 208 微秒对 cudaMemcpy D2H 47 微秒（慢约 4 倍）。边界两侧的数字见第六节。

**CPU 轮询 GPU 标志位的可见性**由两侧配合保证。CPU 侧：volatile 读 + 编译栅栏（tests/sanity.cpp:979-980 的 `MB()` 即 mfence，common.hpp:57；库内部用 READ_ONCE/WRITE_ONCE，gdrapi_internal.h:55-59）；GPU 侧：官方 ping-pong 测试用 `cuda::atomic_ref<uint32_t, cuda::thread_scope_system>` 的 release/acquire 语义（tests/pplat.cu:53-79）；`thread_scope_system` 正是「GPU 显存写入要越过 PCIe 对 CPU 可见」所需的系统级作用域。README.md:284 对乱序可见性有专门警告，轮询模式照抄官方测试的配对即可。

## 六、Ampere GPU 实测：安装与数字

实测环境：Ampere 架构 80GB GPU、驱动 580.178.04、内核 6.2.0-1015-nvidia（headers 在位）、nvcc 12.8、BAR1 128 GiB。对照 README 要求（驱动 ≥331.14、CUDA ≥6.0，README.md:51-52），全部硬性条件满足；内核 6.2 低于 6.15，不触发 fork 特性问题；x86 非 Intel-CC 平台，默认 WC 映射。

安装三步：源码 `make driver lib exes`（gdrdrv.ko 约 10 秒编完）→ `./insmod.sh` 装载模块并建 `/dev/gdrdrv`（权限 0666）→ `CUDA_VISIBLE_DEVICES` 指定空闲卡跑测试。官方 sanity 全部通过（exit 0），`gdr_get_info` 返回 `page_size: 65536`，与内核模块固定的 64 KiB GPU 页（gdrdrv.c:935-938）一致，源码与实机对上了。

**带宽（copybw，128 KiB buffer）**：

| 方向       | 本机 Ampere GPU 实测   | README B200 口径 |
| ---------- | --------------------- | ---------------- |
| CPU→GPU 写 | median **14864 MB/s** | 22360 MB/s       |
| GPU→CPU 读 | median **633 MB/s**   | 890 MB/s         |
| 不对称比   | 约 23.5 倍            | 约 25 倍         |

两代 GPU、两套环境，不对称比稳定在 23-25 倍，机制解释（WC 写合并 vs BAR 不可预取）站得住。

**API 延迟（apiperf，median）**：pin 一次约 91-103 微秒（印证 README「pinning 10 μs-1 ms」的下限段，且 pin 是一次性成本）、map 12-70 微秒、get_info 0.41 微秒、unmap 9-56 微秒、unpin 约 52-64 微秒。pin/map 之后，CPU 直访本身零 API 开销。

**往返延迟（pplat，doorbell 场景的核心数字）**：CPU 写 GPU 标志 → GPU 轮询观察到 → GPU 写回 → CPU 轮询观察到，完整一圈 **2.27 / 2.38 微秒**（min/median）。

**cudaMemcpy 对照（本机同卡实测，10000 次平均）**：

| 大小    | cudaMemcpy H2D | cudaMemcpy D2H | GDRCopy 写           | GDRCopy 读              |
| ------- | -------------- | -------------- | -------------------- | ----------------------- |
| 4 B     | 9.34 μs        | 12.24 μs       | 亚微秒级             | UC 读慢，不建议         |
| 128 B   | 9.49 μs        | 12.74 μs       | 同上                 | 同上                    |
| 1 KiB   | 9.84 μs        | 12.72 μs       | 同上                 | 同上                    |
| 128 KiB | 39.08 μs       | 47.31 μs       | 8.9 μs（按带宽折算） | 约 208 μs（按带宽折算） |

对照读法：小数据写（4 B-1 KiB），cudaMemcpy 被 9-12 微秒的固定开销支配，GDRCopy 的 CPU 直写没有这个开销，标志位轮询场景的完整往返（pplat 2.4 微秒）甚至盖不住它的一半；128 KiB 写 GDRCopy 仍领先约 4 倍；128 KiB 读 cudaMemcpy 反超约 4 倍。第五节的非对称边界在延迟与带宽两个口径上都成立。

## 七、怎么用与怎么选

**谁在用**。UCX 的 gdr_copy transport 直接基于 GDRCopy（UCX 仓库 src/uct/cuda/gdr_copy/，构建开关 `--with-gdrcopy`）；NCCL 自 2026 年 v2.31.2 起新增内部 GDRCopy DMA-BUF 后端（release notes 口径）。典型用法集中在两类：CPU 侧低延迟轮询 GPU 状态（doorbell 模式），以及 CPU 频繁小写 GPU 数据（任务描述符、配置、权重热更新的小片段）。

**与 nvidia-peermem 的分工**。两者同根，都建立在 GPUDirect RDMA 的 p2p 页表机制上，方向相反：peermem 是驱动自带的内核模块（CUDA 11.4 引入，旧的 `nv_peer_mem` 对 R470+ 驱动废弃），把 GPU 显存注册给 IB 子系统，服务 **GPU↔NIC**（RDMA 网卡直接读写显存）；GDRCopy 是独立开源项目，服务 **CPU↔GPU**。peermem 一侧的注册链路、部署门槛与轮询语义见 [GPU 访问网卡](29_gpu_nic_access.md)。

**与系列前三篇的定位**：[GPU 访问系统内存](19_gpu_system_memory_access.md)讲 GPU 视角访问系统内存的五种机制，[GPU 间访问](20_gpu_peer_memory_access.md)讲单机 GPU 间访问，[GPU 访问 SSD](22_gpu_storage_access.md)讲 GPU 访问 SSD；本篇补上 CPU 反向访问 GPU 这一格，加上 [GPU 访问网卡](29_gpu_nic_access.md) 的 NIC 方向，五篇合起来覆盖「发起方 × 目标」矩阵的主格。

**README 六组限制**（Restrictions and known issues，README.md:480-523）：cudaMalloc-only 不支持 managed；`gdr_map` 对齐责任在用户；跨相邻 cudaMalloc 区域的 pin+map 偶发报错或退化为非 WC 低性能；部分驱动上重复 pin 额外消耗 BAR1 空间（README.md:497-500）；proprietary 驱动 + Intel I/O 一致性开启的组合不工作（开源 flavor 无此问题）；fork 对 mmap 区的继承行为依驱动与内核版本而异（6.15+ 可用 `GDR_ATTR_VMA_INHERITED_ON_FORK` 检测）。GDRCopy 文档不涉及 MIG 与 ECC，本文不做断言。

## 参考与链接

- [GDRCopy 仓库](https://github.com/NVIDIA/gdrcopy)（基线 `0d85ee3`）
- [GPUDirect RDMA 文档](https://docs.nvidia.com/cuda/gpudirect-rdma/)（BAR 机制与 peermem 的官方出处）
- [UCX gdr_copy transport](https://github.com/openucx/ucx/tree/master/src/uct/cuda/gdr_copy)
- [NCCL Releases](https://github.com/NVIDIA/nccl/releases)（v2.31.2+ GDRCopy 后端）
- 本仓相关：[GPU 访问系统内存](19_gpu_system_memory_access.md) · [GPU 间访问](20_gpu_peer_memory_access.md) · [GPU 访问 SSD](22_gpu_storage_access.md)

## 源文件索引

| 文件                                         | 关键内容                                                         | 引用点                                                                                |
| -------------------------------------------- | ---------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| `README.md`                                  | 定位与开销参考、非对称带宽解释、B200 实测数字、限制六组          | `:9-25`、`:30-35`、`:51-52`、`:248-250`、`:284`、`:480-523`                           |
| `include/gdrapi.h`                           | API 声明与生命周期、映射类型标志、默认 fence、gdr_info_v2 字段   | `:74-201`、`:130-140`、`:154-159`、`:211-230`                                         |
| `src/gdrapi.c`                               | CPUID/xgetbv 检测、SIMD 派发、NT store + fence 收尾、dmabuf 路径 | `:171-194`、`:813`、`:904-962`、`:1121-1142`、`:1234-1249`                            |
| `src/gdrdrv/gdrdrv.h`                        | 9 个 ioctl 与基数                                                | `:45`、`:75-185`                                                                      |
| `src/gdrdrv/gdrdrv.c`                        | mmap 链路、remap、WC 判定、VM_DONTCOPY、PAT WAR、BAR1 报错       | `:508-519`、`:765-789`、`:935-938`、`:1480-1524`、`:1536-1566`、`:1586`、`:1662-1671` |
| `src/memcpy_avx512.c` / `memcpy_movdir64b.c` | NT store 实现                                                    | `:123`、`:39`                                                                         |
| `tests/sanity.cpp` / `common.hpp`            | CPU 侧 volatile + mfence 模式                                    | `:57`、`:850-851`、`:979-980`                                                         |
| `tests/pplat.cu`                             | GPU 侧 atomic_ref system scope 同步配对                          | `:53-79`                                                                              |
| `tests/copybw.cpp` / `apiperf.cpp`           | 带宽与逐 API 延迟测法                                            | `:86`、`:50-180`                                                                      |
| `scripts/gdrdrv_devnode.sh`                  | 设备节点权限 0666                                                | `:14-16`                                                                              |

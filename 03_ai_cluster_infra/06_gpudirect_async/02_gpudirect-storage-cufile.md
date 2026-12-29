# GPUDirect Storage 与 cuFile：NVMe 直达显存的数据面

> **元信息**：2026-12-02 成文。实测部分基于一台 8 卡 NVSwitch Hopper GPU 服务器（驱动 580.95.05）上的 `gdscheck -p` 输出（GDS release 1.13.1.3 / libcufile 2.12，2026-12-02 采集）；API 语义核对自 cuFile 官方参考；GDS 最新版本线（1.19.1，2026-10 口径）与 cuFile 开源公告（2026-08-04，FMS 2026）为第三方/媒体报道口径。性能倍数（2–3×）为社区普遍量级，未在本机复测。

[姊妹篇](01_gpudirect-async-deep-dive.md)讲的是 GPUDirect 家族里通信的控制面：谁发起网络传输。这篇讲同一家族的另一个分支：**GPUDirect Storage（GDS）**，数据面的存储分支。它解决的问题形状相同：绕过 CPU。网络方向上绕过的是「CPU 代理线程填描述符」，存储方向上绕过的是「CPU 内存 bounce buffer」。

## 一、三条路径：数据到底怎么走

一个训练进程从 NVMe 读数据进显存，数据面有三种可能：

```text
传统路径（无 GDS）:
  NVMe ──PCIe──► CPU DRAM（bounce buffer）──PCIe──► GPU DRAM
  两次 PCIe 拷贝，CPU 内存带宽被数据流占用

GDS 直达:
  NVMe ──PCIe P2P──► GPU DRAM
  单次 PCIe 传输，NVMe 控制器把 GPU 物理地址作为 DMA 目标

兼容模式（GDS 前提不满足时的静默回退）:
  NVMe ──PCIe──► CPU DRAM ──PCIe──► GPU DRAM
  代码行为一致，吞吐差 2–3 倍（社区普遍量级）
```

三条路径对应用程序来说是同一套 cuFile API。这正是 GDS 最大的运维陷阱：**兼容模式的回退是静默的**。代码照跑、结果正确、日志无异常，只有吞吐对不上预期。判定与排查见第四节。

## 二、机制：五步生命周期与两个硬件前提

cuFile 的核心 API 只有约 15 个函数，任何应用都遵循同一个五步序列：

```text
Step 1  cuFileDriverOpen()                # 初始化 GDS 驱动、协商 API 版本
Step 2  cudaMalloc → cuFileBufRegister    # 钉住 GPU 虚拟地址段，建立 BAR 映射
Step 3  open(O_DIRECT) → cuFileHandleRegister  # 校验文件系统，创建 GDS 文件描述符
Step 4  cuFileRead / cuFileWrite          # NVMe 控制器直接 DMA 到 GPU 物理地址
Step 5  Deregister → DriverClose          # 逆序清理
```

两个设计约束值得单独记住：

- **注册有成本，复用有价值**。`cuFileBufRegister` 钉页并建立 DMA 映射，`cuFileHandleRegister` 校验文件系统并建 GDS fd，两者都不是免费操作。正确姿势是初始化时注册一次、整个作业生命周期复用；在热循环里反复注册/注销是常见性能错误。
- **异步与批量是独立维度**。`cuFileReadAsync` 挂 CUDA stream，`cuFileBatchIO*` 系列做批量提交与状态收割，两者可以组合；小 IO 场景靠批量聚合摊单次提交开销。

硬件前提有两条，任一不满足就落入兼容模式：GPU 与 NVMe 必须挂在**同一条 PCIe root complex** 下，且路径上的 **ACS（Access Control Services）需要关闭**（ACS 的地址翻译拦截会让 PCIe P2P 无法直达）。这些拓扑条件用 `gdscheck` 验证。

## 三、实测案例：一个「装了但没在跑直连」的活案例

实测服务器（8 卡 NVSwitch Hopper GPU + 驱动 580.95.05）上 GDS 栈是完整的：`nvidia-fs.ko` 内核模块已加载（DKMS 路径 `/lib/modules/5.15.0-164-generic/updates/dkms/nvidia-fs.ko`），`/usr/local/cuda/gds/` 齐备。但 `gdscheck -p` 的输出是这样的：

```text
 GDS release version: 1.13.1.3
 libcufile version: 2.12
 =====================
 DRIVER CONFIGURATION:
 =====================
 NVMe P2PDMA        : Unsupported
 NVMe               : Unsupported
 ...（全部存储后端 Unsupported）
 =====================
 CUFILE CONFIGURATION:
 properties.use_pci_p2pdma : false
 properties.use_compat_mode : true
 properties.force_compat_mode : false
```

解读：GDS 驱动在、cuFile 库在，但三件事叠加决定了这台机器上所有 cuFile 流量实际走的是 bounce buffer：存储后端全部 Unsupported（NVMe 未启用 P2P 能力或被 ACS 拦截）、`use_pci_p2pdma` 显式关着、`use_compat_mode` 显式开着。这台机器上跑任何 cuFile 程序都能成功，但每一次读都是两跳 PCIe。

这就是「gdscheck 一眼定模式」的价值：先看 DRIVER CONFIGURATION 段（后端是否 Supported），再看 CUFILE CONFIGURATION 段（compat 与 p2pdma 开关），两段对上才知道当前是哪条路径。修复方向依次是：确认 NVMe 型号支持 P2P、检查 ACS 设置、`cufile.json` 里把 `use_pci_p2pdma` 与 `use_compat_mode` 调整后重启 cuFile 驱动服务。

## 四、运维清单

| 工具/配置                                          | 用途                                                        |
| -------------------------------------------------- | ----------------------------------------------------------- |
| `/usr/local/cuda/gds/tools/gdscheck -p`            | 验证 GPU-NVMe 拓扑、驱动状态、当前生效配置（只读）          |
| `gdsio`                                            | 对真实 NVMe 打 IO 验证 GDS 直连吞吐（会写盘，在目标环境跑） |
| `gdscp`                                            | 拷贝工具，直接体验 GDS 路径                                 |
| `cufile.json`（`/usr/local/cuda/gds/cufile.json`） | 行为开关与限额                                              |
| `cuFileDriverGetProperties()`                      | 应用侧运行时自检，代码里先查再跑                            |

`cufile.json` 里最常动的几个键：

- `use_pci_p2pdma` / `use_compat_mode` / `force_compat_mode`：路径三开关（上节）。
- `max_direct_io_size`：单次 GDS 直连 IO 上限（默认 1 GB），超限请求被拆分或回落；实际上限还受 NVMe 的 MDTS（Maximum Data Transfer Size）约束，GDS 内部负责切分。
- `poll_mode` / `poll_mode_max_size_kb`：轮询模式，小 IO 换更低延迟，占 CPU。
- `max_batch_io_size` / `max_batch_io_timeout_msecs`：批量 IO 的聚合窗口（默认 128 条 / 5 ms）。

## 五、2026 年的生态变化：cuFile 开源

两件事更新了 GDS 的生态预期：

- **cuFile 开源宣告，截至 2026-12 未落地**（2026-08-04，FMS 2026）：NVIDIA 宣布把 cuFile API 及其下的纵向存储栈开源到 XIO-SIG 组织（Storage-Next 标准组织，Google/Intel/Meta/NVIDIA 为创始维护者）。但截至 2026-12-28 实地核查：该组织公开不可达（404），官方口径是头文件与实现代码「待生产级栈通过一致性测试后共享」；`libcufile` 引擎仍以二进制 redist 分发（uGDS 论文「仅二进制」的指控在当前时点成立），`nvidia-fs` 内核模块则自 2020 年起就已在 GitHub 公开。此前 cuFile 是 CUDA toolkit 里的闭源组件，存储厂商自行实现与适配的路径目前仍靠第三方（如 uGDS）。
- **第三方实现出现**：学术界的 uGDS（arXiv，2026-10）提供了 cuFile 兼容的用户态开发库（同步、批量、流式三种 API 形态）；GDS 本体版本线仍在 1.x（1.19.1 为第三方口径下的最新版，2026-10，新增 PanFS 支持与 cuFile CUDA 流优先级配置）。

对运维的判断：GDS 的「兼容模式陷阱」在生态扩大后会更常见：第三方存储栈、不同发行版的 `nvidia-fs` 包、容器与裸机的驱动版本差，都会让两台「都装了 GDS」的机器实际跑在不同路径上。`gdscheck` 输出应当进部署验收清单，就像 GPU 机器交付时必跑 `nvidia-smi topo -m` 一样。

## 六、适用边界

值得上 GDS 的场景：大文件顺序读写为主（checkpoint 直写显存、数据集超过显存容量的流式加载）、单文件块大小在 MB 级以上、NVMe 与 GPU 同 root complex。

不值得的场景：小文件随机读（元数据与中断开销吃掉收益）、数据必须先过 CPU 处理（那么 bounce buffer 反而是必要路径）、NVMe 与 GPU 跨 PCIe 拓扑且无法调拓扑。

## 源与参考

- 实测服务器 `gdscheck -p`（2026-12-02，GDS 1.13.1.3 / libcufile 2.12 / 驱动 580.95.05）
- NVIDIA GDS 文档与发布说明：[docs.nvidia.com/datacenter/gpudirect-storage](https://docs.nvidia.com/datacenter/gpudirect-storage/)
- cuFile 开源报道：[NVIDIA Opens cuFile（igorslab，FMS 2026）](https://www.igorslab.de/en/nvidia-opens-cufile-ssd-storage-closer-to-gpu-for-ai/)
- 第三方实现：[uGDS（arXiv 2610.30868）](https://arxiv.org/abs/2610.30868)
- 姊妹篇：[GPUDirect Async 深拆：控制面](01_gpudirect-async-deep-dive.md)
- 四路径对照：[GPU 访问 SSD 的四种方式](../../02_gpu_programming/02_cuda/22_gpu_storage_access.md)（02_cuda 系列，含 compat 回落量化实测与 BaM/MFlashKV 拆解）

# GPU 访问 SSD：机制线与应用线

BaM（ASPLOS 2023）把 NVMe 访问的发起权从 CPU 挪进 GPU 之后，两条研究线各自展开：机制线研究「谁来发起、怎么等」，应用线研究「KV 放进 SSD 之后读什么」，2026 年在 MFlashKV 汇合。本目录收这条线的深拆、综述与精读笔记。

## 文章

- **[研究地图](02_gpu-ssd-research-map.md)** — 双线综述入口：14 个系统的对照总表、三条演进趋势（异步化/远端化/协同化）、三个研究空白，逐系统标注深拆/精读/引用三级口径。
- **[BaM 深拆](01_bam-deep-dive.md)** — 机制线起点的一手源码拆解（ASPLOS'23，HEAD `315fadf` 逐行核对）：队列对驻留显存、`st.mmio` 门铃、二次读一致性屏障。
- **[CoPilotIO 深拆](03_copilotio-deep-dive.md)** — OSDI'26 深拆：三类轮询停顿量化、SQ/CQ 分离与 barrier 挂起、自适应「切绑不迁移」，附公开仓库 5ac629b 五点一手复验。
- **[机制线六系统精读](04-mechanism-line-synthesis.md)** — BaM→AGILE→CAM→CoPilotIO→GORIO→uGDS 逐系统归因与选型：四维决策坐标系、异步化独立增益 1.04-1.39×、跨硬件证据不互证的边界。

## 精读笔记

`references/` 下四篇全文精读笔记（2026-12-25，关键数字经 pdftotext 文本层二次核对）：

- [AGILE：异步 GPU-SSD 集成](references/01-agile-async-gpu-io.md)
- [CAM：GPU 发起、CPU 托管](references/02-cam-gpu-initiated-cpu-managed.md)
- [GORIO：远端 GPU I/O](references/03-gorio-remote-gpu-io.md)
- [uGDS：第三方 GDS 替代](references/04-ugds-gds-alternative.md)

`references/pdf/` 存论文原文 PDF；`img/` 存本系自绘图与论文摘图。

## 相关目录

- **管道底座**（留守 [03_ai_cluster_infra/06_gpudirect_async](../../03_ai_cluster_infra/06_gpudirect_async/01_gpudirect-async-deep-dive.md)）：[GPUDirect Async 深拆](../../03_ai_cluster_infra/06_gpudirect_async/01_gpudirect-async-deep-dive.md)（通信控制面，BaM 的族谱上下文）、[GPUDirect Storage 与 cuFile](../../03_ai_cluster_infra/06_gpudirect_async/02_gpudirect-storage-cufile.md)（官方存储栈，uGDS 的对照物）。
- **MFlashKV 汇合点**：[minimax_m4](../minimax_m4/README.md)——论文解读、开源解析、与五篇分层系统的路线对照、M4 部署栈。
- **姊妹综述**：[KV 容量问题空间精读](../osdi2026/kv-capacity-problem-space.md)（OSDI'26 内存层级侧）、[FAST'26 KV × 存储五篇](../kv_cache/03_fast26/01_fast26-kv-storage-five-scenarios.md)（介质侧）、[SOSP 2026](../sosp2026/README.md)。

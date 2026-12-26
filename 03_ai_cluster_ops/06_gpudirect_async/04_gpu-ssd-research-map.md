# GPU 访问 SSD 研究地图：BaM 之后的机制线与应用线

> 写作日期 2026-12-11，口径分级更新至 2026-12-26（机制线六系统 2026-12-25 起全部达到深拆/精读口径，SolidAttention 同步升级精读口径；逐系统归因与选型见 [机制线六系统精读](06-mechanism-line-synthesis.md)）。机制线六个系统的条目均为深拆或精读口径（arXiv/USENIX/IEEE，编号见文内）；应用线的编号全部取自 MFlashKV 论文参考文献（本地 PDF 文本层核验），其中 FreeKV 等未读原文，只给引用级一句话并标注「引用口径」。本文不做评测，只画地图；性能数字全部是各论文自报口径。

## 结论先行

搬运早已不是差异来源（最终都由物理上限决定）：CAM 的裸盘吞吐与 BaM/SPDK 打平，uGDS 的数据面与官方 GDS 等价——差异全在控制面（谁发起、谁等完成）与算法侧（读什么）的协同上。两条线在 MFlashKV 汇合，但完整可复现的开源栈尚不存在。本文的主要判断：

1. **两条线的分界在「读什么」**：机制线六个系统的读集全部是应用数据依赖；应用线从整段 KV 都要（Mooncake），走到系统猜读集（SolidAttention、Janus），再到模型自己保证读得准（MFlashKV 两层 lookahead）。
2. **MFlashKV 是两条线的汇合点**：机制上吸收 GPU 发起与异步，算法上让模型提前两层给出选块；但机制线内部没有统一者，六个系统各自绑定负载形状。
3. **三条趋势**：异步化把「等完成」挪走而未消灭；远端化把 host DRAM 拿出数据路径，给 CPU 一个传输代理新角色；协同化让读集从「猜的」变成「模型预告的」。
4. **三个研究空白（2026-12）**：「异步 + 模型预告」的完整开源栈不存在；跨 GPU 厂商仅 uGDS 一家、昇腾侧仅 MFlashKV UDMA 一家，跨硬件证据不互证；「远端 + 协同」只在 MFlashKV 一家验证过且全部厂商口径。
5. **引用纪律**：逐系统按深拆/精读/引用三级标注来源；GORIO 为自设对照的 WIP 短文，结论按探路对待。

[四路径对照](../../02_gpu_programming/02_cuda/22_gpu_storage_access.md)里 BaM 只占一行，[深拆篇](03_bam-deep-dive.md)给了它一篇。BaM 值得这个位置：它开创了 GPU 直接读写 SSD 的路线，把 SSD 访问的发起权从 CPU 挪进 GPU；此后这条线没有停，BaM 留下的同步自旋被后续工作反复指摘，异步化、CPU 托管、远端化各自长出了系统。与此同时，另一条线在 LLM 长上下文的压力下展开：KV 放进 SSD 之后，读什么、什么时候读、谁来读，成了 serving 系统的核心设计点。两条线在 2026 年汇合到 MFlashKV。

![GPU 访问 SSD 研究地图：上带机制线 BaM→AGILE→CAM→CoPilotIO→GORIO→uGDS，下带应用线前置一代→检索加速→Janus→Tutti→MFlashKV，红色虚线标出机制线的「GPU 发起 + 异步」被应用线吸收](img/gss-01-map.png)

## 一、这张地图怎么读

两条线回答的问题不同。**机制线**回答「谁来发起、怎么异步」：发起权从 CPU 挪到 GPU（BaM），再解决挪过去之后的算力浪费（AGILE/CAM/CoPilotIO），再把本地路径推广到远端（GORIO）；uGDS 则把发起权留在 CPU，说明 GPU 发起不是必然选择。**应用线**回答「KV 放 SSD 之后读什么」：从「整段 KV 都要」（Mooncake 一代），到「只读选中的块但读不准」（Janus 一代），到「让模型自己保证读得准」（MFlashKV）。

两条线的交叉点值得单独说：应用线最早根本不关心谁发起 IO（Janus 用 CPU 提交），代价是预取不准时回退路径很长；机制线有 GPU 发起和异步的能力，但不知道该读什么。MFlashKV 把两边的答案拼在一起：机制上吸收 GPU 发起与异步（红虚线在图里标的这步），算法上用两层 lookahead 把「读什么」提前两层给出。

口径分级，正文随文标注：**深拆口径**（本仓逐行核对）、**精读口径**（全文笔记）、**引用口径**（仅取自 MFlashKV 论文的引用与描述，未读原文）。机制线六系统 2026-12-25 起全部达到深拆或精读口径。

本文与仓内另外两张综述互为姊妹、分工不同：本文覆盖 GPU 与 SSD 的两条线（机制线管「谁来发起」，应用线管「KV 放 SSD 后读什么」）；[KV 容量问题空间精读](../../09_inference_system/osdi2026/kv-capacity-problem-space.md)覆盖 OSDI '26 KV 五篇的内存层级侧（HBM/DRAM/C2C 之间怎么分层、路由、共享）；[FAST '26 KV × 存储五篇](../../09_inference_system/kv_cache/03_fast26/01_fast26-kv-storage-five-scenarios.md)覆盖存储介质侧（KV 落 SSD 的端侧与数据中心场景）。三篇的系统交集只有 ECHO 与 SolidAttention 两个：前者在本文按「KV 检索」问题线归入（其卸载层实为 host DRAM），在容量精读按内存层级归位；后者在本文是检索加速一代的代表，在 FAST '26 综述是介质侧场景之一。同一系统在不同问题线下角色不同，按需选读，不互替。

## 二、机制线：谁来发起，怎么异步

**BaM（ASPLOS 2023）**：发起权挪进 GPU 的起点。SM 直接提交 NVMe 命令，软件缓存在 HBM，代价是发起线程同步自旋、整次读占住 SM。机制与源码见[深拆篇](03_bam-deep-dive.md)，不再重复；GDRCopy 直写显存底座的一手拆解见 [GDRCopy 专文](../../02_gpu_programming/02_cuda/28_cpu_direct_gpu_memory_access.md)。

**AGILE（arXiv:2504.19365，2025-04，v3 2025-08；SC'25 收录）**：把 BaM 的同步自旋改成异步，轻量异步 GPU-centric I/O 库（消除异步死锁风险、HBM 软件缓存更省）。精读发现收益主因是服务内核架构重构而非异步本身，摘要数字的口径逐条核对见[笔记](references/01-agile-async-gpu-io.md)。

**CAM（ICDE 2025，浙大 RC4ML）**：分工方案。GPU 发起、CPU 托管：SSD 管理与批处理调度交还 CPU，GPU 保留发起权，对程序员暴露同步风格 API（出版页口径）。开源在 [RC4ML/CAM](https://github.com/RC4ML/CAM)。已全文精读（[笔记](references/02-cam-gpu-initiated-cpu-managed.md)）：裸盘吞吐与 BaM/SPDK 打平，赢面在计算-IO 重叠而非裸性能。后续有 ANNS 方向的跟进（arXiv:2507.10070 把它改成 SSD 到 GPU 显存的直传；FlashANNS 做异步流水）。

**CoPilotIO（OSDI 2026，港科大广州）**：把完成轮询从 GPU 挪回 CPU，CPU 以「副驾驶」身份处理 IO 完成事件，GPU 只发请求、不被 IO 干扰（[USENIX 页](https://www.usenix.org/conference/osdi26/presentation/chen-guanyi)口径）。MFlashKV 论文引用它时补了一句限制：「把轮询挪回 CPU 又只覆盖本地 PCIe」，即远端场景不适用。仓库开源于 [ScaleXLab/OSDI26-CoPilotIO](https://github.com/ScaleXLab/OSDI26-CoPilotIO)（论文脚注 1 给的 HKUST-GZ-SYSTEMS 地址 2026-12-22 核实已 404）。已全文精读：[笔记](../../09_inference_system/osdi2026/references/06-copilotio-cpu-copilot-gpu-io.md)；机制与仓库复验见[CoPilotIO 深拆](05_copilotio-deep-dive.md)，论文自身三处口径不一致与公开仓库五点差异见两篇。

**GORIO（arXiv:2607.04415，2026-07）**：本地路径推广到远端。图 ANNS 的下一次访问要在 GPU 的图遍历里才发现，CPU 居中转发的远端存储路径对此错配；GORIO 把查询演化、缺页生成、恢复决策全留在 GPU，CPU 只做 NVMe-oF 传输与完成代理。已全文精读（[笔记](references/03-gorio-remote-gpu-io.md)）：文档为 6 页 WIP 技术报告（未定稿），两个关键倍数的对照物全部自设，结论按探路对待。

**uGDS（arXiv:2610.30868）**：第三方实现的 GDS 替代——用户态 NVMe 全栈（BSD-3-Clause 开源，ScaleX-IO/uGDS，与 CoPilotIO 同属港科大广州 ScaleX Lab），发起权留在 CPU，读集由主机决定时 GPU 发起无从发挥。已完成全文精读（[笔记](references/04-ugds-gds-alternative.md)）：收益在控制面（预注册缓冲零系统调用），数据面与官方 GDS 等价；稳态 I/O 走裸块设备（无 POSIX 文件层），完成处理为用户态轮询、可选 MSI-X 中断。与 cuFile 的关系见 [cuFile 专文](02_gpudirect-storage-cufile.md)第五节。

机制线内部的差别可以用一个问题看清：**GPU 直发之后，等在 GPU 里怎么解**。BaM 让发起线程自己等（占 SM）；AGILE 让计算重叠掉等待；CAM 把托管交回 CPU 但保留发起；CoPilotIO 把完成处理也交回 CPU；GORIO 把整条路径搬到远端。没有谁统一谁，各自绑定了不同的负载形状。

机制线六系统精读把上面的差别收进一个坐标系：任何一版设计都要回答四个正交决策——命令由谁发起（发起权）、提交后怎么等（等待策略）、完成事件由谁处理（完成处理）、数据走哪条路（路径范围），六个系统各占四维空间里的一点。两个读图要点：「不占计算核」是五家共识、实现分五派（BaM 的发起线程自旋是共同的改革对象）；「异步化」本身的独立增益只有 1.04-1.39×，且受缓存、QP 数与计算-IO 比的三重约束。

![六个系统在发起权与完成处理两个决策维度上的落位（依据各自论文绘制）：横轴为发起权从 CPU 全程逐步移交 GPU，纵轴为完成处理归属，红虚线以下表示完成处理已迁往 CPU；六个系统各占一格](img/gss-03-positioning.png)

四维坐标的逐系统走查、归因收拢与选型决策见 [机制线六系统精读](06-mechanism-line-synthesis.md)。

## 三、应用线：KV 放 SSD 之后，读什么

**前置一代（引用口径）**。Mooncake（FAST 2025）确立 KVCache-centric 的分离式 serving 架构；InfiniGen（OSDI）做动态 KV 管理，按注意力重要性预取；RetroInfer（PVLDB 2026）把 KV 当向量存储引擎来管。这三家解决「KV 放存储」的合法性问题，读什么基本按注意力分数或复用。

**检索加速一代**。FreeKV（ICLR 2026，引用口径）加速 KV 检索；SolidAttention（FAST 2026，内存受限 PC 上的 SSD serving，[专文精读](../../09_inference_system/kv_cache/03_fast26/02_solidattention.md)）：KV 按 token 粒度交错排布，让 SSD 顺序读拿到完整注意块（K/V 同 shape，交错让 I/O 次数减半且不掉精度）；相邻迭代的块选择平均约 81% 相似，以此做投机预取，SSD-aware 调度器把缺块加载藏进注意力计算。MFlashKV 论文把它概括为「复用上一步解码的选择」，精读口径下成立，代价是约五分之一的预取块仍需补读，块选择跨层漂移剧烈的负载会退化。这一代的共同点：不改模型，在系统侧猜读集，猜错的代价是精度损失或回退重读。介质侧的姊妹篇（CacheSlide、Bidaw、AITURBO）见 [FAST '26 五篇综述](../../09_inference_system/kv_cache/03_fast26/01_fast26-kv-storage-five-scenarios.md)。

**ECHO（OSDI 2026，题眼是「为原生稀疏注意力做无损预取」）**：已全文精读（[笔记](../../09_inference_system/osdi2026/references/02-echo-kv-offloading-lossless-prefetching.md)）。一处口径要澄清：它的卸载层是 host DRAM（1.8M token 约 1000 GB 主存，PCIe Gen5 经 UVM 由 GPU kernel 直读），全文评估没有 SSD 路径；归入本线是按「KV 检索」问题线，不代表它用了 SSD。无损的来源是「当前步真实分数触发预取 + guaranteed recall 兜底」，与相似度近似预取有本质区别；吞吐收益（对 SGLang 最高 2.15×）主要来自有效 batch 抬升而非预取本身，预取的端到端贡献只测得 +4%。OSDI KV 五篇的问题空间定位与两级选型见 [KV 容量问题空间精读](../../09_inference_system/osdi2026/kv-capacity-problem-space.md)。

**Janus（arXiv:2609.36938，2026）**：投机预取的代表。索引器跑两遍：第一遍用更早层的隐状态预测目标层读集，让 SSD 读与前面的计算重叠；第二遍算精确分数，漏掉的块做纠正读（MFlashKV 论文 §2/§3 的描述口径）。它在自己模型上报告召回 96% 以上，但 MFlashKV 的测试床复现出最差层漏一半（47-54%），纠正读把延迟吃回去。「早状态选不准」是这条路线的结构性约束，MFlashKV 的余弦相似度分析（0.85-0.90）给出了为什么。

**Tutti（arXiv:2605.03375，2026）**：传输形状的优化。用 GPU 原生对象抽象做批量传输，把散块打包成大粒度搬运（引用口径）。与 MFlashKV 论文观察一拆出的粒度错配浪费（256B 条目装 4KiB 页，93.8% 字节浪费）是同一问题的两种解法。

**索引器支线（引用口径）**。IndexCache（arXiv:2603.12201）做跨层索引复用，Multi-layer indexer（arXiv:2611.03768）让索引与注意力重叠执行，稀疏注意力的索引本身成了被优化的 IO 对象。MFlashKV 的两层 lookahead 与这条支线是同题异解。

**MFlashKV（2026）**：两条线的汇合点。机制上吸收 GPU 发起与异步（issue/finish 两段式内核，GPU 不驻留轮询）；算法上改模型：索引器做两层 lookahead，选块提前两层给出，读的粒度、批量、缓存策略围绕选块设计。机制与源码见[论文解读](../../09_inference_system/minimax_m4/mflashkv-paper.md)与[开源解析](../../09_inference_system/minimax_m4/mflashkv-open-source.md)；与 KV 内存层级五篇的路线对照见 [MFlashKV 对照篇](../../09_inference_system/minimax_m4/mflashkv-vs-tiering.md)。

应用线的主线一句话可以说完：**读集的决定权，从系统侧一步步交还给模型**。前置一代不把「读什么」当独立问题（整段都要）；检索加速一代让系统猜——SolidAttention 依据相邻迭代 81% 的选择相似度做投机，Janus 用更早层的隐状态提前预测；但两条路撞上同一个结构性天花板：块选择跨层漂移、早状态与目标层的相关度只有 0.85-0.90，约五分之一（SolidAttention）到最差层一半（Janus）的块仍要补读。ECHO 是对照组：不猜读集，用当前步真实分数触发加 guaranteed recall 兜底换无损，但预取的端到端贡献也只测得 +4%，收益主体仍是卸载腾出的并发。既然系统侧预测存在结构性上限，MFlashKV 把这一步交给模型自己的索引器（提前两层给出读集）——决定权完成移交，这也是它能与机制线拼成完整答案的算法侧条件；Tutti 的传输打包与索引器支线是主线旁的两个侧支，一个优化搬运形状，一个把索引本身变成被优化的 IO 对象。逐系统的两两对照见下一节。

## 四、对照总表：两条线的分界在「读什么」

| 系统           | 年份/会议   | 线       | 发起者                 | 等完成的方式              | 读什么                   | 开源                         |
| -------------- | ----------- | -------- | ---------------------- | ------------------------- | ------------------------ | ---------------------------- |
| BaM            | ASPLOS'23   | 机制     | GPU SM                 | 发起线程自旋              | 应用数据依赖             | 是（研究原型）               |
| AGILE          | SC'25 收录  | 机制     | GPU                    | 异步重叠                  | 应用数据依赖             | 是（arc-research-lab/AGILE） |
| CAM            | ICDE'25     | 机制     | GPU（CPU 托管）        | CPU 侧批处理              | 应用数据依赖             | 是（RC4ML/CAM）              |
| CoPilotIO      | OSDI'26     | 机制     | GPU                    | CPU 副驾驶                | 应用数据依赖             | 是（研究原型）               |
| GORIO          | arXiv 26.07 | 机制     | GPU（CPU 传输代理）    | 分阶段远端操作            | 应用数据依赖（图 ANNS）  | 未标注                       |
| uGDS           | arXiv 26.10 | 机制     | CPU（用户态直发）      | 用户态轮询 / MSI-X 中断   | 应用数据依赖（裸块设备） | 是（BSD-3-Clause）           |
| Mooncake       | FAST'25     | 应用     | CPU                    | 预取/分离                 | 全段 KV                  | 是                           |
| InfiniGen      | OSDI'24     | 应用     | CPU                    | 重要性预取                | 注意力选择               | 是                           |
| FreeKV         | ICLR'26     | 应用     | 混合                   | 预取（引用口径）          | 稀疏选择                 | 未标注                       |
| ECHO           | OSDI'26     | 应用     | GPU（UVM 直读）        | 无损预取 + 兜底 recall    | 稀疏选择（token 级）     | 是（sjtu-zhao-lab/ECHO）     |
| SolidAttention | FAST'26     | 应用     | CPU（用户态 liburing） | microtask 调度 + 投机预取 | top-k 块（历史投机）     | 未标注                       |
| Janus          | arXiv 26.09 | 应用     | CPU                    | 两遍索引 + 纠正读         | 预测读集                 | 未标注                       |
| Tutti          | arXiv 26.05 | 应用     | GPU                    | 对象抽象批量              | 稀疏选择                 | 未标注                       |
| MFlashKV       | 2026        | 两线汇合 | GPU（issue/finish）    | 异步两段式                | 模型提前两层选块         | 部分（仅 I/O 引擎）          |

表里「读什么」一列是两条线的分界：机制线全部是「应用数据依赖」（应用自己算出来），应用线在「注意力选择」上越走越深，直到模型接管。ECHO 行为精读口径（2026-12-22）：开源版 sjtu-zhao-lab/ECHO 通过 Artifact Evaluated，读集为 token 级 top-k；SolidAttention 行为精读口径（[专文](../../09_inference_system/kv_cache/03_fast26/02_solidattention.md)，2026-10-11 读毕）：发起与等待方式按专文改写，开源状态论文未标注；FreeKV 与 Janus 的发起方式仍为引用口径、未经本仓独立核实（Janus 按正文口径记 CPU 提交）；Mooncake 与 InfiniGen 的开源状态同为引用口径，未经本仓核实。

## 五、演进主线与研究空白

三条趋势清晰可见。**异步化**：BaM 的同步自旋是众矢之的，AGILE/CAM/CoPilotIO 各给了一个答案，但「等完成」这件事只是被挪走，没有被消灭；uGDS 干脆把发起权留在 CPU，用用户态轮询与中断解题，不进 GPU 发起的赛道。**远端化**：BaM 只管本地盘，GORIO 上 NVMe-oF，MFlashKV 的存储端本机与远端统一走 RDMA；远端化把 host DRAM 从数据路径上拿掉，也把传输代理的新角色留给了 CPU。**协同化**：应用线从系统猜（复用上一步）走到模型算（两层 lookahead），读集从「猜的」变成「模型预告的」。

三个研究空白。其一，**通用异步框架与模型协同尚未合流**：AGILE/CAM 不知道「读什么」，MFlashKV 的引擎开源范围不含规划器与索引器。想要「异步 + 模型预告」的完整开源栈，2026-12 为止还不存在。其二，**跨硬件覆盖稀疏，证据不互证**：机制线五家在 NVIDIA CUDA 生态；NVIDIA 之外，AMD 只有 uGDS 经 DMA-buf 覆盖（横比 hipFile 1.11-1.19×，见 uGDS 笔记 §2.3/§4.2），昇腾侧只有 MFlashKV 的 UDMA 本机路径一家有代码。其三，**远端 + 协同的组合只在 MFlashKV 一家验证过**，且全部为厂商口径（自建测试床未复现）；GORIO 的远端验证停在图 ANNS。

## 六、口径分级与来源

本节把一节定义的三级口径落到全文提及的每个系统，说明各自的信息来源与核实程度：深拆与精读的说法有本仓笔记可查；引用级的说法转述自 MFlashKV 论文的引用与描述，正文中以「（引用口径）」标注，引用时注意核实。

| 分级                 | 覆盖系统                                                                               | 来源                                                                                                                                                                                                                                                                                                                |
| -------------------- | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 精读（论文全文笔记） | CoPilotIO、ECHO、AGILE、CAM、GORIO、uGDS、SolidAttention                               | CoPilotIO/ECHO 为 OSDI 精读（[osdi2026 目录](../../09_inference_system/osdi2026/README.md)，2026-12-22）；AGILE/CAM/GORIO/uGDS 四篇精读见 [references/](references/)（2026-12-25）；SolidAttention 为 FAST'26 系列专文精读（[专文](../../09_inference_system/kv_cache/03_fast26/02_solidattention.md)，2026-10-11） |
| 深拆（本仓逐行核对） | BaM、MFlashKV、cuFile/GDS                                                              | [BaM 深拆](03_bam-deep-dive.md)、[MFlashKV 论文解读](../../09_inference_system/minimax_m4/mflashkv-paper.md)、[cuFile 专文](02_gpudirect-storage-cufile.md)                                                                                                                                                         |
| 引用（未读原文）     | Mooncake、InfiniGen、RetroInfer、Janus、FreeKV、Tutti、IndexCache、Multi-layer indexer | MFlashKV 论文参考文献与正文描述、[cuFile 专文](02_gpudirect-storage-cufile.md)；引用级一句话，不转述其性能数字                                                                                                                                                                                                      |

应用线的 arXiv 编号均取自 MFlashKV 论文参考文献（本地 PDF 文本层），包括 Janus arXiv:2609.36938、Tutti arXiv:2605.03375、IndexCache arXiv:2603.12201、Multi-layer indexer arXiv:2611.03768。这条线演进极快（引用的多篇是 2026 年下半年的新文），引用前建议按编号复核最新版本。

## 参考资料

**本线入口与深拆**：

- [GPU 访问 SSD 的四种方式](../../02_gpu_programming/02_cuda/22_gpu_storage_access.md)：四路径鸟瞰，本文机制线的入口。
- [BaM 深拆：GPU 主动发起 NVMe 访问的完整链路](03_bam-deep-dive.md)：机制线起点的一手源码拆解。
- [CoPilotIO 深拆](05_copilotio-deep-dive.md)：机制与仓库复验，论文口径差异的逐条核对。
- [GPUDirect Storage 与 cuFile](02_gpudirect-storage-cufile.md)：CPU 提交路径与 cuFile 开源生态（uGDS 所在的语境）。
- [MFlashKV 论文解读](../../09_inference_system/minimax_m4/mflashkv-paper.md)、[MFlashKV 开源解析](../../09_inference_system/minimax_m4/mflashkv-open-source.md)：应用线汇合点的一手拆解，本文应用线编号的来源。
- [机制线六系统精读](06-mechanism-line-synthesis.md)：逐系统归因、口径核对与选型。

**姊妹综述**：

- [KV 容量问题空间精读](../../09_inference_system/osdi2026/kv-capacity-problem-space.md)：OSDI '26 KV 五篇（内存层级侧）的问题空间与两级选型，ECHO 所在综述。
- [FAST '26 KV × 存储五篇](../../09_inference_system/kv_cache/03_fast26/01_fast26-kv-storage-five-scenarios.md)：介质侧姊妹线（SolidAttention/CacheSlide/Bidaw/AITURBO），[SolidAttention 专文](../../09_inference_system/kv_cache/03_fast26/02_solidattention.md)为其一。

**机制线底座**：

- [GDRCopy 专文](../../02_gpu_programming/02_cuda/28_cpu_direct_gpu_memory_access.md)：CPU 直写显存，BaM/AGILE/CAM 共用的底座。
- [GPUDirect RDMA](../../02_gpu_programming/02_cuda/29_gpu_nic_access.md)：GPU 访问网卡的硬件路径，远端化方向的底座。
- [GPUDirect Async 深拆](01_gpudirect-async-deep-dive.md)：异步接口的一手拆解，AGILE/uGDS 的接口语境。
- [GPUDirect P2P](../../01_hardware_architecture/gpudirect/02_gpudirect_p2p.md)、[GDS 基础](../../01_hardware_architecture/gpudirect/03_gds_basics.md)：硬件机制层。

**工业侧与近邻**：

- [DeepSeek 3FS 拆解](../07_storage_3fs/01_deepseek_3fs_paper.md)、[USRBIO 源码深拆](../07_storage_3fs/02_usrbio_io_ring.md)：KV Cache 放存储的已部署实现（聚合读 >10 TiB/s）与读路径设计。
- [MFlashKV 与五篇分层系统对照](../../09_inference_system/minimax_m4/mflashkv-vs-tiering.md)：应用线与 KV 内存层级线的路线对照。
- [M4 部署栈](../../09_inference_system/minimax_m4/m4-deployment-stack.md)：MFlashKV 的部署语境。
- 检索侧近邻：[Helmsman](../../09_inference_system/osdi2026/references/11-helmsman-clustering-anns-all-flash.md)、[FlowANN](../../09_inference_system/osdi2026/references/12-flowann-gpu-billion-scale-anns.md)；KV 跨实例分发见 [KVConnector 生态深拆](../../09_inference_system/vllm/module_analysis/02_kv_connector_ecosystem.md)。

**原文**：

- 机制线原文：[BaM arXiv:2203.04910](https://arxiv.org/abs/2203.04910)、[AGILE arXiv:2504.19365](https://arxiv.org/abs/2504.19365)、[CAM ICDE'25](https://wangzeke.github.io/doc/cam-ICDE25.pdf)、[CoPilotIO OSDI'26](https://www.usenix.org/conference/osdi26/presentation/chen-guanyi)、[GORIO arXiv:2607.04415](https://arxiv.org/abs/2607.04415)、[uGDS arXiv:2610.30868](https://arxiv.org/abs/2610.30868)

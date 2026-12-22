# 显存不够时系统怎么办：vLLM-Moet 把 753B MoE 塞进消费级 GPU 的方法栈

> 基于仓库：[kacper-daftcode/vLLM-Moet](https://github.com/kacper-daftcode/vLLM-Moet) HEAD `55975e2`（2026-12-22），源码断言核对于 2026-12-22。文中所有性能数字均为该项目的自测口径，未经第三方复现；引用时已逐条标注出处，折扣清单见文末总评。

## 结论先行

一次量化解决不了显存不够：权重、KV cache、卡间带宽是三个相互纠缠的子问题。vLLM-Moet 给每个子问题做了一个开源解，再用一套位精确验证纪律兜住改动的可信度；753B 的模型在四张 96 GB 工作站卡上跑出 750K 上下文，就是这套方法栈交付的结果。

- vLLM-Moet 把「装不下」拆成三个子问题并各有开源解：专家权重压到 2-bit 平面（约 1.73 GiB/层，fp4 约 3.2 GiB），KV 压到 4-bit trellis 格式（132 B/vec），跨卡通信在纯 PCIe 拓扑上自写。
- 效果锚点：753B 的 GLM-5.3 以 EXL3 3.08 bpw 在 4× RTX PRO 6000 上服务 750K 上下文（GPU KV 池 839K token），八卡到 1M。
- 显存放不下的专家在 CPU 上算：CUDA 图内 mailbox 握手，AVX-512 kernel 逐位复刻 sm_120 MMA 的舍入规则，单次启动内与全 GPU 路径 0 bit 差异；DeepSeek-V4.1-Flash 552B 在 4× RTX 5090 上单流 145 tok/s。
- 方法栈的可信度来自工程纪律而非单点数字：每个改动挂在 opt-in 开关后面，配位精确门、ABBA 配对基准与 fail-closed 出口；引用任何数字前先过文末折扣清单。

753B 参数的 GLM-5.3，BF16 权重以 TB 计。一张 RTX PRO 6000 只有 96 GB 显存，四张卡加起来 384 GB，装量化后的权重尚可，再装 KV cache、激活值和 CUDA 上下文就见底了。数据中心的标准答案是加卡：GB300 NVL72 有 20 TB 显存和 576 TB/s 聚合带宽。消费级和工作站级别的硬件没有这个选项，vLLM-Moet 走的是另一条路：把「装不下」拆成权重、缓存、带宽三个子问题，逐个用软件手段压缩。

这个仓库的 README 开篇写明了自己的前提（`README.md:4-5`）：stock vLLM 在 sm_120（RTX PRO 6000 与 RTX 5090）与 sm_103a（HGX B300）上「要么拒绝运行，要么留下 2 倍性能和一半的上下文在桌上」。本文按上面四条线拆解它的实现，全部内容基于公开仓库源码，逐条核对了行号。

## 一、问题的三层结构

一个前沿 MoE 模型放到消费级 GPU 上，缺口出在三个层面。

**权重层。** GLM-5.3 是 753B 参数的 MoE，78 个目标层外加 1 个 MTP 层，每层 256 个路由专家激活 8 个（`docs/glm53-sm120.md:3`）。即便按 MXFP4 存储，每个专家层的权重也要以 GiB 计；官方 vLLM 的量化路径（fp8/fp4 块量化）要求专家权重整层常驻显存，这一条就直接把大模型挡在单机门外。

**缓存层。** MoE 模型的 KV cache 同样以长上下文为卖点。DeepSeek 系的稀疏 MLA 在 fp8 下每个 token 的 KV 要 656 字节，1M 上下文的会话需要数百 GB 的 KV 池，消费级卡装不下。

**带宽层。** 就算权重和缓存都压进去了，消费卡之间没有 NVLink。PCIe 5.0 x16 单向约 50 GB/s，张量并行每层要交换的激活量在这种链路上是毫秒级的开销；NCCL 面向数据中心拓扑设计，在纯 PCIe 拓扑上的集合通信性能还有额外折损。

三层缺口相互纠缠：权重压得越狠，精度恢复越依赖更大的 KV 池和更多跨度量；单卡装不下要跨卡，跨卡就撞上 PCIe。vLLM-Moet 的方法栈按这三层展开。

![vLLM-Moet 方法栈全景：权重侧 2-bit 专家平面加 FP4 热池加宿主三级存储，缓存侧 trellis-kv 4-bit 格式加 NUMA 冷内存分层，通信侧 PCIe 自写集合通信，全程以比特级精确验证兜底](assets/moet-method-stack.png)

## 二、压权重：从 2-bit 平面到步内重放

### 2.1 把 e2m1 压成 2-bit

MXFP4 专家权重的每个元素是 4-bit 的 e2m1 码（16 个取值），vLLM-Moet 在加载时把它重新量化为 2-bit 符号对称码本。编码映射是一张 16 项查找表（patch 内新增文件 `vllm/model_executor/layers/quantization/utils/moe_w2_planes.py`，见 `patch/vllm-moet-v0.24.0.patch:14048-14053`）：

```python
_NIBBLE_TO_CODE = torch.tensor(
    [2, 2, 2, 2, 2, 3, 3, 3,   # +0,.5,1,1.5,2,3,4,6
     1, 1, 1, 1, 1, 0, 0, 0],  # -0,-.5,-1,-1.5,-2,-3,-4,-6
    dtype=torch.uint8)
```

正数一律收敛到 +1 或 +4，负数收敛到 -1 或 -4，零归入 -1。每个 2-bit 码的含义是 {-4, -1, +1, +4}，配合原样保留的 block-32 UE8M0 缩放字节喂给 QMMA.SF 指令做块缩放矩阵乘。压缩收益是每层专家权重的显存占用从约 3.2 GiB（raw fp4）降到约 1.73 GiB，43 层专家加 fp8 稠密栈加 KV cache 恰好塞进单张 96 GB 卡（`moe_w2_cubit.py` 文件头，patch:4440-4441）。

代价是精度损失。仓库配了一个补充方案：quintal 精修平面，用 4 个 base-5 数字打包进一个 10-bit 字（5⁴=625 ≤ 1024），对需要保真的专家做 2.5 bit/元素的无损编码，16 个 e2m1 值全部可以精确重建（patch:14091-14098）。稠密残余部分（注意力投影、共享专家）另有 bf12 无损重打包路径。三种格式构成一个可选的精度档位系统，而不是一刀切的 2-bit。

### 2.2 热池：FP4 delta 层

2-bit 全量常驻是基座，热点专家可以升级回 FP4。`moe_w2_delta.py`（patch:8888-8991）维护一个默认 2 GiB 的 GPU 池，每个槽位 12.6 MiB（w13 8.4 + w2 4.2），池内专家按完整 e2m1 平面计算，其余专家留在 2-bit 基座。路由分发核在 CUDA 图内读取一张 `[layers, 256]` 的槽位表（-1 表示该专家在基座），图不用为池内容变化重新捕获。

池的准入策略默认是 freq（按频次），另有 need（按当前步需求）和 lru（最近最少使用）可选。上次运行时的池占用频次表可以持久化到盘，下次启动在图捕获前预载，跨启动的「热身」省掉冷池阶段。

### 2.3 宿主三级存储

GPU 装不下的部分进主机内存。`moe_w2_store.py`（patch:14811-14875）给出三级：

- `PinnedHostStore`：每层 pinned 内存数组，带所有权行映射。这个映射修复过一个真实事故：全量布局给非本 rank 的专家也留全价零行，TP8 下 8 个 rank 合计 520 GiB 不可回收的共享内存，三次触发 cgroup OOM（patch:15030-15037，实测记录 2026-08-19）。
- `MmapPackStore`：行进 4 KiB 对齐的 pack 文件，Linux 页缓存充当 RAM 层，pack 同时兼作跨启动的量化缓存。
- `TieredPackStore`：pinned arena LRU 叠在 pack 之上，arena 命中零拷贝直接 DMA，未命中走 preadv，`VLLM_MOE_W2_TIER_DIRECT=1` 可切 O_DIRECT。

pack 文件带 `ckpt_id`、`quantizer_abi`、`zero_mode` 身份字段。注释里写明了原因：多个模型共享同一个 STORE_DIR 而没有身份校验时，结果「logits 正确但模型错了」，这是最难发现的一类故障。加载时的重量化也不便宜，Kimi-K2.7 上每次重启约 9 分钟，所以量化结果按检查点身份缓存到盘，只在首次构建时付出这个代价（patch:14454-14461）。

### 2.4 置信度门与步内重放

静态档位之外还有一个动态机制：置信度门（`moe_w2_gate.py`）。当 2-bit 基座输出某 token 的最大路由概率低于阈值 τ 时，把该步路由到的专家强制晋升到 FP4，重放该步 forward 再决策。默认 τ=0.60 时实测约 16% 的步触发（precision 约 46%，召回约 68%）；调到 0.67 时约 30% 的 token 触发，能回收约 90% 的 2-bit→FP4 top-1 一致性差距（patch:13165-13297）。每次触发的晋升数有上限（默认 64），重放迭代上限 3 次。

比置信度门更重型的机制是步内重放。2-bit 基座宿主驻留时，GPU 池可能 miss；分发核把 miss 专家的贡献清零并在图内累加 miss 计数，步末采样前读取。只要 miss 非零，就进入 `_moe_w2_base_replay`（patch:21114-21162）：先做 TP 全员共识（`all_reduce` 取 MAX 同步各 rank 的 miss 数，任一 rank I/O 故障则全体中止），同步补齐缺失专家，然后重放同一 forward。早层修正会改变后面的路由，所以重放要迭代到不动点；不收敛直接 fatal，错误信息写得很直白：返回零贡献的 hidden states 是静默的模型腐坏。请求级出口由 `moe_w2_failed_req_ids` 字段传递到调度器，对应请求以 `FINISHED_ERROR` 结束，引擎继续服务其余请求（patch:20446、20313-20324）。

投机解码的草稿步被刻意安排在这个安全点之后：草稿内部 miss 只把贡献清零在草稿范围内，损失的是接受率，rejection sampling 保证输出分布仍然精确，不值得为它做重放（patch:21136-21140）。

这套「低精度基座 + 按需升精度 + 重放到收敛」的分层驻留，是仓库把 753B 模型塞进 4×96 GB 的第一根支柱。GLM-5.3 以 EXL3 3.08 bpw 的档位在 4× RTX PRO 6000 上服务 750K 上下文，GPU KV 池 839K token；八卡时上下文到 1M（`recipes/glm53-exl3-4xpro6000.md:14`、`docs/glm53-sm120.md:147-150`）。

## 三、借算力：CUDA 图内的 CPU 专家

权重分层解决了「装不下」，下一个问题是：显存里只放得下一部分专家时，每一步 decode 都会有专家 miss。把 miss 的专家搬回 GPU 算（promote-on-miss）是主路径，但当 miss 集合太大时，往返带宽本身成为瓶颈。vLLM-Moet 的 MoET Hybrid 给出第三条路：miss 的专家直接在 CPU 上算，结果注回 GPU 的 MoE kernel。

### 3.1 图内握手

关键约束是 CUDA 图。decode 步是一张完整捕获的图，图内不能发起 H2D 拷贝等待，也不能中途回调 CPU。仓库的解法是把 GPU 与 CPU 的交接做进图内（`docs/moet-hybrid.md:47-50`，源码 `tools/dsv41_5090/cpu_tier/cpu_tier_cuda.cu:3-6`）：

1. GPU 侧 publish kernel 把缺失专家对 `(token, expert, row, weight)` 与本步量化激活写入层级的 mapped-memory mailbox，用 `st.release.sys` 做 system-scope 释放（`cpu_tier_cuda.cu:30-31`）；
2. CPU 侧 dispatcher 线程从 mailbox 取任务，在 Zen4 的 CCD 上跑 AVX-512 VNNI 专家 kernel；
3. GPU 在 TopKSum 之前放一个 wait kernel，用 `ld.acquire.sys` 有界自旋等 CPU 的 ack，超时则写错误字、该步 fail closed；
4. CPU 算好的 bf16 行经 zero-copy 注回 `route_output`，让最终求和保持 GPU 自己的累加顺序。

mailbox 用 `cudaHostAllocMapped` 分配（`cpu_tier_cuda.cu:486`），CPU 与 GPU 看到同一块物理内存，交接没有拷贝。

### 3.2 位精确的 CPU kernel

CPU 算出来的数要和 GPU 算的一样，不能只是「差不多」。checkpoint 的专家是 MXFP4 权重乘 MXFP8 激活，GPU 走 sm_120 的块缩放 MMA；CPU kernel 用 AVX-512 VNNI 的 `vpdpwssd` 做整数点积，并把 sm_120 MMA 的舍入与截断规则逐位复刻下来。复刻的依据来自 `qmma_probe.cu`：一个探针程序实测 MMA 硬件在块缩放路径下的具体舍入行为，CPU kernel 照着实现。

验证口径要读仔细：位精确是**单次启动内**的声明。同一次 boot 里，21,040 次 compact 调用、98,220 行 CPU 计算结果与全驻留 GPU 路径零差异（`docs/moet-hybrid.md:29`）；跨 boot 的位复现则需要固定 NCCL 通道数等条件，文档如实标注了这一点（`docs/moet-hybrid.md:128-129`）。

时延数字：DRAM 上每专家每 token 约 111 µs（每个专家切片 4.7 MB，每 CCD 实测 45 GB/s），图内实际等待 130–165 µs（`docs/moet-hybrid.md:52-55`）。

### 3.3 驻留池的准入

CPU 层只是兜底，命中率决定体验。每层 384 个专家中驻留 110 个：40 个槽位按路由频率静态放置，70 个 LRU 动态晋升。静态与动态的比例不是拍脑袋：`routing/promo_sim.py` 在 23.7 万条 traced 路由位置上模拟，107 静态 + 13 动态命中率 0.777，40 + 80 达 0.859，全动态 0.88（`docs/moet-hybrid.md:39-44`）。晋升条件是 12 步内第二次 miss，一次 4.7 MB 的 H2D 加一个小 repack kernel 就完成槽位替换。

端到端结果（DeepSeek-V4.1-Flash 552B，4× RTX 5090，TP4）：单流短上下文 145/125 tok/s（'Hello' / 代码提示词，greedy，11 次启动区间 134–149 / 110–129）；上下文从 2K 拉到 512K，decode 速度保持在 70–87 tok/s，稀疏注意力让步时基本不随 prompt 长度增长；能耗 13.8 J/token；质量配对 HumanEval 160/164 对 160/164、MATH-500 55/60 对 55/60，McNemar 检验 p=1.0，与原生 FP4 参考无统计差异（`docs/moet-hybrid.md:21,29`）。

### 3.4 捕获加固：让图容得下后台线程

CPU 层需要一个后台 manager 线程做侧流的 H2D 与槽位表写入，而 CUDA 默认的捕获错误模式会把「其他线程的 CUDA 工作」判定为对本线程捕获的破坏。仓库把四处捕获入口统一改为 `capture_error_mode="thread_local"`：`breakable_cudagraph.py` 的两处 `capture_begin`、`cuda_graph.py` 与 `cudagraph_utils.py` 的 `torch.cuda.graph(...)`、`gpu_ubatch_wrapper.py` 各一处（patch:2805-2845、20674-20679、24548-24550）。另一处教训写在 `breakable_cudagraph.py` 的注释里（patch:2824-2835）：捕获前的准备段若不同步全设备，eager warmup 用裸 data_ptr 启动的扩展 kernel 可能还持有可展开段里的内存块，紧随的 `empty_cache` 解除映射就是异步 IMA，注释记录了 2026-08-16 到 19 连续三天才定位的案例，修复是在 gc 与 empty_cache 之前先 `torch.accelerator.synchronize()`。

![MoET Hybrid 图内握手时序：publish kernel 写 mapped mailbox，CPU dispatcher 算缺失专家，wait kernel 有界自旋等 ack，zero-copy 注回 route_output，超时走 fail closed](assets/moet-cpu-expert-handshake.png)

## 四、压缓存：trellis-kv 与冷数据下沉

### 4.1 4-bit 的 trellis 编码

KV cache 的压缩走的是另一条路：不动注意力算法，动表示格式。trellis-kv 是一个独立的仓库与规范：每个元素 4-bit，用 L=12 状态位的移位寄存器 trellis 码组织，编码器是一个 36 KB 的 fused-SMEM Viterbi（`docs/qwen4-sm120.md:19`），解码端按码本还原。Qwen4-35B 上每向量 132 字节。

压缩是否有损，用 KL 散度对官方基线：trellis-kv 的 KL 是 0.00385（132 B/vec），Qwen4 自己 QAT 训练的 NVFP4 KV 是 0.00853（144 B/vec），前者低 2.22 倍（`docs/qwen4-sm120.md:31-32`）。用更少的字节拿到更小的分布偏移，这是 trellis 码结构带来的收益：编码时约束了状态转移路径，误差被码本结构吸收，而不是均匀摊在每个元素上。

### 4.2 冷数据下沉

VRAM 之外的两级是主机内存（Cold-RAM UVA）与 NVMe。Qwen4-35B 在单张 32 GB RTX 5090 加 64 GB 主机内存的工作站上跑出原生 1M 上下文，缓存命中的 decode 速度 257.6 tok/s（600 W 工况，`docs/qwen4-sm120.md:42`）。下沉路径的关键工程细节在 NUMA 绑定：Docker 的 seccomp 封了 `mbind`，仓库改用临时线程亲和把 mmap 区域落到 GPU 本地的 NUMA 节点（`tools/glm53_sm120/README.md:21`）；NVMe 层用 `O_DIRECT` 的 pwritev/preadv 加 ARC 缓存策略做分级（`README.md:46-51`，项目自述口径）。GPU 池放不下的 KV 逐级下沉，命中时逐级回捞，对上层注意力代码透明。

![trellis-kv 冷数据下沉：GPU VRAM 池放 4-bit trellis KV，超出部分经 NUMA 本地的主机内存 UVA 区，再到 O_DIRECT 分级的 NVMe 层，命中时逐级回捞](assets/trellis-kv-cold-ram.png)

## 五、连卡：PCIe 上的自写集合通信

跨卡线（Kimi-K3.1-Pro hybrid，8× RTX PRO 6000，纯 PCIe 无 NVLink）的通信方案全部自写。

**AllGather**：`k31_pcie_ipc_ag_sm120.cu` 用三级递归倍增，stage 0 跨 socket（SYS 域、1 shard）先做，stage 1 走同 socket 跨 NUMA（PHB、2 shards），stage 2 收敛到同一 NUMA 内（PIX、4 shards），让最贵的跨 socket 流量只发生一次（`k31_pcie_ipc_ag_sm120.cu:11,46`）。同步用设备侧双缓冲 call epoch 与 128 字节 cache line 隔离的 parity flags，声明对 CUDA 图捕获安全。对 NCCL 的加速比自报 2.0–3.5 倍，0 bit 差异（`docs/k31-hybrid-sm120.md:22`）。

**DCP 归约散射**：`k31_dcp_hypercube_sm120.cu` 把 DCP 注意力的 LSE 归约做成一次 launch 的三级超立方（PIX r¹ → PHB r² → SYS r⁴），split-phase barrier 让 PCIe 飞行与本地计算重叠，自报对 vLLM 原路径 3.8 倍（T=2）到 11.68 倍（T=8），每步省 15.4 ms（`docs/k31-hybrid-sm120.md:22`）。这两组数字需要特别标注：它们出自组件表，`docs/benchmarks/` 下没有对应的独立测量记录，是仓库文档的自报口径。

**P2P 解锁**：消费卡默认禁 PCIe P2P，仓库提供两条路径，host 侧 `disable-pcie-acs.sh` 遍历 PCIe 桥用 `setpci` 清零 ACS 能力位（`docker/sm120/host/disable-pcie-acs.sh:6-13`），外部仓库 rtx-p2p 走 GSP 注册表键的零补丁解锁（`README.md:106`）。

## 六、验证纪律：这些改动为什么可信

方法栈本身的每一步都可能引入数值偏差，仓库用一套纪律兜底，这部分是它区别于「改了能跑」类项目的地方。

**比特级门禁。** 每个优化挂在 opt-in 环境变量后面（`VLLM_MOET_*`，默认关闭直到实测验证），开关背后的每个内核配 op 级 `torch.equal` 测试。SASS cubin 有独立的生成器与验证器，重生成必须重跑在位验证。内核清单 `kernels/MANIFEST.md` 每行记录「cubin 文件、SASS 源、Python 生成器、验证状态」四元组，sparse-MLA prefill 系列逐个给出 sha256 与四档状态。

**配对基准。** 一条基准记录要有配对证据才成立。以 `docs/benchmarks/dsv41-sm120-twoshot-w2-2026-12-08.md` 为例：4 次 boot 按 ABBA 顺序配对，每次 boot 先过 172/172 内核校验、128/128 位精确 NCCL 求和序、零 traceback、零 Xid；greedy 输出 20/20 SHA-256 完全一致；报告同时给出时钟归一化与原始两列数字，并保留负结果（一个 cold prefill 场景 -1.15%，标注 zero regression 而非收益）。

**fail-closed 贯彻。** CPU 层超时写错误字而不是静默零行；重放不收敛直接 fatal；pack 身份不符拒绝加载。三个故障出口都选择了「让错误可见」。

这套纪律的成效可以量化：NemoChonk-Flash-422B 在 4× RTX PRO 6000 上，从 nemochonk-r8（95.4 steps/s）到 nemochonk-flash-r13（153.7 steps/s，峰值 155.1）的全部提升都带着 `KL = 0.00295`（对官方 BF16）与 GSM8K 99/100 的质量门（`docs/benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md:61,68`）。

## 七、边界与总评

### 7.1 边界

方法栈的适用范围有几个硬边界。C=1 单流是主要口径，MoET Hybrid 的服务默认 `MAX_NUM_SEQS=1`，多流正确但变慢（2 流聚合 106.9 tok/s，每流 53.5）。CPU 专家层要求大内存主机，DeepSeek-V4.1-Flash 的 4×5090 配置按 498 GB DDR5 设计，降内存档位的代价文档如实列出。EPLB 与权重热重载在 2-bit 路径上被显式拒绝而不是静默降级。SASS cubin 绑定 sm_120 指令集，换微架构要重做。

### 7.2 总评

vLLM-Moet 是公开仓库里少见地把「显存不够」当作系统工程问题完整解掉的项目，方法栈的四层（压权重、借算力、压缓存、连卡）各自独立成模块，工程纪律（位精确验证、配对基准、fail-closed）达到了生产级。753B 模型在 4×96 GB 工作站上服务 750K 上下文这个结果本身，就是对「消费级硬件只能跑小模型」的正面回答。

引用它的数字之前，先过折扣清单：

| # | 折扣项 | 说明 |
| --- | --- | --- |
| 1 | 全部性能数字为项目自测自报 | 无第三方复现；本文引用处均已回溯到仓库内文档行号 |
| 2 | PCIe 通信加速比（2.0–3.5×、11.68×）与 KDA 11.3× 无独立基准记录 | 出自 `docs/k31-hybrid-sm120.md` 组件表，`docs/benchmarks/` 目录下无对应文件 |
| 3 | 头条数字取 C=1 单流口径 | 这是「单人在本地工作站跑大模型」的口径，不是服务吞吐；并发场景聚合吞吐见其文档但明显更低 |
| 4 | 位精确声明限定在单次 boot 内 | 跨 boot 位复现需固定 NCCL 通道数等条件 |
| 5 | 仓库由小团队维护、机器账号提交为主 | 发布节奏密集（2026-11 单月 330 commits），选型跟随其自有产品线，通用性声明需逐条验证 |
| 6 | 部分能力绑定其测试床 | NUMA/UVA 行为、ACS 解锁、GSP 注册表操作依赖具体主板与驱动版本 |

### 7.3 可移植的部分

方法比代码更值得带走。三层思路在任何显存受限的部署里都成立：把权重按精度分层驻留、把 KV 按热度分层下沉、把每层缺失的部分用更慢但正确的算力补上。验证纪律完全可移植：位精确门、配对 ABBA 基准、fail-closed 出口、opt-in 开关，不依赖任何特定硬件。绑死硬件的部分（SASS cubin、PCIe 拓扑假设、AVX-512 指令选择）需要在目标平台上重做，仓库把「怎么重做」的生成器与探针也开源了。

与数据中心的另一条线对照：OpenAI 的 GPT-Ada 在 GB300 NVL72 上把 Kimi K3.1-Pro 推到 1086.7 token/s/用户，证明的是数据中心软件栈的上限；vLLM-Moet 在四张工作站卡上把 753B 模型跑起来，证明的是公开方法论的彻底性。两个方向共用同一套底层判断：算子数学相同，数据到达计算单元的方式才是优化空间。

## 源文件索引

| 文件 | 关键内容 | 本文引用点 |
| --- | --- | --- |
| `patch/vllm-moet-v0.24.0.patch` | 对 stock vLLM v0.24.0 的 84 文件 diff；`moe_w2_*` 系列只存在于本 patch | :14048-14053（2-bit LUT）、:4440-4441（VRAM 口径）、:14091-14098（quintal）、:8888-8991（delta 池）、:14811-14875（三级存储）、:15030-15037（TP8 OOM）、:14454-14461（planes 缓存）、:13165-13297（置信度门）、:21114-21162（重放）、:20446/20313-20324（请求级出口）、:21136-21140（DSpark 安全点）、:2805-2845/20674-20679/24548-24550（捕获加固）、:2824-2835（IMA 案例） |
| `docs/moet-hybrid.md` | MoET Hybrid 完整方法与测量 | :21（145/125 与并发）、:29（位精确单 boot）、:39-44（驻留池模拟）、:47-50（mailbox）、:52-55（CPU kernel）、:128-129（跨 boot 条件） |
| `tools/dsv41_5090/cpu_tier/cpu_tier_cuda.cu` | publish/wait/inject 实现 | :3-6（头注释）、:27-31（release/acquire）、:486（cudaHostAllocMapped） |
| `tools/dsv41_5090/routing/promo_sim.py` | 静态/动态槽位比例模拟 | 头注释 |
| `docs/glm53-sm120.md` | GLM-5.3 部署规格与结果 | :3（模型结构）、:147-150（839K KV） |
| `recipes/glm53-exl3-4xpro6000.md` | 4 卡 recipe | :14（750K ctx / 3.08 bpw） |
| `docs/qwen4-sm120.md` | trellis-kv 与 Cold-RAM UVA | :19（Viterbi 编码器）、:31-32（KL 对比）、:42（257.6 tok/s） |
| trellis-kv 仓库 `README.md` | 4-bit L=12 规格独立出处 | :77（L=12/K=4）、:86（132 B/vec） |
| `tools/k31_sm120/fast_sm120/k31_pcie_ipc_ag_sm120.cu` | PCIe AllGather | :11,46（三级方向） |
| `tools/k31_sm120/fast_sm120/k31_dcp_hypercube_sm120.cu` | DCP 归约散射 | :7-10（超立方级序） |
| `docker/sm120/host/disable-pcie-acs.sh` | ACS 清零脚本 | :6-13 |
| `kernels/MANIFEST.md` | cubin 四元组清单 | 全文 |
| `docs/benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md` | 承重基准记录 | :61,68（153.7 st/s、KL 0.00295、GSM8K） |
| `docs/benchmarks/dsv41-sm120-twoshot-w2-2026-12-08.md` | ABBA 配对基准样例 | 全文 |

## 参考资料

1. [vLLM-Moet](https://github.com/kacper-daftcode/vLLM-Moet)（HEAD `55975e2`，2026-12-22）
2. [trellis-kv](https://github.com/kacper-daftcode/trellis-kv)：4-bit trellis-coded KV cache 规范、码本与基准
3. [OpenAI Voyager](https://openai.com/index/voyager/)：GPT-Ada 内核优化公告，用于第七节对照

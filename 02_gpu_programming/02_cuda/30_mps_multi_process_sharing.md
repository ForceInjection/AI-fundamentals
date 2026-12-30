# MPS 深拆：多进程共享 GPU 的官方答案——从时间片串行到并发共享

> 素材：NVIDIA MPS 官方文档（docs.nvidia.com/deploy/mps，总览 / When to Use / Architecture / 两个 Appendix 五页），查询于 2026-12-30。官方文档 2026-11-11 改版引入 MPS v3 接口（opt-in 的可脚本化命令、命名 server 与 TOML 配置），本文按 Legacy MPS v2 口径拆解，即当前主流驱动实装的形态。实证：一台 8 卡 Ampere 代际数据中心 GPU 服务器（80 GB 版，108 SM/卡），驱动 580.178.04，nvcc CUDA 12.8，当日实测。文中未注明「文档口径」的数字均为本次实测，机器为共享服务器，复测数字会随环境浮动。

## 结论先行

多进程共享一张 GPU 时，各进程的负载常常只占整机算力的一小部分，而时间片调度器让它们串行轮转，算力因此大量闲置，这是多进程共享场景最常见的浪费。MPS（Multi-Process Service，多进程服务）是 NVIDIA 为此提供的官方机制：把多个进程的提交路径合并到同一个硬件调度域里，让不同进程的 kernel 真正并发执行。本文按官方文档拆它的架构、配额与故障边界，并在一台 Ampere 服务器上实测验证了文档的关键主张。

- 无 MPS 时，4 个进程运行同一低占用负载，每进程 GPU 时间从单进程的 3.80 s 拉长到 16.5 s（4.3 倍）；开启 MPS 后回到 3.85 s，总墙钟从 18.4 s 缩到 8.7 s。时间片串行化是多进程共享 GPU 的首要瓶颈。
- MPS 由控制守护进程、驱动内客户端运行时、服务进程三件套组成。Volta 起客户端直连 GPU、地址空间完全隔离，服务进程退出关键执行路径，只居中协调共享资源。
- 配额是封顶不是预留。实测 active thread percentage 设 50%，设备 SM 属性从 108 降到 54，单客户端显存足迹从 416 MiB 降到 220 MiB，而只用 8 个 block 的低占用负载耗时不变。
- 隔离有明确边界：地址空间完全隔离，致命错误按 GPU 子集 containment；但未同步就 Ctrl-C 的客户端会使服务进程和所有客户端进入未定义状态，安全终止应使用 `terminate_client`。

## 一、为什么需要 MPS：时间片调度器的串行化

先看实测反差。同一段 CUDA 程序（发射 6000 次小规模 kernel，单进程 3.8 秒），4 个进程同时运行在一张 GPU 上：不启用 MPS，每个进程都耗了 16.5 秒，与 4 个进程依次串行执行的总时间相当；启用 MPS，每个进程还是 3.85 秒，四份工作重叠在一张卡上完成。本节解释这一现象的成因。

### 1.1 单 context 内：Hyper-Q 已经给了并发

CUDA 程序的发射单位是流（stream）。驱动把流映射到 GPU 的工作队列（work queue）上，工作队列是硬件资源，承载某个引擎按序执行的命令子集。有 Hyper-Q 的 GPU 配备一个并发调度器，同一个 CUDA context 的工作队列之间可以并发执行：单进程创建几条流，kernel 与拷贝即可重叠。这就是「单进程内多流并发」的硬件基础。

### 1.2 多 context 之间：时间片调度器接管

关键限制在 context 边界上。官方 Architecture 页的原话：

> The GPU also has a time sliced scheduler to schedule work from work queues belonging to different CUDA contexts. Work launched to the compute engine from work queues belonging to different CUDA contexts cannot execute concurrently.

不同 context 的工作队列由时间片调度器接管，来自不同 context 的 kernel 在计算引擎上不能并发执行。每个进程默认有自己的 context，于是 N 个进程共享同一张卡时，GPU 在它们之间来回切换时间片，单进程只分到 1/N 的卡时。实测里每进程 3.8 秒的负载被拉长到 16.5 秒，正是这个机制。这里有一个监控上的陷阱：时间片切换得足够快时，`nvidia-smi` 的利用率读数并不低，但四份工作实际在串行排队，这一差距只在总时长上体现。诊断多进程共享问题不能只看利用率快照，应对比各进程完成同量工作的耗时。

### 1.3 MPS 的合并点

MPS 的思路与硬件特性一致：既然并发调度器按 context 生效，那就把多个进程的提交合并进同一个调度域。MPS 是 CUDA API 的另一个二进制兼容实现，客户端进程照常调 CUDA API，提交路径被驱动里的 MPS 客户端运行时重接到服务进程上；对应用程序透明，也无需重新编译。合并之后，不同进程的 kernel 进入同一个硬件调度视野，时间片串行化这个环节被移除。

文档 When to Use 页给出的适用画像很具体：每个进程的 grid block 数少、occupancy 低，典型场景是 strong scaling：问题规模不变、进程数增加，每个进程分到的工作量越来越少，GPU 越来越空。

### 1.4 为什么不干脆合成一个进程

多进程往往有各自的理由：MPI 各 rank 是独立进程，显存地址空间互不可见；不同用户的任务必须隔离；进程级故障不相互波及。这些需求都指向「保持进程边界、共享硬件」，MPS 的定位就在这里。它与「把负载写成单进程多流」是两条正交的路：负载形态可调整的优先调整负载（03_cuda_streams 那条线），难以调整的多进程场景使用 MPS。

## 二、架构三件套

MPS 由三个组件构成，文档口径如下。

### 2.1 控制守护进程：`nvidia-cuda-mps-control`

通常装在 `/usr/bin`，以 root 运行。它负责服务进程的起停，以及客户端与服务进程之间的连接协调。它属于「控制面」，不参与 GPU 上的实际计算。MPS 仅支持 Linux 与 QNX，服务进程在其他系统上无法启动。交互模式下支持一组命令（`get_server_list`、`start_server -uid`、`ps`、`terminate_client`、`sm_partition` 等），第五章会用其中几个。

### 2.2 客户端运行时：藏在驱动里

MPS 客户端运行时内建于 CUDA 驱动库，任何 CUDA 程序透明可用。程序首次初始化 CUDA 时，驱动尝试连接控制守护进程：连不上，就按普通方式继续运行，没有任何额外动作；连上了，才进入 MPS 路径。这个「连不上就回落」的设计让 MPS 的开关只由守护进程的存在性决定，应用程序无需改动。

### 2.3 服务进程：`nvidia-cuda-mps-server`

服务进程是客户端共享的 GPU 连接点，按需启动：客户端连到守护进程时，若还没有服务进程在运行，守护进程启动一个，UID 与客户端相同。它拥有 GPU 上的 context，为每个客户端创建一个 worker 线程接收命令；客户端退出后，服务进程清理其未显式释放的资源。

生命周期上有两个细节需要注意。其一，客户端全部退出后服务进程并不关闭，守护进程只在「新客户端来自不同 UID」或发生致命故障时才让它退场。本次实证里，4 个客户端运行结束退出后 `get_server_list` 仍能看到服务进程 PID，与文档一致。其二，同一时刻一个守护进程只允许一个活跃服务进程，也就是说默认配置下一台机器（同一 pipe 目录域内）只有一个用户的服务进程在运行；其他用户的客户端到达时排队，等当前服务进程退出后才能换 UID 启动下一个。

### 2.4 Volta 前后：服务进程离开关键路径

Volta 之前的 MPS 里，服务进程在关键执行路径上：客户端的 work 都要经它转发，所有客户端还共享同一个 GPU 地址空间，一个进程越界写入会波及全部客户端。Volta 架构带来三项改进，今天在 Volta 及之后的 GPU 上启用 MPS 会自动生效：

1. 客户端直连 GPU 提交 work，不再穿过服务进程，服务进程只调解剩余的共享资源，退出关键执行路径；
2. 每个客户端拥有独立的 GPU 地址空间，不再全体共享；
3. 支持有限的执行资源配给（QoS），即第三章的 active thread percentage。

![MPS 三件套架构：三个客户端进程经驱动内的 MPS 客户端运行时直连 GPU 提交 work；控制守护进程与服务进程构成协调面，不在执行关键路径](assets/mps-02-architecture.png)

### 2.5 部署形态：EXCLUSIVE_PROCESS + MPS

GPU 计算模式有 `DEFAULT`、`EXCLUSIVE_PROCESS`、`PROHIBITED` 三档。MPS 会让 `EXCLUSIVE_PROCESS` 对所有客户端表现得像 `DEFAULT`（因为直连 GPU 的只有一个服务进程）。文档推荐的做法是保持 `EXCLUSIVE_PROCESS` 再启用 MPS：这样保证 GPU 上只有服务进程这一个 CUDA 进程，服务进程是所有 CUDA 进程的唯一仲裁点，增加一层保障。

## 三、配额与 QoS：从动态封顶到静态切分

Volta MPS 的执行资源配给有两条路线：动态的 active thread percentage 和程序化接口，外加 Ampere 后文档新增的静态 SM 分区。

### 3.1 active thread percentage：给客户端封顶

active thread percentage（下文简称 ATP）限制客户端 context 可用的线程（SM 执行资源）比例，默认 100%。文档对它的两层语义表述明确：

- 降内存足迹：每个客户端有独立地址空间，也就各自分配 context 存储和调度资源，规模与可用线程数成正比。多进程同时运行时，为每个客户端都设 100% 既无必要，也浪费资源。
- QoS 控制：限制可用算力上限，把客户端的工作集中到一组 SM 上，减少与其他客户端的相互干扰。

设了上限不等于预留资源。文档明确说这只是封顶，不同客户端的 kernel 经负载均衡仍可能落在同一个 SM 上。实测也印证了「封顶」语义：ATP 设为 50% 后，只用 8 个 block 的负载耗时 3.84 s，与未设配额时的 3.85 s 没有差别。

设置分三个层级，取最严者生效：

| 层级         | 手段                                                                                                         | 生效点                     |
| ------------ | ------------------------------------------------------------------------------------------------------------ | -------------------------- |
| 守护进程级   | 环境变量 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`（随守护进程启动）或 `set_default_active_thread_percentage` 命令 | 之后所有服务进程的默认值   |
| 服务进程级   | `set_active_thread_percentage <PID> <pct>`                                                                   | 该服务进程之后新建的客户端 |
| 客户端进程级 | 客户端启动前设同名环境变量                                                                                   | 只会进一步收紧，不会放宽   |

生效值会反映到设备属性上：`cudaDevAttrMultiProcessorCount` 返回的就是配给后的份额。实测 108 SM 的卡设 50%，程序查询到的 SM 数为 54。另外还有 per-context 非均匀划分（需显式启用 `CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING`），同一进程内不同 context 可以拿不同比例，此处不展开。

### 3.2 四档配给策略

文档按精细程度给出四档，各有一句适用判据：

1. 均分：N 个预期客户端每个设 100%/N。分配最省，但偶尔需要空闲资源的客户端无法利用余量。
2. 半数均分：按预期数的一半来分，每个设 100%/(N/2)。给负载均衡留了重叠执行的余地，文档认为是比上一档更优的默认。
3. 按负载比非均匀：两个客户端负载比 30:70 就设 30%/70%，把不同客户端的工作集中到不相交的 SM 集合上，干扰最小。
4. 精确 SM 数：编程接口 `cuCtxCreate_v3()` 带 `CUexecAffinityParam`，直接指定 context 可用的 SM 数量，可用 `cuCtxGetExecAffinity()` 查询。文档举例：84 SM 的设备给客户端 1 配 24 个、客户端 2 配 60 个。

取整规则分两个方向：百分比向下取整到硬件支持的粒度，程序化接口向上取整。前者可能多给一点余量，后者保证分区确定。

### 3.3 显存限制：pinned device memory limit

算力之外，显存也能按客户端封顶。控制命令 `set_default_device_pinned_mem_limit <dev> <value>` 设全局默认，`set_device_pinned_mem_limit <PID> <dev> <value>` 按服务进程收紧，客户端侧环境变量 `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` 再进一步收紧（取最严者）。取值形如 `0=1G,1=512MB`，按设备序号或 UUID 给每卡限额。超限的后果是分配调用直接返回 out of memory，额度把 CUDA 内部设备分配也算在内。这让调度系统可以按显存份额做部署决策：多租户共享一张卡时，可防止单一客户端耗尽显存。

### 3.4 静态 SM 分区：文档口径与实测负结果

当前文档还写有静态 SM 分区：Ampere 及之后支持，守护进程以 `-S` 启动进入该模式，用 `sm_partition add <UUID> <chunks>` 按 chunk 划分区（dGPU 上 pre-Hopper 每 chunk 4 SM，Hopper+ 每 chunk 8 SM），客户端以 `CUDA_MPS_SM_PARTITION` 环境变量绑定分区，不设则 context 创建直接失败。分区是空间隔离：不同客户端的 SM 集合不相交，资源分配确定。开启后动态配给（active thread percentage 等）整体被忽略。

实测结果与此不符：本文实证机（驱动 580.178.04，Ampere）上的 `nvidia-cuda-mps-control` 二进制不接受 `-S` 和 `--static-partitioning`，usage 列表中没有该选项，二进制内也检索不到 `sm_partition` 相关字符串。文档描述的这个功能在所测驱动上不可用。查询于 2026-12-30，该功能与驱动的版本对应关系文档未写明，使用前先在目标机器上运行 `nvidia-cuda-mps-control --help` 确认。

### 3.5 MLOPart：Blackwell 之后的内存局部性分区

更新的硬件上还有一条线：Memory Locality Optimized Partitions（MLOPart）。通过 `start_server -uid <UID> -mlopart` 启动服务进程，支持的 GPU 会派生出若干 MLOPart 设备，把算力和显存物理上放置到相邻位置，换取更低延迟和更高带宽。同一底层 GPU 派生的多个 MLOPart 设备共享显存、可直接互访。限制同样明确：`nvidia-smi` 不感知这些设备；与静态分区、vGPU、MIG 互斥。该特性距当前主流机房的落地尚远，此处仅作概念介绍。

## 四、故障域与生命周期

### 4.1 错误 containment：按 GPU 子集划界

地址空间隔离之后，错误边界是文档着墨最多的部分。containment 规则如下：一个 Volta MPS 客户端触发的致命 GPU 错误，波及范围是「与肇事客户端共享该 GPU 的全部客户端」这一子集；该子集内的所有客户端都会收到致命错误报告，报告不指明肇事者，由受影响客户端自行退出；子集外的客户端不受影响，照常运行至完成。

文档的例子把这套逻辑讲得很具体：设备 0、1、2 上有四个客户端，A 用设备 0，B 用 0 和 1，C 用设备 1，D 用设备 2。A 触发致命错误后，因 A、B 共享设备 0，波及面是设备 0 和 1；A、B、C 都收到错误报告；只有 D 独善其身。这个例子说明 containment 的粒度是 GPU，不是进程：共享一张卡的进程仍然绑在一起，这是 MPS 与 MIG 的本质差距（第六章）。

服务进程状态机随错误事件迁移，在 `INITIALIZING`、`ACTIVE`、`FAULT` 三个状态间转换。致命错误后进入 `FAULT`，等待受影响 GPU 上的全部客户端退出，期间新客户端连接被拒，报 `CUDA_ERROR_MPS_SERVER_NOT_READY`；全部退出后服务进程在受影响设备上重建 context，回到 `ACTIVE`。Volta 之前没有这套恢复：致命错误后服务进程直接退出。日志会记录肇事客户端 PID（限内存类致命错误）、受影响设备与客户端清单。还有一层：CPU 侧的 CUDA API 错误（runtime/driver 返回值）只送调用方，不扩散。

### 4.2 多用户：默认排队与 `-multiuser-server` 的代价

默认一用户一服务进程，不同用户的客户端到达时，前一个用户的服务进程要等其客户端全部退出才退场，GPU 在用户之间串行切换。`-multiuser-server` 放开这条限制：所有用户客户端以 root 名义连进同一个服务进程。文档对代价的表述很明确：用户间隔离（含与 root 之间）必须可以安全放弃；所有用户的日志混写；错误 containment 规则跨用户生效，一个用户的致命错误可以拖垮共享 GPU 的其他用户客户端。这是以隔离换取免排队，多租户场景慎用。

### 4.3 客户端退出：最常见的事故源

文档单开一节讲的事故形态：未同步就终止客户端（Ctrl-C、段错误、信号）会让服务进程与其他客户端进入未定义状态，可能挂死、失败或数据损坏，此时受影响的服务进程及其全部客户端均需重启。规则是先对全部流 `cudaDeviceSynchronize` 或 `cudaStreamSynchronize`，确认空闲后再退出。

对必须强杀的场景，控制命令 `terminate_client <server PID> <client PID>` 是安全通道：服务进程代为终止目标客户端的 CUDA context，成功后目标进程拿到粘滞错误 `CUDA_ERROR_MPS_CLIENT_TERMINATED`，此时再用 `SIGKILL` 终止该进程就不影响服务进程和其他客户端。容器场景有一个易错点：命令要求传控制进程 PID namespace 中的 PID，容器内 PID 6 的进程在宿主机上可能是 1024，需先换算再传入。

### 4.4 工具与监控的边界

调试器：cuda-gdb 在 MPS 下不可用，绕行办法是把 `CUDA_MPS_PIPE_DIRECTORY` 置空或指向不存在的目录，让程序回落到非 MPS 路径。compute-sanitizer 支持；nvprof 与 CUPTI 系分析器支持。监控侧的口径有两版：文档说 NVML 系工具（含 `nvidia-smi`）把客户端行为都记到服务进程头上；本次实测的驱动上，客户端以 `M+C` 类型独立成行（416 MiB/个），服务进程以 `C` 类型成行，两者并存（两版口径的实测对照见第五章）。

### 4.5 连接上限与已知问题

每个服务进程在默认 `CUDA_DEVICE_MAX_CONNECTIONS=2`（Volta MPS 客户端默认值）下，每设备最多 60 个客户端 CUDA context，超限的表现是 `cuCtxCreate()` 或首个触发建 context 的 runtime 调用报错。连接池的语义要分两种情况：无 MPS 时每个 CUDA context 各有独立连接池；MPS 下全体客户端共享一个池，且 Volta MPS 客户端独占池中份额，因此调大 `CUDA_DEVICE_MAX_CONNECTIONS` 会压缩可用客户端数。文档已知问题还有一条：文件描述符上限，建议 `ulimit -n` 不低于 16384。

## 五、实操与实证

### 5.1 环境与负载

实证环境：一台 8 卡 Ampere 代际数据中心 GPU 服务器（80 GB 版，108 SM/卡），驱动 580.178.04，nvcc CUDA 12.8。0–3 号卡有其他任务驻留显存，实验固定用 4 号卡。负载程序刻意做成 MPS 文档描述的候选形态：全 grid 只有 8 个 block（约占 108 个 SM 的 7%），每线程运行一条 20 万次迭代的 FMA 依赖链，连续发射 6000 次，单进程 3.8 秒。

```cuda
__global__ void busy_kernel(float* out, int iters) {
    float acc = 1.0f + (float)threadIdx.x * 1e-6f;
    for (int i = 0; i < iters; ++i) {
        acc = fmaf(acc, 1.0000001f, 1e-7f);  // 依赖链，编译器无法消除
    }
    out[blockIdx.x] = acc;
}
// 发射: busy_kernel<<<8, 256>>>(d_out, 200000) × 6000 次
// gpu_time 以 cudaEvent 环绕发射循环测得，事件间隔包含 GPU 服务其他进程的时间
```

### 5.2 三组对照

| 场景             | 每进程 GPU 时间 | 4 进程总墙钟 |
| ---------------- | --------------- | ------------ |
| 单进程（无 MPS） | 3.80 s          | —            |
| 4 进程，无 MPS   | 16.5 s          | 18.4 s       |
| 4 进程，MPS      | 3.85 s          | 8.7 s        |

无 MPS 时每进程 16.5 s ≈ 4.3 × 3.8 s，与「四进程公平轮转、各得四分之一卡时」的预测吻合；总墙钟 18.4 s 里多出的一段是进程启动与 context 创建。MPS 后每进程 3.85 s 与单进程持平：四份负载在 108 个 SM 上互不干扰（4 × 8 = 32 个 block，占用不足三成），重叠执行没有付出可见代价。总墙钟 8.7 s 对 18.4 s，纯调度收益约 2.1 倍；若负载本身能占满 GPU（多进程争抢算力），这个收益会递减，MPS 改善的是调度串行，不创造算力。

![时间片串行与 MPS 并发的时序对比：无 MPS 时四个进程在 GPU 时间轴上轮转，每进程 16.5 s；开 MPS 后四条带同起同止，每进程 3.85 s](assets/mps-01-timeslice-vs-mps.png)

### 5.3 守护进程视角：ps 与 nvidia-smi

实验用自定义 pipe 目录启动独立 MPS 实例（5.6 节），运行中从控制守护进程查询客户端表：

```text
$ echo ps | nvidia-cuda-mps-control
PID       ID        SERVER   DEVICE                  NAMESPACE   COMMAND
779049    1         779057   GPU-6b82c6c5-f184-f6fb  4026531836  ./bench
779050    2         779057   GPU-6b82c6c5-f184-f6fb  4026531836  ./bench
779051    3         779057   GPU-6b82c6c5-f184-f6fb  4026531836  ./bench
779048    4         779057   GPU-6b82c6c5-f184-f6fb  4026531836  ./bench
```

四个客户端同属服务进程（PID 779057），设备列是 4 号卡的 UUID。对应的 `nvidia-smi` 进程表（节选）：

```text
|    4   N/A  N/A      779048    M+C   ./bench                 416MiB |
|    4   N/A  N/A      779049    M+C   ./bench                 416MiB |
|    4   N/A  N/A      779050    M+C   ./bench                 416MiB |
|    4   N/A  N/A      779051    M+C   ./bench                 416MiB |
|    4   N/A  N/A      779057      C   nvidia-cuda-mps-server   36MiB |
```

客户端进程以 `M+C` 类型各自成行（每个 416 MiB），服务进程以 `C` 类型成行（36 MiB，且在全部 8 张可见卡上各挂一份 context 开销）。`M+C` 的 M 即 MPS 客户端标识。有两点需要留意：全额配给下每个客户端的 context 存储是 416 MiB，8 个客户端就超过 3 GB，这是 3.1 节「配额降足迹」的现实基数；服务进程的 36 MiB 小额开销会出现在它可见的每张卡上，在共享机器上统计显存占用时，这部分开销需要计入。

### 5.4 配额实测：ATP=50

服务进程保持不变，客户端启动前设置环境变量：

```bash
CUDA_VISIBLE_DEVICES=4 CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50 ./bench info
# device=... sms=54        （108 × 50%，cudaDevAttrMultiProcessorCount 直接反映配额）
```

同一程序带配额实测：GPU 时间 3.84 s，与未设配额的 3.85 s 持平（负载只用 8 个 block，封顶到一半 SM 对它没有影响）；`nvidia-smi` 里该客户端的占用从 416 MiB 降到 220 MiB，缩水近半。三个数字合起来正是 3.1 节的两层语义：SM 属性证「封顶」，耗时证「不是预留」，显存证「降足迹」。

### 5.5 静态分区：文档有、本机无

按 3.4 节文档口径在实证机上复现静态分区，第一步即受阻：`nvidia-cuda-mps-control -d -S` 与 `--static-partitioning` 都被拒绝（Unrecognized option），usage 里没有该选项，二进制内也检索不到 `sm_partition` 字符串。版本背景：控制二进制自报 `Binary version: 13000`（CUDA 13.0 系用户态组件，随驱动 580.178.04 分发），但接口世代停在 Legacy MPS v2，字符串层面检索不到 `v3`、`TOML`、`module verb` 等新接口痕迹。本机的 MPS 能力边界以实测为准：动态配给（ATP）可用，静态分区不可用。这台机器的驱动与文档所载功能存在版本差，按 3.4 节的提醒，部署前先在目标机器上 `--help` 确认。

### 5.6 共享机器上的隔离部署：pipe 目录多实例

本次实验全程用自定义 pipe 目录启动独立 MPS 实例，守护进程与客户端带同一组变量：

```bash
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-exp
export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-exp-log
nvidia-cuda-mps-control -d          # 实验实例，仅接受带同值变量的客户端
```

这正是文档多实例模式的用途：只有带同值环境变量的进程会连进这个实例，机器上其他用户的新任务完全不受影响。反之，在共享服务器上直接以默认 pipe 目录启动守护进程，会把机器上所有用户新启动的 CUDA 进程接入 MPS，干扰其他用户的任务环境。实验结束清理用 `echo quit | nvidia-cuda-mps-control`，服务进程与管道目录一并退出。

## 六、谱系对照：MIG、MPS、green contexts

NVIDIA 的 GPU 切分谱系有三层。MIG 在硬件层切：一张卡物理分成多个实例，各自有独立的 SM、显存带宽、L2 切片与故障域，隔离最强、切分粒度最粗（Ampere 一张卡最多 7 份），需要管理员配置。MPS 在进程层共享：整卡（或 MIG 实例内）的 SM 由多个进程并发使用，配额做软隔离，地址空间独立但故障域按 GPU 子集划分。green contexts 在 API 层切：CUDA 12.4 起应用程序自己申请 SM 子集创建 context，单进程内做算力切分，无进程隔离能力。

选型的第一问是要「硬隔离」还是「软共享」：多租户安全边界选 MIG，同信任域内提利用率选 MPS，进程内算力编排选 green contexts。三者的详细机制各自成篇，本文不展开。

## 总评

MPS 是一个定位清晰、边界诚实的系统：文档对「它不做什么」的着墨不比「做什么」少。三个判断：其一，多进程共享 GPU 的第一瓶颈确实是 context 间时间片串行，且这个瓶颈在利用率表上具有欺骗性，实测 4.3 倍的每进程耗时膨胀在「利用率不低」的表象下发生，strong scaling 与多服务共卡场景应先实测这项开销再规划扩容。其二，Volta 之后的 MPS 架构（直连提交、独立地址空间、动态配给）已经把「共享」的代价压得很低，低占用负载实测零性能损失，主要成本是每客户端数百 MiB 的 context 存储，配额可回收近半。其三，运维面是需要投入最多注意力的部分：退出陷阱、单用户服务进程、工具支持边界、监控口径，每一项都有明确的文档规则，但也都需要写进部署预案。

折扣清单：

- 每进程 3.8 s 与 16.5 s 等数字来自单机单负载实测，kernel 形态（8 block、FMA 依赖链）对调度行为敏感度不同，换负载前不当外推；机器为共享服务器，背景任务的显存驻留可能影响 context 创建开销。
- 416 MiB→220 MiB 的足迹缩放比例来自全额与 50% 两点实测，中间比例未测；`M+C` 标识与 36 MiB 服务进程开销为所测驱动（580.178.04）行为，其他驱动版本可能不同。
- 静态 SM 分区在实证机上不可用，3.4 节内容为文档口径转述，未经实测验证；MLOPart 全节同此（文档口径，Blackwell 及之后硬件）。
- 60 客户端/设备上限、`ulimit -n` 16384 建议值为文档口径，本次实验规模（4 客户端）远未触及。
- 文档说监控工具把客户端行为归到服务进程，实测驱动上客户端以 `M+C` 独立成行，两处口径不一，读数时以所在驱动环境的实测为准。
- 官方文档 2026-11-11 改版引入 MPS v3 接口（可脚本化命令、命名 server 与 namespace、TOML 配置，opt-in 选择），本文全部机制拆解与实测按 Legacy MPS v2 口径（当前主流驱动实装形态）完成，v3 接口未实测；旧 Introduction 页已并入总览页。

## 引用页索引

均为 NVIDIA MPS 官方文档（docs.nvidia.com/deploy/mps/），查询于 2026-12-30：

| 页面                                                                                                                             | 关键内容                                                                                                                                        | 本文引用点   |
| -------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | ------------ |
| [总览](https://docs.nvidia.com/deploy/mps/latest/index.html)                                                                     | MPS 定义与三组件、MPS v3 接口公告                                                                                                               | 一、二       |
| [Quick Start](https://docs.nvidia.com/deploy/mps/latest/quick-start.html)                                                        | 守护进程启停、多 pipe 目录实例、`-S`、`-mlopart`、`ps` 与 `M+C` 验证                                                                            | 一、三、5.3、5.6 |
| [When to Use MPS](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html)                                                | 候选负载画像、系统限制、compute modes、错误 containment、四档配给策略、60 客户端上限、显存限制、工具边界、`terminate_client`、MLOPart、静态分区 | 二、三、四    |
| [Architecture](https://docs.nvidia.com/deploy/mps/latest/architecture.html)                                                      | 时间片调度器与 Hyper-Q、客户端直连、Volta 三改进、服务进程供给序列与状态机、客户端 attach/detach                                                | 一、二、四   |
| [Appendix: Tools and Interface Reference](https://docs.nvidia.com/deploy/mps/latest/appendix-tools-and-interface-reference.html) | 控制命令全集、环境变量层次、日志格式、`ulimit` 已知问题                                                                                         | 三、四、五   |

## 参考资料

1. [NVIDIA Multi-Process Service 官方文档](https://docs.nvidia.com/deploy/mps/latest/index.html)（总览 / When to Use MPS / Architecture / Appendix: Tools and Interface Reference，查询于 2026-12-30）
2. 本文实证负载程序（bench.cu）完整源码见文中 5.1 节，发射参数与计时方法在 5.2 节有说明

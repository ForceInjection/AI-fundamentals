# 没有进程、没有文件系统：把推理系统写成一个操作系统（ModelOS 调研）

> **元信息**：基于开源仓库 [yunwei37/modelos](https://github.com/yunwei37/modelos) HEAD `d3712af`（2026-12-24，MIT 许可，`os/` 与 `models/` 约 11.4 万行 Rust）核对，事实核对完成于 2026-12-28；GitHub 元数据（116 星、12 fork）截至 2026-12-28。仓库全部性能数字为作者自测口径（单块 RTX 5090、KVM 虚拟机 VFIO 直通 GPU），本文未独立复现，引用处逐条标注。相关仓内文章：[OSDI 2026 论文精读](osdi2026/osdi2026-systems-review.md)（Strata、Mirage MPK）、[GPU 访问 SSD 研究地图](gpu_ssd_io/02_gpu-ssd-research-map.md)（BaM）。

## 结论先行

ModelOS 把「推理系统」这个词推进到了它的字面意义：一台机器启动后不跑 Linux，一个用 Rust 写的内核直接接管硬件，管理对象从进程和页换成了权重、KV Cache 和专家。请求从网卡进来，经过同一个核上的 TCP、HTTP、分词，直接变成 GPU 命令。本文判断：这是「以 GPU 为中心的操作系统」这个方向上目前走得最远的公开实现，它的证据值得认真对待，也需要按它的自查记录打折。

- **抽象替换是全面的**：进程换成 Image/Instance、页换成模型对象组、调度器换成 Step、socket 换成 owner 核里的 TCP 栈、文件系统换成三级放置，共九组替换（`README.md:120-136`、[设计文档](https://github.com/yunwei37/modelos/blob/main/docs/design.md)§3）。16 个 OS 模块全部是可插拔 Unit（`os/lib.rs:16-33`）。
- **性能空间是真的，但集中在小模型**：五轮中位口径下，128 并发 Qwen3-0.6B 批吞吐 2.4 倍于 llama.cpp（2.39 s 对 5.79 s 一轮）；冷启动到首 token 4.95 s，对 SGLang 的 54.6 s 是 11 倍。但仓库的评估自查清单里写着「single-model floor is behind」：单模型基线目前还落后于 Strata、vLLM 和 SGLang（`docs/osdi/eval-gaps.md:46-48`）。
- **为 agent 自我改进而设计**：58 项参数走一个 HTTP 调参接口，每次修改先写撤销步骤（主机测试 116 次试验全部恢复），整个 OS 镜像可以在运行中替换并回退（`README.md:169-206`）。
- **证据边界要记住**：所有数字出自一块消费级卡（RTX 5090 32 GB）加 KVM 虚拟机环境；训练只有对象接口、没有前向反向；没有多租户隔离；默认贪心解码。它是方向性证据，不是生产系统的替代。

---

## 一、为什么值得认真看一个 116 星的项目

一个 HTTP 请求到达一台 ModelOS 机器时，发生的事情和普通服务器完全不同：没有系统调用，没有进程切换，没有内核和用户态之间的拷贝。网卡被轮询着，TCP 栈、HTTP 解析、分词、批调度、GPU 命令提交，全部在同一个核上完成（`os/engine/owner_loop.rs:24`，设计文档 `docs/design.md:99-105`）。这个核在 ring 0 上运行，它就是操作系统本身。

这不是突发奇想。今天的推理栈是分层的：vLLM 或 SGLang 在用户态管理模型，Linux 在中间管理进程和内存，闭源 GPU 驱动在底下管理显存和命令提交。懂模型语义的和管物理资源的分成两拨，中间隔着窄接口。仓库设计文档把这个观察写成了三句话（`docs/osdi/story.md:42-44`，原文即中文）：

> 传统 OS 有控制权，但不了解负载的语义，所以它的 policy 是盲的。
>
> 用户态引擎了解语义，但拿不到控制权：管不了物理内存、拷贝引擎和 GPU 页表，提交 kernel 还要经过驱动。
>
> ModelOS 两者都有，所以 policy 既能更丰富，也能更精确。

![传统推理栈与 ModelOS 的栈对比：左侧用户态引擎、Linux 内核、闭源驱动三层各管一段，两个资源管理者；右侧 ModelOS 单内核从 ring 0 直写 GPU 页表、门铃与拷贝引擎](assets/modelos-01-two-stacks.png)

这个方向上还有更激进的同伴。2026 年 11 月，一个叫 asm-llm-os 的项目把 Qwen3-0.6B 烤进 24 KB 纯 x86-64 汇编写的内核，作者自述 decode 比 Linux 上的 llama.cpp 快最多 54%（prefill 反而更慢；数字出自李博杰 2026-11-28 的[转述与点评](https://x.com/bojie_li/status/2126651563183632858)）。云微在同一条推文的回复里贴出了 ModelOS：同样的路线，但支持 GPU、支持多模型，规模也大得多。两件事属于同一场运动：当 LLM 推理成为一台机器最重要的负载，为它重写整个底座在经济上开始成立。

开发方式本身也是个样本。仓库公开的 `AGENTS.md` 记录了一个 operator、一个 coordinator 与多条开发 lane 的多 agent 协作结构，其中几条规则很硬：设计文档只能由 coordinator 定点修改；基准设置、论文故事和设计主张的改动权保留给 operator 本人；原始测量数据不允许删除。`results/index.jsonl` 里躺着 4,725 条带 commit、命令与原始数据位置的测量记录，这篇文章依赖的所有数字都能在里面找到出处。

---

## 二、九组抽象替换：ModelOS 与 Linux 的对照

README 把这个系统概括成一张替换清单：把通用操作系统的抽象，一组一组换成专为模型设计的抽象。下图是九组替换的全貌。

![ModelOS 的九组抽象替换：进程换成 Image 与 Instance、页换成模型对象组、调度器换成 Step、Socket 换成 owner 核里的 TCP 与 HTTP、文件换成三级直接放置、内核模块换成 Unit、分立调参换成统一接口、原地修改换成可撤销修改、重装系统换成运行中替换镜像，最后两组为 agent 自我改进设计](assets/modelos-02-nine-swaps.png)

前五组决定「运行的单位是什么」。一个模型以 Image 形式发布，对象的显存布局在打包时就算好；运行中的模型是 Instance，激活它是把对象 DMA 到位的一轮操作，停放时保留状态等待唤醒（`docs/design.md:75-84`）。

内存没有页：权重、KV 块、专家、GPU 程序等都是对象，在 VRAM、RAM、磁盘三级之间按负载放置，移动是批量 `Move` Op，与服务中的计算重叠（`os/memory/mod.rs:1-8`，`docs/design.md:138-141`）。调度没有线程：一个 Step 是一轮前后有栅栏的 GPU 计算，请求的行作为数据传入，Program 模板不随 batch 形状重新捕获。网络没有 socket：一个小 TCP 栈跑在 owner 核的轮询循环里。

后四组决定「这个系统能不能被改」。每个 OS 模块是一个 Unit，声明依赖和运行时可改的动作，16 个 Unit 的清单硬编码在 `os/lib.rs:16-33`，运行中的系统通过 HTTP 公布它。全系统 58 项参数走同一个调参接口，一个 POST 可以同时改磁盘、网络、调度和内存的值，一个值不合法整个请求拒绝（`README.md:202`；58 是运行口径，代码里扩展参数槽是 32 加动态注册）。应用可以用 Python 插件把自己注册成 Unit，一次试验同时改 OS 和应用两侧。

最后一组最少见：整个操作系统镜像可以在运行中被替换。修改控制程序（内核外的一个普通程序）先记录撤销步骤，再发布新镜像，在实际流量上测量，然后保留或回退；镜像崩溃或控制器自己死掉，用同样的参数执行 recover 就能在虚拟机不应答的情况下完成撤销（`README.md:169-206`，`os/platform/replace.rs`）。直通 GPU 的虚拟机里 QEMU 保存不了 GPU 状态，替换失败时退化为重启进入已安装镜像；镜像替换本身在无 GPU 的 KVM 虚拟机里测试（`README.md:429-434`，`os/platform/README.md:88-101`）。

机器级资源策略跟着抽象一起换：全机一份预算，每个模型保有相同的 VRAM 和 RAM 下限，其余按需借出，空闲模型停放到 RAM，唤醒顺序按等待请求的截止时间排（`README.md:136-141`）。第五节「全局作用域」的论证就落在这份预算上。

这组替换换来了什么，看仓库自报的亮点数字（`README.md:33-62`，全部为单块 RTX 5090、KVM guest 直通 GPU 口径）：

| 场景                         | ModelOS                      | 基线                                                | 口径                                                       |
| ---------------------------- | ---------------------------- | --------------------------------------------------- | ---------------------------------------------------------- |
| 128 并发 Qwen3-0.6B 一轮完成 | 2.39 s                       | llama.cpp 5.79 s（首 token 更早，0.57 s 对 1.15 s） | 两边各五轮中位                                             |
| 64 token 短请求              | 2.28 ms                      | SGLang 5.48 ms                                      | ModelOS 数字是 2026-11-06 历史 receipt，当前树复测 3.83 ms |
| Qwen3.8-27B 首 token         | 56 ms                        | vLLM 80 ms、SGLang 87 ms                            | 11-22 批准口径；当前树复测 61 ms 以上                      |
| 冷启动到首 token（0.6B）     | 4.95 s                       | SGLang 54.6 s、CRIU 恢复 24.5 s                     | guest 恢复口径；含 QEMU 启动全程为 8.8 s                   |
| 冷启动到首 token（27B）      | 8.0 s                        | llama.cpp 31.4 s                                    | 基线为单次运行                                             |
| 停放模型重新可用             | 1.19 s                       | vLLM sleep 1.55–1.69 s                              | 磁盘激活口径；RAM 内 park→wake 实为约 45 ms                |
| 长上下文（27B）              | 48,064 token 首 token 8.48 s | SGLang 同卡输入上限 15,760 token                    | 五条分层请求完成四条，156K 超时，输出未做正确性验证        |
| 启动后空闲显存               | 31.44 GiB / 32 GB            | vLLM 至多给权重和 KV 留 28.85 GiB                   | 单次启动记录                                               |
| 六模型混部完成数             | 1,346 / 1,800                | 固定等分显存 1,169 / 1,800                          | 小模型、0.5 请求/秒/模型                                   |

这些数字都能在 `results/index.jsonl` 的 receipts 里逐条复现（口径差异见第七节的清单）。它们构成一个一致的模式：批吞吐、冷启动、多模型密度这些「整机指标」上优势明显；单请求延迟和首 token 这类「单路径指标」上 llama.cpp 会反超（Qwen3-8B 单请求 98.5 对 87.0 token/s，`README.md:435-438`），仓库对此没有隐瞒。

---

## 三、关键工程实现：启动、驱动与 CUDA

对照清单回答了「换成什么」，这一节回答「怎么做到」：启动、驱动、CUDA 三件工程依次拆开，末尾列出目前跑通的模型。

### 启动：两条链

ModelOS 由固件或引导器直接启动，启动之前和运行期间都没有 Linux（`docs/design.md:47-49`）。从 Linux 源码里它只保留了早期启动代码：x86 启动头、解压器、E820 和 ACPI 发现、拉起其他核（`docs/design.md:50-56`；启动入口是 `os/boot/head.S`，Rust 侧从 `os/platform/entry.rs:62` 接手）。进程、VFS 和 page cache、socket、调度器、kthreads、softirq 和定时器这些抽象被整体删掉。

把两侧的启动链并排画出来，冷启动数字的来源就看得见了：Linux 栈每多一层初始化，冷启动就多一段等待；ModelOS 把中间环节换成直启、重放和镜像激活。

![Linux 推理栈与 ModelOS 的启动链对比：左列通用栈七步（固件引导、内核全量初始化、systemd、NVIDIA 驱动、引擎进程、权重逐层拷贝、就绪），右列 ModelOS 五步，黄色三环（内核直启、重放约 164 万步的 GPU 启动录制、镜像激活 DMA）为 ModelOS 独有；冷启动到首 token 仓库自测数字 4.95 秒对 SGLang 54.6 秒](assets/modelos-03-boot-chains.png)

### 没有驱动，怎么用 GPU：录制、重放、自管

GPU 是最硬的部分：它没有厂商驱动，也没有 CUDA 运行时（`docs/design.md:71-73`）。ModelOS 的解法分三段。

录制在离线完成。项目 pin 了一个 NVIDIA 驱动 fork，在 Linux 上让真驱动完整初始化一遍 GPU，把每一步记录成 `plan.bin`：1,640,374 步操作，分九个 phase（寄存器与中断、PCI/BAR、GSP 队列、SYS 与固件加载、FSP 固件、VRAM 与页表、GSP RPC、通道/引擎/上下文、handoff），每步带名字和语义标注，GPU 固件版本随之 pin 死在 615.78.08（`docs/bring-up.md`）。

重放在开机时完成。ModelOS 逐条重放这份录制（`os/gpu/bootstrap.rs:1-5` 的录制 ABI），把 GPU 带到与真驱动跑完时相同的状态。

自管覆盖驱动运行时的全部职责：

| 驱动职责           | ModelOS 的替代                                                                             | 出处                                             |
| ------------------ | ------------------------------------------------------------------------------------------ | ------------------------------------------------ |
| 命令提交           | 直接持有继承来的 GPFIFO，写门铃                                                            | `os/gpu/channel.rs:23-32`                        |
| GPU 页表与显存映射 | 自己写 PTE，走 BAR0/BAR1，等 MMU fence                                                     | `os/gpu/page_tables.rs:20-26`                    |
| 缺页与访问计数     | 直接消费 GPU 的 C369/C365 通知环，做法对照 NVIDIA 开源驱动的 `uvm_hal_turing_fault_buffer` | `os/gpu/fault_buffer.rs:2`、`os/gpu/access.rs:2` |
| 拷贝引擎           | 自研 CAB5 命令编码器                                                                       | `os/gpu/dma.rs:2`                                |
| RM 控制命令        | 用 pin 住的 nvidia-capture 头编码                                                          | `os/gpu/rm.rs:8-11`                              |

GSP 保留为固件不替换，按原固件队列 ABI 对话（`os/gpu/gsp.rs:1-6`）。

这套自由的代价是工程锁定：GPU（GB202/RTX 5090）与固件版本全部 pin 死，bring-up 文档原话「arbitrary GPU/firmware replacement is not supported」（`docs/bring-up.md:46`）；换一块 GPU，要重新解析受影响的 catalogue 条目并重跑精确性门禁。

### 没有 CUDA，怎么跑 kernel：只用产物，不用运行时

运行时没有 libcuda，没有 CUDA runtime，也没有 CUDA context：kernel 到达 GPU 时已经是编译好的 cubin。CUDA 只出现在两个离线环节。capture 路径在 Linux 上跑生产引擎（SGLang、vLLM、Strata），把它们经 CUDA 提交的 pushbuffer 命令流（kernel launch、拷贝、信号量）录制成带补丁点的 Program 模板，运行时换数据重放。composition 路径在打包镜像时把 kernel 编译成 cubin。

加载和启动这些产物的代码同样自研：`os/gpu/cubin.rs:2-7` 是一个 SM120 cubin 加载器，直接解析 CUDA 的 ELF（`EM_CUDA`、`.nv.info` 属性，连 CUDA 13 SM120 的 1024 字节保留前缀都单独处理）；`os/gpu/launch.rs:2` 自己生成 Blackwell compute-B 的 QMD v5.0 启动描述符，注释原话「generated from launch arguments, not replayed」。

所以 CUDA 生态的产物（编译好的 kernel 二进制、生产引擎的命令流）被原样继承，CUDA 的运行时（libcuda、驱动栈、context、缓存分配器）被整段替换。kernel 本身仍然一个都不自己写：cuBLAS、Strata、SGLang、ggml 的生产二进制原样注册进来，capture 与 composition 两条路径产出同一种产物（`docs/design.md:158-160`）。这是整个项目里务实的一项设计：它不需要重新积累 kernel 生态。

### 目前支持的模型

模型目录目前有六个条目。Qwen3-0.6B 与 Qwen3-8B 是 BF16 基础模型；Qwen3Guard-Gen 0.6B 和 8B 是两个微调版；Qwen3.8-27B 用 NVFP4 量化和混合 Gated DeltaNet 注意力，带 MTP 投机解码；Qwen3.8-Flash-Next 是 IQ3_S 量化的 MoE，专家常驻 RAM。另有 Qwen4-35B-A3B（IQ4_XS 两分片）按 Flash 架构单独组装（`README.md:292-300`，`models/catalog/` 六个目录文件）。

---

## 四、为什么现在才可能

拆掉用户态边界这件事，exokernel 年代的人想过，unikernel 做过，为什么到 2026 年、在一块消费级显卡上成立了？仓库的故事文档给出三个前提，本文逐条对过，都成立。

第一，负载的语义是固定的。一个模型推理由一张固定算子图定义，权重和请求都是图上的数据。Image 在安装时校验一次即可信任；之后哪怕权重被污染，能改变的也只是那组固定算子算出的数字，坏模型损失的是输出质量，进不了内核状态（`docs/osdi/story.md:15-19`）。通用操作系统必须防御任意代码，这套边界在「唯一负载是一张已知计算图」的机器上失去了大部分存在理由。

第二，kernel 不需要自己写。生产二进制原样注册（第三节已述），CUDA 生态里十几年的 kernel 积累直接继承。自己写 kernel 的项目要同时打赢两条战线：OS 结构和算子实现；ModelOS 只打第一条。

第三，打补丁的路线已经被试过并关掉了。作者前作 [bpf-gpu-server](https://github.com/yunwei37/bpf-gpu-server) 用 eBPF 给 GPU 推理做传输路径：同一执行器下 BPF 与原生路径吞吐完全相同，原生执行器放宽容量后 P99 大幅优于 BPF，且把工作从用户态挪进系统态让 CPU 尾部恶化。仓库研究笔记的结论是「关闭该方向的有界性能搜索」（`docs/research/prior-work-bpf-gpu-server.md`）——传输层补丁没有收益，问题在宿主本身。负结果先于系统出现，这在这类项目里不多见。

设计上还有一个明确的参照：DeepSeek 开源的 [DSH（DeepSeek Harness）](https://github.com/deepseek-ai/deepseek-harness)，主张「万物皆插件」。ModelOS 把这套风格搬进内核：一次修改落在一个 Unit 里，agent 才分得清哪些东西能改（`README.md:147-160`）。

---

## 五、语义和控制权合在一起之后

抽象替换本身是手段，仓库真正想论证的是：语义和控制权合到一处之后，策略（policy）能做三件以前做不到的事。故事文档 §3.3 逐条对比了跑在 Linux 上的 vLLM、SGLang、Strata 的策略，本文把三点区别整理如下（`docs/osdi/story.md:55-74`）。

**能执行的动作变多。** 用户态引擎只能通过 CUDA 做事：拷贝、stream、按尺寸捕获的 graph。物理放置、GPU 页表、拷贝引擎调度、runlist 优先级与计算抢占、GPU 缺页、访问计数器，全在驱动手里，引擎的策略看得见用不上。ModelOS 把这些机制收归 OS，策略可以直接指挥：GPU 可重放缺页变成放置路径的入口，访问计数器用来分 KV 冷热，多个拷贝引擎与计算真正并行（仓库实测一组数据合跑 20.00 ms、分开合计 31.97 ms，`docs/osdi/story.md:85-101`）。

**执行一个决定的代价变低。** 传统引擎里很多策略被静态 graph 卡住：Strata 每种 token 数和布局要单独捕获一个 graph，准入受形状限制；改放置要和主机同步。在 ModelOS 里改放置是一个 `Move` Op 加一次页表写入，请求放哪一行是数据，不触发重新捕获。激活一个模型是一轮 Step：磁盘激活 1.19 s（vLLM sleep 同口径 1.55–1.69 s），RAM 内 park→wake 约 45 ms。

**作用范围是全局的。** 每个 server 进程只看得到自己；多模型共用一块 GPU 时，显存被驱动或 MPS/MIG 静态切开。ModelOS 看得到所有模型、所有请求和全部硬件状态，按边际收益统一分配：六模型混部的对比 receipts 就是这条策略的直接产物。

这套结构还有一个更长的用意。设计目标第一条写着「OS 级 RSI（递归自我改进）」：agent 在正在服务的机器上做实验，参数和策略代码可改、可撤销、可测量；主机端 116 次试验每次都恢复了全部 58 个值（`README.md:177`）。修改控制程序在内核外，用日志文件记录每一步 undo。OS 的形态本身是按「将被非人类迭代」设计的，这个视角在现有推理系统里找不到第二家。

仓库官方架构图画的就是这个循环的闭环：

![ModelOS 官方架构图：RSI 四阶段循环。Control Interface（Tuning API 与 Policy Loader）修改 16 个可插拔 Unit，GPU Boot 重放 NVIDIA 驱动启动，请求经轮询 NIC 与 owner core 到达 GPU，所有模型共享 VRAM 与 RAM；调参 agent 发请求、读结果、提议下一次修改；修改控制程序先记撤销、再应用、在实际流量上评估、保留或回退，并可替换整个 OS 镜像。前两个阶段在 ring 0，后两个在 ModelOS 之外](https://raw.githubusercontent.com/yunwei37/modelos/main/docs/architecture.svg)

---

## 六、谱系：这条路从哪里来

把 ModelOS 放进文献坐标，它旁边站着四类系统。仓库的研究线对每篇都做了原文核对（`docs/research/competitors.md`，标注了哪些数字是作者口径、哪些硬件未验证），下面引用的数字均为文献口径。

**OS 构造线**：exokernel（SOSP'95）把资源多路复用留在内核、策略放进应用库；unikernel 和 UKL 把应用搬近硬件，但应用仍是通用程序。

**dataplane 线**：IX、Caladan 这类系统为单个设备释放一条路径，收益证明了「边界有成本」，但只覆盖网络或存储。

**LLM serving 自带的 OS 机制**：vLLM 的 PagedAttention 是用户态虚存管理，SGLang 的 RadixCache 加 HiCache 是三层页缓存，vAttention（ASPLOS'25）直接用 CUDA VMM 给 KV 做连续虚存，Llumnix 做请求级迁移，Aegaeon（SOSP'25）把多模型复用做到 token 粒度（生产 GPU 从 1,192 台降到 213 台，负载口径未完全公开）。

**GPU 侧执行线**：PTask（SOSP'11）二十年前就做了 OS 管理的 GPU 数据流图；Mirage MPK（OSDI'26，见本文引用的仓内[精读](osdi2026/osdi2026-systems-review.md)）把持续批调度搬进 GPU 里的 mega-kernel；LithOS（SOSP'25）在驱动之上做内核级隔离与调度。

按这份矩阵的核对结果，ModelOS 的位置在两个「第一次」的交集上：第一次把模型语义和全部硬件控制权放进同一个执行环境；第一次用「换宿主」而不是「在宿主上改」来实现它。仓内两条研究线正好走在同一条路的前段：BaM 让 GPU 自己管理存储访问（[GPU 访问 SSD 研究地图](gpu_ssd_io/02_gpu-ssd-research-map.md)），MPK 把调度搬进 GPU。三件事连起来看，方向是一致的：GPU 从「被驱动的设备」变成「被操作系统直接管理的核心资源」，管理逻辑逐层下沉，直到 OS 和推理系统合成一个东西。

---

## 七、证据的边界：仓库自己怎么标注

这篇调研最省心的一点是仓库的诚实标注。`docs/osdi/eval-gaps.md` 是一份自查清单，第七条原话：「**The single-model floor is behind.** Every receipt so far trails Strata, vLLM and SGLang」（`docs/osdi/eval-gaps.md:46-48`）。README 亮点数字（小模型、固定输入场景）与论文目标场景（Flash 对 Strata、27B 的 agentic 全上下文流量）的差距，仓库没有混着讲。论文还在写：`paper/` 目录是空的，`docs/osdi/` 下全是规划文档，「十个数字」表里 Flash 冷启动、一卡两模型、OS 策略独占收益等多数格子还标着 no receipt（`docs/numbers.md:56-67`）。

核对中确认的口径差异，引用前需要对齐：

| 数字                        | 注意什么                                                                                                                                              |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| 短请求 2.28 ms              | 2026-11-06 历史 receipt；当前树复测 3.83 ms，仍快于 SGLang 的 5.48 ms                                                                                 |
| 27B 首 token 56 ms          | 11-22 批准口径；当前树 61 ms 以上，仓库自己记着「still slower than the approved 56ms」                                                                |
| 冷启动 4.95 s               | guest 恢复到首 token；含 QEMU 启动全程 8.8 s。同表另一组 7.00 s 是更旧 receipt 的 QEMU 口径                                                           |
| 「park 后 1.19 s 重新可用」 | 是卸载后从磁盘激活；RAM 内 park→wake 约 45 ms。两个口径混用会高估或低估                                                                               |
| 长上下文 48K                | 五条分层请求完成四条的 p50；156K 超时零输出；262,144 是配置容量不是实测能力；输出文本未验证正确性                                                     |
| 六模型混部 1,346            | 完成数口径（另一轮 SLO 口径是 1,204 对 1,042）；且是小模型组合，大模型混部实测远低于计划（count-6 完成 3/23 个激活目标，`docs/design-status.md:586`） |

功能边界还有三处。训练只有对象和接口：`docs/design-status.md:26` 明确写着「no end-to-end forward/backward/optimizer serving workload; do not describe it as implemented training」。隔离和多租户排在路线图最后。Flash（MoE）的组合执行路径还在开发，且 11-25 之后单 token 延迟一度从 25.4 ms 涨到 383 ms 以上（`docs/todo.md` 记录）。

还有一处仓库内部矛盾要单独说。顶层 `README.md:373-376` 写「工具调用、结构化输出和其他采样值返回 400」，但仓库自己的 API 文档（`os/server/README.md:362-374`）与实现（`os/server/text/src/lib.rs:333` 解析 tool_calls、`os/engine/sampling.rs:11-30` 实现带 seed 的非贪心采样）显示：function 工具声明与解析已支持，thinking 可通过 `chat_template_kwargs.enable_thinking` 开启，采样默认贪心但支持非贪心，仍被拒绝的只有结构化输出和 legacy `function_call`。本文以 API 文档为准。

一个两个月大的项目 README 落后于自己的 API 文档，本身是开发速度的证据。

---

## 总评

**判断一：负载特化操作系统的性能空间是真实的，而且收益来源可拆。** 批吞吐、冷启动、多模型密度上的倍数级优势，来自三件可解释的事：显存预算从驱动和分配器手里回到 OS（31.44 对 28.85 GiB）、数据路径收进一个核、物理布局与 GPU 状态直接可控。这些收益机制每一件都能对应到删除的抽象，因此有理由相信它们在别的硬件上会以类似方式再现，前提是有人重做一遍工程。

**判断二：「以 GPU 为中心的操作系统」要拆成两条路线读。** 演化路线留在 Linux 上，把 GPU 状态管理逐层下沉：vAttention 用 CUDA VMM、LithOS 在驱动上做调度、eBPF 系工作给驱动挂钩子。革命路线以 ModelOS 为代表，直接换宿主。数据中心的多租户、安全合规和存量生态决定了演化路线在短期内是落地主力；革命路线先吃的是「一台机器一个负载」的场景：推理一体机、本地推理盒子、专用推理实例。两条路线不互斥，前者在给后者探路。

**判断三：给革命路线加码的两个变量，恰好是这个项目押注的方向。** 一是 agent 负载：多模型共存、快速切换、冷启动从边缘指标变成一等指标，ModelOS 的强项正是这一组。二是 RSI：当优化实验主要由 agent 执行，「OS 可编程、每次修改可撤销」从工程偏好变成硬需求。ModelOS 长期价值可能在 OS 形态设计（Unit 插件、统一调参、可撤销试验、运行中换镜像）而不在几个基准数字；这套形态设计对任何路线的从业者都有参考价值。

折扣清单：

- 全部数字为作者自测，无第三方复现；硬件与模型面窄，单块 RTX 5090、Qwen 系为主
- 论文还在写，目标场景落后于基线（仓库自查）；训练、隔离、MoE 组合路径未完成
- 二手文献数字转引自仓库研究笔记，未回原文核对

仓库迭代极快，引用数字前建议对照 `docs/design-status.md` 的最新自查。

---

## 源文件索引

| 文件                                                                                | 关键内容                                                         | 本文引用点                                                                                                               |
| ----------------------------------------------------------------------------------- | ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `README.md`                                                                         | 项目总览、亮点数字、快速开始、状态                               | 33-62（亮点）、120-136（工作原理）、169-206（运行中修改）、292-300（模型表）、373-376（API 限制旧表述）、419-440（状态） |
| `README.zh-CN.md`                                                                   | 中文版 README，术语以它为准                                      | 全篇术语                                                                                                                 |
| `docs/design.md`                                                                    | 设计文档：论题、抽象表、框架、工程形式                           | 47-56（无 Linux）、64-73（抽象对照）、75-105（对象与运行）、138-141（内存）、158-160（kernel）                           |
| `docs/osdi/story.md`                                                                | 论文故事：论题、policy 三点区别、机制表                          | 15-19（边界为何可去）、42-44（三句话论证）、55-74（三点区别）、85-101（机制表）                                          |
| `docs/osdi/eval-gaps.md`                                                            | 评估自查清单                                                     | 46-48（single-model floor）                                                                                              |
| `docs/numbers.md`                                                                   | 论文十个数字与 receipts、agentic 流量方法                        | 22-43（流量回放）、56-67（十数表）、76-88（receipt 归属）                                                                |
| `docs/design-status.md`                                                             | 设计落地的逐条自查                                               | 26（训练未实现）、576-586（数字口径链）、586（大模型混部）                                                               |
| `docs/osdi/experiments.md`                                                          | RQ1-RQ5 实验设计                                                 | 63-118（五问）、164（KVM 限制）                                                                                          |
| `docs/research/competitors.md`                                                      | 竞品与先例矩阵（一手来源核对）                                   | 全篇谱系数字                                                                                                             |
| `docs/research/prior-work-bpf-gpu-server.md`                                        | 作者前作负结果分析                                               | 结论段                                                                                                                   |
| `os/lib.rs`                                                                         | 16 个 Unit 注册表                                                | 16-33                                                                                                                    |
| `os/engine/owner_loop.rs` / `os/engine/worker.rs`                                   | owner 循环与 worker 核                                           | 24 / 1-4                                                                                                                 |
| `os/gpu/bootstrap.rs` / `os/gpu/rm.rs` / `os/gpu/gsp.rs`                            | GPU 启动重放、RM 命令、GSP 固件                                  | 1-5 / 8-11 / 1-6                                                                                                         |
| `os/gpu/channel.rs` / `page_tables.rs` / `dma.rs` / `fault_buffer.rs` / `access.rs` | 运行时 GPU 管理：GPFIFO 与门铃、页表、CAB5 拷贝、缺页/访问计数环 | 23-32 / 20-26 / 2 / 2 / 2                                                                                                |
| `os/gpu/cubin.rs` / `os/gpu/launch.rs`                                              | CUDA cubin 加载与 QMD 启动描述符                                 | 2-7 / 2                                                                                                                  |
| `docs/bring-up.md`                                                                  | GPU 启动录制：九 phase、1,640,374 步、固件 615.78.08             | 九 phase 表、46                                                                                                          |
| `os/memory/mod.rs`                                                                  | 三级内存与 Move                                                  | 1-8                                                                                                                      |
| `os/engine/training.rs`                                                             | 训练对象接口                                                     | 2-4                                                                                                                      |
| `os/platform/replace.rs` / `os/platform/README.md`                                  | 镜像替换与撤销                                                   | 88-101                                                                                                                   |
| `os/server/README.md` / `os/engine/sampling.rs`                                     | API 能力与采样实现                                               | 362-374 / 11-30                                                                                                          |
| `AGENTS.md`                                                                         | operator/coordinator/lane 开发规则                               | 开发方式                                                                                                                 |

---

## 参考资料

- [yunwei37/modelos](https://github.com/yunwei37/modelos)：项目仓库；[中文 README](https://github.com/yunwei37/modelos/blob/main/README.zh-CN.md)；[设计文档](https://github.com/yunwei37/modelos/blob/main/docs/design.md)
- [bpf-gpu-server](https://github.com/yunwei37/bpf-gpu-server)：作者前作，eBPF GPU 推理路径，负结果收尾
- [deepseek-ai/deepseek-harness（DSH）](https://github.com/deepseek-ai/deepseek-harness)：插件化 agent harness，「万物皆插件」参照
- [李博杰对 asm-llm-os 与 ModelOS 的点评线程](https://x.com/bojie_li/status/2126651563183632858)（2026-11-28）：asm-llm-os 数字为该帖转述口径
- [云微（yunwei37）](https://x.com/yunwei37)：作者主页
- 谱系文献（数字为文献口径，转引自仓库研究笔记）：[Exokernel (SOSP'95)](https://pdos.csail.mit.edu/6.828/2008/readings/engler95exokernel.pdf)、[vLLM](https://arxiv.org/abs/2309.06180)、[SGLang](https://arxiv.org/abs/2312.07104)、[vAttention (ASPLOS'25)](https://apanwariisc.github.io/publications/asplos-2025-vattention/vattention-asplos25.pdf)、[Aegaeon (SOSP'25)](https://ennanzhai.github.io/pub/sosp25-aegaeon.pdf)、[Llumnix (OSDI'24)](https://www.usenix.org/system/files/osdi24-sun-biao.pdf)、[Mirage MPK (OSDI'26)](https://arxiv.org/html/2512.22219v2)、[LithOS (SOSP'25)](https://www.cs.cmu.edu/~dskarlat/publications/lithos_sosp25.pdf)、[PTask (SOSP'11)](https://baishakhir.github.io/uploads/sosp11rossbach-ptask.pdf)

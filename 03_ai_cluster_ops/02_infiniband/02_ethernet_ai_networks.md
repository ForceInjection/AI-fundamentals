# 以太网 AI 网络：UEC 1.1、Spectrum-X 与 Scale-up 的三条路线

> **元信息**：2026-12-02 成文。事实核对基于三方公开资料：UEC 官网 1.1 发布页（ultraethernet.org，2026-10-12 更新）、NVIDIA 新闻稿与开发者博客（Spectrum-XGS / Spectrum-6 / ConnectX-9，厂商口径）、Broadcom Tomahawk 6 / Tomahawk Ultra / SUE 产品页（厂商口径）。本机无以太网 AI fabric 环境，全部内容为公开资料整理，未做实测；引用性能数字时注意均为厂商或标准组织口径。

[InfiniBand 理论文档](01_ib_network_theory.md)讲的是一条已经跑了二十多年的路：专用协议、专用硬件、链路级无损。这条路线的统治地位在 2025 年之后遇到了真正的对手，对手不是另一张专用网络，而是以太网本身。UEC 1.1 于 2026 年 10 月发布，NVIDIA 的 Spectrum-XGS 把以太网 fabric 拼成了跨数据中心的「AI 超级工厂」，Broadcom 用 Tomahawk 6 把 scale-up 也拉进了以太网。本文与 IB 理论文互为姊妹篇：那边讲专用路线怎么运维，这篇讲以太网路线的三股势力各自走到了哪一步，以及运维视角要准备什么。

## 一、为什么现在要谈以太网：三条路线的格局

AI 集群网络当前分裂成三条技术路线，它们对同一个问题（怎么让几千张 GPU 之间无损、低延迟、高带宽地搬 tensor）给出了不同答案：

| 路线          | 代表                             | 无损机制                                            | 开放程度                        | 典型部署                      |
| ------------- | -------------------------------- | --------------------------------------------------- | ------------------------------- | ----------------------------- |
| InfiniBand    | NVIDIA Quantum-2/X800            | 链路级信用流控（协议自带）                          | NVIDIA 一家供应                 | 传统 HPC 与大模型训练集群     |
| NVIDIA 以太网 | Spectrum-X / Spectrum-XGS        | 自适应路由 + 包级调度（私有，交换机与网卡配对生效） | NVIDIA 一家定义，以太网底座     | xAI Colossus 等新一代 AI 工厂 |
| 开放以太网    | UEC 规范 + Broadcom Tomahawk/SUE | 标准 CSIG 拥塞信号 + 可编程拥塞管理                 | UEC 100+ 成员，Linux 基金会托管 | 规范落地初期，生态建设中      |

三条路线的底层以太网帧格式只有开放路线在坚持「与标准以太网线上互通」：UEC 1.1 的 scale-up 优化明确保留了完整 IP 路由能力，而 IB 是独立协议栈，Spectrum-X 的部分能力（包重排、参数分配）需要 Spectrum 交换机与 ConnectX 网卡成对启用。选哪条路，运维手册会完全不同。

## 二、UEC 1.1：开放路线走到哪了

UEC（Ultra Ethernet Consortium）由 Linux 基金会托管，成员超过 100 家。1.0 规范 2025 年 6 月发布，定义了 UET（Ultra Ethernet Transport）这个核心传输；1.0.2 为维护修订（2026-01-28）；**1.1 于 2026 年 10 月发布**，增量集中在四个方向：

### 2.1 Scale-up：把以太网推进机柜内部

1.1 之前，UEC 管的是 scale-out（机柜之间）。1.1 新增了 scale-up 优化组，目标是以太网也能干 NVLink 的活：

- **小包效率**：缩短帧间隙（最多省 11 个 idle 字节）。scale-up 流量以小包为主，帧间隙的开销占比远高于 scale-out。
- **统一转发头（UFH）**：相比传统 IP 包头省 20 字节，同时保留完整 IP 路由能力与标准以太网的线上互通。这是与「另起炉灶的私有 scale-up 协议」最本质的区别。
- **Unified Local profile**：一套简化传输，支持 write / read / atomic 三类操作，对标 NVLink / RDMA 的单边语义。

### 2.2 UET Verbs：给存量应用留门

1.1 为 AI Base profile 提供了 UE 的 Verbs 映射（UET Verbs），配合跨逻辑服务与同步组的弹性内存映射（复制有序完成语义）。用途很直接：已有 RDMA Verbs 应用迁移到 UET 时，代码改动量可以压下来。

### 2.3 在网集合通信（INC）

交换机参与集合通信：1 GB 的 all-reduce 中端点只需发出 1 GB（而非 2 GB），规范口径是集合通信最高 2 倍提速，小消息集合的延迟也下降。这与 NVIDIA 的 SHARP（IB 侧）和 NVLS（NVSwitch 侧）是同一思想在以太网上的标准化版本。

### 2.4 拥塞控制：从「交换机配置」走向「NIC 代码」

这是 1.1 对运维影响最深远的一块：

- **CSIG**（Congestion Signaling）：4 或 8 字节的 Layer-2 带内遥测标签，由 NSCC 与 RCCC 两类算法消费。相比传统 ECN（改 IP 头 + 交换机队列阈值），CSIG 把拥塞信号做成了标准化的带内通道。
- **PCM**（Programmable Congestion Management）：一套标准化 API，允许把自定义的拥塞控制与负载均衡算法编译到 NIC 上运行。

UEC 同时与 OCP 合作（把 1.1 的 scale-up 技术带入下一版 ESUN 规范，并通过 SUE-T 扩展端点支持）、与 IEEE 合作（推动 CSIG 标准化）。规范原文的表述是：新一代 AI 与 HPC 部署已经在采用 1.0 的大量技术。

## 三、NVIDIA 路线：Spectrum-X 从 scale-out 走到 scale-across

NVIDIA 的以太网路线不参与 UEC 标准化，走的是交换机与网卡成对优化的私有路线，两年里把覆盖范围从机柜内推到了数据中心之间：

- **Spectrum-X 平台**：自适应路由 + 遥测驱动的包调度，能力只在 Spectrum 交换机与 ConnectX SuperNIC 配对时完整生效。按 NVIDIA 官方口径，Multiplane 两级架构可扩展到 512,000 个 GPU。
- **Spectrum-6 芯片与新一代交换机**：SN6810（102.4T）与 SN6800（409.6T），配合 ConnectX-9 SuperNIC：单口 800G（ConnectX-8 需要 400G×2 才能凑出），整卡吞吐最高 1.6 Tb/s（厂商口径）。
- **Spectrum-XGS scale-across**（2025 年 10 月发布）：在 scale-up / scale-out 之外新增的第三层，把跨城市、跨国家的多个数据中心连成一个「Giga-Scale AI Super-Factory」，核心是跨站点的拥塞控制与 isolation 策略调整。

对运维的含义：Spectrum-X 把大量「手工调优」变成了「平台自动」，代价是必须留在 NVIDIA 的整机生态里：交换机、网卡、驱动、固件全部成套。

## 四、Broadcom 路线：SUE 与 Tomahawk 系

Broadcom 的答案是用现有以太网芯片的规模效应做 scale-up：

- **Tomahawk 6**（BCM78910 系列）：102.4 Tb/s 交换容量，宣称支撑最多 512 个 XPU 的 scale-up 集群。
- **Tomahawk Ultra**：面向紧耦合低延迟 scale-up/HPC 场景的另一颗交换芯片，与 AMD Instinct GPU + EPYC CPU 组成标准以太网 scale-up fabric。
- **SUE**（Scale-Up Ethernet）：Broadcom 定义的 scale-up 以太网协议族，立场是「用以太网存量投入替代新建协议」。

与 UEC 的关系值得注意：SUE 是 Broadcom 的私有协议族，但 UEC 1.1 通过 SUE-T 与 OCP ESUN 的协作给出了融合路径，以太网阵营内部走向「分层开放」：物理层与转发互通，协议细节允许各家竞争。

## 五、运维视角：RoCE 数据中心要调什么

IB 集群里「无损」是协议自带的：链路级信用流控由硬件处理，运维只管链路 up 不 up。以太网默认是有损的，RoCE 要做到无损，以下参数每一项都要人工保证全网一致：

| 配置项          | 作用                               | 典型值                                                   |
| --------------- | ---------------------------------- | -------------------------------------------------------- |
| PFC（802.1Qbb） | 无损队列的逐跳优先级流控，防丢包   | 按 DSCP/PCP 映射 no-drop 队列；全网络 PFC 风暴防护要评估 |
| ECN             | 交换机在队列超限时打标记，网卡降速 | 阈值与 marking 概率需按集群规模实测调整                  |
| DSCP trust      | 交换机信任入口 DSCP 而非 PCP       | 全网统一                                                 |
| 头阻塞隔离      | 同队列多流量类型互相拖累           | AI 流量独占 no-drop 队列                                 |

这套配置的痛点是「全网一致」：一台交换机漏配 PFC，对应队列就会丢包，RDMA 退化为重传，训练只表现为「莫名变慢」。这和 IB 文里「IB 出问题往往不是报错」的判断同源，但调优面大得多。

UEC 1.1 的 CSIG/PCM 如果按规范落地，改变的正是这一层：拥塞信号标准化（不再依赖各厂商的 ECN 私有阈值语义）、拥塞控制可编程（算法进 NIC 而不是交换机配置）。规范与产品化之间有一段距离，值得按季度跟踪 UEC 与 OCP 的落地公告，但方向是明确的：**以太网 AI 网络的运维负担会从「全网手工一致性」向「NIC 内标准化算法」转移。**

## 六、三条路线怎么选

| 你的处境                        | 更可能的选择                    | 理由                                         |
| ------------------------------- | ------------------------------- | -------------------------------------------- |
| 已有 IB 集群与运维团队          | 继续 IB（NDR/XDR 升级）         | 存量工具链与技能栈直接复用                   |
| 新建 NVIDIA 全栈 GPU 集群       | Spectrum-X / XGS                | 与 GPU 生态成套，自动调优换生态锁定          |
| 多厂商 GPU（AMD/自研 ASIC）混部 | UEC 路线以太网                  | 开放标准是混部的前提                         |
| 跨数据中心训练                  | Spectrum-XGS 或标准以太网 + UEC | scale-across 是以太网的天然优势（IP 可路由） |

一个务实的判断方法：问「这个集群里有没有非 NVIDIA 的加速器」。有，以太网路线（UEC/SUE）几乎是必选；没有，IB 与 Spectrum-X 之间的选择更多是采购与生态偏好问题，两条路线的运维团队技能栈并不通用。

## 七、跟踪建议

- UEC 官网按季度看规范与落地公告（1.1 之后关注 ESUN / SUE-T 与 IEEE CSIG 进展）。
- NVIDIA 侧跟踪 Spectrum-6 / ConnectX-9 的正式出货与 Mission Control 文档。
- RoCE 存量集群先把 PFC/ECN 全网一致性的巡检脚本化（可复用本目录 [IB 健康检查](health/) 的框架改造成以太网版），这条无论 UEC 何时落地都值得做。

## 参考资料

- [UEC Releases Specification 1.1](https://ultraethernet.org/ultra-ethernet-consortium-releases-specification-1-1-advancing-ai-and-hpc-networking)（2026-10）· [UEC 1.0 发布公告](https://ultraethernet.org/ultra-ethernet-consortium-uec-launches-specification-1-0-transforming-ethernet-for-ai-and-hpc-at-scale) · [UE Specification v1.0.2（PDF，2026-01-28）](https://ultraethernet.org/wp-content/uploads/sites/20/2026/01/UE-Specification-1.0.2-1.pdf)
- [NVIDIA Introduces Spectrum-XGS Ethernet](https://nvidianews.nvidia.com/news/nvidia-introduces-spectrum-xgs-ethernet-to-connect-distributed-data-centers-into-giga-scale-ai-super-factories) · [Scale-Across Networking 开发者博客](https://developer.nvidia.com/blog/how-to-connect-distributed-data-centers-into-large-ai-factories-with-scale-across-networking/) · [Spectrum-X 平台页](https://www.nvidia.com/en-us/networking/spectrumx)
- [Broadcom Tomahawk 6（BCM78910）产品页](https://www.broadcom.com/products/ethernet-connectivity/switching/strataxgs/bcm78910-series) · [Broadcom Networking for AI 媒体资料](https://www.broadcom.com/company/news/resources/media-kits/networking-for-ai-ethernet-scale-up-scale-out-2025)
- 姊妹篇：[InfiniBand 网络理论与实践](01_ib_network_theory.md)

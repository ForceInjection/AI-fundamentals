# MiniMax M4 技术报告精读报告

> 来源：papers/minimax-m4-technical-report.pdf（本目录 papers/，78 页 PDF）；公众号发布文《MiniMax M4: 算力约束下的智能前沿》（mp.weixin.qq.com/s/W7QO62j4ltKKipv5VIgD9w，2026-12-04 抓取）。技术报告 GitHub 仓库 MiniMax-AI/MiniMax-M4（截至 2026-12-04：8 commits，权重未开源，README 仅言 "We will release the weights soon"）。核对方式：pdftotext 全文抽取逐条对照，引用标报告节号（§）与印刷页码（p.X）；公式与图表数字存在文本抽取错位风险，关键数字均经正文两处以上交叉。报告数字一律为厂商自报口径，第三方数据仅 SemiAnalysis InferenceX 一处。公众号文与报告的口径差异集中在 §九。本文注 = 本文推断/点评；未核实 = 报告或公开渠道查不到支撑。

## 一、速览

- 完整标题：MiniMax-M4: Scaling Model Intelligence Under Compute Constraints（p.1）
- 发布形态：技术报告已公开（PDF 在仓库 docs/ 下）；权重未开源，「未来几周」完成内部及第三方安全评测后开放（公众号口径）；截至 2026-12-04 仓库无模型代码与配置文件
- 一句话定位：2.74T 总参、66B 激活的 MoE 原生多模态模型，为 HBM 受限的国产芯片反向定制注意力与 KV 存储栈——把 decode 路径的 KV Cache 一级存储从 HBM 挪到 SSD
- 开源/集成情况：权重未放出，无推理框架接入信息；报告自述的整套栈（MSA2 kernel、独立索引器组、MFlashKV、FP8/FP4 QAT）均为定制组件，第三方复现门槛极高（本文注）

模型结构参数（§4.2，p.27）：

| 项          | 值                                                                                                               |
| ----------- | ---------------------------------------------------------------------------------------------------------------- |
| hidden size | 7,168                                                                                                            |
| 层数        | 68（前 4 层 dense FFN，其余 MoE；全部 68 层注意力均为 MSA2）                                                     |
| 注意力      | 128 query 头共享 1 个 KV 头，head dim 256；每 token 每层缓存一个 256 维共享向量                                  |
| 稀疏选块    | 块 16 token，每 query 选 128 块（预算 2,048 token；1M 上下文选择率约 0.2%）                                      |
| 索引分支    | 16 索引 query 头 + 1 索引 key 头（d_I=128），索引键 4 连压缩；lookahead m=2（前 2 层无 lookahead）               |
| MoE         | 384 路由专家 + 1 共享专家，top-4；专家 FFN 中间维 5,120                                                          |
| 视觉编码    | MiniMax ViT（ViT-H 骨干，631M 参数，32 层，3D RoPE）                                                             |
| 投机解码    | MTP 模块（与主模型联合训练）后换 5 层 dense DSpark draft（1M 长训练阶段起联合训练，梯度不回传主干，§2.4.3 p.11） |
| 位置编码    | 统一 1D 位置 + 部分 RoPE；YaRN 外推（不做 attention temperature 缩放——选块数不随长度增长，§2.4.4）               |
| 优化器      | Muon（矩阵参数）+ AdamW（其余）；WSD 调度，峰值 LR 2e-5，weight decay 0.1                                        |

## 二、问题与动机

报告的起点不是「更大」，是「在什么硬件上继续扩大」（§1，p.2-3）：目标算力池横跨多种国产芯片，其中昇腾 950DT 的 HBM 容量/带宽约为 GB300 的 50%、FP4 峰值算力只有 13%。三个设计理念为公众号表述（跨芯片可跑以累积算力；模型-系统协同压榨单芯片；推理效率与训练效率同权重）；报告 §1 未列条目，仅以「deep model–system codesign」「把训练与推理推到功耗墙」的表述呼应，且全文无「RL 与评测占 30-40%」之数——报告自己的算力口径是中训练 20%、RL 21%（§1 p.3，详见 §六与 §九第 12 行）。

由此推出全文主线：HBM 容量是首要约束 → KV 必须变小（MSA2）→ KV 剩余部分必须搬出 HBM（MFlashKV）→ 搬运可隐藏的前提是访问模式可预测（lookahead 索引）。本文注：这条因果链每一环的参数都能从上一环推出，自洽度是本报告最值得学的地方。

## 三、核心机制一：MSA2 稀疏注意力（§2.1 p.4-7，§3.1 p.11-13）

### 3.1 设计链逐层推演

MSA2 保留双分支范式：轻量索引分支按块给因果上下文打分选块，主分支对选中 token 做精确 softmax 注意力。四个架构改进及各自的硬件理由：

1. **共享 KV 的 MQA（G=128）**。算术强度近似式 `I ≈ 2G(d_k+d_v)/s_KV`：每份 KV 读摊到的矩阵计算随 G 线性增长；同位置 query 头共享选块，128 头打包进 score 矩阵行方向同时满足 MMA tile 形状。KV 足迹相对上代 MSA 降 4×（§2.1 p.5；G=128 的 roofline 论证见 §3.1 p.11）。
2. **head dim 256**。低精度 MMA 让矩阵算力增速超过 SFU（指数单元）吞吐，瓶颈向 softmax 移动；每指数摊到的矩阵计算 = 2(d_k+d_v)，增大 head dim 不增加指数次数；但 backward 的片上缓冲随之膨胀会迫使 tile 变小，256 是平衡点（§3.1 p.12-13）。
3. **块 16、选 128（预算 2,048）**。MQA 把算术强度与块大小解耦后，从 MSA 的 128×16（大块少选）改为 16×128（小块多选），选择粒度细 8×。不细到 token 级的三个理由：候选池与索引位宽收紧（1M 上下文 65,536 块，块 ID 塞 16 bit；TopK 把保序 16-bit 分数与块 ID 打包成 32-bit key 做原生比较，p.13）；选块连续、对齐硬件搬运粒度；FP8 KV 下每块恰好一个 4 KiB SSD 页，零读放大（p.13）。
4. **rotary-free V（§2.1 p.5）**。V 复用完整旋转 K 会把绝对位置带进输出；DeepSeek V4 的 VO-RoPE 反转抵消只在精确算术下成立，BF16/FP8 中间存储时旋转对内离群通道产生不可逆舍入，自注意位置（j=i）的尾 token 梯度相对误差最重。M4 让 V 只取 192 个非旋转维，K 保留完整 256 维，不做逆旋转。
5. **索引器（16 头、d_I=128、键 4 连压缩）**。全上下文索引计算二次方增长，故对每 16-token 块的 4 个连续索引键做学习池化压缩（每块剩 4 个压缩键），索引计算与键缓存各降 4×；主分支仍对未压缩 KV 做注意力（§2.1 p.5-6）。
6. **lookahead m=2（§2.1 p.7）**。第 n 层选块在第 n−2 层算（取其注意力后、MoE 前的隐状态），留出两个 MoE 块 + 一个注意力块的调度窗口：索引计算与 expert 通信重叠、SSD 预取藏进前序计算。索引分支训练时从主干 detach，KL 损失对齐其负责的 8 个 query 头的平均注意力分布（16 索引头每组管 128/16=8 个 query 头）。

### 3.2 训练侧的注意力

QAT 从 1M 中训练阶段开始贯穿 SFT 与 RL，训练前向、RL rollout、部署推理共用同一量化方案（§2.4.2 p.10）：稀疏注意力 QKV 用无 block scale 的 FP8 E4M3；索引器 query/key 走 block-scaled FP4、反量化值做 BF16 打分（训练时暴露选块量化误差）；反向用去量化操作数跑 BF16 GEMM，V 梯度从重算分数与 log-sum-exp 重构前向舍入状态（forward-backward 精度匹配）。共享 KV 还把 K/V 梯度原子累加合并为单张量片上合并后单次原子写，原子流量降为 d_k/(d_k+d_v)（§3.1 p.14）。

### 3.3 kernel 收益与同行对比

相对上代 MSA 的注意力 kernel TFLOP/s（Figure 6，p.13；仅注意力 kernel，不含索引器与 TopK；各方法用各自原生头配置）：BF16 前向 3.98×、BF16 反向 1.54×、FP8 prefill 4.48×、FP8 decode 8.00×。同图对比 QSA、GLM DSA、DeepSeek-V4-Pro CSA，四个工况 MSA2 全部领先。本文注：公众号把 4.48×/8× 称为「Prefilling 和 Decoding 吞吐」，报告口径是 kernel 级 TFLOP/s，引用时应降级措辞；对比也非同配置受控实验。

## 四、核心机制二：MFlashKV（§3.3.2，p.21-22）

### 4.1 机制

SSD-backed 配置下完整 KV 历史放本地/远程 SSD，HBM 只留：活跃会话的压缩索引、钉住的 sink/local 块、缓存的历史 KV 热块。三个构件：

- **缓存规划与提前取数**：用 lookahead 产出的真实选块清单提前规划——请求内逐层去重选块、解析缓存命中、为缺失块预留 HBM 槽位；prefill 阶段的选块预热 decode 缓存以降低初始 miss；4 KiB 页对齐布局作为读与缓存分配的公共单元；预留槽位保护到注意力最后一次使用。注意力等全部选块就绪才启动，读慢只造成等待、不改变模型选块。
- **GPU 驱动异步 I/O**：提交 kernel 发出批量读后即返回（无常驻轮询 kernel），消费注意力执行前由独立完成 kernel 校验完成状态并建立数据可见性；本地与远程 SSD 端点均无逐 I/O 的 CPU 处理。
- **与计算的重叠窗口**：m=2 lookahead 使索引计算、I/O 提交、SSD 读全部落进前序层计算窗口。

### 4.2 与 memory-tiering 系列的对照（本文注）

既有笔记系列（`../kv_cache/04_memory_tiering/`，Strata/DirectKV/NEO/eLLM/FlatCake）走的是系统侧路线：在访问模式不可预测的前提下，用 GPU-assisted I/O、大块传输、cache-aware 调度把损失压低。MFlashKV 是模型侧路线：MSA2 的块级稀疏 + 两层提前索引使「下一步要读哪些页」提前两层确定，SSD 随机读从不可规划的开销变成可预取的确定性工作集。两条路线的分工：系统侧方案对任意模型生效、是推理框架的通用能力；模型侧方案收益更大（SSD 成一级 KV 存储、HBM 只留索引与热块）但要求模型结构、索引训练、页布局、I/O 引擎四位一体。本文注：这也是对 vLLM 三代 offloading（OffloadingConnector/tiering，见 `09_inference_system` 目录）的提醒——通用 offload 的访问不可预测性是模型结构给定的，框架侧只能缓解。

## 五、部署栈其余部分（§3.3）

| 优化                | 机制                                                                                          | 报告口径收益                       |
| ------------------- | --------------------------------------------------------------------------------------------- | ---------------------------------- |
| 投机 online softmax | TopK 按分数降序发块，首块几乎必含真最大值，先按参考值累积非归一化权重，假设失效才回退全量更新 | kernel 提速约 10%（§3.3.1 p.20）   |
| 索引器独立放置      | 超节点内通信已快到 overlap 无意义，索引器拆到独立设备组与主模型并行                           | 端到端延迟约 −10%，吞吐约 −2%（§3.3.1 p.20） |
| TP GEMM 融合        | QK GEMM 融合 RMSNorm/RoPE/FP8 量化/KV 写入，O GEMM 融合 reduce-scatter，消中间往返            | 端到端延迟约 −8%（§3.3.1 p.20-21） |
| AFD 注意力-FFN 分离 | 非超节点设备上 attention 小微批喂大专家批，微批流水连接两池                                   | 提升并发 decode 吞吐（§3.3.3）     |
| 功耗感知调优        | 接受硬件节流优于限资源/串行；能量中心调优换后继算子频率                                       | 多层 prefill 约 −6%（§3.3.4）      |
| Fast MegaEngine     | 小批量 decode 的持久内核链，rank0 独占索引分支（§3.3.5，见 5.3）                              | 未给出端到端对比数字               |

### 5.1 AFD：非对称饱和建模（§3.3.3，p.22-23）

attention 与 MoE 的高效工作点不同：前者 memory-bound、后者 batch 越大越划算，同池部署使二者 batch 与并行配置耦合。AFD 把两者拆成独立 GPU 池，微批流水连接，小 attention 微批喂大专家批。报告给了专家算术强度模型：`I_ffn(n_e) = 6hf·n_e / (3β₄hf + c·n_e)`，半饱和点 `n_{1/2} = 3β₄hf/c`（h=7,168、f=5,120、β₄ 为 FP4 每元素字节；公式 19）；`n_e ≪ n_{1/2}` 时专家权重流量主导。Figure 12 的推论（解析模型非实测）：加大 EP 宽度降低 FFN-通信交叉负载、缩短段时间，但三档 EP 宽度的 combine crossover 相同——**更宽 EP 不提高每专家 token 上限**，收益只在时间维度。

### 5.2 功耗外部性（§3.3.4，p.23-24）

消内存停顿与流水气泡后，持续 prefill 先撞功耗墙再撞算力 roofline，隔离算子延迟不再可加。现象：计算密集的 QKV/O 投影从第一层就跑在受限频率，中等强度的 MSA2 注意力与 MoE grouped GEMM 从 boost 频率逐层下滑；微基准归因于两级功耗管理（快保护机制 + 慢自适应控制），频率状态跨算子共享——重算子给后继算子留下降频状态，报告称之为流水线的「功耗外部性」。多层 prefill 消融：把投影换成时长匹配的占位张量计算（维持功耗约束下的活动），未改动的下游算子反而提速约 10%，超过完全绕过投影的收益——塑造 kernel 的功耗形状比删掉它的工作更能惠及后继。

三条编程准则：① 接受硬件节流而不是躲——`P_dyn ∝ f^κ`、`E_op ∝ f^(κ−1)`（κ>2），限资源或串行化虽消掉功耗墙上的运算，却使受限 kernel 自身延迟 +60–150%，实测纯亏；② 能量中心调优：对频率不敏感、功耗受限的投影降 `E_op`（tile 排序、布局变换、协同复用降片外流量），attention 输出投影省下的功耗经硬件调频转化为后继 MSA2/MoE 的更高频率，多层 prefill 延迟约 −6%（过半收益来自下游算子）；③ 流水级功耗预算与评测：通信在关键路径时刻意压低并发计算流的资源占用换频率余量；候选 kernel 在整段或端到端口径下评测、ABBA 顺序交错以抵热漂移与频率历史。

### 5.3 Fast MegaEngine：小批量 decode 的持久内核链（§3.3.5，Figure 13，p.23-25）

单请求（B=1）decode 的极端延迟优化：每计算单元一个 workgroup 的持久 kernel；第 2 层起每层每 GPU 两个持久 kernel，靠早期 launch 链接。三个构件：rank0 独占索引分支（持全部 68 层的索引投影与压缩索引缓存，在 layer n 的 kernel 内算 layer n+1 的选块——输入 `x'_{n−1}` 在 layer n−1 的 MoE kernel 完成即定型；精确 top-128 选择跑在没有路由专家工作的 MoE workgroup 上）；块 ID 以 epoch-tag 记录推入各 rank 的 layer n+1 arena，注意力 kernel 的生产者线程组发现 ID 已发布、等前驱 MoE 排空后**精确预取 2,048 个召回 token**；TP all-reduce 在 kernel 内进行，跨 GPU 交接全走推入对端映射显存的记录，无常驻轮询 kernel。

## 六、训练过程（§3.2，§4-§5）

- **预训练数据**（§4.1 p.26）：web 文档、书籍、学术文献、PDF、代码、视频与领域视觉数据；全文本管线加图像感知处理（图像过滤与去重、图文相关性评估、模型质量打分）；另建 alt-text 生成、captioning、visual grounding、OCR、视频理解、GUI 交互、视觉编码等任务化视觉数据集。总 token 数报告未披露：未核实。
- **预训练设置**（§4.2 p.27）：24K 序列长度从头开稀疏注意力；WSD 峰值 LR 2e-5。
- **训练基础设施与容错**（§3.2 p.14-19）：ViT 与 LLM 解耦调度（ViT 全 rank 复制，前向在 LLM 前向-反向开始前处理全局 batch 全部视觉输入，反向靠重算，与参数 all-gather/梯度归约重叠）；LLM 骨干用 interleaved combined-1F1B 流水 + EP + CP；省激活显存选 selective recomputation 而非 activation offload——host 传输会与 RDMA 的 MoE token dispatch/combine 抢同一互联与内存带宽。容错按 `T_lost = T_detect + T_diagnose + T_restart + T_reload`（式 18）分解：三层遥测（硬件层检退化 GPU/链路/fail-slow；中间件层部署集合通信与 EP inspector、pyspy、GPU kernel 调试器、PyTorch Flight Recorder 捕获退出后仍存活的挂起状态；应用层全局对齐时钟逐 rank 计时每个流水操作）+ LLM agent 承载专家诊断技能做跨层取证 + MGraph 全 rank 依赖图执行分析器（关键路径分析与 what-if replay——把可疑算子延迟重置为健康基线估可回收步时——隔离根因算子与 rank）。恢复侧：容器预编译 C++ 扩展、共享缓存加载 Triton kernel 与调优结果、checkpoint 预取 page cache、启动 warm-up；checkpoint 异步化（仅在参数与优化器态拷入 pinned /dev/shm 时短暂停训练）。
- **Muon 细节**（§2.3 p.9-10）：正交化更新缩放至 RMS≈0.2 对齐 AdamW；10 步 Newton-Schulz 调度把小至 1e-5 的归一化奇异值映射到接近 1（对比 Polar Express 与 DeepSeek-V4 调度，Figure 5）；按语义边界（逐头 QKV、gate/up 分离等）分块正交化。
- **中训练三段**（§5.2 p.28）：24K→192K→1M，第三段做轨迹主导的 SFT（ChatML）；YaRN scale 每段相对 24K 原始长度重设、优化器状态重初始化。轨迹数据覆盖六垂类：Coding、Cowork、Computer-Use、Design、RSI、Cyber（§5.1 p.27）。
- **多 harness 训练**（§5.1 p.28）：在 Claude Code、Codex、OpenCode、Pi、WorkBuddy 等数十个外部 harness 上混训以摆脱单一交互协议；另训练五档推理努力级别（low/medium/high/xhigh/max）。
- **视觉路由**（§2.4.1 p.9-10）：视觉 token 相似度高、易扎堆热专家，改块级 expert-choice（专家在块内选 token，式 10）；负载统计与偏置更新只计入文本 token，防视觉分布扰动文本路由。文本路由偏置 b_e 的更新由带界有符号不均衡计数器调节：不均衡连续同向则计数器累加、步长加大至上限，反向即施加纠正更新并清零。
- **实时冗余专家**（§3.2.1 p.14 附近）：UltraEP，复制热专家并重路由 token。
- **算力分配**（§1 p.3）：「mid-training and RL amount to 20% and 21% of the pre-training compute budget, respectively」——中训练 20%、RL 21%。全程无 loss spike（§1）。

## 七、后训练 RL 体系（§6）

### 7.1 MSynth：RL 任务合成（§6.1 p.29-33）

任务统一为 Harbor 格式 (Query, World, Verifier) 三元组，Verifier 对 policy 隐藏。四条流水线：标准流水线（挖掘真实场景）+ 三条定向流水线（弱类目合成、在线失败模式挖掘、opt-in 内部工作区快照重放）。所有候选过 Mill 精炼：Author→Solver→Reviewer 三个 agent 严格上下文隔离，机械门要求参考解重复通过、no-op 失败、trap 全拒、替代解全收；随后盲测 rollout + 只见任务实况的 Reviewer 按缺陷/作弊分类学（不可解规格、泄漏、坏验证器、过/过松约束、篡改历史或测试）判 correct/false negative/false positive；Controller 分 clean/usable/disputed/unsolvable 四路。本文注：Mill 对 reward hacking 的工程化处理（trap + 盲审 + 分类学）是这份报告里可迁移性最强的部分，适用于一切可验证奖励的 RL 数据生产。

### 7.2 28 个领域专家 + CISPO（§6.2 p.33-37）

28 个专家 track 跨 7+ 域（Table 1，p.35）：Coding 9、Terminal Use & Agent 6、Computer Use 4，其余为 Design & Artifacts、Science、Cybersecurity（含 cryptanalysis/threat hunting/Web3 安全）、Finance、法律/咨询/电路等，合计 28。各 track 从同一 SFT 冷启动检查点独立并行训练。

基础算法 CISPO（式 21-22，p.34-35）：token 归一化的组轨迹目标，重要性比 r 做 min(r,c) 裁剪且**裁剪项不参与微分**（stop-gradient），防止大失配 token 主导更新。RL 训练全程 FP4。优化器仍是 Muon+AdamW；报告给了一个 AdamW ε 阻尼分析：未采样 token 的 softmax 残差梯度跨词表累积会造成参数漂移，ε 起阻尼作用（§6.2.2 p.35-36）。

效率惩罚（§6.2.3 p.36-37）：长度惩罚只能缩短单轮、轮数不变；改为组相对的分位数基线惩罚（式 28-29）并约束惩罚上限小于正负样本间的奖励差（保序约束，式 31）后，联合长度+轮次惩罚使奖励继续上升、交互轮数骤降、每轮 token 数上升，总轨迹 token 约短 20%；DeepSWE v1.1 上联合惩罚的前沿在长度惩罚的左上方——所有 effort 档位都以约 80% 输出长度拿到更高通过率。

### 7.3 MOPD 多教师在线蒸馏（§6.3 p.39-45）

学生 on-policy 采样，对应领域专家对同一交互上下文下的同一动作打分，token 级 log-prob 差作为稠密信号；在 Forge 上运行，以标准蒸馏算力的一小部分匹配甚至略超单个专家的天花板，并作为下一轮迭代的更强基座。细节三则：**路由与配比**（§6.3.2）——每个样本只由其领域的专家打分，采样频率不直接决定该域对优化的影响，环境失败、专家打分失败、截断与样本过滤都会实际重加权；**分阶段视界扩展**（§6.3.4）——专家-学生 log-prob 差集中在轨迹前段（此时学生上下文仍接近专家自己会访问的状态，专家预测校准良好），而动作与环境输出的小偏差逐轮累积使学生后段上下文对专家越来越 OOD，尾部专家打分引入系统性上下文偏差而非零均值噪声，token 级聚合下从头训全轨迹会让偏差尾部主导梯度、学生过早平台化；截断还同时省掉 rollout、专家 prefill 与优化的算力。前缀收敛后按域评估是否扩展视界——专家依赖轨迹末端结构化行为（最终校验、验证类）时才扩展。报告自述的第三块难点是多教师同时监督的 log-prob 差振荡（§6.3.3 稳定化细节本次精读未展开：未核实）。

### 7.4 Forge 与 RSI（§6.4 p.29-30）

Forge：预测式 rollout 调度、prefill/decode 原地热切换、Fast MegaEngine 长尾解码、Tree-MSA 与 rollout 驱动 EPLB 的双向 rollout-训练协同、统一内存平面与 checkpoint 服务（增量式专家热切换）、AFlow 接入外部 harness、分层在线容错（§6.4.3）。RL 算力占比：28 track + MOPD 合计消耗预训练算力的 21%，报告称核心 agentic 基准「持续爬升、无明确饱和迹象」，三支柱支持从 28 扩到数百 track 的多轮 RL-蒸馏迭代。

RSI：公众号称 M4 早期版本参与自身后训练研发、占研发总算力约 15% 且比例在提升；报告中可佐证的只有 RSI 作为中训练垂类（§5.1）与 RSI-Infra Bench 22.5 分（§6.5.2 p.56），15% 占比报告未见：未核实（公众号口径）。

### 7.5 真实任务实证：自动密码分析与仓库审计（§6.6 p.60-62）

**自动密码分析**（§6.6.2；脚注 3：全部实验用**内部网络安全检查点**而非公开发布版）：

- 同行评审方案：CAESAR 获奖认证加密 COLM0 的结构性缺陷，仅 2 次加密查询完成 nonce-respecting 伪造；后量子签名 SBCVOLE 的压缩弱点，单签名 0.06 秒提取完整密钥（六个参数集全部）；NSA 分组密码 ARADI 利用公开常数结构，实用单核密钥恢复从 5 轮扩到 8 轮（2.4–16.0 秒），理论积分攻击到 9–12 轮。
- NIST 候选：SHA-3 候选 Waterfall（0.045 秒）与全轮 Blender-256（0.73 秒）的**首个实用碰撞**；后量子 KEM LOCKER（先自行修补参考实现内存损坏 bug 才跑成实验）线性系统从 42 PB 压到 58 MB，九参数集 2 秒内全破；ROLLO-I-128 等价密钥 5.97 秒；另在十个其他候选中发现并利用十余个此前未知的漏洞。
- 公开挑战：TII McEliece 挑战代数系统约简至 6.59×，解出 94 个 Track-2 实例（55 个此前未破），速度为既有纪录的 6,180×–43,400×；HAWK 攻击复杂度全参数集降 9.3–23.8 bits，单核 30.9 分钟恢复挑战密钥（690×）。
- 数学之外：推翻 Tokareva 关于 Boolean bent functions 的两个猜想，反例在 Lean 4 形式化。
- 范围与披露：所有目标均为未标准化提交、轮数削减变体或公开挑战，「None of these findings affect standardized or production cryptography」；发表前通知原作者，验证脚本与工件开源于 github.com/MiniMax-AI/Research。

**真实仓库审计**（§6.6.3）：口径是「风险收敛」而非「找到特定 bug」——10 个生产开源仓库跨六语言生态（rdesktop/proftpd/net-snmp/httpd/7zip 的 C/C++、grafana 的 Go/TS、roundcubemail 的 PHP、django 的 Python、rails 的 Ruby、spring-ai 的 Java），最初 198 个历史 CVE 种子；试点中模型反复报出真实的未记录漏洞，于是用三个模型各 8 遍共 24-pass 扫描加人工分诊确认 358 个此前未记录漏洞，ground truth 扩到 556。评测在标准 Claude Code harness 内用最小无引导提示，F2 分数（recall 双倍权重）为主指标：单轮 Pass@1 定位并修补 48.2%（F2=52.4%），三轮 Pass@3 过 70.9%。

本文注：§6.6.2/6.6.3 使公众号「破解密码方案」「发现未知漏洞」两条声明有了报告支撑（修正见 §九第 3 行），但能力口径是**内部安全检查点**、公开版已限制（公众号自述）；仍无报告支撑的是「组合漏洞逃逸沙箱、获取宿主机权限并攻击公司基础设施」。§6.6.4 真实金融案例本次精读未展开：未核实。

### 7.6 结论与八条自述局限（§7 p.64-65）

报告以「各阶段持续增益、无明确饱和迹象」收束，并自列八条局限：① 预训练仍有余量、专业域语料有缺口；② 中训练数据规模有限、数据管线内的评测覆盖不全；③ 与专有前沿的能力差距仍在（软件开发方向）；④ effort 分配与 agent 可靠性——推理努力与 token 消耗同任务需求匹配不足，产出的工件与其对工件的声明之间一致性需要更强的控制；⑤ 实际 computer use——基准强不等于真实效率，多轮感知开销使常规任务比人工慢，Windows 桌面 harness 与用户抢输入焦点；⑥ 代码驱动 3D/视频的真实感与物理保真——人/动物等有机体、复杂动力学多物体交互、AAA 级游戏质量均仍有距离；⑦ 科学能力广度与深度尚早；⑧ RL 数据与环境复杂度可继续扩，教师间行为冲突使合并模型不总达到最佳专家的性能与 token 效率。

## 八、基准成绩的严格读法（Table 2，p.54；§6.5.2 p.56-57）

主表结论：30 个基准中 27 个为对比开源模型中最高。主表成绩在 Max reasoning effort 档报告（§6.5.1 p.55 自述）。

Agentic Coding（11 项中 10 项开源第一）：

| 基准                | M4   | 开源次优                           | 专有最高         |
| ------------------- | ---- | ---------------------------------- | ---------------- |
| FrontierCode-AA 2.0 | 33.0 | DeepSeek-V4.1-FlashPro 28.2（+4.8） | Fable 5.2 48.8   |
| Terminal Bench 4.1  | 56.6 | **Kimi K3.1 68.2（M4 落后 11.6）**  | Gemini 4 Neon 65.2 |
| SWE-Marathon v1.2   | 44.0 | Kimi K3.1 39.2（+4.8）             | Fable 5.2 73.3   |
| SWE-SWEEP           | 3.9  | Kimi K3.1 2.9                      | Gemini 4 Neon 12.8 |
| ProgramBench        | 40.0 | Kimi K3.1 31.5（+8.5）             | Claude Opus 5.5 65.0 |

读法：开源阵营内部长程 agentic 编码确实领先，但 Terminal Bench 输 Kimi K3.1 十余分；对专有前沿在 SWE-Marathon 级别仍有约 30 分量级差距（44.0 vs Fable 5.2 的 73.3）。研究/系统工程类 6 项中 5 项开源第一（FrontierCS 46.6，+12.6；RSI-Infra 22.5，+8.3；Posttrain Bench 38.2）；Computer Use：OSWorld v2.1 80.0，距 Claude Opus 5.5 的 81.8 差 1.8 分（报告自述「competitive」）。表内列对位按 layout 模式重提的 Table 2（p.54）校正：开源列序为 Kimi K3.1 / DeepSeek-V4.1-FlashPro / GLM-5.3。

吞吐（§1 p.3 + Figure 1b）：950DT 上 100 tps/用户打到 1,589 tps/卡，「matching GB300 peers and beating all GB200 baselines」；GB200/GB300 数据来自 SemiAnalysis InferenceX（报告性能数字唯一的第三方信源）。950DT 的 HBM 容量/带宽为 GB300 的 50%、FP8 峰值 20%、FP4 峰值 13%；绝对值由报告 Figure 1 内嵌图直接给出（144 vs 288 GB、4 vs 8 TB/s、1 vs 5 PF、2 vs 15 PF）。

effort 档位（Figure 28，p.57）：low→max 三基准分别 +18.3 分@1.5×、+10.6 分@1.9×、+7.4 分@5.7× 输出 token——token 换分数的曲线单调、可预期。

定价（仅公众号口径，报告未载）：国内每百万 token 输入 5 元/输出 20 元/缓存读 0.3 元；海外 $0.8/$3.1/$0.05。缓存读仅为输入价 6%，与 KV 住 SSD 的架构叙事自洽（本文注）。时效提醒：价格与开源计划变动快，引用前复核。

## 九、公众号文（官方发布文 + 新智元实测）vs 技术报告口径差异

| #   | 公众号表述                                                                                                             | 报告事实                                                                                                                                                                                                                                                                          | 处理建议                                             |
| --- | ---------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| 1   | 「强化学习上投入了相当于预训练 20% 的算力」                                                                            | 中训练 20%、RL 21%（§1 p.3；§6.4 亦言 RL consumed only 21%）                                                                                                                                                                                                                      | RL 按 21% 引用                                       |
| 2   | RL 算力占比后续提至 50%                                                                                                | 报告无此计划表述                                                                                                                                                                                                                                                                  | 仅公众号口径                                         |
| 3   | 「破解多个经同行评审且此前未有公开破解方法的现代密码方案；发现并修复大量未知高危漏洞；组合漏洞逃逸沙箱获取宿主机权限」 | 前两条**有报告支撑**：§6.6.2 自动密码分析（COLM0 两查询伪造、SBCVOLE 0.06s 提全钥、SHA-3 候选首个实用碰撞、McEliece 94 实例等）与 §6.6.3 仓库审计（556 ground truth、Pass@1 48.2%）；但脚注 3 表明用的是**内部网络安全检查点**而非公开版；第三条（沙箱逃逸/宿主机权限）报告无细节 | 前两条按报告引用并注明内部检查点口径；第三条：未核实 |
| 4   | 「Prefilling 和 Decoding 吞吐分别提升 4.48 倍和 8 倍」                                                                 | 稀疏注意力 kernel 的 TFLOP/s（不含索引器与 TopK），相对上代 MSA（Figure 6）                                                                                                                                                                                                       | 降级为「kernel 级 TFLOP/s」                          |
| 5   | 「950DT 吞吐比 GB300 上的 Kimi-K3.1 大 3 倍（援引 SemiAnalysis）」                                                     | 报告原文为「1,589 tps/chip at 100 tps/user, matching GB300 peers, beating all GB200 baselines」；「3× Kimi-K3.1」对位数字报告正文未见（出自公众号配图）                                                                                                                           | 未核实；引用报告原文口径                             |
| 6   | RSI 占研发算力约 15%                                                                                                   | 报告仅见 RSI 垂类与 RSI-Infra Bench 22.5 分                                                                                                                                                                                                                                       | 未核实（公众号口径）                                 |
| 7   | 「68 个注意力层」                                                                                                      | 68 层（前 4 层 dense FFN），全部注意力层用 MSA2                                                                                                                                                                                                                                   | 基本一致                                             |
| 8   | 「单 Token 激活 660 亿」「KV 容量下降 4 倍」                                                                           | 66B ✓；KV 足迹相对 MSA −4× ✓                                                                                                                                                                                                                                                      | 一致                                                 |
| 9   | 定价、M Plan、限时优惠                                                                                                 | 报告未载                                                                                                                                                                                                                                                                          | 仅公众号口径                                         |
| 10  | 新智元：「面对同量级开源模型更是拉出数倍优势」                                                                         | 报告口径为 1,589 tps/卡@100 tps/用户「matching GB300 peers, beating all GB200 baselines」（§1 p.3）；「数倍」无对应数字                                                                                                                                                           | 未核实，按报告原文引用                               |
| 11  | 新智元与开发者：「近 3T 开源模型」「开源后能冲进全球开源前二」                                                         | 权重截至 2026-12-04 未放出（repo README: "We will release the weights soon"）；「开源前二」为匿名 X 开发者预判                                                                                                                                                                    | 「开源」是预定口径非既成事实；「前二」是 hearsay     |
| 12  | 官方文与新智元：「强化学习和评测占整个研发过程 30-40% 的算力」                                                         | 报告口径：中训练 20% + RL 21%，分母是预训练算力（§1 p.3）；「30-40%」的口径是「整个研发过程」且含评测，分母与范围均不同                                                                                                                                                           | 两口径并存时各自注明分母                             |
| 13  | 新智元：950DT 配 144GB HBM、4TB/s 带宽                                                                                 | 报告 Figure 1 内嵌图即给出绝对值（144 vs 288 GB、4 vs 8 TB/s，另有 FP8 1 vs 5 PF、FP4 2 vs 15 PF）；§1 正文只给比例（HBM 容量/带宽为 GB300 的 50%）。新智元数字与报告一致                                                                                                                                                          | 按报告 Figure 1 口径引用                             |

## 十、总评与适用边界

**判断**：这是近年少见的把「约束 → 架构 → 系统 → 数据 → 算法 → 基础设施」整条链写透的厂商报告。技术上最实的贡献有四块：MSA2 的参数锁定设计（MQA 解耦算术强度与块大小 → 16-token 块对齐 4 KiB SSD 页 → lookahead 让 SSD 读可预取）、MFlashKV 的确定性预取存储栈、Mill 的反 reward-hacking 数据流水线，以及 §6.6 把密码分析与仓库审计做到可核验披露的程度（工件开源、负责任披露、明确不影响标准化密码）。基准面上「开源第一（27/30）」成立，但「智能前沿」要按开源口径理解，对专有前沿差距仍大（SWE-Marathon 44.0 vs 73.3），§7 局限章自己也承认这一点并列出八条短板。

适用边界（引用本报告任何数字时建议逐条带上）：

1. 全部基准为厂商自报（附录 B 载明评测协议，本文未逐项复核第三方榜单数字）。
2. kernel 对比各方法用原生头配置，非同配置受控实验；4.48×/8× 是 kernel TFLOP/s 不是端到端吞吐；Figure 12/19 等为解析模型非实测。
3. 权重未开源（截至 2026-12-04），一切数字第三方不可复现；开源后推理侧需要 MSA2 kernel、索引器、MFlashKV I/O 引擎、FP8/FP4 QAT 全套定制栈，通用框架短期大概率只能低配复现。
4. 达标吞吐（1,589 tps/卡）依赖超节点硬件与完整定制栈，普通集群形态不可平移。
5. 1M 上下文 0.2% 选择率的召回质量：报告含消融但本次精读未逐项复核：未核实。
6. 密码分析与漏洞挖掘两项声明有报告实证（§6.6.2/6.6.3），但用的是内部网络安全检查点而非公开版；「沙箱逃逸攻击公司基础设施」与 RSI 15% 算力占比仍无报告支撑。
7. 主表成绩统一在 Max effort 档，与日常低成本档位的体验有差距（Figure 28 显示 low→max 差 7-18 分）；§7 自述 effort 分配与产出-声明一致性是当前短板。

## 十一、与仓内其他内容的衔接

- `kv_cache/04_memory_tiering/`：MFlashKV 与 Strata（GPU-assisted I/O + cache-aware 调度）构成同一问题的模型侧/系统侧两解；DirectKV/NEO/eLLM 的页对齐与预取思想在 MFlashKV 与 Fast MegaEngine 里均有回声。对照文已写成：[MiniMax M4 的 KV Cache 搬进 SSD：MSA2 + MFlashKV 与五篇系统侧论文的路线对照](mflashkv-vs-tiering.md)。
- 09_inference_system 的 vLLM 三代 offloading（OffloadingConnector/tiering）：通用路径的访问不可预测性是模型结构给定的，M4 给出模型侧解法。
- 03_ai_cluster_infra（集群基础设施）可引用的素材：950DT/真武 M890 超节点的一手厂商部署口径（引用时保留厂商口径标注），以及 §3.2 的故障分解与 MGraph 诊断、§3.3.4 的功耗外部性，都是集群运维线可参考的新视角。
- 06 MoE 并行（384 选 4 + UltraEP 热专家复制 + rollout 驱动 EPLB + AFD 的 EP 宽度交叉分析）与 08_agentic_system 的递归自我改进（RSI 垂类、Posttrain Bench 38.2、§6.6.2 的 Lean 4 形式化）可作更新素材。

## 参考资料

- 技术报告 PDF：papers/minimax-m4-technical-report.pdf（本目录，78 页）
- 技术报告仓库：<https://github.com/MiniMax-AI/MiniMax-M4>
- 密码分析验证脚本与工件：<https://github.com/MiniMax-AI/Research>
- 系列内对照篇：[mflashkv-vs-tiering.md](mflashkv-vs-tiering.md)（与 memory-tiering 五篇的路线对照）
- 公众号发布文：<https://mp.weixin.qq.com/s/W7QO62j4ltKKipv5VIgD9w>
- 新智元首发实测《昇腾扛起3T大模型，国产芯上跑出开源「天花板」！MiniMax M4首发实测》（2026-12-04 抓取）：<https://mp.weixin.qq.com/s/0feMsXYh20N2XpLl_M193A>
- SemiAnalysis InferenceX（报告引用的 GB200/GB300 数据源，本文未独立核对）

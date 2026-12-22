# 绕过 ptxas：Blackwell SASS 级 GPU 编程的完整工具链

> 基于仓库：[kacper-daftcode/cubit](https://github.com/kacper-daftcode/cubit)、[sasskit](https://github.com/kacper-daftcode/sasskit)、[blackwell-isa](https://github.com/kacper-daftcode/blackwell-isa) 与 [vLLM-Moet](https://github.com/kacper-daftcode/vLLM-Moet)（cubit @ main、sasskit v2、Moet HEAD `55975e2`，本地检出于 2026-12-22）。性能数字均为项目自测口径，折扣清单见总评。

## 结论先行

绕过 ptxas 的动机很实际：编译器的调度偏保守，在消费级这类不在优化路径上的硅片上留下了大量性能空间。cubit、sasskit、blackwell-isa 三个仓库把写 SASS、改二进制、逆向微架构做成了带 CI 门禁与 BUG 台账的常规工程；vLLM-Moet 的 612 个 cubin 证明了这条产物链能规模化交付。

- SASS 汇编可以完全绕开 NVIDIA 闭源工具链：cubit 用 Rust 实现，内置 166,153 个编码变体的 ISA 表，169 个生产 cubin 的 1,811,600 个指令字严格往返全过、157/157 逐字节重建，CI 每次 push 跑全量测试与字节 pin 语料。
- 微架构行为可以实测逆向：sm_120 的 ALU 实为三类共享子单元（ISA 表的 INT/FP 分类与物理不符），sm_103a 存在未文档化指令 QFMA4/QMUL4/QADD4；探针与审计器源码随仓库开源。
- 改已编译的黑盒二进制在生产上可行：sasskit 做 14-pass 确定性重写，发货前过四道门（cubit fail-closed 重编码 → 形式合法性 → 成本/物理分诊 → 冷 L2 硅片 AB/BA 加位精确校验），案例内核 chain_ring_M8 提速 21.22%（15/15 胜，0 bit 差异）。
- vLLM-Moet 的 612 个 cubin 是这条产物链的规模化证明：Python 生成器产出 SASS 文本，cubit 汇编，op 级验证后登记进 MANIFEST 四元组；人改生成器，不改文本。

CUDA 程序的编译链终点是 ptxas：把 PTX 翻译成 SASS 机器码的闭源组件。它决定指令选择、寄存器分配、指令调度这些直接决定性能的事，但不解释任何决策，也不给干预接口。NVIDIA 官方的优化努力集中在数据中心架构上，消费级卡（RTX 5090 这类 sm_120 设备）长期处在优化路径之外。vLLM-Moet 项目给出的估计是：在消费级 Blackwell 上，stock 工具链会留下约 2 倍性能和一半的上下文。

这个估计怎么兑现？答案在编译器之下：直接写 SASS、直接改已编译的二进制、用探针程序逆向微架构行为。本文拆解支撑这套工作的三个开源仓库：cubit（Rust 写的 SASS 汇编器）、sasskit（编译后二进制重写器）与 blackwell-isa（ISA 数据库），以及它们在 vLLM-Moet 里支撑 612 个手写 cubin 的完整产物链。

## 一、cubit：零 nvcc 的 SASS 汇编器

cubit 的自我定位（`README.md:3,11`）：开源 Rust 汇编器、反汇编器与调度器，覆盖 SM120、SM103a、SM100a、SM121a 四个 Blackwell 目标，全程零 nvcc、零 ptxas、零 PTX。四个能力：把 SASS 文本直接编码成 128-bit 机器码指令字；把 cubin 解码回可再汇编的文本；逐字节重建既有 cubin；发射独立的 ELF `.cubin`，供 `cuModuleLoad` / `cuLaunchKernel` 直接加载。

### 1.1 ISA 数据从哪来

汇编器的底气是 ISA 表。cubit 的 `tables/` 下有四份 gzipped ISA 数据（每个架构一份，合计约 2.5 MB 压缩），通过 `include_bytes!` 在编译期打进二进制（`src/table.rs:54`），每份表的来源与 SHA-256 pin 在 `tables/SOURCE.json`。四份表覆盖 166,153 个编码变体，这个总数在 blackwell-isa 仓库、cubit 与 vLLM-Moet 三方 README 里口径一致，按架构分解（38,970 + 38,695 + 38,547 + 49,941）逐项加总无误。

Python 侧走 maturin 绑定，`pip install maturin && pip install -e .` 之后可以直接 `cubit.encode(...)`、`cubit.asm(...)`。

### 1.2 正确性怎么证明

SASS 没有公开文档，汇编器的正确性只能靠与硅片对质。cubit 的证据是一条严格往返声明（`README.md:14`）：对 169 个生产级 SM120 cubin（覆盖 FlashInfer 0.7.2 sparse-MLA 与 MXFP8 GEMM、DeepGEMM FP4/FP8、b12x MoE），全部 1,811,600 个指令字解码、打印、重解析、重编码后逐字相同；157 个含代码的 cubin 经 `disassemble --frozen → asm -T` 逐字节重建成功。CI 的每次 push 会跑全量测试套件与 ISA 表字节 pin 校验，其中 pin 的 SM120 严格语料是去重后的 32,963 个指令字（`tests/corpus_pins.rs:191-195`）。

另一个佐证来自一个不属于 LLM 的场景：用 cubit 写的 secp256k1 ECDLP 求解内核在 RTX 5090 上跑到 25.36 GH/s（Boost 工况），比 RetiredCoder 的闭源手写汇编二进制快 20.5–21.8%，且 nvdisasm 报 0 个 OPEX 错误（对方二进制是 171 个）（`README.md:15`）。自报口径，但错误计数可以直接用 nvdisasm 复核。

### 1.3 fail-closed 的 BUG 台账

SASS 编码布满未文档化的陷阱，cubit 的策略是拒绝而不是放行。README 列出的拒绝项：未验证的操作数组合、跨寄存器不对齐（BUG-037/488）、奇数寄存器起址的 IMAD.WIDE 64-bit 累加器（BUG-008）、保留的 OPEX 控制码、regcount shadow 违例（BUG-040）。台账分布在 `docs/ENCODER_GUARDS.md`（编码守则）、`docs/KNOWN_ISSUES.md`（项目级已知缺陷清单）与 CHANGELOG 的修复史里，每个 BUG 号都能追溯到具体行为与拒绝逻辑。

一次真实的编码规范迁移记录在 vLLM-Moet 的 `kernels/MANIFEST.md:19-28`：新版 strict encoder 拒绝了 QMMA.SF 上并不存在于 SM120 编码的 `.ROW/.COL` 操作数后缀（BUG-272），也拒绝 nvcc 地址惯用的 4 操作数 `IMAD.WIDE.U32` 写法（硅片把第 4 个操作数读作 64 位对，BUG-008）。90 个 SASS 源重写为规范拼写，两种拼写经 `cubit encode` 验证编码到同一个 128-bit 字，86 个匹配内核的指令级 diff 显示与已发布 cubin 只差 NOP 尾部。

## 二、微架构逆向的探针方法

SASS 级优化需要知道硬件真实行为，而官方文档并未记载这些内容。仓库的方法是写探针程序实测，两份逆向文档记录了完整方法论。

### 2.1 sm_120 的 ALU 其实是三类共享子单元

`docs/sm120-alu-subunits.md` 的探针设计：单个 SM 上放一个 16 warp 的 CTA，用 `warpid & 0x4` 把两类各 2+2 warp 配到同一调度器（在调度器层面配对，结论才关于执行单元而非仲裁）；每 warp 背靠背发射 512 个同类操作，8 寄存器轮转隐藏延迟，用 `SR_CLOCKLO` 计时；再用 IMAD|HMMA 做正对照（4.69/32.0，张量单元独立），证明探针有能力区分共享与分离。方法在文档内自足描述；配套的 quadrant 与时钟基准探针源码在 `tools/glm53_sm120/probe_*.py`。

结论推翻了 ISA 表的分类：A 类 `IMAD ≡ IDP.4A ≡ HFMA2 ≡ HADD2` 共享同一物理单元（整数乘法与 fp16 ALU 是同一个东西，ISA 表的 INT/FP pipe 分类与物理不符）；B 类 `LOP3 ≡ PRMT`；S 类 `SHF ≡ SGXT`。单类吞吐 0.50 指令/周期/调度器，A|B 组合 0.66，A|S 达 0.94（接近双发射）（`docs/sm120-alu-subunits.md:31-49`）。

这些测量直接变成设计规则。B 端口（LOP3+PRMT）的份额预算不超过约 33%：一个指令数少 11% 但 B 端口占 57% 的手写内核，实测比 nvcc 的 29% 份额更慢（:76-81）。HMMA 的 F32 累加不掉速（F16/F32/QMMA 均 63.83 cyc/instr/warp，:92-108），所以「为省寄存器用 F16 累加」在这代硬件上是伪优化。quadrant 维度上，HMMA 与 EXL3 解码跨 quadrant 配对零干扰，同 quadrant 每条流亏约 12%；HMMA 打上 `Y=1`（yield）标志能把 26% 的完成偏斜压到 0.02%（:180-197）。

### 2.2 sm_103a 与未文档化指令

B300 的逆向（`docs/sm103a-microarch.md`）每条结论都有 148-SM 实测加 SASS 发射审计支撑，配套 29 个探测器的审计器在 `tools/k3_b300/sm103a_microarch/sass_audit_sm103a.py`。要点：FFMA2 独占两条 16 宽 FP32 pipe（与 IMAD/HFMA2 零重叠，sm_120 上 IMAD|LOP3 只有 0.66，这里到 0.94）；三寄存器源的 FFMA2 撞寄存器堆读端口墙（3.00 cy），换成 uniform 寄存器源回到 2.00 cy（+50.5%）；`CREDUX.MAX.F32` 比 5 级 SHFL 蝶形归约快 3.68–4.04 倍；`MUFU.EX2.BF16x2` 禁用，精度比 FP32 版劣化 2,238–10,870 倍（:15-42）。

最有意思的发现是三条未文档化指令：`QFMA4 0x27b`、`QMUL4 0x27c`、`QADD4 0x27d`，4 宽 FP8/E3M4/FP6/E8 向量 ALU，构成第三条可并发 SMSP pipe（QMUL4|FFMA2 组合吞吐 89%，QADD4|FFMA2 90%，:138-142）。三点说明：「sm_103a-only」是 B300 硅片实测口径，blackwell-isa 的 sm100a 编码表里也带同样的 468 条 Q*4 行（sm120/sm121a 表为空）；tcgen05 侧同步确认了 B300 的 UTCQMMA 带 25-bit E8M25 累加器，没有 Hopper E8M13 的截断问题，去掉周期性 FP32 提升让 K=4096 FP8 GEMM 延迟降 43.86%（680.65 → 1,212.42 TFLOPS，:73-75）；STTM 两种格式的带宽差 3.24 倍、UTCCP 慢 12.6–14.9 倍且拖慢并发的 MMA 37.2%（:47-60）。

![SASS 级工具链产物链：Python 生成器产出 .sass 文本（禁止手改），cubit 汇编为 .cubin，gen/*_check.py 做 op 级验证，sasskit 做编译后重写并过四道认证门，最后登记进 MANIFEST](img/sass-artifact-pipeline.png)

## 三、sasskit：编译后二进制重写

cubit 解决「从头写」，sasskit 解决「改已编译的」。定位（`README.md:3,9`）：编译后 SASS 审计器、14-pass 确定性重写器、TDP/DVFS 物理引擎、四道认证门的调优器，整个运行时核心是纯 Python 3.11+ 标准库（`dependencies = []`，推理时零 numpy）。它能审计和重写 `.cubin`、`.o`、`.so`、`.fatbin`、`.whl` 等形态的黑盒二进制，这意味着可以不动源码、不重新编译，直接给第三方发布的轮子做手术。

### 3.1 十四个 pass 与三十八条规则

14 个 pass 分两组（`README.md:125-126`，与 `src/sasskit/rewrite/` 下 14 个模块一一对应）：核心与架构组 9 个（reuse-inject 寄存器复用提示注入、ws-yield-polarize、sm120-shfl-ffma-y0、l2-policy L2 驱逐策略、sm120-port-balance 端口均衡、b300-ffma2-ur、b300-credux、reg-rescue、coexec-polite），窥孔与 Track I 组 5 个（fhfma-peephole、udp-offload、ldcu-offload、bank-parity、pred-to-bra）。审计规则族 38 条（COM 18 条 + S120 7 条 + S103 13 条），覆盖 RD1–RD9 九个硅片定律族。

### 3.2 四道认证门

改动怎么才被允许发货，定义在 `docs/ARCHITECTURE.md:100-104`：

- **Gate 0 汇编**：cubit fail-closed 重编码，0 OPEX 错误、0 越格操作数；
- **Gate 1 形式合法性**：`legality_report(flow=True)` 与 legality diff，RD8/RD9 P0 级违例一票否决；
- **Gate 2 成本与物理分诊**：.text SHA-256 去重后按 cubit 成本表与 `sasskit.physics` 的 TDP/DVFS 预测排序，筛掉大概率变慢的候选；
- **Gate 3 硅片 AB/BA**：计数器平衡的 AB/BA 双进程实测（冷 L2，≥13/15 胜出，Student's t 检验 p<0.01），配 3× SHA-256 位精确校验。

vLLM-Moet README 概括的三条件（cubit 校验 + 冷 L2 AB/BA 更快 + 0 bit diff）对应的是 Gate 0/1 与 Gate 3，没提的第四道是 Gate 2 分诊。

实测案例读一张表就够了：`vllm_moet_bf16_replica_gemm_sm120.so`（15 内核复合 cubin）的 `chain_ring_M8` 内核 99.33 → 78.25 µs，+21.22%，15/15 胜出零位差；同批 Triton 编译的 LLM 内核也能收益（FP16 decode GEMV +4.68%，FP8 TC GEMM +3.81%，639.1 → 664.4 TFLOPS）（`sasskit/README.md:14-16`）。注意区分口径：Moet 侧 README 另有一组「+7.5..15.1%，N=16384 时 +23.2%/1.303×」的数字，那是 `patch_dsv41_so_sasskit.py` 对 8 个 served 内核的另一张测量表，同族不同表，引用时不能互相替换。

### 3.3 零改动热替换

部署侧的巧思是 `libsasskit_hook.so`：纯 C11 的 LD_PRELOAD 拦截器（`-Wall -Wextra -Werror`，内建 FIPS-180-4 SHA-256，零外部依赖），record 模式捕获未修改的 cubin，apply 模式在内存里透明替换为重写版本，零磁盘改动（`csrc/libsasskit_hook.c:173`）。对不敢动生产二进制文件的场景，这是无侵入路径。项目自报 309 个自动化测试（离线 stdlib、physics parity、RD8/RD9 硅片定律、live cubit、CLI 端到端六类，`README.md:19`；精确总数未独立复核）。

## 四、端到端：612 个 cubin 的产物链

工具链的价值在 vLLM-Moet 的 612 个 cubin 上兑现（实数核对）。产物链每一环都有实体：

1. **生成器**：`kernels/gen/gen_moe_w2.py` 用 Python 参数化生成 SASS 文本，人改生成器不改文本；
2. **文本**：`kernels/sass/moe_w2_mm_k384.sass` 头部第一行就是 `GENERATED — edit the generator, not this file`；
3. **汇编**：`cubit asm sass/<name>.sass -o <cubin> --kernel <kernel> --mercury-stub sass/qmma_e4m3.merc.stub`（stub 是 Mercury 桩，位于 vLLM-Moet `kernels/sass/`）；
4. **验证**：`kernels/gen/moe_w2_check.py` 做 op 级数值对照；
5. **登记**：`kernels/MANIFEST.md` 每行记录 cubin、SASS 源、生成器、验证状态四元组，sparse-MLA prefill 系列逐个带 sha256 与状态（shipped / opt-in / superseded / not to be selected）。

这套链路的伸缩性在实验集上有实测记录：`cubins-sm120-s1/` 的依赖感知重调度集（43 个文件）把每 warp stall cycles 从 260,651 降到 125,070（-52%），37/37 内核实测更快，但清单同时写着「stall 周期数的减少不等于时间等比减少」并给出同内核三种构建全 bit 相同却耗时 373/304/354 µs 的反例，且明确标注该集合「无端到端数字」。负结果与边界写进清单，是这个仓库一贯的做法。

![sasskit 四道认证门漏斗：Gate 0 cubit fail-closed 重编码，Gate 1 形式合法性审计，Gate 2 成本与物理分诊，Gate 3 冷 L2 硅片 AB/BA 实测加位精确校验，全过才允许替换发货](img/sasskit-four-gates.png)

## 五、可复用的工程纪律与总评

这套工具链留给后来者的方法论，比任何单个性能数字更有迁移价值：

**双向不信任。** 不信任编译器（所以绕过它、重写它），也不信任自己（所以每一步改动作都要过位精确校验和硅片 AB/BA）。两个方向的怀疑缺一个，这套流程就不成立。

**fail-closed 文化。** 汇编器拒绝写可疑内核而不是生成可能能跑的二进制；BUG 台账公开且每个号可追溯；实验集的边界与反例写进清单。错误可见优先于错误可用。

**测量卫生。** 正对照证明探针有能力回答问题再回答问题；时钟归一化与原始数字双列；「更少 stall 不等于更快」这类反直觉结果保留原始记录。

总评：cubit + sasskit + blackwell-isa 是目前公开程度最高的 Blackwell SASS 级工程栈，把「编译器之下」这个原本只有芯片厂商与少数逆向外挂团队才碰的层面做成了带 CI 门禁、BUG 台账和认证流程的常规工程。对内核作者，它提供了一条不信任 ptxas 的完整退路；对推理系统工程师，它证明了「第三方二进制直接手术」在生产上是可行的。折扣清单：

| # | 折扣项 | 说明 |
| --- | --- | --- |
| 1 | 全部性能数字自测自报 | secp256k1 对比、GEMM 加速比均为项目自己的测量；nvdisasm 错误计数等少数项可独立复核 |
| 2 | sm_120 ALU 探针本体未随仓库发布 | 方法在 doc 内自足描述，已发布的探针源码是 quadrant/clockbench 系列 |
| 3 | 总数性声明未逐项复核 | 「309 个测试」「mercury 暴露 949 个 ptxas 旋钮」为 README 口径，本地未运行复现 |
| 4 | ISA 行为绑定具体硅片 | sm_120/sm_103a 的结论换微架构需重测；Q*4 指令的「sm_103a-only」是硅片口径，sm100a 编码表同样带行 |
| 5 | 小团队 + 机器账号提交 | cubit 历史曾重写一次（2026-11-03，清理构建产物），fork 需重新 clone |
| 6 | SASS 级工作的人力成本高 | 612 个 cubin 对应 124 个 SASS 源与 25 个生成器，个人项目照搬需评估投入 |

对想入门的读者，路径是明确的：先读 `docs/ENCODER_GUARDS.md` 理解编码陷阱，再跑 `cubit roundtrip` 感受往返验证，然后用 `kernels/gen/` 里的生成器改一个自己的内核，最后用 sasskit 对它做四道门的认证。

## 源文件索引

| 文件 | 关键内容 | 本文引用点 |
| --- | --- | --- |
| cubit `README.md` | 定位、往返声明、ECDLP 案例 | :3,11,14,15,36-59 |
| cubit `src/table.rs` | ISA 表编译期内嵌 | :54 |
| cubit `tests/corpus_pins.rs` | CI pin 语料 | :191-195（32,963 词） |
| cubit `docs/ENCODER_GUARDS.md` / `KNOWN_ISSUES.md` | fail-closed 台账 | 全文 |
| cubit `tables/SOURCE.json` | 表来源与 SHA-256 pin | 全文 |
| blackwell-isa `README.md` | 166,153 变体口径 | :11,19 |
| vLLM-Moet `kernels/MANIFEST.md` | 产物链登记与迁移记录 | :3-4,19-28,518-522 |
| vLLM-Moet `kernels/gen/gen_moe_w2.py` / `moe_w2_check.py` | 生成器与 op 级验证 | 头注释 |
| vLLM-Moet `kernels/sass/moe_w2_mm_k384.sass` | GENERATED 文本形态 | :1-2 |
| vLLM-Moet `docs/sm120-alu-subunits.md` | ALU 子单元逆向 | :15-24,31-49,76-81,92-108,180-197 |
| vLLM-Moet `docs/sm103a-microarch.md` | B300 逆向与 Q*4 指令 | :15-42,44-75,138-142 |
| vLLM-Moet `tools/k3_b300/sm103a_microarch/sass_audit_sm103a.py` | 29 探测器审计器 | docstring |
| vLLM-Moet `tools/glm53_sm120/probe_*.py` | quadrant/时钟探针 | 全文 |
| sasskit `README.md` | 14-pass、4-gate、案例 | :3,9,13-19,125-126 |
| sasskit `docs/ARCHITECTURE.md` | 四道门定义 | :100-104 |
| sasskit `src/sasskit/rewrite/`、`audit/`、`certify/bench_local.py` | pass/规则/判据实现 | 14 pass 模块、:102 |
| sasskit `csrc/libsasskit_hook.c` | LD_PRELOAD 拦截器 | :173 |

## 参考资料

1. [cubit](https://github.com/kacper-daftcode/cubit)：Rust SASS 汇编器、反汇编器与调度器
2. [sasskit](https://github.com/kacper-daftcode/sasskit)：编译后 SASS 审计与重写
3. [blackwell-isa](https://github.com/kacper-daftcode/blackwell-isa)：Blackwell ISA 数据库（166,153 编码变体）
4. [vLLM-Moet](https://github.com/kacper-daftcode/vLLM-Moet)：612 个 cubin 的生产现场
5. [blackwellsmatter.com](https://blackwellsmatter.com)：硅片实测记录（secp256k1 案例的完整 writeup）

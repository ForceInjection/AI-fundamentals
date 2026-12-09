# 118 元一卡一小时：DeepInfer 昇腾生产代码拆解（二）

> 2026-12-01 | 源码深读系列之二。基于 [deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer) HEAD `7008148`（2026-12-01）的 README、`doc/inference_deployment_qa.md` v0.2 与源码，所有路径相对 DeepInfer 仓库根目录。性能与收入数字除注明外均为官方口径，本文未在 SM100 或昇腾 950 上实测。系列第一篇《[155 万亿 tokens/天背后的引擎](deepinfer-source-deep-dive.md)》基于 `774ce24`（2026-10-20）逐行拆过 ZOS / DSpark / YOCO / Wide-EP；本文按新版行号重写关键机制并标注变化点，更细的代码走读见第一篇。

2026-12-01，DeepSeek 官方宣布开源 DeepInfer 在华为昇腾平台上的生产级推理代码，同步给出昇腾 950DT-PC16 UBL128 机型的线上数据：平均 98K tokens 输入下，P50 首字时延 277 ms，单流输出 138 tokens/s，按闲时价格折合每卡每小时收入 118 元。部署 Q&A 里同一口径换算成美元：950DT 每加速卡时 17.6 美元，SM100 是 47.5 美元（`doc/inference_deployment_qa.md:17`）。

这是六周内的第二次披露。10 月 20 日第一次开源时（`774ce24`），支持硬件清单里只有 SM100，昇腾出现在文档中；收入口径是单一的「每卡 38 美元（谷价）」，不分平台。这次更新之后，昇腾有了成体系的代码，收入第一次分平台公布。公告的数据表还多了一列「某竞品」同场对比。

本文回答三个问题：这六周仓库发生了什么；昇腾侧落地了什么代码；公告里的两个数字靠哪些机制支撑。最后按分平台口径把账本重算一遍。

## 一、六周演进：从纯 code drop 到开始合并社区 PR

| 维度          | 2026-10-20（第一篇基线） | 2026-12-01（本文基线） |
| ------------- | ------------------------ | ---------------------- |
| commits       | 3                        | 7                      |
| 已合并社区 PR | 0                        | 7                      |
| open PR       | 58                       | 294                    |
| open issues   | 全部关闭                 | 320                    |
| stars         | 约 9k（开源 4 天）       | 26,637                 |
| release / tag | 0                        | 0                      |

![图 6：DeepInfer 六周演进时间线](assets/deepinfer-06-timeline.png)

**图 6**｜2026-10-16 建仓到 12-01 官宣的关键节点。蓝为官方动作，灰为社区 PR，红为本次官宣。

变化集中在两条线。官方线是 11-28 的 News 条目（950DT 专项优化：fused attention、Mega Gate、Mega-MHC、FP8 einsum、UDMA 专家 shuffle、hugepages KV 分配）和 12-01 的主推送：259 个文件，+18,681/−10,447 行。社区线是 7 个被合并的 PR：10 月的两个是工具类小修（#157 子模块指针、#218 环境变量解析），11 月 18–19 日的五个（#289、#291–294）由社区贡献者把 DeepInfer 移植到 NVIDIA Blackwell SM120（RTX PRO 6000），MoE 部分落在 FlashInfer 的 Cake MegaMoE 上。

硬件支持因此从一条线变成三条：SM100（官方）、昇腾 950（官方，本次落地）、SM120（社区）。维护形态有一个实质松动：第一篇成文时 issues 全关、合并 PR 为零，是单向的代码投放；现在开始合并社区 PR 了。不过 release/tag 仍然是零，294 个 open PR 对六周 7 个的合并速率，说明多数外部贡献仍在排队。

## 二、昇腾侧落地了什么代码

![图 7：DeepInfer 的双硬件线](assets/deepinfer-07-ascend-stack.png)

**图 7**｜机制层两线共用，kernel 后端分列。红框为 12-01 落地的昇腾线。

第一篇写的是「Ascend 文档限定 950」。这次打开仓库，昇腾是一条完整的代码线，分四块：

**vendor 双版本。** `.gitmodules` 里 6 个子模块全部指向 deepseek-ai 自己的仓库：NVIDIA 线挂 FlashMLA、DeepGEMM、DeepEP、DeepSelect，昇腾线挂 DeepGEMM-Ascend、DeepEP-Ascend。vendor 目录同时维护两套 kernel 依赖。

**昇腾版算子。** 昇腾 kernel 的主体不在 `npu_ops/`（这个目录只有 3 个文件、182 行，内容是 vendor 安装脚本的导入补丁和 VE attention），而在 `deepinfer/model_executor/layers/tilelang_ops/asc/`：33 个文件，与 `cuda/` 子目录对应，覆盖 sampler、CP、KV 量化、EPLB 调度、dflash 等算子。`tilelang_ops/` 两个平台合计 109 个文件、约 2.6 万行，是全仓库最大的板块。

**模型层 NPU 分支。** 11-28 News 点名的 Mega Gate 和 Mega-MHC 在模型代码里：`v4_modules/` 的 `index_attn.py`、`v41f_projections.py`、`mlp.py` 承载 Mega Gate MegaMoE，Mega-MHC 对应 `mhc_modeling.py`、`mhc_ops.py`、`hc.py`、`hc_blocks.py`。

**集群拓扑。** `deep_cluster/hardware/ascend.py` 通过 `/sys/class/ubcore` 的 sysfs 和 `/dev/davinciN` 设备文件做昇腾拓扑发现，按 UDMA 域排序枚举设备。代码里搜不到「950DT」或「UBL」字样，这两个词只出现在 Q&A 的机型名里；代码层的对应物是 ubcore、UDMA 这些通用接口。

一个对第一篇结论的修正：第一篇指出「NPU 上直接 assert 不支持 batch invariant」。本次 `runtime_config.py:51–63` 里这个 assert 已删除，`DEEPINFER_BATCH_INVARIANT=1` 在 NPU 上走与 GPU 相同的 `use_deterministic_algorithms(True)` 路径，README 的 11-28 News 也把 batch-invariant 与确定性采样列进 950DT 支持清单。可复现性特性现在是双平台的。

部署口径：CANN 9.3、torch-npu 2.13.0、aarch64 host（`requirements-ascend.txt`）；README 的 benchmark 配置为昇腾 8 NPU prefill / 64 NPU decode，SM100 侧 4 GPU prefill / 64 GPU decode，均在单 scale-up 域内。注意 prefill 与 decode 是两条独立基准、各自扫各自的参数（复现命令在 `examples/sweep`），「4 与 64」不是部署比例；生产的 P:D = 1:1 是另一个口径（见第四节）。绝对数值只在 README 的帕累托图里，正文未给。

## 三、关键机制：两个数字的实现路径

![图 8：两个数字的实现路径](assets/deepinfer-08-ttft-path.png)

**图 8**｜首字靠 KV 存储与复用体系，吐字靠 Wide-EP + EPLB + DSpark。

公告的两个数字各有自己的支撑体系。277 ms 首字的大头不在引擎，在 KV 存储与复用；138 tok/s 单流靠 decode 侧三件套。以下按 `7008148` 行号描述，机制本身第一篇都拆过，这里给合力与本次变化点。

### 3.1 首字：命中靠存储，重算靠 bounded replay

Q&A 描述的 KV 体系分三层：在跑请求的 KV 在 GPU 显存；SWA KV 在本机主机内存（`StateBlock` 固定槽位，20 层 × 134 token × 528 B ≈ 1.4 MB/序列）；分页 block KV 全量放专门的 3FS 存储集群，约 100 PiB SSD、10+2 纠删码，按 GPU 算逻辑容量约 14.4 TB/卡（`doc/inference_deployment_qa.md:105`、`:187`）。TTL 分流量：agent 72 小时，特意覆盖一个周末；chatbot 7 天。官方给过经验值：把 chatbot 的 TTL 压到 3 天，要损失 0.5–1% 的命中率。

请求进来先做前缀匹配，命中长度由 block KV 决定；SWA 段缺失时靠 bounded replay 兜底：只重算最近 128 个 tokens，注意力窗口截断在重放段内（`:235–241`）。这个设计的意义在成本函数：重算是 O(128) 的常数，与上下文长度和层数无关。decoder 侧更极端，完整重建要 2,560 tokens 过 20 层，截断后总 prefill 计算量接近减半。命中长度封顶在 L−134（128 窗口 + 6 tokens 回退），SWA 段缺失就整体退一个 block。

这套体系是 277 ms 的前提：98K 平均输入靠裸算 prefill，任何引擎都到不了这个数。README 第 38–42 行列的三项缺失里第一项就是它（KV cache system）；仓库里只有引擎内部的本地 paged block 与 StateBlock，3FS 客户端与 Entrypoint 匹配逻辑不在开源范围内。

### 3.2 吐字：Wide-EP + EPLB

生产并行配置 prefill EP2–8、decode EP64–128（`:47–49`），TP、CP 都不用：CP 实测端到端比 DP 慢最多 5%，还会恶化 expert 负载均衡（`:67`）。EPLB 用冗余专家加周期重排压不均衡，官方实测 moe_lb（最慢 rank / 均值）：prefill 1.045–1.074，decode 1.090（`:127`、`:131`），整体达到理想均衡离线基准的约 80%（`:155`）。11-28 之后，专家 shuffle 在昇腾上走 SHMEM UDMA 后端（`eplb/shuffle_ops.py`），NVIDIA 侧仍是 symm_mem/IPC。

### 3.3 DSpark：验证预算按置信度分配

draft 每步生成 5 个 tokens（`environ.py:130`），confidence head 给每个 draft 打接受率分，调度层把验证预算分给最可能被接受的前缀。官方数据：每步实际验证数从 5.00 降到 3.2–4.4，平均接受长度基本不变，生产工作点（60 并发/rank）吞吐 +4–7%，96 并发 +11%（`:299–316`）。这条路径本次重写：`csrc/engine/mtp_varlen.hpp:160–280` 改为模板化实现，新增各 rank 决策的 allreduce/allgather 同步；GPU 侧重算入口 `schedule_mtp_varlen.py:12–115` 也加了 NPU 分支。

### 3.4 ZOS：CPU 与 GPU 重叠，这次 prefill 也进了流水线

ZOS 把一步拆成 forward、post-process、schedule 三段错位重叠。第一篇记录的行为是「prompt 步当场 post-process 并清空 prev_step_state，流水线在每次 prefill 处排空」。本次改了这里：`worker.py:188` 的注释现在是「ZOS defers both prefill and decode post-processing to overlap the next forward」，当场处理的分支只剩非 ZOS 步，清空 `prev_step_state` 移到 flush 路径。生产里 P/D 本来就是分开的引擎，decode 引擎在偶发 prefill 时不再排空流水线。

### 3.5 FP4：三处量化

主 KV per-16 e4m3（NVFP4 去掉全局 scale），indexer KV 与 MoE 路由专家权重 per-32 ue8m0（MXFP4）（`:267–275`）。配合 SWA KV 的 MXFP8（528 B/token），V4.1-Flash 的持久化 KV 压到 890 B/token，逐层算式见本站 [KV cache 课第 7 讲](../../10_ai_related_course/kv_cache_course/07-deepseek-v41-kv-cache/README.md)。

### 3.6 给读过第一篇的读者：机制变化与行号对照

本次机制层面有四处实质变化：ZOS 的 prefill 延迟（3.4）、DSpark 重写与 DP 同步（3.3）、EPLB 的 `rebalance_experts_global` 删除（改为 `schedule_experts` 与各 rank 分层计算再 all_gather 的 `schedule_experts_distributed`，`eplb/policy.py:15–125`）、sampler 拆分（`sampler.py` 从 683 行缩到 83 行协调器，验证布局移入 `layers/target_sampling.py`，SO mask 改由 `structure_output/mask.py` 的 SoMaskBuffer 承担）。

| 第一篇引用（`774ce24`）                               | 现位置（`7008148`）                | 变化                            |
| ----------------------------------------------------- | ---------------------------------- | ------------------------------- |
| `worker.py:96–187` ZOS docstring                      | `:90–197`                          | prefill 也延迟 post-process     |
| `mtp_varlen.hpp:228–267`                              | 重写为 `:160–280`                  | 模板化 + DP 同步                |
| `sampler.py:55–88` 验证布局                           | 文件拆分                           | 移入 `target_sampling.py`       |
| `eplb/policy.py:73–140`                               | `:15–125`                          | `rebalance_experts_global` 删除 |
| `runtime_config.py:61–69`                             | `:51–63`                           | NPU assert 删除                 |
| `llm_engine.py:800–858` PD 空实现                     | `:829–887`                         | 移位，新增 `copy_decode_states` |
| `cache_engine.py:766–848` TO_CE                       | `:655–794`                         | 移位                            |
| `scheduler.hpp:288–295 / 373–451 / 1061–1122`         | `:333–339 / :419–497 / :1155–1215` | 移位                            |
| `config.py:151–173` 并行维度                          | `:160–184`                         | 移位，仍无 TP/PP                |
| `zos.cpp:142–195`、`yoco.py:19–21`、`config.py:13–16` | 原位                               | 未变                            |

开源边界本身没有变化：README 第 38–42 行的三项缺失（KV cache system、VE/Prefill/Decode 分离编排、DP 副本负载均衡）逐字未动，Q&A 里的四个 LB 与 kvcache-store 仍在仓库外。

## 四、口径演变与分平台账本

![图 9：闲时每卡时收入两本账](assets/deepinfer-09-ledger.png)

**图 9**｜斜纹为 10-09 口径（平台未注明），仅作参照，不作同平台对比。

两波披露的口径放在一起看：

| 指标                         | 2026-10-09                          | 2026-12-01                                               |
| ---------------------------- | ----------------------------------- | -------------------------------------------------------- |
| 平均输入长度                 | 77K                                 | 98.44K                                                   |
| 首字时延                     | 400 ms 平均 / 1000 ms P99           | P50 277 ms / P90 459 ms（SM100：205 / 380）              |
| 输出速度                     | 230 tps（每用户；代码场景 300）     | 137.9 tps（单流；SM100 238.9）                           |
| 每卡时收入                   | $38（谷价，全 fleet）               | $17.6 / ¥117.9（950DT）；$47.5 / ¥318.1（SM100），闲时   |
| KV TTL                       | 72 小时                             | 表格「大于 72 小时」；Q&A 细分 agent 72 h / chatbot 7 天 |
| prefill 每卡吞吐             | 60K → 1.5M tps（不含命中 → 含命中） | 950DT 26.03K → 929.6K；SM100 77.74K → 2.776M             |
| decode 每卡吞吐              | 14K tps                             | 950DT 7.409K；SM100 17.84K                               |
| 输入缓存命中率               | 96%                                 | 97.20%（两列共享）                                       |
| P:D 卡数                     | 接近 1:1                            | 950DT 1.24:1；SM100 1:1                                  |
| 闲时牌价（命中/未命中/输出） | $0.003 / $0.15 / $0.60 每 M         | ¥0.02 / ¥1 / ¥4 每 M，按 6.7 汇率与 10 月一致            |
| 观测窗口                     | 未说明                              | 2026-12-01 16:00–18:00（2 小时）                         |
| 集群总量                     | 155 万亿 tokens/天                  | 155 万亿 tokens/天（Q&A v0.2 维持）                      |

表中「SM100」指公告竞品列，按 Q&A 正文口径。

三个口径提醒。其一，TTFT 从「平均 / P99」换成「P50 / P90」，输出从「每用户」换成「单流」，不能连成趋势线。其二，吞吐与命中率本次都披露了，但 10 月是全 fleet 单列，12 月按平台拆成两列，两边不能直接连线；能确定的走势只有命中率 96% → 97.20%。其三，表格自带的对比显示 SM100 列的 TTFT 与单流速度都优于 950DT，「全球第一梯队」的自评与这组数字一致：第一梯队不是第一名。

「某竞品」列对应 Q&A 正文里标注为 SM100 的口径：47.5 美元与表格的 $47.5 / ¥318.1 逐位一致。除此之外，披露没有给出这一列的更多硬件信息，本文不作推测。

分平台账本（年收入 = 每卡时收入 × 8,760 小时）：

| 平台                     | 闲时每卡时收入  | 单卡年收入                   |
| ------------------------ | --------------- | ---------------------------- |
| SM100                    | $47.5（¥318.1） | 约 $416,100                  |
| 昇腾 950DT               | $17.6（¥117.9） | 约 $154,176                  |
| 10-09 口径（平台未注明） | $38             | $332,880（第一篇账本的基数） |

**收入行可以完整复算。** 表格加三个脚注（牌价、汇率、P:D 与负载折算）刚好构成自洽系统，两列收入都能从吞吐与命中率复算出来，以 950DT 为例：

```text
prefill 卡：929.6K tps × 3600 s × 80% = 2,677M tok/时
  97.2% 命中 × ¥0.02/M + 2.8% 未命中 × ¥1/M ≈ ¥127.0/卡时
decode 卡：7.409K tps × 3600 s = 26.7M tok/时 × ¥4/M = ¥106.7/卡时
P:D = 1.24:1 → (1.24 × 127.0 + 106.7) / 2.24 ≈ ¥117.9/卡时
```

SM100 列用同样算法得 prefill ¥379.3、decode ¥256.9，P:D 1:1 下平均 ¥318.1/卡时，同样逐位吻合。也就是说收入行不是独立测量，而是吞吐、命中率、牌价、负载折算的导出量；37% 的收入差距可以拆到因子上：prefill 计费吞吐差 3.0 倍，decode 吞吐差 2.4 倍，单流速度差 1.7 倍。两列里 prefill 卡的每小时收入都高于 decode 卡，方向与第一篇经济学文章一致，比值从 1.6 收窄到约 1.2。

昇腾卡的收入密度是 SM100 列的 37%。量子位的报道按人民币换算写作 37.4%；不管哪种写法，这个比值混合了定价、流量结构与利用率，不能读成硬件效率差。950DT 的整机成本没有公开，昇腾侧的单卡利润率测不出来；沿用第一篇 $30–40k 全栈 capex 的假设（NVIDIA 价位假设，对昇腾卡未必成立），2 年折旧下单卡利润率约 85–89%。这个数只说明「收入降到 37% 后账仍然成立」的量级，不是对 950DT 的真实测算。

**生产数字与自家离线基准对得上。** README 的 Performance benchmarks 一节（`README.md:89–94`）给出四个象限的离线帕累托曲线：SM100 与 Ascend 950 各测 prefill / decode，128K 上下文，decode EP64DP64、nextn=3 fixed + 75% 接受率（τ=3.25），prefill 带每序列 140 token 的 decoder bounded replay，复现命令在 `examples/sweep`。把公告表格对到自家曲线（数值为读图近似）：

| 对照点                        | 生产披露   | 自家离线曲线（对齐运行点，读图近似）                     | 生产/离线 |
| ----------------------------- | ---------- | -------------------------------------------------------- | --------- |
| SM100 decode @ 238.9 tps/用户 | 17.84K tps | 19.0–20.7K（128 req→23.7K@185 与 64 req→18K@287 间插值） | 86–94%    |
| SM100 prefill 不含命中        | 77.74K tps | 79.5K（batch 8,192，约 100ms/步近点）                    | ≈98%      |
| 昇腾 decode @ 137.9 tps/用户  | 7.409K tps | 7.9–8.25K（64 req→8.4K@130 与 32 req→6.8K@210 间插值）   | 90–94%    |
| 昇腾 prefill 不含命中         | 26.03K tps | 25.7–27.5K（batch 2,048 与 4,096 两点之间）              | 95–101%   |

组网注记：离线 prefill 为 SM100 4 卡（EP4DP4）/ 昇腾 8 卡（EP8DP8）。NVIDIA 侧的 4 卡取自 Q&A「HBM 允许下最小 EP/DP」原则，EP4 属于生产 EP2–8 配置族，但与生产 8 卡机组网不是同一配置；decode 两侧都是 64 卡、单 scale-up 域，SM100 侧装得下 64 卡的 NVLink 域是机架级形态（HGX 8 卡域装不下）。四个口径自洽点：①「含命中吞吐 = 不含命中 ÷ 未命中率」两侧精确成立（77.74K ÷ 2.8% = 2.776M；26.03K ÷ 2.8% = 929.6K）；②生产 decode 并发（17.84K ÷ 238.9 ≈ 75 路；7.409K ÷ 137.9 ≈ 54 路）分别落在自家曲线 64–128 与 32–64 req 采样区间内；③离线假设的接受长度 τ=3.25 与生产 DSpark 实际接受长度（Q&A：约 3.2–3.3）几乎一致，投机解码口径可比；④P:D 比例与吞吐闭合——SM100 侧 prefill 77.74K ÷ decode 17.84K = 4.36 个计算输入/输出，昇腾侧 1.24 ×（26.03 ÷ 7.409）= 4.36，两平台独立披露的四个数交叉出同一个工作负载不变量（推导值）；按未命中率 2.8% 折算计费输入约 156 个/输出，对应平均输入 98.44K 时每请求约 630 个输出 token。

## 五、总评

这次更新的实质是两件事：昇腾支持从文档变成一条完整的代码线（vendor 双版本、33 个昇腾算子、模型层 NPU 分支、UDMA 拓扑发现），收入口径第一次分平台。引擎机制是 10 月那套的延续与重写，没有出现新机制；开源边界逐字未动，三大件（KV store、P/D 编排、DP 负载均衡）仍然不在仓库里。

适合谁、不适合谁，与第一篇一致且更强了：研究 DeepSeek 怎么把 V4.1 在两种硬件上跑起来、复现引擎内部机制，核心代码从 10 月的约 5.3 万行涨到约 6.0 万行，昇腾侧第一次有了可对照的生产级实现；拿它替代 vLLM / SGLang 做通用在线服务仍然不合适，它只认 V4.1-Flash 一个模型。

适用边界：

- 全部性能与收入数字为厂商口径，「全球第一梯队」是自评；本文未实测。
- $38（10 月）的平台归属未获官方确认，10 月与 12 月的收入对比不成立；调价因素已由脚注牌价排除。
- 「某竞品」列的硬件信息披露仅到「SM100」为止，本文不作进一步推测。
- 37% 是收入密度比，混着定价、流量结构与利用率；950DT 整机成本未公开，昇腾侧利润率无法测算，文中 85–89% 依赖第一篇的 NVIDIA 价位 capex 假设。
- 表格吞吐是「满载」口径，收入行按 prefill 80% 负载折算，观测窗口只有 12-01 当天 16:00–18:00 两小时，日内波动与代表性未说明。
- 维护形态仍以单向披露为主：0 release/tag、294 个 open PR、六周合并 7 个，社区贡献能否持续进入主线待观察。
- 昇腾 benchmark 只有 README 里的帕累托图，正文未给绝对值，复现入口在 `examples/sweep`。

## 源文件索引

以下路径均相对 DeepInfer 仓库根目录，行号对应 HEAD `7008148`。

| 文件                                                 | 关键内容                                                | 引用点                                                                |
| ---------------------------------------------------- | ------------------------------------------------------- | --------------------------------------------------------------------- |
| `README.md`                                          | 硬件支持、缺失三件套、11-28 News、benchmark 配置        | 35, 38–42, 48, 94                                                     |
| `doc/inference_deployment_qa.md`                     | 分平台收入、EP 配置、存储与 TTL、moe_lb、DSpark 表、FP4 | 17, 33, 47–49, 67, 105, 127, 131, 155, 187, 235–241, 267–275, 299–316 |
| `deepinfer/worker/worker.py`                         | ZOS 延迟 post-process（含 prefill）                     | 90–197                                                                |
| `deepinfer/worker/runtime_config.py`                 | batch invariant 平台无关                                | 51–63                                                                 |
| `csrc/engine/mtp_varlen.hpp`                         | DSpark 调度重写 + DP 同步                               | 160–280                                                               |
| `deepinfer/model_executor/layers/sampler.py`         | 83 行协调器                                             | 全文件                                                                |
| `deepinfer/model_executor/layers/target_sampling.py` | 验证布局、SO mask 应用                                  | 71, 104, 307–308, 469                                                 |
| `deepinfer/structure_output/mask.py`                 | SoMaskBuffer                                            | 全文件                                                                |
| `deepinfer/model_executor/eplb/policy.py`            | `schedule_experts(_distributed)`                        | 15–125                                                                |
| `deepinfer/model_executor/eplb/shuffle_ops.py`       | GPU IPC / NPU SHMEM UDMA                                | 全文件                                                                |
| `deepinfer/model_executor/layers/tilelang_ops/asc/`  | 昇腾版 TileLang 算子 ×33                                | 目录                                                                  |
| `deepinfer/model_executor/models/v4_modules/`        | Mega Gate / Mega-MHC NPU 分支                           | 目录                                                                  |
| `deep_cluster/hardware/ascend.py`                    | ubcore / davinci 拓扑发现                               | 全文件                                                                |
| `doc/images/*_pareto*.png`                           | 离线基准帕累托曲线（本文读图取数）                      | 目录                                                                  |
| `deepinfer/npu_ops/`                                 | 导入补丁 + VE attention（3 文件）                       | 目录                                                                  |
| `deepinfer/environ.py`                               | NEXTN 默认 5                                            | 130                                                                   |
| `csrc/engine/zos.cpp`                                | ZOS remap（未变）                                       | 142–196                                                               |

## 参考资料

- 深度求索公众号：《[DeepSeek 开源生产级昇腾推理代码：国产算力换挡提速](https://mp.weixin.qq.com/s/8Y1J1SYx3F6qTCtIlD3pWg)》，2026-12-01。
- 量子位：《[刚刚，DeepSeek 开源华为昇腾生产级推理代码！已跑起 DeepSeek V4.1](https://mp.weixin.qq.com/s/4-OAgyiYYP4WzS2h5ZRAxw)》，2026-12-01。
- [DeepSeek V4.1 Flash Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md) v0.2，2026-12-01。
- 系列（一）：[155 万亿 tokens/天背后的引擎：DeepInfer 源码拆解](deepinfer-source-deep-dive.md)，基线 `774ce24`。
- 本站：[DeepSeek 推理集群单卡经济学](../cost_analysis/deepseek_inference_cluster_unit_economics.md)，10-09 口径的单卡账本；本篇的分平台账本与它互补。
- 本站：[KV cache 课第 7 讲](../../10_ai_related_course/kv_cache_course/07-deepseek-v41-kv-cache/README.md)，890 B/token 的逐层算式。
- [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)，模型权重。
- [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe)，MIT，API 协议与 token 编解码组件。

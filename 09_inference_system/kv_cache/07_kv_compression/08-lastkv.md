# 只留最后一层的 KV Cache：LastKV 把长上下文缓存压向 1/L（ICLR 2027 深读）

> **论文**：Last Layer Key-Value Cache is All You Need（LastKV），Zefan Cai 等 9 人，威斯康星大学麦迪逊分校 + Adobe
> **版本**：COLM 2026 Efficient Reasoning Workshop Spotlight（PDF，2026-10-02 编译）；ICLR 2027 已录用（2026-12-29 见报，OpenReview 因反爬未能直核，审稿细节为媒体转述口径）
> **开源**：[Zefan-Cai/LastKV](https://github.com/Zefan-Cai/LastKV) @ `cbc0bf6`（2026-12-29 clone）；权重 [MrSaltForest/LastKV-LLM-8B-Base](https://huggingface.co/MrSaltForest/LastKV-LLM-8B-Base)
> **核对**：2026-12-29。数字对论文文本层与作者博客（2026-12-16 版）双源核对，代码指控逐行读仓核验

## 结论先行

LastKV 对 Transformer 只动了一处：每个历史 token 不再每层各存一份 KV，只保留最后一层那份，其余所有层直接读它。缓存量从 `L·T` 走向 `T + (L−1)·C`（L 是层数，C 是 chunk 大小），长上下文趋近 `1/L`。这篇论文把一个 2020 年就出现过的想法做成了能训、能测、能服务的完整工作。口径怎么膨胀、复现链哪里断，本文一并记录。

本文的四条主张：

1. 显存收益真实且巨大：3B 模型在 128K 上下文、4K chunk 下，KV 缓存实测从 36 GiB 降到 3.75 GiB（9.6 倍），LLM 的保留率稳定在 10.2%–10.4%。
2. 「又小 10 倍又更好」是两套实验拼出来的：显存数字出自随机初始化、未验证性能的模型（论文附录原话「只测运行开销」），质量证据来自 760M 从头预训练与 8B 续训；训练每步慢 8%–13%，注意力计算量一分未减。
3. 收益的大头来自「深层结论回流给浅层」，而非压缩本身：去掉反馈的对照模型，长上下文 RULER 从 17.52 掉到 9.43，比标准 Transformer 的 16.52 还低。把它当有损压缩用，得不偿失。
4. 工程侧已可用但带伤：8B 权重已发布、vLLM 0.25 后端已给出；开源数据管线存在两处会破坏复现的 bug（本文读码确认，详见第五节）；rebuttal 补测显示单请求解码无提速，收益要在并发容量上兑现（媒体转述口径）。

## 一、从一条「彻底解决」的帖子说起

2026 年 12 月 26 日，第一作者蔡泽凡在 X 上发帖，宣布「彻底解决了 KV Cache 问题」：128K 上下文的缓存占用从 36 GiB 降到 3.75 GiB，性能不降反升。原帖没有附论文和代码链接（[报道](https://finance.sina.com.cn/wm/2026-12-29/doc-inkftiua1567042.shtml)口径）。

第二天，Adobe Research 研究员江翰文公开提出异议。他认可这项研究的实验结果，也肯定了蔡泽凡的贡献，分歧在措辞：KV Cache 优化是一串工程权衡，把特定条件下的实验结果说成「彻底解决」超出了结论本身。他还提到两点：合作者事先不知道这条帖子；几天前的 JEPA 事件已经演过一遍同样的剧本。技术层面他补了一句，36 GiB 的参照系是标准 Transformer，YOCO 加上工程优化可以压得更低。

12 月 28 日，知乎出现一篇 283 赞的[长评](https://www.zhihu.com/question/2120335283216462045/answer/2120926317084464095)，列出六条指控，其中两条是代码级 bug。12 月 29 日，媒体确认论文已被 ICLR 2027 录用，初审评分 2、2、3（两份 Weak Reject、一份 Weak Accept），靠 rebuttal 和 AC 翻盘。

事件线到此齐了。本文不采信任何一方的宣传词，把论文文本层、作者博客、开源仓库三方摆在一起逐条核对；核验结果散布在下面各节，第五节集中给出。

## 二、机制：把 KV Cache 变成所有层共用的递归状态

### 2.1 一处改动：历史只存顶层

标准 Transformer 里，第 `t` 个 token 在第 `ℓ` 层做注意力，读的是历史 token 在**同一层**的 KV。LastKV 把历史部分换成最后一层（第 `L` 层）的 KV：

```text
A_t^ℓ = Attn( q_t^ℓ, [ K^L_{<t} ; k^ℓ_t ], [ V^L_{<t} ; v^ℓ_t ] )
```

方括号是沿序列维拼接。也就是说，第 1 层处理新 token 时，读到的历史是最后一层算出来的 KV：深层网络对过去的加工结果，浅层现在也能直接用。QKV 投影、残差、FFN 全部不动（论文 §4.1，式 3）。

![缓存布局对比：标准 Transformer 每层各存一份全部保留，LastKV 历史只留最后一层、各层共用](../../assets/lastkv-01-cache-layout.png)

### 2.2 chunk 化：把串行依赖圈在边界上

逐 token 做上面的替换会把训练退化成 RNN：第 2 个 token 的第 1 层要等第 1 个 token 算到第 24 层。LastKV 的做法是按 C 个 token 切 chunk（语言模型实验用 C = 4,096）：chunk 内部照常做并行因果注意力，整块过完所有 L 层之后，它的顶层 KV 才追加进共享历史，交给后续 chunk。一条 T 个 token 的序列，串行步数从 T 降到 `T/C`（论文 §4.2，式 5）。

### 2.3 blending：抹平 chunk 边界

chunk 边界两侧的 query 读到的是两套 KV：边界前一个位置读同层 KV，边界后一个位置读顶层 KV。论文量出了这个突变：不加处理时，边界后第一个 token 的 NLL 比前 32 个位置的均值高出 1.20 nats，注意力分配的 Jensen–Shannon 散度跳变 0.246（附录 B，表 6）。

修法是 previous-chunk blending：刚算完的 chunk 多保留一份逐层 KV，下一 chunk 读它时与顶层 KV 做线性插值，`K̃ = (1−α)·K_逐层 + α·K_顶层`。`α` 由每个 KV head 一个可学习的 sigmoid 门给出，K、V 共用，初始 0.5（式 6–8）。加回之后，首 token 超出降到 0.046 nats，注意力份额在边界两侧持平（77% 到 81%）。代价是缓存公式里的 `(L−1)·C` 项：一个 chunk 的逐层 KV 永远在架上。

### 2.4 反馈不只是省显存

![跨 chunk 递归示意图：顶层 KV 反馈给下一 chunk 的每一层，训练时梯度沿共享 KV 反传](../../assets/lastkv-02-recursion-feedback.png)

如果只是换个地方存 KV，收益有限。LastKV 的关键选择是把共享 KV 留在计算图里：后面 chunk 的 loss 沿共享 KV 反传进前面 chunk 的深层计算，形式上就是跨时间与深度的 BPTT。论文附录 A 用随机初始化的小模型做了梯度探针：标准 Transformer 的浅层梯度能到达的高层历史单元是 35 格中的 0 格，LastKV 是 35 格全部；把共享 KV 从图里 detach（前向完全不变），立刻归零。换个角度看首 chunk：它的梯度只有 7.9% 来自自己的 loss，60.1% 来自后面的 chunk。早期上下文主要被「未来」训练。

第四节的消融会回答「这个反馈到底值几分」。

### 2.5 两处自由度：读哪一层、切多长

反馈源不一定是最后一层。论文附录 J.1 与图 7 把源深度从 1/12 扫到 6/6：视角合成的两个数据集都随源加深单调变好（Objaverse 22.05 → 25.97 dB，DL3DV 16.67 → 17.80），末层最优；短上下文语言模型的 PPL 却在 5/6 层最低（52.23），末层回升到 52.64。哪层最优由任务决定，作者博客把它列进「我们还不知道」。

chunk 大小是另一个旋钮。32K 上下文下，试过的最小 chunk（1,024 token）tail loss 最低（3.0862），chunk 越大损失越高；训练开销朝反方向走，见 3.3 节的 2.11 倍对 1.08 倍。短上下文里 PPL 对 chunk 大小不敏感，只有最小的 128 token 略好。质量与吞吐的取舍没有自动答案，论文按 4K 定参。

## 三、「缩小 10 倍」的精确口径

### 3.1 36 GiB 与 3.75 GiB 的来历

实测设置在附录 I.1：BF16、标准多头注意力、batch 1、4K chunk、128K 上下文、混合权重固定 0.5，A100-SXM4-80GB。以 3B 模型反推：每层所有 head 的 K、V 维度合计 3,072，一个 token 在一层的 KV 占 `2 × 3072 × 2 B = 12 KiB`；一个 chunk 在一层的 KV 是 48 MiB。标准 Transformer 存 32 个 chunk × 24 层 = **36 GiB**。LastKV 存 32 份共享顶层 KV，外加每层两个大小为一个 chunk 的缓冲（当前 chunk 与 blending 用的上一 chunk），合计 `(32 + 48) × 48 MiB =` **3.75 GiB**。比值 9.6。

各模型 prefill 后的物理 KV（表 10，decode 128 token 后数字几乎不变）：

| 工作负载      | Transformer | LastKV    | 保留率 |
| ------------- | ----------- | --------- | ------ |
| LLM 760M      | 18.000 GiB  | 1.875 GiB | 10.4%  |
| LLM 1.5B      | 25.000 GiB  | 2.562 GiB | 10.2%  |
| LLM 3B        | 36.000 GiB  | 3.750 GiB | 10.4%  |
| 视频 1.3B     | 11.247 GiB  | 1.982 GiB | 17.6%  |
| 视角合成 8 层 | 0.375 GiB   | 0.047 GiB | 12.5%  |

### 3.2 这两个数字出自随机初始化的模型

附录 I.1 原话：「1.5B and 3B use matched random initialization, so they measure runtime only」。作者博客说得更直白：这些配对「measure runtime only」。质量证据在完全另一组实验里：从头预训练最大做到 760M，8B 走的是续训。「小 10 倍」和「更好」从未在同一次实验里同时成立。宣传帖把它们捏在一句话里，是整个争议的起点。

### 3.3 三个代价

训练更慢。表 11：760M 在 32K 上下文、开激活检查点时，Transformer 每步约 2.93 s；LastKV 用 4K chunk 是 3.28 s（1.13 倍），8K chunk 3.16 s（1.08 倍），1K chunk 6.23 s（2.11 倍）。chunk 越小反馈越频繁、质量越好，但串行步数越多。论文最终取 4K。

注意力照旧。省下的只有存储；每个 query 还是读全部历史，`O(T²)` 的计算量一分未减。吞吐还取决于 kernel 与缓存布局，论文博客把这条列进「我们还不知道」的第一条。

短上下文折扣大。缓存比率是 `1/L + (1−1/L)·C/T`：128K 时约 1/10，8K 上下文配 4K chunk 时约 1/2。「10 倍」是长上下文的专属结论。

## 四、效果地图：四个域加一个 8B

| 域              | 设置                             | 结果                                                                                                              | 但书                                                                                                          |
| --------------- | -------------------------------- | ----------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| 长上下文预训练  | 124M/760M 从头训，32K 上下文     | 124M：RULER 均值 20.05 对 Transformer 16.52，32K 处 13.97 对 8.93；760M：34.3 对 34.2，持平，tail loss 2.556 最低 | 124M 的 tail loss 反升（3.1067 对 3.0869）；760M 在 4K/8K 段落后                                              |
| 短上下文预训练  | 4K 上下文，20 tokens/参数        | 124M：PPL 52.6 对 54.7，十任务均值 42.5 对 41.5；760M：25.9 对 26.6                                               | PPL 不是最优：124M 输给 YOCO 的 52.2，760M 输给 Mamba-2 的 25.7                                               |
| 状态跟踪        | 七族合成任务，2K 上下文          | 七族全部高于 Transformer：MQAR 68.4 → 100.0，模式切换 78.8 → 92.6                                                 | LaCT 在模和上更高（25.6 对 21.3），Mamba-2 在群词问题上远高                                                   |
| 视角合成 / 视频 | 8 层 NVS 模型；1.3B/14B 视频微调 | DL3DV 17.80 对 17.41 dB；VBench 81.8 → 82.4（1.3B）、80.3 → 81.6（14B）；用户研究 355:85、326:114                 | 14B 的 imaging quality 66.9 → 62.8 下降；Objaverse 一侧 LastKV 用训练中随机视角评测（作者自标 †，不可直接比） |
| 8B 续训         | 同 1.7T 语料、8K 窗口、18,432 步 | 17 项基准均值 46.21 → 48.62；编程涨最猛                                                                           | 见下文，提升高度集中在编码两项                                                                                |

表 1 的对照组铺得宽：滑窗、线性注意力一族（Mamba-2、DeltaNet、Gated DeltaNet、Kimi Delta Attention）、稀疏注意力（NSA、MoBA）、测试时训练（LaCT）、跨层共享（YOCO、HySparse）各有人上榜。LastKV 没有横扫：124M 段 HySparse 以 18.74 紧随其后，760M 段 MoBA 与 Transformer 并列 34.2。状态跟踪的训练曲线（图 4b，博客读图口径）是另一幅景象：LastKV 约 7.8K 步到达标记的目标精度，Transformer 要约 26.7K 步。

8B 的数字要拆开看。HumanEval 从 36.46 提到 50.30（+13.84），HumanEval+ 从 30.39 到 44.63（+14.24），两项合计贡献了均值净增量的 68.5%；把这两项拿掉，15 项均值只从 47.92 到 48.77。窗口内的检索反而回退：RULER@8K 约 86 对 73。窗口外是碾压局：32K 处约 22 对 12，64K 起 Transformer 归零，LastKV 在 256K 还有 5.38，BABILong@128K 9.00 对 0。买 LastKV 的 8B，买的是长度外推和编程。

全文最有信息量的一张表是反馈消融（图 8）。对照组把同样的顶层 KV 只交给最终 target、不在构造上下文时复用，其余全部相同：长上下文 RULER 从 17.52 掉到 9.43，低于 Transformer 的 16.52；NVS 掉 0.66/0.48 dB；VBench 掉 0.54；tail loss 纹丝不动。这份对照把两件事拆开了：**缓存变小的功劳在共享，任务变好的功劳在反馈**。只图省显存的读者，LaCT 一类的固定状态递归可能更省事。

## 五、审稿、锐评与两条代码 bug

### 5.1 审稿线（媒体转述口径）

初审 2、2、3，两份 Weak Reject。审稿人点名的问题包括：ACL 2024 的 LCKV（[Layer-Condensed KV Cache](https://aclanthology.org/2024.acl-long.602/)）早已提出「所有层的 query 共用顶层 KV」，而 LastKV 没有引用它。本文对论文全文做了检索，「LCKV」「condensed」零命中，这个批评属实。两者想法同源，差别在实现路径：按锐评对 LCKV 的解读，它靠多轮迭代前向来逼近共享语义（首轮各层用零占位 KV，次轮起读上一轮的顶层 KV）；LastKV 把这层逼近换成 chunk 边界上的显式递归，一轮到位，代价是 chunk 间的串行依赖。作者在 rebuttal 里给的区隔与此一致。针对推理效率的质疑，作者补了 vLLM 实验（数字见 6.4）。AC 的最终意见承认实际推理收益仍然有限。

OpenReview 处于反爬状态（API 与页面均返回浏览器验证），审稿细节无法从原帖直核，本小节整体按媒体转述口径采信。报道同时给出了另一个 OpenReview 链接（`HkC21QUD8D`），应为审稿线程所在，同样未能直核。

### 5.2 知乎六条锐评的逐条核验

那篇 283 赞的锐评[列了六条](https://www.zhihu.com/question/2120335283216462045/answer/2120926317084464095)。本文逐条对论文文本层与 `cbc0bf6` 的代码做了核验：

| #   | 指控                                                                                                                                            | 本文核验                           | 结论             |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- | ---------------- |
| 1   | 「小 10 倍」的 3B 模型随机初始化，性能从未验证                                                                                                  | 附录 I.1 原文与博客自认            | 成立             |
| 2   | 主表三个规模用了三种 KV 构造（124M `perlayerkv`、760M `sharekv`、8B `reusekv`）；760M 若用 `reusekv`，RULER 只有 30.7，低于 Transformer 的 34.2 | 表 1 脚注与表 7 原文               | 成立             |
| 3   | 8B 均值提升的 68.5% 来自 HumanEval 双项                                                                                                         | 文本层确认 +13.84/+14.24，重算一致 | 成立             |
| 4   | MMLU-Redux 上 Transformer 16.5% 空答案计错分（59.36 对 65.52）                                                                                  | 表 5 带 † 脚注，博客明文承认       | 成立（作者自认） |
| 5   | 预处理脚本把整份数据写进每个分片                                                                                                                | 读码一致，见 5.3                   | 读码成立         |
| 6   | 训练管线跳过拼接切分，跨 chunk 反馈不会发生                                                                                                     | 读码一致，见 5.3                   | 读码成立         |

指控 2 还有一层工程含义。`perlayerkv` 让每个接收层用自己的投影处理顶层隐藏状态，124M 上效果最好，但推理时面临两难：只缓存顶层隐藏状态，读历史就要逐层重算投影；把各层投影结果都存下来，共享省下的显存大部分又吐回去。三条构造各有各的账，论文没有给出选择规则。

指控 5、6 是代码级问题，下一节展开。

### 5.3 两条代码 bug 的读码过程

**Bug A：每个分片写入整份数据。** `llm/train/data/prepare_long_data_collections.py` 的分片导出循环（68–77 行）先 `shuffle` 打乱数据，再用 `dataset.shard(...)` 切出第 i 份，然后取 `shard.with_format("arrow").data.table` 直接写盘：

```python
shard = dataset.shard(num_shards=args.num_shards, index=i, contiguous=True)
table = shard.with_format("arrow").data.table   # 取到的是分片共用的原始表
```

`.data.table` 拿到的是底层完整表，绕过了按索引取行的步骤。锐评作者给出了实测：按仓库要求的 `datasets==3.4.0`，512 条样本切 256 份，生成的 256 个文件逐字节全同，每条样本重复 256 次；把该行改成 `shard.with_format("arrow")[:]` 即按索引取出对应数据。本文读码与指控一致，未复跑实测（需要该版本 datasets）。

**Bug B：预切分数据绕过拼接逻辑。** 训练文档声称：预处理文档会在训练时拼接、按 32,768 token 切成样本。但 `llm/train/flame/data.py` 的迭代器（172–206 行）对带 `input_ids` 的样本直接 yield，不进 token 缓冲：

```python
for sample in self.tokenize(self.data):
    if isinstance(sample, dict) and 'input_ids' in sample:
        yield sample
        continue          # 拼接与定长切分都不会发生
```

而 Bug A 那个脚本产出的恰恰是 `input_ids`。更关键的是 `llm/train/PROVENANCE.md` 明文写着这两个组件就是要配套用的：`flame/data.py` 改成接受预切分 `input_ids`，「so the Arrow shards written by `data/prepare_long_data_collections.py` train without re-tokenization」。按现在的代码串起这条链：每篇文档各成一个训练样本，长度不足一个 chunk，一次跨 chunk 反馈都不会发生。锐评的例子：16 篇 2,048 token 的文档，按文档描述应拼成一条 8 chunk 的样本，实际得到 16 条连一个 chunk 都凑不齐的样本。

**影响怎么定性**：这两条打的是开源复现链，不是论文结果本身，没有证据表明论文数字有问题；但按当前代码复训 8B，既会用错数据，也触发不了论文的核心机制。修复都不难，锐评甚至给出了改法。issue 区在锐评发布时尚无回应，复现结论以修复后的代码为准。

### 5.4 作者自己的口径

作者博客（2026-12-16）是目前最诚实的二手材料。TL;DR 直接写明「1.5B and 3B use matched random initialization」「a training step takes 1.10–1.13× as long」，末尾一节 [What we still don't know](https://zefancai.com/en/blog/lastkv) 列了八条：注意力仍平方；`1/L` 不约束训练显存；三种 KV 构造没有选择规则；反馈到底携带什么信息不知道；所有结果是单次训练，34.3 对 34.2 应读作平局；124M 的 tail loss 回退原因不明。论文附录的自我限定同样密集，比如「式 (10) 的推理缓存计数不构成训练显存的上界」「表 6 的对比不是独立种子估计」。这种自我限定的密度，在近期论文里并不多见。

## 六、对推理系统的意义

### 6.1 容量公式换轨

KV 容量规划的老公式 `M = 2 · L · T · n_kv · d_h · bytes`，在 LastKV 形态下换成 `T + (L−1)·C` 加每层两个 chunk 缓冲（论文实测口径为 `T + 2LC`）。压缩轴从「每层压多少」（GQA、MLA）换成「存几层」（只存 1 层）。两者正交，理论上可以叠加。

### 6.2 与 MLA 的分工

DeepSeek 的 MLA 解决的是「每份 KV 多大」，LastKV 解决的是「存多少份」。前者的模型照常每层各存，后者把 L 份合成 1 份。代价结构也不同：MLA 兼容既有推理栈的 KV 粒度，LastKV 要求模型本身按新架构训练或续训，KV 的读写时序还多出 chunk 边界这个维度。

### 6.3 服务化现状

开源仓的 `vllm/` 子项目是 vLLM 0.25 后端，服务已发布的 8B 权重（架构名 `CustomRecurrentMarinAKV254ReuseKVForCausalLM`，`akv254_kv_mode` 为 `reusekv`）：chunk 对齐调度、CUDA graph 解码、paged KV blocks、跨请求 prefix cache 复用，已在 H100（SM90）验证。后端实现在 `vllm/src/lastkv/vllm/backends/recurrent_vllm/`（缓存改写、块布局、runner 等模块，另有 SM90 专用旁路）。限制写得很清楚：单卡单模型，无张量并行、无流水线并行。一个查证提示：`vllm/README.md` 里写的权重路径 `ZefanCai/LastKV-LLM-8B-Base` 在 HF 公开列表中不存在，实际发布在 [`MrSaltForest/LastKV-LLM-8B-Base`](https://huggingface.co/MrSaltForest/LastKV-LLM-8B-Base)（2026-12-29 经 HF API 核实，架构名一致）。想复现「10 倍」体感，这条路径是通的；论文正文没有给吞吐数据，见 6.4。

### 6.4 收益在哪里兑现（rebuttal 数据，媒体转述口径）

针对审稿人的推理效率质疑，作者在 rebuttal 补了单张 H100、8B 模型的 vLLM 测试：128K 上下文单请求解码 80.7 → 81.0 tokens/s，几乎没有变化；显存装不下所有长会话时，128K、16 路并发的总吞吐从 11.3 提到 141 tokens/s（约 12.5 倍）；另一组 8B 测试里，128K/256K 的峰值显存分别降约 44%/62%（低于 KV 理论降幅，权重和工作区占大头）。这些数字与机制自洽：**单请求不提速，收益全部在并发容量上兑现**，前提是 KV 显存恰好是瓶颈位。

### 6.5 重训门槛

LastKV 不是 SnapKV 那类即插即用压缩，落地路径只有从头预训练或续训。8B 续训实验同时说明：窗口内检索会回退，换来的长度外推和编程收益是否合算，取决于业务在窗口外的真实暴露。

## 七、总评

**判断一：想法不新，做成是新的。** token 级反馈在 2020 年的 Feedback Transformer 里就有，顶层 KV 共享在 2024 年的 LCKV 里就有（尽管论文没引它）。LastKV 的新贡献是把这件事做成能训的工程组合：chunk 级并行保住训练效率，blending 抹平边界，梯度留在共享 KV 里换来跨时间的信用分配，再加四个域的验证。反馈消融（RULER 17.52 对 9.43）是全文最重的一张表，它把「KV Cache 可以是一个活的递归状态」从口号变成了测量结果。

**判断二：正文与附录之间存在真实的落差。** 附录 A 到 J 给每条证据主动加限定，博客列了八条「我们还不知道」，这种自我校准在近期论文里少见。但标题的宣称强度、主视觉的「36 → 3.75 GiB」，与附录写明的随机初始化口径之间，隔着一条作者自己清楚、读者未必知道的缝。宣传帖把这层缝踩掉了，媒体又放大一级。

**判断三：最重的问题不在论文里，在开源仓里。** 数据管线两处 bug 若被社区确认，8B 复现链是断的；三种 KV 构造没有选择规则，主表跨构造混用也让横向比较打折扣。在修复落地、第三方复现出现之前，把它当「已验证的推理系统组件」为时尚早。

折扣清单（引用数字时逐条带上）：

- 「10 倍」是长上下文、推理存储口径；短上下文约 2 倍；训练每步慢 8%–13%；注意力 `O(T²)` 不变
- 显存数字出自随机初始化模型；质量证据是 760M 从头加 8B 续训，两套实验
- 主表跨三种 KV 构造（`perlayerkv`/`sharekv`/`reusekv`）混用，无统一最优；全部单种子
- 8B 均值 +2.41 的 68.5% 由两项高度相关的编码基准贡献；MMLU-Redux 存在空答案失真（作者自认）
- 开源数据管线两处 bug（本文读码确认，未复跑实测）；未引用最近先验 LCKV
- 审稿过程与 rebuttal 数字为媒体转述口径（OpenReview 反爬）；录用为 ICLR 2027，初审 2/2/3

## 源文件索引

| 文件                                              | 内容                                 | 本文引用点               |
| ------------------------------------------------- | ------------------------------------ | ------------------------ |
| 论文 §4.1，式 (3)                                 | 顶层历史替换层内历史                 | 2.1                      |
| 论文 §4.2，式 (5)–(8)                             | chunk 化与 previous-chunk blending   | 2.2、2.3                 |
| 论文 式 (9)–(10)                                  | 缓存计数与比率                       | 三                       |
| 论文 §5.1–5.5，表 1–5                             | 四域实验与 8B 续训                   | 四                       |
| 论文 §5.7，图 7、8                                | chunk 大小、源深度、反馈消融         | 四                       |
| 论文 附录 A，图 2                                 | 梯度探针协议与结果                   | 2.4                      |
| 论文 附录 B，表 6、图 3                           | 边界突变与 blending 度量             | 2.3                      |
| 论文 附录 I.1，表 10–11                           | 显存与训练时间实测（随机初始化口径） | 三                       |
| 论文 附录 J.1，表 7、12                           | 三种 KV 构造对比                     | 5.2                      |
| `llm/train/data/prepare_long_data_collections.py` | 数据分片导出                         | 5.3（Bug A，68–77 行）   |
| `llm/train/flame/data.py`                         | 训练数据迭代器                       | 5.3（Bug B，172–206 行） |
| `llm/train/PROVENANCE.md`                         | 两组件配套使用声明                   | 5.3                      |
| `vllm/` 子项目                                    | vLLM 0.25 服务后端                   | 6.3                      |
| 作者博客（2026-12-16）                            | TL;DR、八条未解问题                  | 5.4 等多处               |

## 参考资料

- 论文：[OpenReview 7EzHdJarRE](https://openreview.net/forum?id=7EzHdJarRE)（COLM 2026 ER Workshop Spotlight PDF）；报道给出的审稿线程 [HkC21QUD8D](https://openreview.net/forum?id=HkC21QUD8D)（未能直核）
- 作者博客：[Last Layer KV Cache is All You Need](https://zefancai.com/en/blog/lastkv)（2026-12-16）；中文研究页 [只需最后一层的键值缓存](https://zefancai.com/zh/research/lastkv)
- 开源：[GitHub Zefan-Cai/LastKV](https://github.com/Zefan-Cai/LastKV)（本文基线 `cbc0bf6`）；权重 [MrSaltForest/LastKV-LLM-8B-Base](https://huggingface.co/MrSaltForest/LastKV-LLM-8B-Base)
- 先验工作：[LCKV: Layer-Condensed KV Cache（ACL 2024）](https://aclanthology.org/2024.acl-long.602/)；[Feedback Transformer（2020）](https://arxiv.org/abs/2002.09402)；[YOCO（NeurIPS 2024）](https://arxiv.org/abs/2405.05254)
- 社区：[知乎问题「KV Cache 缩小了 10 倍」](https://www.zhihu.com/question/2120335283216462045)；[AI碗吞贬六条锐评（283 赞）](https://www.zhihu.com/question/2120335283216462045/answer/2120926317084464095)；[白露未晞me 的回答](https://www.zhihu.com/question/2120335283216462045/answer/2121080072899662124)
- 事件报道：[新浪财经转 PaperWeekly「又一个难题被『彻底解决』？」](https://finance.sina.com.cn/wm/2026-12-29/doc-inkftiua1567042.shtml)（2026-12-29）；[网易转载](https://www.163.com/dy/article/LF9BTVJ605568W0A.html)
- 当事人原帖：[蔡泽凡 X 帖（2026-12-26）](https://x.com/Zefan_Cai/status/2136583129792159988)；[江翰文异议](https://x.com/hanwenjiang1/status/2136764247548055990)

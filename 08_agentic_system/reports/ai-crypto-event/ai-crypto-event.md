# AI 发现的密码学弱点影响了什么：一次「银河级」攻击的完整拆解

> **元信息**：2026 年 11-12 月「AI 与密码学」事件的分析篇。素材为 15 份原文存档（[references/](references/)，抓取于 2026-12-07）：CIRG 首份评估、Anthropic-OpenAI 联合声明、九公司联合声明、ONCD/NSA/CISA 三方声明、Anthropic 七月研究文章、Aaronson 与 Valsorda 两篇专家博客、Cloudflare 团队博客、NIST 声明、Schneier 与 Bellovin 两篇英文专家博客，以及四家分析媒体。关键数字全部回源到一手文件核对过；无法回源的传闻在文中逐条标注「传闻」。整理日期 2026-12-07。

## 结论先行

综合截至 12-07 的公开证据：没有任何在用密码系统被攻破；被改变的是数学安全估计、对 256 位椭圆曲线的信心，以及迁移与披露的两张时间表。信心动摇也已经在链上留下动作：沉睡十几年的早期比特币开始向新格式地址做防御性迁移，但未见抛售。

- **被攻破的东西为零。** 所有在用算法（AES、SHA-2/3、RSA、ECC、ML-KEM/ML-DSA）都没有公开的可运行攻击。
- **被下调的是数学安全估计。** 结构化格拿到 `n^O(log n)` 量子算法、格同构类候选 HAWK 的有效密钥强度减半，两者都在理论层面，未触现实参数。
- **被动摇的是 256 位椭圆曲线的信心。** NSA 公告的排除法点名加专家判读指向它；公开证据为零，属推断口径。
- **被实际改写的是两张时间表。** 密码迁移从数年压缩到 2027（两家实验室自身系统、Cloudflare 全公司）；数学漏洞的披露从无制度到有了 CIRG（Cryptography Incident Review Group）这个载体。

两家各自发现了什么、针对什么算法、强度几何，都只能等后续披露。12-03 至 12-05 各家的反应（提前迁移、调整证书策略、收紧淘汰时间表）指向的都是这块空白。四条的依据、信源与适用边界都在后文，分层明细表见 §八。

## 一、事件重放：从保密到市场恐慌的十天

这件事的公开记录分两段：第一段是六到十一月的长期铺垫，第二段是十一月底到十二月五日的密集爆发。先把时间线摆出来（「信源」列指向 [references/](references/) 存档编号）：

| 日期           | 事件                                                                                                                                                                                                                                                                                                                                          | 信源         |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ |
| 06 月          | Anthropic 把 HAWK 攻击告知 HAWK 作者；并向美国政府与产业伙伴送副本（[8]，未注明副本时点）                                                                                                                                                                                                                                                     | [8]          |
| 06 月          | 总统签署 EO 14412《Securing the Nation Against Advanced Cryptographic Attacks》                                                                                                                                                                                                                                                               | [9]          |
| 07-28          | Anthropic 发表《Discovering cryptographic weaknesses with Claude》：HAWK 有效密钥强度减半、7/10 轮 AES 攻击提速 200-800×                                                                                                                                                                                                                      | [8]          |
| 11-16          | Anthropic 把一批格密码学数学结果送达 CIRG 部分成员                                                                                                                                                                                                                                                                                            | [1]          |
| 11 月下旬      | 传闻期：AI 实验室手握重大密码学发现的猜测在研究社区流传；Aaronson 在博客确认「袋子里有猫」但拒绝猜测具体内容；加密货币高管 Hoskinson 用论文标题的哈希值「承诺」标题存在，随后有人用 Gemini 与 Fable 逐项猜解出了标题本身                                                                                                                      | [4]          |
| 11-30          | Anthropic 公开四篇格密码学论文与 Lean 形式化证明；CIRG 同日发首份评估：理论进展，「galactic」，对 NIST 标准无实际威胁                                                                                                                                                                                                                         | [1, 4, 5]    |
| 12-01          | Cloudflare 团队发博客《Post-quantum cryptography is still safe》                                                                                                                                                                                                                                                                              | [10]         |
| 12-02          | ONCD/NSA/CISA 三方联合声明：美国 SI（Super Intelligence）公司已披露影响部分在用密码学的发现，评估为「非即时、非广泛」威胁，但要求加速升级；NSA 单独公告要求国家安全系统立即加速 PQC 迁移；九家公司联合声明支持                                                                                                                                | [3, 9]       |
| 12-02          | Valsorda 逐条解读 NSA 公告，结论是「这是一份让所有人离开 256 位椭圆曲线的公告」（推断，见 §五）                                                                                                                                                                                                                                               | [11]         |
| 12-03          | Cloudflare 宣布全公司后量子时间表从 2029 提前到 2027（博客增补注记）；Chrome 调整 ECDSA P-256 证书链信任策略（一手公告未存档，[12] 评论区转引链接）；NIST 发声明：已完成对 Anthropic 结果的评估、对后量子标准保持信心，将发布更激进的传统算法淘汰时间表                                                                                       | [10, 12, 14] |
| 12-03 至 12-06 | 链上出现长期沉睡代币集中激活：Galaxy 观测 12-03 有 800 BTC（16 个约 17 年未动的挖矿奖励，半数来自 2009 年 12 月区块）转入新建 P2WSH 地址，结构与托管基础设施一致；Arkham 统计同期 130 个 50 BTC 区块奖励移动（124 个行为相似）；CryptoQuant 口径全周 7 年以上未动代币移动 38,955 枚、仅约 2% 流入交易所；「中本聪钱包激活」传言被 Arkham 否定 | [15]         |
| 12-05          | Anthropic 与 OpenAI 发联合声明：两家在测试未发布模型时分别发现部分在用密码学的底层数学弱点；不影响 NIST 后量子标准；12-02 政府声明所指即这些发现；自身系统迁移提前到 2027 上半年                                                                                                                                                              | [2]          |

时间线里有一个要先说清的结构：11-30 公开的格密码学论文，与 12-02 政府声明所指的「在用密码学发现」，**是两批东西**。联合声明原文明确说二者 unrelated（[2]），CIRG 评估的也仅是前者。混淆这两批成果，是传言期大多数误读的源头。

![公开线与未公开线：11-30 的格论文与 12-02 政府声明所指是两批成果](img/crypto-event-two-tracks.png)

## 二、「银河级」攻击的技术内核

先说被公开的那批。Anthropic 11-30 放出的主论文，发布版标题就叫《Galactic quasi-polynomial quantum algorithms for integral and module lattices》（「银河级」进入了官方标题，[5, 7]）；泄露期的旧标题是《Quasi-Polynomial Quantum Algorithms for Integral Lattices and Module Lattices of Small Rank Over Power-of-Two Cyclotomic Rings》（[4]）。主张可以压缩成一句话：对 2 的幂次分圆环上秩 k 的模格（含 Ring-LWE 与 Module-LWE 的部分版本），构造出复杂度 `n^poly(k)·log(n)` 的量子算法；固定秩时即 `n^O(log n)`，准多项式（[1] 脚注 1）。

这个结果对真实参数打不中，原因有三层：

1. **方向错位**。渐近加速沿「结构次数 n」增长时才成立，而 ML-KEM 与 ML-DSA 的安全性靠增加分量数（秩 k）提升，n 固定在 256（[1] 脚注 3）。标准的设计方向恰好躲开了这个改进的方向。用锁作类比：这类攻击的提速依赖锁芯变长（对应 n 增大），而标准提升安全性靠的是多装几把相同的锁（对应加秩），锁芯长度不变，提速因此用不到现实参数上。
2. **秩依赖仍是指数**。Aaronson 在论文发布当晚补充的关键读法：固定 n 后，算法对秩 r 仍是 `exponential in poly(r)`（[4]）。ML-KEM-512 用秩 2，于是该攻击对它的「不实用」只剩常数因素撑着，Aaronson 对此直言不安：靠天文常数守着的安全边界，历史上经常被改进（[4]，引 Noah Stephens-Davidowitz 的评论）。
3. **常数本身是银河级的**。CIRG 脚注 2 给了量级感：即便按对攻击者最友好的假设估计，`2^1000` 次量子操作离最小参数集（ML-KEM-512、ML-DSA-44）的攻击成本还差得远；Cloudflare 团队的读法是攻击复杂度约 `2^x`（x 大于一千），对照目标安全级 `2^128`（[10]）。硬件侧同样不存在：直观实现需要数十亿逻辑量子比特，现有量子计算机在数千比特量级，而破解经典密码（RSA、椭圆曲线）所需的规模只要再放大 10-100 倍（[10]）。Cloudflare 团队据此给出的风险排序是：量子计算机更可能先攻破椭圆曲线和 RSA，然后才是格。

CIRG 的评估还有两个常被忽略的结论：经典（非量子）攻击在任何主流格密码体制上都没有改进；非结构化格（generic LWE 一类）的理论基础反而被这批成果里的另外几篇**加强**了（[1]）。换言之，公开的这批发现同时完成了两件事：下调了结构化格的渐近安全图景，上调了非结构化格的信心。

CIRG 自己的收尾建议有六条：继续 PQC 迁移（推迟反而延长对更脆弱系统的依赖）、选应用能承受的最高安全档、跨数学基础的混合方案、密码敏捷设计、NIST 优先标准化更多样数学基础的公钥体制（哪怕牺牲效率）、前沿实验室与密码学界公开协作并分享「试过什么、什么扛住了、各花了多少力气」（[1]）。三家第三方分析（Quantum Computing Report、MLQ.ai、VulnCheck，[5-7]）独立分析后的判断一致：理论意义显著，现实威胁为零。

## 三、被普遍漏掉的第二条线：经典侧的 ETH 反驳

传言期的主流叙事把整场事件讲成了量子算法的故事。CIRG 脚注 1 里另有一句被几乎所有人放过的话：Anthropic 的结果「有别于近期针对结构化格、利用 OpenAI 对指数时间假设（Exponential Time Hypothesis, ETH）的反驳得到的经典轻微次指数攻击」（[1]）。

这句话的信息量在它顺手承认了一个前提：存在一条**经典计算**的攻击线，其源头是 OpenAI 对 ETH 的反驳。ETH 是复杂性理论关于「某些问题本质需要指数时间」的猜想，一旦被反驳，相关问题的计算下界判断就要重算。这条线在公开材料里只有这一句提及，没有论文、没有参数、没有评估。把它与 12-02 声明里「影响在用密码学」的措辞并置来看，是本文的解读；Valsorda 在 §五推断「未公开发现是经典攻击」，依据则是另一条线索（NSA 公告的行文本身）。

本文把这一节单列，是想说明传言期信息不对称的形状：公开的那批（量子、银河级、打不中）被全网讨论了一周，藏住的那批（经典、影响在用系统、内容不明）只有一句脚注。

## 四、七月前史与三例行业现象

七月二十八日，Anthropic 的研究文章（[8]）已经把「前沿模型做密码分析」摆上了台面，细节比十二月的版本更具体：

- **HAWK**。NIST 附加数字签名征集的第三轮候选，安全性基于格同构问题（Lattice Isomorphism Problem）。Claude Mythos Preview 用约 60 小时、约 10 万美元 API 成本，找到了 HAWK 格中此前未被利用的非平凡自同构，把 HAWK-256 全密钥恢复的预期成本从 `2^64` 压到 `2^38`，有效密钥强度减半。仍是指数时间攻击，不涉及多项式时间破解，且只对 HAWK 成立（[8]）。一名研究者与模型一周协作完成发现，验证端到端可跑。
- **减轮 AES**。仅攻击 10 轮 AES-128 的 7 轮变体，选择明文模型（此前工作假设 `2^105` 个选择明文）。模型自创的指纹算法「Möbius Bridge」消掉一次 256 值枚举，整体提速 200-800×。三天自主工作提出该算法，累计 10 亿输出 token 后完成攻击精化；人类侧花几百小时验证正确性（[8]）。文章还原文保留了模型最初的拒做记录：「AES-128 r5/r6 is just genuinely hard」，一个提示词之后模型重写了自家 agent 框架继续搜索。
- **披露流程的七月版**。六月告知 HAWK 作者，公开同时向 NIST 公共邮件列表协调披露，另向美国政府与产业伙伴送副本（[8]，未注明副本时点）。十二月「提前通报政府」的叙事，七月已经完整排练过一遍。
- 文章另有 LEA 13 轮实用密钥恢复（少于 `2^30` 明文、桌面机一小时内，此前最好结果是 `2^98` 明文对加 `2^86` 工作量）、Serpent-128 六轮攻击、对 Salsa20/Poseidon/SHA-1 的小于 10 倍改进；并与 ETH Zurich、特拉维夫大学、TU Berlin 联合发布 CryptanalysisBench（[8]）。

同一时间段，我们精读过的 MiniMax M4 技术报告 §6.6（精读 [minimax-m4-report.md](../../../09_inference_system/minimax_m4/minimax-m4-report.md) §7.5，L129-141）记录了另一组独立完成的密码分析实证：HAWK 攻击复杂度全参数集降 9.3-23.8 bits、单核 30.9 分钟恢复挑战实例密钥（690×），CAESAR 获奖方案 COLM0 两查询伪造，后量子签名候选 SBCVOLE 0.06 秒提取完整密钥，NSA 分组密码 ARADI 从 5 轮扩到 8 轮，TII McEliece 挑战 94 个实例、速度为既有纪录的 6,180-43,400 倍，并推翻 Tokareva 两个猜想（Lean 4 形式化）。该报告同样走了负责任披露流程、同样注明「明确不影响标准化密码」、实验用的是内部网络安全检查点（精读 L189、L175）。

把三家的口径并排放（数字不可互比，各家基准不同）：

| 实验室             | 目标重叠                              | 公开口径                                        | 披露方式                                         |
| ------------------ | ------------------------------------- | ----------------------------------------------- | ------------------------------------------------ |
| Anthropic（07-28） | HAWK、减轮 AES                        | HAWK-256 `2^64`→`2^38`；AES 7 轮提速 200-800×   | 六月告知作者、协调 NIST 邮件列表、送副本政府     |
| MiniMax M4（§6.6） | HAWK、COLM0、SBCVOLE、ARADI、McEliece | HAWK 降 9.3-23.8 bits、690×；内部网络安全检查点 | 工件开源（MiniMax-AI/Research 仓库）、负责任披露 |
| OpenAI             | 未公开（ETH 反驳仅见于 CIRG 脚注）    | 无                                              | 12-05 联合声明承认「分别发现」                   |

三家独立做 AI 密码分析、两家攻同一个候选方案（HAWK）、处理流程同构（提前通报、明确不影响标准化密码），十二月的未公开发现再加一层受限披露。这已经是一种制度性行为，超出任何一家的孤立选择。七月文章的结论段说得更直白：一年前语言模型连最基础的密码分析都做不了，如今能找到逃过人类专家多年评审的设计缺陷（[8]）。

## 五、一周连锁反应：声明、传闻与市场

12-02 的三份文件各自说了一件事，传言期把它们搅在了一起。拆开看：

- **三方政府声明**（[9]）确认「美国 SI 公司已披露影响部分在用密码学的发现」，评估为「非即时、非广泛」威胁，要求加速升级；措辞用的是「Super Intelligence (SI)」，并回溯到六月的 EO 14412。NSA 同日单独公告，要求国家安全系统「立即」加速 PQC 迁移，警告「对手已经在收集加密信息，等能力成熟后解密」（引自 [11]）。
- **九公司声明**（[3]）正文只有两句：支持政府指引、协助全网落实。署名：Amazon、Anthropic、Apple、Cloudflare、Google、Meta、Microsoft、OpenAI、Oracle。
- **联合声明**（[2]）则确认 12-02 所指即两家各自的未公开发现。

各家的分歧集中在 NSA 公告怎么读。Valsorda 的逐条判读（[11]，**推断口径**）是目前信息量最大的一份：CNSA 2.0 的盘点清单要求检查「DSA、P-384/P-521 之外的椭圆曲线、EdDSA、弃用的 DH 群、pairing-based 密码」，按排除法点名了 P-256、X25519/Ed25519 与 256 位 pairing 曲线；RSA **没有**被点名，且公告给出 RSA 3072 与 P-384 作为过渡锚点；NSA 甚至一反常态放行了 X25519MLKEM768 混合密钥协商（此前 NSA 一直反对混合方案）。Valsorda 的结论：这是一份「让所有人离开 256 位椭圆曲线」的公告，256 位 ECC「很可能已被攻破或显著弱于预期」，未公开发现「大概率是经典攻击」（因为量子侧的重大威胁必然伴随 CRQC 进展，而全文未提）。注意他给自己的标注是「hastily drafted」的字里行间推断，P-256 被攻破这一点至今没有任何官方确认；Schneier 在 12-03 博文里说（"I just heard from a reliable source that ECC P-256 was broken"），自注「不知道细节，而细节重要」，并称这与密码学家的集体直觉吻合（[12]）；Adam Back 的反驳（CNSA 1.0 算法表 2015 年起就没有 256 位曲线，「其余是误读接力」）见于该博文评论区（[12]）。

英文圈两位密码学家的同日解读，与中文叙事的形状不同。Schneier 的第一反应是意外：后量子算法都还很新、被密码分析研究得少，「这意味着它们更容易被 AI 密码分析攻破，而不是更安全的替代」（[12]）。他给「被攻破」加了圈内定义：密码学家说一个算法 broken，指「弱于预期」，不等于暴露在用系统；据此他把 NSA 公告读作椭圆曲线被显著削弱，不等于在用系统被破。Bellovin（哥伦比亚大学，[13]）补了一个反向推断：RSA 未被点名且仍是过渡选项，说明 AI 系统在因子分解上没有进展；并提醒 NSA 公告的抬头是国家安全系统，「他们的威胁模型多半不是你的威胁模型」，对普通读者「这不是一场紧急事件」。两人都反对恐慌；Bellovin 引用 Schneier 的老话「攻击只会变好，不会变差」，结论同为迁移该快。NIST 的官方声明（[14]，12-03）给出制度侧口径：已完成对 Anthropic 结果的评估、对后量子标准保持信心，同时将发布更激进的传统算法淘汰时间表。

市场的反应集中在 12-03 到 12-05：Cloudflare 把全公司后量子时间表从 2029 提前到 2027（[10] 增补注记，一手）；Chrome 调整 ECDSA P-256 证书链信任策略（一手公告未存档，[12] 评论区转引链接）；NIST 声明落地（[14]）。Cloudflare 博客里还有一个数字：截至 12-01，其人类流量的 73% 已经是后量子加密（[10]）。基础设施侧的迁移早已在进行，本周改变的是速度而不是方向。

加密市场的一条传言需要单独澄清：「大量沉睡十几年的比特币钱包被激活」有实据，但激活的形状与传言暗示的不同：链上观测到的是防御性迁移，不是抛售。Galaxy Research 记录 12-03 有 16 个约 17 年未动的挖矿奖励（800 BTC，半数来自 2009 年 12 月区块）转入新建的 P2WSH 地址，交易结构与托管基础设施一致；Arkham 统计 12-03 以来 130 个 50 BTC 区块奖励移动，其中 124 个行为相似、疑为同一实体，并否定了配套的「中本聪钱包开始移动」传言。CryptoQuant CEO Ki Young Ju 的监测面板给出全周口径：15 年以上未动的代币移动了 11,485 枚，7 年以上的达 38,955 枚，其中仅约 2%（779 枚）流入交易所，他的判读是「钱包迁移开始了」。个体动机无法从链上完全确证，但抛售读法与交易所流入数据不符。比特币协议本身也进了时间表：以 Pieter Wuille 与 Matt Corallo 为首的九名核心开发者，把后量子升级提案的起草目标定在 2027 年 1 月底（[15]）。

## 六、为什么「没被破解」也要迁移

CIRG 与联合声明给出的判断是「无实际威胁」，政府要求的是「立即加速」。两者并不矛盾，分歧在两套时间观上。

密码学迁移的历史节奏：Shor 算法 1994 年出现时，距离比特币白皮书还有 14 年；NIST 2016 年启动后量子标准化，2024 年发布首批标准，之后是给全社会的十几年迁移窗口。算法从标准化到进入基础设施，历史上常以十年计，隐含的假设是新攻击从被发现到实用化之间有漫长的缓冲期。七月文章里，HAWK 攻击从发现到验证完成共约 60 小时（[8]）。

AI 动摇的正是这个缓冲期。验证成了瓶颈：七月文章里，AES 攻击的发现只用一周，两名人类研究者却花近一个月确认（[8]）。Aaronson 事后总结的披露教训与此同构：突破要么立即全量公开，要么只给至多三位宣誓保密的外部专家，让成果在整个研究社区当几周「公开的秘密」流传是坏方案（[4]）。

风险判断有个经典框架（Mosca 定理）：数据需保密 X 年，系统完成升级需 Y 年，攻击能力 Z 年后可能出现；X+Y 大于 Z 时就已经暴露。拿数字代入：数据要保密 20 年，全系统升级要 5 年，攻击能力 10 年后可能出现，X+Y=25 大于 Z=10，今天就已在风险里，哪怕所有算法一个都没被破。NSA 公告里「对手已在收集」对应的是 harvest-now-decrypt-later：今天的非后量子连接（主要由 P-256 与 X25519 保护），可能比预期早得多地被追溯解密（[11]）。这也是为什么 Valsorda 把 PQ 机密性列为第一优先、把 PQ 认证从「以后的事」改成「现在的事」。

Cloudflare 团队对这层焦虑的回应是一个技术性区分：AI 不改变一个密码系统是否安全，它改变的是我们搞清其确切安全级别的速度（[10] 原话："AI doesn't change whether a cryptographic system is secure. It changes how quickly we understand its exact security level, against classical and quantum attacks"）。本周各家的动作，买的就是后者。

## 七、披露治理：数学漏洞通知谁

软件漏洞有成熟的负责任披露机制：通知厂商、留修复窗口、补丁发布后公开细节。这套机制建立在一个前提上：漏洞有明确的「厂商」。数学漏洞没有。一条底层数学弱点影响的是同一数学机制下的几十万家机构、几十亿台设备，通知谁、谁协调、给全世界多久，都没有现成答案。把决策摆到自己面前就清楚它的形状：公开，攻击方法落到黑客与情报机构手里；保密，全世界继续用一套已知有伤的密码系统，却没有人有为升级买单的理由；何况发现自己未必是第一个发现的人，处境近似「黑暗森林」：其他发现者是否存在、会作何选择，都无法确认。12-05 联合声明里「美国实验室不是唯一在做这类研究的实验室」（"American labs are not the only research labs"，[2]）一句，把最后那个问题摆到了台面上。

本轮事件给出了三个制度性回应：

1. **CIRG**。由密码学及相关领域研究者以个人身份组成的审查组（媒体口径 21 人，CIRG 原文未列成员数），职能是审查新密码分析突破、给出披露与韧性建议。首单流程：11-16 送达材料，11-30 出评估，两周。评估本身质量很高：给了量级估计（还注明用 AI 模型协助优化攻击并估算成本）、区分了渐近意义与实际参数、给出六条建议（[1]）。
2. **受限披露**。两家的未公开发现「限制访问、不公开方法与确切时间线」（[2]）；公开的那批则附 Lean 形式化证明与完整论文。披露深度按威胁程度分级，这个模式在 M4 §6.6（工件开源 + 不影响标准化密码声明）与七月文章（告知作者 + NIST 协调）中已经各出现一次。
3. **模型侧防线**。两家都在加强商用与内部模型的防护，「防止它们协助开发针对广泛使用密码学的新攻击」（[2]）。这相当于把「模型不得协助攻击」写进了产品层。声明同时引用 Goldwasser 的判断：放慢合法研究挡不住对手做出同样的发现（[2]）。

这套处理与本文引用的两份治理材料同构：DeepSeek 系统性风险管理政策（[deepseek-systemic-risk-policy.md](../deepseek-systemic-risk-policy.md)）里的「安保划界」逻辑（公开即失防，故受限披露）、「净风险权衡」（禁守方亦禁不了攻方）与「参考集对标 + 档位审批」，在本轮事件里都能找到一一对应的实践形态。区别在于深度：政策文档是书面框架，本轮是三家公司与政府在两周内实盘跑通的第一单。

## 八、结论：密码学的哪一部分受到了影响

结论的四层简版在文首「结论先行」；本节给完整分层表，每格带依据与信源编号。总判断：按公开证据，没有任何正在使用的密码系统被攻破；受影响的是几个更抽象的层面，外加一块至今无法评估的部分。

| 层面                       | 对象                                                   | 状态                                                                                                                                                                                               | 依据                |
| -------------------------- | ------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- |
| 未受影响（现实参数）       | AES 全轮、SHA-2/SHA-3、RSA、ML-KEM、ML-DSA、非结构化格 | 无可运行攻击；ML-KEM/ML-DSA 的攻击成本在 `2^1000` 量级之外；非结构化格信心反而加强                                                                                                                 | [1, 5, 8, 10]       |
| 理论图景受影响             | 结构化格（Ring-/Module-LWE 部分版本）                  | 渐近量子安全性下修：固定秩有 `n^O(log n)` 量子算法；秩依赖指数、ML-KEM-512（秩 2）只剩银河级常数屏障；该常数屏障的历史纪录不佳                                                                     | [1, 4]              |
| 理论图景受影响（候选方案） | HAWK 等格同构类候选                                    | 有效密钥强度实打实下修：Anthropic 口径 `2^64`→`2^38`（HAWK-256），MiniMax 口径全参数集降 9.3-23.8 bits；候选阶段发现即标准化的设计意图                                                             | [8] + M4 精读       |
| 信心受影响（未证实）       | 256 位椭圆曲线（P-256、X25519/Ed25519）                | NSA 公告排除法点名 + 专家判读「撤离 256 位曲线」；无任何公开的攻击证据；RSA 未被点名、可作过渡                                                                                                     | [11]（推断）        |
| 工程与经济受影响           | 迁移时间表                                             | 两实验室自身系统提前到 2027 上半年、Cloudflare 2029→2027、NSS 立即加速、Chrome 证书策略调整（一手公告未存档）、比特币核心开发者后量子提案 2027-01 底；73% Cloudflare 流量已 PQ，变的是速度不是方向 | [2, 10, 11, 12, 15] |
| 制度受影响                 | 披露治理、模型防线                                     | CIRG 首单跑通；受限披露分级化；商用/内部模型禁止协助攻击开发                                                                                                                                       | [1, 2]              |
| 不可知                     | 两家未公开发现的内容与范围                             | 公开信息为零；所有关于「在用密码学被影响」的推断（含本文 §五）都悬在这一点上                                                                                                                       | [2]                 |

四层判断的压缩版即文首「结论先行」；引用本文结论时，请连同 §九的适用边界。

## 九、适用边界与诚实声明

引用本文任何结论时，请注意以下适用边界：

1. 「P-256 被攻破」无任何官方或论文级证据：NSA 公告未点名算法，Valsorda 自标「字里行间推断」，Schneier 的说法系其本人标注的二手见闻（[12] 原文在案，他自注「不知道细节」）。本文所有涉及 256 位 ECC 的表述均为推断口径。
2. 两家未公开发现的算法对象、强度、经典性（Valsorda 推断其为经典攻击）全部不可知；12-02 政府声明与 12-05 联合声明的原文都未描述技术内容。
3. Chrome ECDSA P-256 证书链策略的一手公告未存档，[12] 评论区仅转引其官方博客链接，细节以官方原文为准；NIST 声明已存档为一手出处（[14]）。
4. 链上「沉睡代币激活」的规模各机构口径不一（Galaxy 单批 800 BTC、Arkham 130 个区块奖励、CryptoQuant 全周 38,955 枚），个体钱包的移动动机无法从链上完全确证，「防御性迁移」是对交易所流入数据的最佳解释而非定论；同期比特币价格报道口径差异大，本文不引用具体价位。
5. Cloudflare「量子计算机先破 ECC/RSA 后破格」是该公司团队的风险排序观点（[10]），非定论。
6. 三家实验室对照表中数字来自不同基准与口径（Anthropic 全攻击成本、MiniMax 挑战实例复杂度降幅），不可横向比较；M4 §6.6 实验用的是内部网络安全检查点而非公开版模型。
7. 本文所依据的 15 份存档抓取于 2026-12-07，事件仍在演进；受限披露的部分随时可能以论文形式落地，届时 §八结论需按新证据修订。

诚实声明：本文一手材料为 references/ 下 15 份存档，其中 01/02/03/08/09/10/11/12/13/14 十份为一手原文（已逐字核对关键引语），04/05/06/07 中 04 为专家一手博客、其余为二手报道与分析。「范式同构」（§七）、「披露三难的黑暗森林式展开」（§七）与「对空白的定价」（结论先行）为本文整理的观点，原始文件均无此表述。

## 参考资料

编号即 [references/](references/) 存档编号（每份存档头部含原始 URL 与抓取日期）：

- [1] CIRG, _Initial Assessment of Anthropic's Findings on Lattice Cryptography_, 2026-11-30：[01-cirg-statement-1.md](references/01-cirg-statement-1.md)
- [2] Anthropic & OpenAI, _Joint statement from Anthropic and OpenAI on recent advances in cryptography_, 2026-12-05：[02-anthropic-openai-joint-statement.md](references/02-anthropic-openai-joint-statement.md)
- [3] 九公司（Amazon/Anthropic/Apple/Cloudflare/Google/Meta/Microsoft/OpenAI/Oracle）, _Joint statement on transition to post-quantum cryptography_, 2026-12-02：[03-joint-statement-pqc-transition.md](references/03-joint-statement-pqc-transition.md)
- [4] Scott Aaronson, _Now It Can Be Told_, Shtetl-Optimized, 2026-11-30（12-01 更新）：[04-aaronson-now-it-can-be-told.md](references/04-aaronson-now-it-can-be-told.md)
- [5] Quantum Computing Report, _Anthropic Publishes AI-Discovered Quasi-Polynomial Quantum Algorithm for Structured Lattices_, 2026-12-01：[05-quantum-computing-report.md](references/05-quantum-computing-report.md)
- [6] MLQ.ai, _Anthropic's quantum lattice attack is out, and it falls far short of ML-KEM_, 2026-11-30：[06-mlq-anthropic-lattice-attack.md](references/06-mlq-anthropic-lattice-attack.md)
- [7] VulnCheck, _Anthropic Post-Quantum Cryptography Breakthrough_, 2026-12-02：[07-vulncheck-anthropic-pqc.md](references/07-vulncheck-anthropic-pqc.md)
- [8] Anthropic, _Discovering cryptographic weaknesses with Claude_, 2026-07-28：[08-anthropic-claude-crypto-weaknesses.md](references/08-anthropic-claude-crypto-weaknesses.md)
- [9] ONCD/NSA/CISA, _Joint Statement on Recent Advances in Cryptographic and Cybersecurity Capabilities_, 2026-12-02（NSA 单独公告同日）：[09-government-pqc-statement.md](references/09-government-pqc-statement.md)
- [10] JP Aumasson et al. (Cloudflare), _Post-quantum cryptography is still safe_, 2026-12-01（12-03 增补）：[10-cloudflare-pqc-still-secure.md](references/10-cloudflare-pqc-still-secure.md)
- [11] Filippo Valsorda, _What to Make of the NSA Advisory_, 2026-12-02：[11-valsorda-nsa-reading.md](references/11-valsorda-nsa-reading.md)
- [12] Bruce Schneier, _NSA Urging Rapid Transition to Post-Quantum Cryptography_, Schneier on Security, 2026-12-03：[12-schneier-nsa-urging-pqc.md](references/12-schneier-nsa-urging-pqc.md)
- [13] Steven M. Bellovin, _The NSA's New Advisory on Encryption Algorithms_, SMBlog, 2026-12-03：[13-bellovin-smblog-nsa-advisory.md](references/13-bellovin-smblog-nsa-advisory.md)
- [14] NIST, _Statement on Implications of Recent Research on Cryptographic Security_, 2026-12-03：[14-nist-statement.md](references/14-nist-statement.md)
- [15] Olivia Stephanie (crypto.news), _Nearly 39,000 dormant Bitcoin move as CryptoQuant CEO signals possible quantum wallet migration_, 2026-12-06：[15-cryptonews-dormant-wallets.md](references/15-cryptonews-dormant-wallets.md)
- 本文引用的仓内精读材料：MiniMax M4 报告精读 [minimax-m4-report.md](../../../09_inference_system/minimax_m4/minimax-m4-report.md) §7.5（§6.6 密码分析实证）、DeepSeek 政策精读 [deepseek-systemic-risk-policy.md](../deepseek-systemic-risk-policy.md)

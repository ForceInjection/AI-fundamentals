> **来源**：NSA Urging Rapid Transition to Post-Quantum Cryptography — Schneier on Security
> **URL**：https://www.schneier.com/blog/archives/2026/12/nsa-urging-transition-to-post-quantum-cryptography.html
> **发布日期**：2026-12-03 07:25（美东），多次 EDITED TO ADD 增补（同日，modified_time 2026-12-03T17:10Z）
> **抓取日期**：2026-12-07
> **说明**：Bruce Schneier 对 NSA 12-02 公告的解读博文（71 条评论），含 P-256 二手传闻的原文出处与「broken」的密码学圈定义。全文含评论保存（评论保留与本事件直接相关者，含 Adam Back 反驳与 Soatok 分析）。

---

# NSA Urging Rapid Transition to Post-Quantum Cryptography

（正文要点摘录，原始格式为博文 + 编辑增补 + 评论）

## 正文（Bruce Schneier，2026-12-03）

The NSA just published a press release—"NSA Advises Immediate Transition to Post-Quantum Cryptography to Protect National Security Systems":

> Frontier SI companies have engaged with the U.S. government to responsibly disclose recent discoveries that impact the security of some cryptographic systems currently in use. This threat, alongside the existing concerns about quantum computing, presents a significant threat to cryptographic systems protecting sensitive information. NSS, critical infrastructure, and nearly every other facet of modern technology depend on cryptography for secure communications and trusted systems. Adversaries are already collecting encrypted information to decrypt once the capabilities become available.

This surprised me. The post-quantum algorithms we have are all relatively new, and therefore far less cryptographically studied. That implies that they are more vulnerable to AI cryptanalysis, and not safer alternatives.

I think the answer is in another NSA release, talking about what to prioritize:

> Record which algorithms each system uses for key establishment, signatures, and certificates, particularly checking for algorithms not approved in CNSA 2.0 or CNSA 1.0 (e.g., DSA, elliptic curves other than P-384 or P-521 for ECDH or ECDSA, EdDSA, deprecated Diffie-Hellman groups, pairing-based cryptography).

This implies a break to elliptic curve systems. Almost certainly not a break that exposes operational systems, but one that significantly weakens the current parameters. (Remember that cryptographers have very different definitions of "broken" than regular people do. We think an algorithm is broken is if it weaker than expected, not if it can expose operational systems.)

Some commentary（引自 Filippo Valsorda）:

> They are _explicitly_ calling out the P-256 elliptic curve (by exclusion), and Ed25519 (which is the only EdDSA in the NIST specifications). This implicates X25519/Curve25519/Ed25519 along with P-256.
> They are not calling out RSA.
> "Pairing-based cryptography" is preponderantly done over curves with ~256-bit prime subgroup order, so it's another hint we lost 256-bit ECC specifically.
> The NSA wants you to move to PQC _in such a rush_ that it's saying explicitly, against all its previous recommendations, that you can use the X25519MLKEM768 hybrid key exchange since it's the most widely available solution.

Something's going to drop.

EDITED TO ADD: CISA released a statement that tries to dial back any panic:（引三方声明「非即时、非广泛」段）

There's also a short joint statement from Amazon, Anthropic, Apple, Cloudflare, Google, Microsoft, OpenAI, and Oracle:（引支持迁移段）

I don't think the panicked statements are warranted, but this seems real and important. The NSA does not make these sorts of statements lightly.

EDITED TO ADD: OpenAI is telling its AI researchers to stop doing cryptography. That'll help for a few months, until the open-source models catch up in capabilities.

EDITED TO ADD: I just heard from a reliable source that ECC P-256 was broken. (Remember that cryptographers have a different definition of "broken" than normal people do.) I don't know the details (and they matter), but other things are safe (for now). So that matches the collective hunches of the cryptographers.

## 关键评论（与本事件直接相关）

- **Adam Back**（12-03 13:49）：「The omission of ec 256 from cnsa 1.0 table of algorithms in the nsa advisory actually dates back to 2015… So absent a time machine that doesnt make sense, and the rest is Chinese whispers on a misreading.」——CNSA 1.0 算法表对 256 位曲线的省略 2015 年就有，解读属误读接力。
- **Soatok**（12-03 09:13）：链自己 12-02 文《Rumors Will Metastasize》（soatok.blog/2026/12/02/rumors-will-metastasize/），主张部署混合方案（RFC 10024 的 x25519mlkem768，「以前叫 X-Wing」）。
- **Soatok**（12-04 11:00）：不必靠传闻即可推断 256 位 ECC 被点名——两条观察：NSA 对 P-256 与 RSA-2048 的排序变化（其博文 12-04 更新节）、知情人行动（Chrome 博客 blog.google/security/keeping-https-connections-safe-in-chrome/）；并给出纯推测：2015 年前后 NSA 或已发现 ECDLP 算法进展并保密，AI 实验室披露的问题「可能更严重」。
- **Danny Moules**（12-03 18:49）：指 EO 于 2026-06-25 登载 Federal Register（document 2026-12909, "Securing the Nation Against Advanced Cryptographic Attacks"），多项时限为 6 个月，「这次发声可能一半是半年前政治事件的反应」。
- **GratefulReader**（12-04）：录得 NIST 12-03 声明链接与「assessed the recent research results reported by Anthropic and remains confident」引文。
- 批评声音（多条）：Schneier 的「I just heard」加「I don't know the details」等于传谣（用户 irresponsible 等）；质疑 SI 措辞政治化（多条）；Ciaran Martin（前 NCSC 主管，经 BBC 转述）称 Prince 的帖子「grotesquely irresponsible」，NCSC 现行指引仍给到 2031。

---

*抓取备注：正文与关键评论全录；71 条评论中与本事件无关的闲谈（单位制玩笑、 war 泛论等）未全录。博文编辑增补未标时刻，均发生于发布日至 12-04 之间。*

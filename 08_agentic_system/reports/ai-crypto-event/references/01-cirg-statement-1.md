> **来源**：Initial Assessment of Anthropic's Findings on Lattice Cryptography — CIRG
> **URL**：https://cirg.org/statements/1
> **发布日期**：2026-11-30
> **抓取日期**：2026-12-07
> **说明**：密码学事件审查小组（CIRG, Cryptography Incident Review Group）对 Anthropic 格密码学发现的第一份评估声明，最重要的一手文件。全文含脚注保存。

---

# Initial Assessment of Anthropic's Findings on Lattice Cryptography

A statement by the Cryptography Incident Review Group on Anthropic's findings on lattice cryptography.

November 30, 2026

On November 16th, Anthropic shared with several of us a collection of mathematical results about lattice cryptography, a leading category of "post-quantum" cryptography (PQC) — the term for cryptosystems meant to be secure against attacks by future quantum computers. We welcome cryptographic research of this kind by frontier AI labs, with responsible disclosure of the results.

Anthropic's findings relate to two flavors of lattices: structured ones and unstructured ones. A family of structured lattices called _module lattices_ forms the basis of several NIST PQC standards. Unstructured lattices are the foundation for other cryptosystems that are less efficient, but may offer fewer avenues for attack.

Anthropic's most prominent claim is a _quantum, quasi-polynomial-time_ algorithm for attacking certain module-lattice problems, including some versions of Ring- and Module-LWE.[^1] This is discussed below.

By contrast, Anthropic said it found no improvement in _classical_ (non-quantum) attacks on any mainstream lattice cryptosystems of either flavor, or in quantum attacks on the _unstructured_ ones. Moreover, other findings in its report strengthen the theoretical foundation for cryptography based on unstructured lattices. We view this as meaningful evidence in support of the post-quantum security of mainstream unstructured-lattice systems.

## NIST structured-lattice PQC standards.

_At present, when applied to NIST's structured-lattice standards (currently ML-KEM and ML-DSA), Anthropic's attack algorithm requires vastly more computation than the best previously known attacks._ Those earlier attacks are already far beyond practical reach, and the scale of the new attack is _galactic_.[^2] Moreover, the attack requires large-scale _quantum_ computation, which is far more costly to carry out than classical computation of comparable scale.

The significance of the new attack is _asymptotic_: it says that if these standards were scaled up in a certain way, their quantum security would increase much more slowly than previously believed.[^3] This asymptotic improvement comes from exploiting the kind of algebraic structure used in these standards. It is reasonable to expect that the attack will be improved in the near future. A key question is whether such improvements will actually reduce the cost of breaking the NIST standards or other practical structured-lattice systems.

## Recommendations.

We recommend continuing the transition to post-quantum cryptography. At present, the reported attack falls far short of compromising the current NIST standards, and delaying the transition would prolong reliance on existing systems that can be broken with far fewer quantum resources than this new attack requires. Researchers should continue to assess whether these or other techniques could threaten the standards' intended security.

We recommend that those adopting the current NIST standards choose the highest security level each application can support. We also encourage hybrids that combine schemes based on different mathematical foundations, and we recommend designing agile systems so that individual schemes can be replaced quickly if the need arises.

To provide a wider choice of alternatives, we strongly recommend that NIST and other bodies prioritize standardizing additional public-key cryptosystems based on diverse designs, even at some cost in efficiency.

Finally, we urge frontier AI labs to work with the cryptographic community to assess the systems we rely on today and those we may rely on tomorrow, and to share their findings — including what they tried, which systems resisted attack, and how much effort they devoted to each. This collaboration should be part of a broader investment in cryptanalysis and in the design of more resilient cryptographic systems.

## Footnotes

[^1]: Specifically (and ignoring polynomial factors in the input length), the asymptotic running time is n^poly(k) · log(n) for module lattices of rank k over power-of-two cyclotomic rings of degree n; this is n^O(log n) for fixed rank k. Anthropic's result is separate from recent classical, slightly subexponential-time attacks on structured lattices using OpenAI's refutation of the Exponential Time Hypothesis.

[^2]: We used AI models to help optimize the current attack and estimate its cost. To give a sense of scale, even (say) 2^1000 quantum operations would be far below its cost for the smallest parameter sets (ML-KEM-512 and ML-DSA-44), even under assumptions favorable to the attacker.

[^3]: More precisely, the asymptotic speedup applies as the degree n of each structured component grows. By contrast, ML-KEM and ML-DSA reach higher security levels by increasing the number of components (the rank k) while keeping n=256 fixed.

---

*原文脚注标记为上标数字（1/2/3），此处转为脚注引用；正文中 2^1000 原文记作 2^1000（幂形式）。*

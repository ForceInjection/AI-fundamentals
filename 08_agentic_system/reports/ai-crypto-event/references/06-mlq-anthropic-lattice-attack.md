> **来源**：Anthropic's quantum lattice attack is out, and it falls far short of ML-KEM — MLQ.ai
> **URL**：https://mlq.ai/news/anthropics-quantum-lattice-attack-is-out-and-it-falls-far-short-of-ml-kem
> **发布日期**：2026-11-30（published_time：2026-11-30T23:12:16-05:00，12-01 更新；编辑 Peter Foy，10 min read）
> **抓取日期**：2026-12-07
> **说明**：MLQ.ai（AI 新闻室，对照一手来源核查）对 Anthropic 四篇格密码论文的详细分析，含 CIRG/Peikert/Cloudflare 等各方反应。全文保存（原文广告位、"Discover more"推荐块略）。

---

# Anthropic's quantum lattice attack is out, and it falls far short of ML-KEM

Updated Nov 30, 8:14 PM EST · Nov 30, 2026 · By MLQ.ai Newsroom · Edited by Peter Foy · 10 min read

## Key points

- Anthropic posted four lattice papers and a Lean 4 formalization on GitHub, saying the results were discovered by an internal research Claude model [1][4].
- In a post on X, Anthropic said the results "do not have practical, real-world consequences for today's security systems" but lower its long-term confidence in structured lattices [11].
- The main paper gives a quasi-polynomial-time quantum algorithm for module-lattice problems, including random search Module-LWE, over power-of-two cyclotomic rings [2].
- Anthropic calls the algorithms "galactic" and not practical for ML-KEM and ML-DSA; CIRG says even 2^1000 quantum operations would be far below the attack's cost on the smallest parameter sets [1][3].
- CIRG, whose members include Dan Boneh, Matthew Green and Chris Peikert, says the transition to post-quantum cryptography should continue and urges NIST to standardize more diverse schemes [3].
- Michigan cryptographer Chris Peikert said the attack is quasi-polynomial in theory but "ultra-galactic" in practice, mainly because it blows the lattice up to enormous dimensions [12].
- Cloudflare, which says 73% of human traffic it carries is post-quantum encrypted, said the papers are "purely theoretical" and do not affect deployed cryptosystems [16].

**Update, Dec. 1:** Anthropic confirmed the release in a post on X, saying the results "do not have practical, real-world consequences for today's security systems" and that it still believes ML-KEM and ML-DSA "are two of the strongest public key algorithms available" [11]. Cryptographer Chris Peikert, a member of the review group, published a breakdown putting the attack's concrete cost at "far more than 2^1000 quantum ops" against the standards [12].

Anthropic has published the cryptanalysis result that followed a week of online rumors: a quantum algorithm that solves certain structured lattice problems, the mathematics under NIST's post-quantum standards ML-KEM and ML-DSA, in quasi-polynomial time [1][2]. The company posted four papers and a Lean 4 formalization of their theorems to its formal-math repository on GitHub, merged at 22:47 UTC on Monday, Nov. 30, and says the results "were discovered by an internal research Claude model" [1][4].

The result is not a practical break of today's encryption. The paper itself says the algorithms "are galactic: the bounds on their running times are asymptotic, and the algorithms are not practical for the parameter sets of ML-KEM and ML-DSA" [2]. The Cryptography Incident Review Group (CIRG), a panel of academic and industry cryptographers with whom Anthropic shared the results on Nov. 16, said in its first statement that the attack "falls far short of compromising the current NIST standards" [3]. MLQ.ai first reported the coming announcement in "Anthropic's coming crypto result targets post-quantum encryption, not RSA," after Reuters and The Guardian reported it on Nov. 30 [9][10].

## What Anthropic published

The four papers, all credited to "Anthropic" and dated November 2026, are [1]:

The first, "Galactic quasi-polynomial quantum algorithms for integral and module lattices," is the attack paper [2]. For module lattices of polylogarithmic rank over the power-of-two cyclotomic rings used in lattice cryptography, its algorithms approximate the shortest vector, shortest independent vectors and closest vector problems within a factor linear in the dimension, solve random instances of search Module-LWE with short secret and error for suitable polynomial-size moduli, and find the key-carrying submodule of NTRU lattices with a short enough key [2]. Scott Aaronson had reported a leaked, slightly different title for the paper on Monday [10].

The other three papers go the other way: they strengthen the theoretical case for lattice cryptography by extending worst-case-to-average-case reductions, including a converse of the well-known "dual attack" and a classical reduction basing public-key encryption on GapSVP within a smaller approximation factor than published reductions [5][6][7].

## Machine-checked proofs

Alongside the papers, Anthropic released a Lean 4 formalization written by AI models, covering 132 main theorem statements and 190 intermediate statements [1]. The repository says the statements assume no conjecture and no published theorem, because cited results were formalized with their proofs, and that algorithms are modeled as programs on a quantum machine defined in about 1,000 lines of Lean, with running time counted in its steps [1]. The Module-LWE theorem, for example, is stated with a running time of 2^(c·rank^8·(log n)^2) steps [1].

A full build takes a little over an hour on 12 cores with 12 GB of memory, the repository says [1]. It also says what readers must trust: the statements and definitions, the checker configuration and the checkers, adding that "that the statements say what the papers say is for the reader to judge; AI readers have compared them with the text" [1].

## Why ML-KEM is not broken

CIRG says the significance of the attack is asymptotic [3]. Its running time is n^(poly(k)·log n) for module lattices of rank k over rings of degree n, which means that if the standards were scaled up by growing n, their quantum security would rise much more slowly than believed [3]. But ML-KEM and ML-DSA reach higher security levels by increasing the rank k while keeping n fixed at 256, and against them the new attack needs "vastly more computation than the best previously known attacks," which were already far out of reach [3]. ML-KEM's three parameter sets, ML-KEM-512, ML-KEM-768 and ML-KEM-1024, are specified in NIST's FIPS 203 [8].

"To give a sense of scale, even (say) 2^1000 quantum operations would be far below its cost for the smallest parameter sets (ML-KEM-512 and ML-DSA-44), even under assumptions favorable to the attacker," CIRG wrote, adding that it used AI models to help optimize the attack and estimate its cost [3]. The paper adds that for lattices of rank 1,024, one run of a circuit in its decoder prepares about 2^840 copies of a quantum "class state" [2].

Anthropic told CIRG it found no improvement in classical attacks on any mainstream lattice cryptosystem, structured or unstructured, and no quantum improvement against unstructured lattices [3]. CIRG called this, together with the supporting papers, "meaningful evidence in support of the post-quantum security of mainstream unstructured-lattice systems" [3]. It also noted the result is separate from recent classical attacks on structured lattices built on OpenAI's claimed refutation of the Exponential Time Hypothesis [3].

## What cryptographers recommend

CIRG's members, serving in a personal capacity, include Dan Boneh of Stanford, Matthew Green of Johns Hopkins, Vadim Lyubashevsky of IBM Research, Chris Peikert of the University of Michigan and Vinod Vaikuntanathan of MIT [3]. The group recommends continuing the transition to post-quantum cryptography, because delaying it would prolong reliance on existing systems that a quantum computer could break with far fewer resources than this attack needs [3].

It also recommends choosing the highest security level each application can support, using hybrids that combine schemes with different mathematical foundations, and designing systems so individual schemes can be swapped quickly [3]. It "strongly" recommends that NIST and other bodies standardize additional public-key schemes based on diverse designs, and says "it is reasonable to expect that the attack will be improved in the near future" [3]. The key open question, CIRG says, is whether improvements reduce the cost of attacking the NIST standards themselves [3].

The group urged frontier AI labs to share what they tried, which systems resisted attack and how much effort they spent [3]. The papers follow Anthropic's July attack on the HAWK signature candidate.

## What Anthropic and cryptographers said after release

In its post on X on Monday evening US time, Anthropic said the results "were found using unreleased Claude models" and were shared in draft form "with a group of outside cryptographers and the US government" before publication [11]. It said it had tested whether the method could be extended to pose a practical threat to widely deployed security schemes, and "it could not" [11]. The results "do, however, lower our long-term confidence in structured lattices," the company wrote, calling them "a limited signal that weaknesses in structured lattices could be found in the future," while the other three papers "raise our overall confidence in unstructured lattices" [11]. Anthropic recommended continuing the move to post-quantum cryptography, "using hybrid setups and agile systems that can be switched quickly if flaws are found" [11].

Chris Peikert of the University of Michigan, a CIRG member, set out the result in a thread on X [12]. The attack applies to module lattices with the algebraic structure used in ML-KEM, ML-DSA and fully homomorphic encryption, not to unstructured proposals such as FrodoKEM, he wrote [12]. Its running time is quasi-polynomial in the ring degree n but "much worse than exponential in the module rank k," which matters because ML-KEM and ML-DSA keep n at 256 and reach higher security levels by raising k [12]. Asked whether the dependence on k can be improved, he wrote: "So far our attempts with (public) models haven't succeeded, but it's a good question to keep investigating" [12].

Peikert called the concrete cost "(ultra-)galactic," far more than 2^1000 quantum operations "even with very attacker-favorable assumptions and counting only one main subroutine," and said one big reason is that the attack expands the public-key lattice to enormous dimensions through high "wedge" and "tensor" products: "Even writing down a vector of this dimension is infeasible" [12]. He added that the gap between the asymptotic and concrete pictures is "uncomfortable, largely new territory for cryptography" and that new ideas would be needed to close it [12].

University of Maryland cryptographer Ian Miers wrote that "the rumors of cryptography's demise have been greatly exaggerated," while noting that he could not "quite balance this result with the level of worry I heard from some folks" [13]. CrowdStrike co-founder Dmitri Alperovitch called the papers "impressive results but with no practical impact on anyone today," adding that LLMs "are getting much better at cryptanalysis," which he called "probably the most important takeaway" [14]. Scientific American noted that the algorithm, at real cryptographic sizes, is slower than brute-force guessing [15]. NIST had not published a statement on the papers as of 01:00 CET on Dec. 1.

## Cloudflare says deployed post-quantum encryption is unaffected

Cloudflare, which turned on post-quantum key agreement for all websites and APIs on its network in 2022, said in a blog post published at 01:04 UTC on Dec. 1 that the research "is purely theoretical, and does not impact the security of deployed cryptosystems" [16]. The post, by Bas Westerbaan, says 73% of human traffic to Cloudflare is now post-quantum encrypted [16].

Cloudflare gave two reasons the new quantum algorithms are impractical [16]. On hardware, it said a straightforward implementation would need "at least billions of logical quantum bits," while today's machines have on the order of thousands of qubits, and it expects quantum computers to break elliptic-curve cryptography and RSA well before lattices [16]. On runtime, it called the method a "galactic algorithm" whose speedup appears only at enormous sizes, saying that when the security level of ML-KEM and ML-DSA is scaled up the attack "isn't even really quasi-polynomial, but exponential" [16].

Cloudflare noted that ML-KEM relies only on Module-LWE, while the ML-DSA signature scheme relies on both Module-LWE and Module-SIS [16]. It estimated that attacking ML-DSA with the new method would take about 2^x operations with x above 1,000, against a target of 2^128 for the smallest ML-DSA instance, which it said makes the attack orders of magnitude slower than the best known classical attacks [16].

"AI doesn't change whether a cryptographic system is secure," Cloudflare wrote, adding that what AI changes is how quickly the security level of a system is understood [16]. As of about 02:10 CET on Dec. 1, MLQ.ai found no statement on the papers from NIST, Britain's NCSC or Germany's BSI.

Disclosure: MLQ.ai's newsroom uses AI tools, including Anthropic's Claude, to help produce its coverage.

## Further sources

- [1] Anthropic, formal-math repository, "Four papers on lattices: a Lean 4 formalization…"
- [2] Anthropic, "Galactic quasi-polynomial quantum algorithms for integral and module lattices…"
- [3] Cryptography Incident Review Group, "Initial Assessment of Anthropic's Findings…"
- [4] GitHub, anthropics/formal-math pull request #66, "Add lattices: four papers and…"
- [5] Anthropic, "Approximate search SVP reduces to SIS and SIVP and, quantumly, to L…"
- [6] Anthropic, "A converse of the dual attack, and a quantum equivalence of SIVP an…"
- （原文另有 +10 more 参考来源，未展开。）

---

*This article was produced by MLQ.ai's AI newsroom and checked against primary sources such as company filings, official releases and court documents. Reports from a single outlet are attributed. Editor: Peter Foy.*

*（原页广告位、"Quantum-safe cryptography solutions"等站内推荐块、"Companies mentioned"空区块与页尾订阅框略。）*

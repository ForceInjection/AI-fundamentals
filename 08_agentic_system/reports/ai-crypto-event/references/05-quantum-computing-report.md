> **来源**：Anthropic Publishes AI-Discovered Quasi-Polynomial Quantum Algorithm for Structured Lattices — Quantum Computing Report
> **URL**：https://quantumcomputingreport.com/anthropic-publishes-ai-discovered-quasi-polynomial-quantum-algorithm-for-structured-lattices
> **发布日期**：2026-12-01（published_time：2026-12-01T05:20:23+00:00，作者 Mohamed Abdel-Kareem）
> **抓取日期**：2026-12-07
> **说明**：Quantum Computing Report（QCR）对 Anthropic 四篇格密码论文与 Lean 4 形式化的行业报道，含一张评估维度对照表。全文保存（原文表格转 Markdown）。

---

# Anthropic Publishes AI-Discovered Quasi-Polynomial Quantum Algorithm for Structured Lattices

Artificial intelligence developer Anthropic has published four theoretical research papers and a machine-checked Lean 4 formalization detailing an AI-discovered quantum algorithm targeting structured lattice problems underlying major post-quantum cryptography (PQC) standards. Led by a 283-page paper titled _"Galactic quasi-polynomial quantum algorithms for integral and module lattices,"_ the release was discovered by an internal research Claude model, previewed in commentary by quantum computing theorist Scott Aaronson, and evaluated by the Cryptography Incident Review Group (CIRG).

| Anthropic Module-Lattice Quantum Algorithm & Security Assessment | |
| --- | --- |
| **Lead Attack Paper** | _"Galactic quasi-polynomial quantum algorithms for integral and module lattices"_ (283 pp.): approximates SVP, SIVP, and CVP within _O_(_kn_), solves random search Module-LWE (rank _d_ ≤ log^_O_(1) _n_) and Module-SIS over **Z**[x]/(x^n + 1), and recovers NTRU rank-one submodules |
| **Companion Hardness Papers** | Three companion papers (114 pp., 95 pp., and 49 pp.) extending worst-case-to-average-case reductions below the smoothing parameter, proving a quantum converse to the dual attack, and tightening classical encryption reductions from GapSVP within _Õ_(_n_) |
| **Affected & Unaffected Standards** | Targets NIST-standardized Module-Lattice-Based Key-Encapsulation Mechanism (ML-KEM, FIPS 203) and Digital Signature Algorithm (ML-DSA, FIPS 204) asymptotically; unstructured LWE, code-based schemes, hash-based signatures, and RSA remain unaffected |
| **Algorithmic Complexity & Cost** | Quasi-polynomial runtime scaling as 2^(_O_(_k_^4 + _k_^2 log _n_))^2 steps on a fault-tolerant quantum computer; CIRG estimates that even 2^1000 quantum operations fall far below the attack cost on ML-KEM-512 and ML-DSA-44 |
| **Lean 4 Formal Verification** | 132 main theorem statements and 190 intermediate statements across all four papers (including 81 main theorems for the lead attack paper) formalized in Lean 4 on a quantum word RAM model |
| **Operational Guidance** | Both Anthropic and CIRG advise continuing PQC migration using highest available security levels, crypto-agile architectures, and hybrid classical-quantum deployments |

The lead algorithm relies on discrete Gaussian sampling on the duals of integral lattices and hidden-subgroup state conversion to compute canonical filtrations of module lattices of polylogarithmic rank _k_ over power-of-two cyclotomic rings of degree _n_. However, because ML-KEM and ML-DSA scale security by increasing module rank _k_ while holding ring degree fixed at _n_ = 256, and because class-state sampling carries prohibitive constants (requiring roughly 2^840 class-state copies in rank 1,024), Anthropic states that the method is strictly asymptotic and dramatically slower than known attacks at all standardized parameter sizes. Simultaneously, the three companion papers strengthen worst-case hardness foundations for general, unstructured lattice schemes.

While both Anthropic and the Cryptography Incident Review Group confirmed that the findings pose no practical threat to deployed encryption, and Germany's Federal Office for Information Security (BSI) noted that separate rumors claiming RSA-2048 had been broken remain unsubstantiated, researchers observed that the lead result lowers long-term confidence in structured algebraic rings and underscores the value of crypto-agile and hybrid deployments in case future refinements narrow the algorithm's constants.

Bottom line: This particular research does not represent any threat to the existing classical cryptographic algorithms including RSA or ECDSA in use today. Nor does it represent a threat to existing implementations of the post-quantum algorithms that have previously been approved by NIST as this approach would require an impracticably large number of operations to implement, even for the very large quantum processors anticipated in the future. However, this research does represent the first known effort we've seen to attack the NIST PQC candidates using a quantum computing approach. But there are sure to be more in the future; which is why operational guidance from Anthropic and CIRQ listed above is advice well worth taking.

Read the lead paper on GitHub here, access all four papers and the Lean 4 formalization repository here, view the Cryptography Incident Review Group assessment here, and read Scott Aaronson's technical commentary here.

*(页尾 QCR Alerts 订阅、GQI Portal 推广等样板内容略。原文正文里的幂记号 2^1000、2^840 在原页为上标形式。)*

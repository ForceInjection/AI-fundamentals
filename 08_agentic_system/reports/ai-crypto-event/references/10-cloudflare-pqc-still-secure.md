> **来源**：Post-quantum cryptography is still safe — Cloudflare Blog
> **URL**：https://blog.cloudflare.com/pq-is-still-safe/
> **发布日期**：2026-12-01（published_time：2026-12-01T01:04:14Z；2026-12-03 增补更新注记，modified_time 2026-12-03T17:52:12Z）
> **抓取日期**：2026-12-07
> **说明**：Cloudflare 密码学团队（JP Aumasson、Mari Galicer、Christopher Patton、Bas Westerbaan）对 Anthropic 格密码论文的评估博客，实际标题用词为 "still safe"。全文保存（站内导航/标签列表/多语言切换等样板略）。

---

# Post-quantum cryptography is still safe

**Research · AI · Cryptography · Post-Quantum**

December 1, 2026

JP Aumasson, Mari Galicer, Christopher Patton, and Bas Westerbaan

5 minute read

_Dec. 3, 2026: Based on our own risk analysis and the NSA's joint statement, we have accelerated our timeline to be fully post-quantum from 2029 to 2027. The results we discuss below are still accurate._

On November 30, Anthropic published four math papers about lattice-based cryptography, along with their Lean formalization. The main paper uncovers new strategies that may help tackle the lattice-based math problems that underpin widely used post-quantum cryptography algorithms, ML-DSA and ML-KEM. This research is purely theoretical, and does not impact the security of deployed cryptosystems. Your encrypted data and Internet connections are still safe, and so is your infrastructure protected by Cloudflare.

We remain committed to swiftly upgrading the Internet to post-quantum cryptography: we began our migration in 2019, enabled post-quantum encryption for all websites and APIs in 2022, and as of the date of this post, 73% of human traffic to Cloudflare is post-quantum encrypted.

Anthropic's research comes amidst a flurry of rumors around the reliability of virtually all cryptography we depend on, from RSA to elliptic curve cryptography to lattices. However, nothing indicates a practical threat. Anthropic's cryptanalysis work is part of a longstanding tradition of research that strengthens confidence in cryptographic systems.

AI-assisted research accelerates the rate at which we find attacks. New, AI-assisted methods in cryptographic research, when paired with responsible disclosure, help the industry find and address potential risks faster than malicious actors.

In today's post, we'll dig into what we know so far about the results and explain why we remain confident that the core mathematical techniques behind lattice-based, post-quantum cryptography standards remain robust.

## The main result: theoretical quantum solvers of lattice problems

Anthropic's research describes quantum algorithms for solving problems behind the ML-KEM encryption and ML-DSA signature scheme's security, namely Module-LWE (learning with errors) and Module-SIS (short integer solutions). These are computational problems over math structures called lattices, which you can learn more about in our beginner's guide. An efficient solver for Module-LWE or Module-SIS would undermine ML-DSA's security, while ML-KEM only relies on Module-LWE.

Anthropic's research tackles the core lattice problems that mathematicians and cryptographers have been studying for decades. But there are two things that make these quantum attacks impractical, and of little relevance from a risk perspective.

First, the **hardware** does not exist. The algorithms require a quantum computer of humongous size, with at least billions of logical quantum bits (qubits) for a straightforward implementation. In comparison, today's quantum computers have of the order of thousands of qubits, and a 10× to 100× scaling is necessary to break classical cryptography. Which means quantum computers are far more likely to break elliptic curves and RSA before lattices.

Second, the computational **runtime** is difficult to fathom. Although it appears somewhat efficient from a theoretical angle, the actual speed-up only materializes at a very large scale, or asymptotically, and is impractical for realistic instances. This is known as a _galactic algorithm_. In the present case, executing the algorithm on parameters deployed in practice would require more resources than are available in our galaxy. It isn't even really quasi-polynomial, but exponential, when scaling up the security level of ML-KEM and ML-DSA.

Specifically, attacking ML-DSA or ML-KEM using the new attack would be orders of magnitude slower than with the best known classical (non-quantum) attacks. Based on the paper's estimates, the actual complexity to attack ML-DSA would be of the order of 2^x, for values of _x_ greater than a thousand, whereas the target security level is 2^128 for the smaller ML-DSA instance. （原文此处为上标 2^x 与 2^128，抓取时压平为 "2x / 2128"，已恢复。）

From a broader perspective, the results of this paper are exciting for their novel mathematical techniques, which apply techniques from different fields in a new context. It could mark the start of a wave of AI-assisted research into applying quantum algorithms towards lattice problems, and may eventually drive implementation-level optimizations similar to the semi-autonomous advances on discrete logarithm circuits (the hard problem underlying elliptic curve cryptography).

## Understanding the impact of AI on cryptography

One way to think of modern AI systems is as aggregators of human knowledge. From Navier-Stokes to the Riemann Hypothesis, what we have seen AI do best is connect dots between different research communities. No human can read every math or cryptography paper, but AI can; and this will allow us to uncover ideas we didn't know were there.

AI-assisted research will push the state of the art in cryptanalysis, improving known attacks and discovering new ones. Over time, more research reinforces the confidence in our cryptosystems. But unlike in software security, the adage "it will get worse before it gets better" may not apply.

We believe there _are_ computationally hard problems that we can rely on to build cryptography out of reach by any attacker, quantum or not. In particular, Anthropic's results don't indicate a fundamental flaw in ML-KEM or ML-DSA. AI-assisted cryptanalysis may shave off a bit of security, but standards are deliberately chosen with security margins to withstand the test of time and improved attacks. If a cryptosystem is fundamentally secure, no AI or quantum computer will ever break it.

AI doesn't change whether a cryptographic system is secure. It changes how quickly we understand its exact security level, against classical and quantum attacks.

---

*（原页另有站内导航、标签云、相关博文列表 "Project Quantum Leap: Cloudflare will be fully post-quantum in 2027"（2026-12-03）等样板内容，略。）*

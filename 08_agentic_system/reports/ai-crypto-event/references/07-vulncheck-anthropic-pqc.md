> **来源**：Anthropic Post-Quantum Cryptography Breakthrough — VulnCheck Blog
> **URL**：https://www.vulncheck.com/blog/anthropic-post-quantum-cryptography-breakthrough
> **发布日期**：2026-12-02（publishedTime：2026-12-02）
> **抓取日期**：2026-12-07
> **说明**：VulnCheck 对 Anthropic ML-KEM 理论弱点的分析博客，含 SHA-1 历史类比与 2^1000 量级的算术估算。全文保存（表情包图片略，保留图注说明）。

---

# Anthropic Post-Quantum Cryptography Breakthrough

*Anthropic found a theoretical weakness in the post-quantum algorithm ML-KEM. Should we panic? Not yet, but it shows these new algorithms still need scrutiny.*

The past few months in the maths world of AI proofs have been a bit crazy. We've had:

This is only a small list of some of the well-known ones; there are many more. On the first of December 2026, the only entry on the Wiki page I just linked is on cryptanalysis. Rumours were flying that Anthropic had broken RSA or Diffie-Hellman, or come up with a new prime factoring algorithm.

*(配图：meme "Okay, it's happening! Everyone, stay calm!"，略)*

Fortunately, as is often the case with these claims, it was mostly hype. Kind of.

The short story is that they have found a theoretical weakness in a quantum-resistant algorithm called ML-KEM (Module-Lattice-Based Key-Encapsulation Mechanism). Should we panic? Na! The attack wouldn't finish before the heat death of the universe.

But it does highlight that it isn't a flawless algorithm and needs improvement. This is unsurprising, as these new algorithms haven't faced as much scrutiny as algorithms like RSA, DHE, ECDHE, and SHA-256 over the past few decades.

This blog will not go into details about ML-KEM algorithms. There are plenty of exceptionally clever mathematicians out there who still remember what a cyclotomic ring is, or what the lattice problem is. I haven't studied maths since 2013 and, at most, it rings a bell.

All we can say here is that lattice-based algorithms are a separate class from classical ones, such as Elliptic Curve Diffie-Hellman, which rely on number-theory problems rather than geometric problems in hundreds of dimensions.

*(配图：meme "Lattices and cyclotomic rings? I have no memory of this place"，略)*

The Cryptography Incident Review Group (CIRG) released a report saying that even with 2^1000 quantum operations, you wouldn't be able to crack ML-KEM-512. This is realistically a lower bound.

What does this mean? Let's pretend we have a quantum computer that can do as many quantum operations per second as LineShine, currently the fastest known supercomputer, does classical ones: about 2.3 × 10^18 per second (2.3 exaFLOPS). That's a very generous assumption. Real quantum hardware is nowhere near that speed, and one quantum operation is not the same as one floating-point operation. But let's do the maths anyway.

2^1000 is about 1.07 × 10^301 operations. Divide that by 2.3 × 10^18 operations per second, and you get about 4.7 × 10^282 seconds, or 1.5 × 10^275 years.

The universe is about 13.8 billion years old, so that's 1.1 × 10^265 times the age of the universe.

*(配图：meme "It's been 1.5 × 10^275 years"，略)*

Anthropic, being responsible cyber citizens, didn't immediately release their findings. After giving certain people early access to read the paper, one of these people decided to tweet about it and even shared the SHA3 hash of the title.

Well, someone decided to guess the input, using all the juicy cryptographic words they could think of. Lo and behold, they cracked it, to reveal the catchy title `Quasi-polynomial quantum algorithms for integral lattices and module lattices of small rank over power-of-two cyclotomic rings`.

*(配图：laughing man in a suit and tie，略)*

By the time the paper was published, the title had been changed to `Galactic quasi-polynomial quantum algorithms for integral and module lattices`. A galactic algorithm is one that's great on paper but would never be practical to run, which is a much less panic-inducing way to put it.

This breakthrough, alongside recent major mathematical findings like the proof of the Riemann hypothesis, is reshaping how researchers view future possibilities.

Think about the algorithms in the past that have had theoretical attacks found, which have laid the groundwork for making them achievable. For instance, in 2005 Wang's team showed SHA-1 collisions could be found in about 2^69 operations instead of the expected 2^80. That was a theoretical result, far too expensive to run. Refinements brought the cost down, and in 2017 Google and CWI Amsterdam published the first real collision ("SHAttered"), using about 2^63 computations, roughly 6,500 CPU-years plus 110 GPU-years. By 2020 a more dangerous chosen-prefix collision ("SHA-1 is a Shambles") had been demonstrated, costing approximately $45,000 in rented GPUs.

Perhaps ML-KEM might be the next victim. Only time will tell. The only thing we know for certain in cryptography is that a perfectly executed one-time pad will always be unbreakable.

*(配图：meme "Keep calm and use post-quantum cryptography"，略)*

VulnCheck's research team tracks internet-facing exposure and exploitation activity using our Target Intelligence and Initial Access Intelligence datasets.

Sign up for the VulnCheck community today to get free access to our VulnCheck KEV, enjoy our comprehensive vulnerability data, and request a trial of our Target Intelligence, Initial Access Intelligence, and Exploit & Vulnerability Intelligence products.

---

*注：原文开头"We've had:"后紧跟一个指向 Wikipedia「List of unsolved problems in mathematics」类条目的链接（正文网页内嵌，抓取时链接文字未带出）。*

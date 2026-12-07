> **来源**：Now It Can Be Told — Shtetl-Optimized (Scott Aaronson)
> **URL**：https://scottaaronson.blog/?p=10405
> **发布日期**：2026-11-30（published_time：2026-11-30T18:17:02+00:00；多次更新，最后修改 2026-12-01T06:03:04+00:00）
> **抓取日期**：2026-12-07
> **说明**：Scott Aaronson 博客《Now It Can Be Told》全文（含 11-30 晚间重要更新与 12-01 更新），正文完整保存；原页 195 条评论未全录，文末附两条最有技术含量的读者评论（Noah Stephens-Davidowitz）作为关键引文。

---

# Now It Can Be Told

**Shtetl-Optimized — The Blog of Scott Aaronson**

*If you take nothing else from this blog: quantum computers won't solve hard problems instantly by just trying all solutions in parallel.*

Posted on Monday, November 30th, 2026 at 12:17 pm. Filed under AI, Complexity, Obviously I'm Not Defending Aaronson, Quantum, The Fate of Humanity.

---

So, it appears that Anthropic is going to imminently release a paper entitled "Quasi-Polynomial Quantum Algorithms for Integral Lattices and Module Lattices of Small Rank Over Power-of-Two Cyclotomic Rings." What happened was that a cryptocurrency executive named Charles Hoskinson tweeted a cryptographic hash of the paper title, as a way of committing to it (and proving later that he knew it) without revealing it. But then, extremely amusingly, Michael DeBono used Gemini and Fable to decrypt the title, basically just by guessing every plausible thing it could be. In any case it looks like Anthropic will make a public announcement later today.

**Important Update (evening of Nov. 30):** Anthropic has finally released its paper on this; see also here for an initial assessment from the Cryptography Incident Review Group (CIRG) that Anthropic briefed, and here for very helpful commentary from Chris Peikert.

The most important new piece of information is that, even while the scaling of the attack is n^O(log n) (where n is the "structure degree") for any fixed lattice rank r, it's _also_ exponential in poly(r). Thus, while this is a much better scaling with n than was previously known or expected, and than we know how to achieve classically, the effect on RingLWE- and ModuleLWE-based encryption might **strongly** depend on whether or not the rank dependence can be improved. Thanks also to the commenters who pointed this out!

[On the other hand, Noah Stephens-Davidowitz points out in my comment section that the NIST standard ML-KEM-512 uses only r=2—so in that case, the new attack is considered to be impractical "merely" because the constant factors are galactic. Personally, I'm deeply uncomfortable with any cryptosystem whose security rests only on constant factors, rather than on the hypothesis that any attack takes time that scales exponentially with some parameter, and that parameter being sufficiently large. As I noted before, astronomical constants can be and often are astronomically improved.]

With hindsight, while I don't regret answering my readers' requests to help them through an informational void, by relaying what I was hearing from cryptographic experts as faithfully as I could without violating confidences, I _do_ regret how that informational void caused me to miss key technical points such as the exponential dependence on rank.

One lesson that I think we've clearly learned, from this along with previous disclosures of AI math breakthroughs, is that it's best _either_ just to publicly disclose all details of a breakthrough right away (assuming that, as in this case, there's no imminent risk to any deployed cryptography), _or else_ to work with a tiny number of outside experts (say, at most three) who are sworn to absolute secrecy. What _doesn't_ work is to let the breakthrough become an open secret in a whole research community for weeks, spread via rumor mill and/or tiny drips of public information (like talk schedules and "teaser" statements), while still expecting all the experts to refrain from sharing what they know with the public.

The above update **already supersedes some of what's in the following section of this post**, which however I'll leave up for "historical completeness," with modifications noted.

---

For cryptographers, the paper title is pretty self-explanatory, but for those tuning in from home: the upshot is that some of the main forms of "post-quantum" cryptography that people had been switching to, on the advice of standards bodies like NIST, are not fully "post-quantum" at all. Specifically, assuming (as I henceforth will) that the claimed result is correct, the structured lattice problems called RingLWE and ModuleLWE can no longer be considered quantumly hard in an asymptotic sense [**added:** at least, not in the low-rank case]. The AI discovered a quasipolynomial (meaning, n^polylog(n)) time quantum algorithm to solve these problems, albeit one whose constants are apparently bad enough to render it impractical, even supposing you had a scalable quantum computer capable of running (e.g.) Shor's factoring algorithm. But constants can be and very often are improved!

One possibility is that this will force the field of post-quantum crypto to fall back on stuff like _generic_ LWE and lattice problems, which are apparently still standing, but which the practical people don't like because they require larger key sizes. When NIST finalized its standards based on stuff like RingLWE and ModuleLWE in 2022, I remember asking people: _why dance on the ledge? why not just accept the friggin' larger key sizes, in exchange for a less structured lattice problem that's less likely to admit some clever algorithm?_ And I never got an answer that fully made sense to me.

Anyway, as I tried to explain to everyone last week, this is a major development in cryptanalysis, but _not_ an imminent danger to current encryption: firstly because the attack needs a quantum computer, secondly because of the huge constants, [**added:** thirdly because of the exponential dependence on rank], and fourthly because these ModuleLWE-based systems apparently aren't used in isolation even when they're currently used. If the labs _are_ sitting on any imminent dangers to current encryption, then I have no specific information about that—just a huge number of rumors whose chain of custody I can't trace but that I can't entirely dismiss, given that we now live in an unprecedented time where decades of mathematical research happen in weeks.

As a quantum computing theorist, of course what I care about most is to understand how the new algorithm works—it _must_ represent a significant advance in quantum algorithms in general. But we won't know that until Anthropic releases the paper [**added:** which they did]! Given the lack of any imminent threat, I confess that I don't understand why they didn't just release the paper once the rumors started circulating.

---

Finally, this cat is now out of the bag, and _I'm_ not the one who released it! My crime was basically that I _refused to lie_ when asked directly about the subject by commenters on this blog—that I followed the exact same approach I consistently have in 21 years of blogging, namely "just answer every question I'm asked as openly and honestly as it's possible for me to answer it, no matter how much I'm mocked and condemned on Twitter."

So "yes," I said, "I _have_ heard meowing from the bag. I'm almost certain that a cat is in there. I've also heard many rumors that venomous snakes and live Ebola are in the bag as well, and I can't dismiss those rumors, but I also don't know how much to credit them."

For this, the _Financial Times_ called my post "very annoying." Hundreds on Twitter and other social media called me an irresponsible rumor-mongerer, a bullshitter, an attention whore, and I don't remember what else. Someone named Bull Meechum demanded that UT Austin fire me for "peddling in rumors"—because, you see, I had spread the lie that classical computers that deal with 0s or 1s only could possibly threaten cryptography, hiding the obvious fact that only a quantum computer that processes 0s and 1s simultaneously could do so (this guy turns out to be a D-Wave investor). One guy, whose Twitter is full of classical antisemitism, responded to the discussion by asking Grok "Is Scott Aaronson Jewish?" (he needed AI to tell him that??)—the idea, apparently, being that causing panic about cryptography is part of a sinister Hebraic plot.

Any of these people are welcome to apologize, now that it's obvious that I _was_ just telling the truth as best I could at the time, though I won't hold my breath!

---

**Update (Dec. 1):** Over on Hacker News, a comment thread on this post branched off into a spirited debate about my blogging, temperament, and fundamental human worth. A few choice excerpts:

> "Aaronson is a sort of tragic figure; he has the perfect intellect for the current moment, but absolutely the wrong temperament … What I mean is that temperamentally, he's sort of a neurotic mess, fearful of the future, strongly affected by criticism even from random strangers, and easily riled up. I wish him well and I have always enjoyed his writing, but I fear he's not in the best place mentally to meet the current moment."

> "I generally agree, but I wouldn't blame him for this. Pretty much nobody is ready for that moment."

> "He's bad at not feeding the trolls, and easy to get a rise out of, in a way that's bad for his mental health. (He openly acknowledges this.)"

> "100% agree, everything I read by him is sorta painful in a way. He writes as if his audience is a bunch of hostile detractors who are jeering at him and trying to tear him apart."

> "I've seen some of the hate mail he gets; like it or not, there _are_ hostile detractors jeering at him."

> "What do you mean? I love his temperament. He seems to me one of the few old school nerds (for lack of a better term) in a sea of posers."

> "he seems to be the kind of person that can get worked up by being interpreted the wrong way or in poor faith, which you're constantly bombarded with if you have any mainstream public exposure at all. if you're at all an obsessive person getting any sort of spotlight can be absolutely crushing because lots of people just want to see you fail despite any facts or information you want to provide to prove them wrong. I struggled with this early on with the internet myself, and it's the recipe for a very angry person if you can't adapt"

> "the problem is that it's entirely asymmetrical… the hits come from a never ceasing pseudo-anonymous wave that will continue to hit you, even if you're down, until you're sufficiently irrelevant in the eyes of the many-faced ever-changing mob"

> "Well, in my eyes, seeing him handle these attacks and remain himself is a positive example of what good and consistent character looks like."

> "There's something fundamentally wrong with him. He can't stop throwing fits on the Internet and then throwing another one when people make the thoroughly reasonable observation that he's asking for it."

> "I mean, I don't like his writing myself but it doesn't especially seem like his readership is suffering from his outbursts."

---

## 关键读者评论（技术内容，存档者节选）

原页共 195 条评论，此处仅录两条技术性最强的（Noah Stephens-Davidowitz，格密码研究者）：

**Comment #106 (Nov. 30, 10:38 pm):**

> Also, Anthropic did not assemble CIRG. We held a workshop with (roughly) this group; and at that workshop, we both discussed forming a group to handle things like this and learned about this result from Anthropic.
>
> And your correction "[at least not in the low-rank case]" still isn't right.
> 1) Even for Ring-LWE, the algorithm is currently thought to be galactic.
> 2) The most relevant case is ML-KEM-512 takes k = 2. So, the rank is essentially minimal for Module-LWE unless we're counting Ring-LWE as a degenerate case of Module-LWE. … I think that's pretty clearly low rank. But, that's exactly the parameter setting where we've been saying very loudly that the algorithm as it is today absolutely does not break anything. So, saying Module-LWE "can no longer be considered quantumly hard" in the low-rank case is both inaccurate and risks suggesting that ML-KEM-512 is broken, which would be a very big deal.

**Comment #111 (Dec. 1, 12:53 am) — 对该算法成本结构的拆解（节选）：**

> The good news is that there seem to be multiple reasons that the algorithm is galactic. The algorithm really splits more-or-less cleanly into two steps:
> (1) a beautiful quantum algorithm for finding unit vectors in an integral lattice in n dimensions in time ~n^{4log_2 n}, which after some tricks and a QFT gives you vectors in the dual of such a lattice with length ~n; and
> (2) a quite complicated classical reduction from structured lattice problems to this lattice problem.
>
> The quantum part isn't quite galactic, but it is kind of stellar E.g., the simplest way of interpreting ML-KEM-512 as a lattice problem yields dimension 1024, which is already time 2^{400}, ignoring lower-order terms. …
>
> The resulting algorithm as written is comically absurdly ridiculously galactic. After all the tensor-product dust settles, you end up with lattices whose dimension is significantly larger than 2^{10,000}. The algorithm then then runs a quasipolynomial-time quantum algorithm on such lattices.
>
> … The bad news is that the algorithm is very complicated, the paper is AI slop, and we have not understood it adequately yet. …

**Aaronson 回复 #112：** "Thanks so much!! I feel like this post is a stone soup to which you've just added the meat and vegetables. …"

---

*Shtetl-Optimized is proudly powered by WordPress.（页脚略）*

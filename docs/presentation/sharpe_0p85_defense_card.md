# The 0.85 defense card — read this before the call

**One-line repositioning of the whole talk.** PRISM is not "a 0.85-Sharpe strategy." It is a
**market-neutral crypto alpha sleeve that beats bitcoin risk-adjusted with near-zero correlation,
presented by someone who audits his own work hard enough to cut his own headline in half.** The
product is the *diversification + the rigor*. 0.85 is the honest price tag, not the pitch.

---

## Three sharpening moves on the existing (already-honest) deck

**1. Flip the spine of Slide 13.** Today it reads "0.85 — and I want to be direct, it's *down* from
1.37." Lead with the strength, let the integrity carry it:
> "The headline is a Sharpe of 0.85, net of costs, market-neutral — against 0.56 for bitcoin over the
> same window, with near-zero beta. And it's a number I trust *because* of how I got to it: auditing my
> own pipeline I found a second lookahead leak — I was selecting my tradeable universe with end-of-sample
> information — plus an undercosting bug. Fixing both roughly halved the Sharpe. I'd rather present a
> defensible 0.85 than an indefensible 1.37."

**2. Promote diversification from a closing aside to a headline.** The standalone Sharpe undersells the
actual product:
> "What this is, is a sleeve with 0.16 correlation to bitcoin that was *flat while bitcoin fell 65% in
> 2022*. As a standalone it's a modest 0.85; as a diversifier in a portfolio that already owns crypto or
> equity beta, that near-zero correlation is the whole point."

**3. Pre-arm the DSR fail so it reads as rigor, not weakness** (see Q2 below).

---

## The new proof point from the 2026-06-24 stress-exposure test — use it on Slide 8 or 20

I falsification-tested my own locked design. My regime matrix de-risks in *stress*, but my own analysis
shows signal skill is *highest* in stress — so I asked whether the de-risk was leaving money on the table.
Swept the stress exposure from 0.25 to 1.0:
> "My first-principles stress de-risk — 0.40, set from theory, never tuned to the backtest — sits exactly
> on the joint optimum of Sharpe *and* drawdown. De-risking less only deepened drawdown for no Sharpe gain.
> That's the test I'd want an evaluator to run on me: a locked parameter landing on the empirical optimum
> is evidence the design was *specified*, not *fitted*."

This is the cleanest possible answer to "did you optimize your way here?" — **no, and here's the
falsification test that proves it.**

---

## The five hardest questions and exact rebuttals

**Q1 — "0.85 Sharpe, bootstrap lower bound 0.28, below your own 0.5 floor. Why should I care?"**
> "You shouldn't deploy on it, and I don't — that's why the lower bound is on the slide. What I'm
> presenting is a *process* that produced a marginal-but-honest edge and an unbiased way to settle it: a
> live forward test. The backtest's job was to decide whether the live test is worth running. On a
> near-zero-beta diversifier, it is."

**Q2 — "Your deflated Sharpe fails outright. Isn't that disqualifying?"**
> "It fails, and I report it as a fail. The mechanism is specific: my CPCV path dispersion is high relative
> to a marginal mean Sharpe, so the expected best-of-N under the null exceeds my observed Sharpe. That's
> the honest cost of ~330 weekly observations — small sample, wide paths. It's exactly why I don't lean on
> the backtest point estimate and treat the forward test as the only unbiased read."

**Q3 — "Why does your backtest start in 2019?"**
> "Two of my three books depend on perpetual funding, and the USDT-perp market doesn't exist before ~2019 —
> earlier funding data isn't an API limit, it's that the instrument wasn't trading. I extended the price/
> on-chain history back to 2014 to check, and my pre-funding strategy was actually *negative* (−0.49
> Sharpe). So 2019 isn't cherry-picked — it's the honest inception of the edge, and I can show the earlier
> period is worse, not hidden."

**Q4 — "How do I know there's no more lookahead?"**
> "I built a perturbation-based causality test — it shifts future data and confirms past signals don't move.
> My rolling IC weights and my regime model both pass with a max difference of zero. And the strongest
> evidence is that I've *found* leaks twice and reported the Sharpe hit each time — a pipeline that only
> ever produces good news is the one to distrust."

**Q5 — "0.85 isn't investable. What's the point?"**
> "Three things. One, as a diversifier the bar isn't a high standalone Sharpe — it's low correlation and
> positive expectancy, which it has. Two, the infrastructure is the deliverable: data-to-execution, a
> validation framework, a live platform — reusable for any signal, not just this one. Three, the discipline:
> I can tell you exactly which line of code computes every number and which gates fail. That's the skill
> set, more than this specific Sharpe."

**Q6 — "Did you optimize your way to this number?"**
> Use the stress-exposure proof point above. "No — and I ran the falsification test. My locked parameters
> sit at the empirical optimum without being fitted there."

---

## What NOT to do tomorrow
- Don't apologize for 0.85. State it flat, in BTC-relative and diversification terms.
- Don't volunteer a 'but I could probably get it higher by…' — that invites the overfitting question and
  undercuts the rigor story. The honest answer is "further gains need new data/signals, not more tuning."
- Don't claim the documented 1.24/1.37 — those are lost-canonical-data figures. Anchor on the
  reproduced-on-current-data 0.85 and lead with provenance if pushed.

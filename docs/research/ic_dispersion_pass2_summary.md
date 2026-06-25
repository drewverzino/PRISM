# PRISM — Dispersion Diagnostics, Pass 2 (Factor Decomposition): Summary & Presentation Call

**Date:** 2026-06-25 · **Branch:** `feature/ic-dispersion-diagnostics` · **Config:** `combined_e2_bv26`,
2019-11-01→2026-06-13. Raw: `docs/research/ic_dispersion_pass2_report.md`,
`analysis/ic_dispersion/factor_stats.json`.

> **In-sample, descriptive, single-run.** The "idiosyncratic" (beta-hedged) Sharpes below remove a
> **full-sample, contemporaneous** beta — an in-sample fit — so they are an **optimistic upper bound** on
> what a causal (rolling/lagged) hedge would deliver. The stress regime is **n=162 days (~6%)**, so its
> point estimates are noisy. Read the lever below as a *hypothesis to validate causally*, not a result.

---

## Executive summary

Crypto is overwhelmingly a **single-factor** market (PC1 explains **69%** of return variance, all-positive
loadings). PRISM is already **near-market-neutral unconditionally** (β = −0.05, the market explains just
3.3% of its variance) and its **idiosyncratic alpha is positive in *every* regime — including stress**
(+0.42 idiosyncratic Sharpe). So the stress loss is **not** bad idiosyncratic bets, and **not** a
"long-into-crashes" beta. It is the strategy's roughly-constant **short-market tilt** (β = −0.08 in stress,
a *designed* consequence of the regime templates up-weighting the short/contrarian books) losing money
because the high-vol "stress" regime is **net market-up** in this sample — while the *same* short tilt
*helps* in choppy. The decisive consequence: total Sharpe by regime is **{1.64, 0.65, −0.58}** (range 2.22),
but the beta-hedged Sharpe is **{1.58, 0.51, +0.42}** (range 1.16). **A market-beta hedge roughly halves the
cross-regime dispersion while slightly raising the overall Sharpe (0.82→0.87).** This is the first clean,
theory-grounded, evidence-backed lever the diagnostic program has produced.

---

## Findings (with numbers and caveats)

**1. Crypto is a one-factor market.** PCA on the common-history window (2021-05→2026-06): explained variance
**[0.69, 0.035, 0.033]** — PC1 alone is 69%; PC1 loadings are all positive and near-equal (0.21–0.26), i.e.
PC1 ≈ the equal-weight market. The single-market-factor premise is strongly confirmed.

**2. PRISM is unconditionally near-market-neutral and idiosyncratic.** Regressing strategy daily returns on
the EW market (n=2317): **β = −0.049 (NW t = −2.78), factor R² = 3.3%**; idiosyncratic Sharpe **0.87** >
total **0.82**. The market explains almost none of the strategy's variance, and removing it slightly
*improves* the Sharpe. **This confirms the deck's "~94% idiosyncratic / low-beta" framing** — no contradiction.

**3. The per-regime betas are small and come from a *designed* short tilt.** β = +0.010 (trending, n.s.) /
−0.061 (choppy, NW t −3.49) / −0.084 (stress, NW t −2.57). The net-short tilt in choppy/stress is the
mechanical result of the locked regime templates giving more weight to the contrarian/short books there.

**4. Idiosyncratic alpha is positive in every regime.** Daily idiosyncratic mean: trending +0.00124, choppy
+0.000285, stress +0.000216. The books' *idiosyncratic* bets net positive everywhere — including stress.

**5. The stress loss is the short tilt, not the bets — and hedging compresses the dispersion.** Because the
stress regime is net market-up (forced by the algebra: mean(strat)=α+β·mean(mkt) with α>0, β<0, total<0 ⇒
mean(mkt)>0), the short tilt bleeds in stress. Beta-hedged vs raw Sharpe by regime: trending 1.64→1.58
(tiny cost), choppy 0.65→0.51 (the short tilt *helps* here), **stress −0.58→+0.42** (the big win). **Regime
dispersion: range 2.22 → 1.16, std ≈1.11 → ≈0.64 — roughly halved** — at a slightly *higher* overall Sharpe.

**6. Idiosyncratic IC ≈ raw IC.** Stripping the market barely moves the books' cross-sectional IC (tf
−0.0014→−0.0026, ct +0.0288→+0.0316, fc +0.0157→+0.0158) — expected, since a common factor doesn't change
cross-sectional ranks. CT remains the best book idiosyncratically too.

**7. Reconciles Pass-1's transfer-coefficient >1.** Pass 1 found realized IR ≫ cross-sectional-IC-implied IR
and read it as "the edge is directional." Pass 2 sharpens this: the edge is **per-asset time-series
(directional) idiosyncratic alpha** — idiosyncratic (not market-factor) but **not** cross-sectional (not
ranking). The fundamental-law/ICIR lens measures cross-sectional ranking skill, which PRISM lacks, so it
understates the true (idiosyncratic, time-series) edge. Both findings are consistent.

---

## Implied next intervention — the lever

**Build a causal market-beta-hedge overlay and re-run the failing gates.** Estimate the strategy's market
beta with a *causal* rolling/lagged window, hedge it out (short a BTC-perp or the EW basket sized to the
estimated β), apply on top of the existing pipeline, and re-run **DSR, bootstrap-lower, and WFCV-10**.
Hypothesis: removing the short tilt flips the stress-regime drag positive, compresses the CPCV path-Sharpe
std (currently 0.57, the thing that kills DSR) and the WFCV fold spread, moving the failing gates toward
passing — at no mean-Sharpe cost (idio 0.87 ≥ total 0.82). This is **Paleologo factor-neutralization applied
as an overlay**, so it is **Rule-6 compliant** (it does *not* touch the locked template weights).

This is the payoff of the whole program: the carry sleeve was rejected, vol-management is untested vs the
dispersion objective, and **the beta hedge is the lever the data actually points to.**

---

## Should this go in the presentation?

**Recommendation: yes — present Pass 1 + Pass 2 together as a single "diagnosis → fix-hypothesis" arc,
with the caveats up front.**

**Include (strong, Paleologo-grade, defensible):**
- **The arc:** Pass 1 localizes the dispersion (regime composition explains ~80% of CPCV path-Sharpe
  variance; we lose in stress) → Pass 2 traces it to a **residual market-beta tilt** (idiosyncratic alpha
  is positive in all regimes; the stress loss is the short tilt) → identifies **factor-neutralization** as
  the fix, with the IS decomposition showing it ~halves the regime dispersion at no mean cost.
- This is exactly the language of *Advanced Portfolio Management* / *Elements of Quantitative Investing*
  (separate factor from idiosyncratic, neutralize unwanted factor exposure to cut variance → higher Sharpe)
  and it turns "our DSR fails" into "we diagnosed why and have a theory-grounded, testable fix." That is an
  A-grade seminar/interview narrative.
- **Pass 2 resolves the Pass-1 caution:** the edge *is* idiosyncratic (β −0.05, market R² 3.3%, α>0 in all
  regimes) — so the deck's idiosyncratic-alpha claim is **supported**, not contradicted.

**Frame carefully / caveat up front:**
- Everything is **IS / descriptive / single-run**; stress is **n=162**; the beta-hedged Sharpes use a
  **full-sample** beta and are an **upper bound**. Present "0.82→0.87 + dispersion halved" as the
  **motivation for a causal test**, *not* as an achieved result.

**Still do NOT claim:**
- **Cross-sectional stock-selection skill** (Pass 1). The books are weak cross-sectional rankers; the edge
  is idiosyncratic time-series alpha. The deck should not imply "our signals rank assets well."

**Bottom line for the deck:** include the two-pass diagnostic as the analytical centerpiece (it is the most
rigorous, most professor/interviewer-aligned work in the project), lead with the caveats, and present the
beta-hedge as the *next experiment*, not a finished win.

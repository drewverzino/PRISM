# PRISM — Dispersion Diagnostics, Pass 2 (Factor Decomposition): Summary & Presentation Call

**Date:** 2026-06-25 · **Branch:** `feature/ic-dispersion-diagnostics` · **Config:** `combined_e2_bv26`,
2019-11-01→2026-06-13, **18 assets**, **SIMPLE returns**. Raw: `docs/research/ic_dispersion_pass2_report.md`,
`analysis/ic_dispersion/factor_stats.json`.

> **In-sample, descriptive, single-run.** The "idiosyncratic" (beta-hedged) Sharpes remove a **full-sample,
> contemporaneous** beta — an in-sample fit — so they are an **optimistic upper bound** on a causal hedge.
> Stress is **n=162 days (~6%)**, so its estimates are noisy. The market-beta estimate is also
> **convention-sensitive** (overall β = −0.049 on log returns vs −0.004 on simple), so the *exact* hedge
> magnitude is uncertain — the **direction** is what's robust. Read the lever as a *hypothesis to validate
> causally* (Pass 3), not a result.

---

## Executive summary

Crypto is a **single-factor** market (PC1 = **66%** of variance, all-positive loadings). PRISM is
**market-neutral unconditionally** (β = −0.004, **not** significant; market explains 0.3% of its variance)
with **idiosyncratic alpha positive in *every* regime — including stress** (idio Sharpe +1.05). So the
stress loss is **not** bad bets and **not** a long-into-crashes beta. It is a **short-market tilt that is
significant only in stress** (β = −0.077, NW t=−2.65) losing money because the high-vol "stress" regime is
**net market-up** in this sample. The consequence: total Sharpe by regime is **{1.77, 0.75, −0.48}** (range
2.25), but the beta-hedged Sharpe is **{1.63, 0.78, +1.05}** (range 0.85). **A market-beta hedge roughly
*thirds* the cross-regime dispersion while slightly raising the overall Sharpe (0.93→0.97)** — the first
clean, theory-grounded, evidence-backed lever the program has produced.

---

## Findings (with numbers and caveats)

**1. Crypto is a one-factor market.** PCA (common-history window 2021-05→2026-06): explained variance
**[0.66, 0.038, 0.035]** — PC1 alone is 66%, loadings all positive and near-equal (PC1 ≈ the EW market).

**2. PRISM is unconditionally market-neutral and idiosyncratic.** Strategy-on-EW-market regression
(n=2317): **β = −0.004 (NW t = −1.08, not significant), factor R² = 0.3%**; idiosyncratic Sharpe **0.97** ≥
total **0.93**. The market explains almost none of the strategy's variance. **This confirms the deck's
"~94% idiosyncratic / low-beta" framing.**

**3. The market tilt is significant only in stress.** β = +0.017 (trending, n.s.) / −0.004 (choppy, n.s.) /
**−0.077 (stress, NW t = −2.65, significant)**. *(On log returns the choppy tilt looked significant; on
simple returns it is ≈0 — so "the short tilt helps in choppy" does **not** survive the convention change.
The robust statement is: a short tilt that bites only in stress.)*

**4. Idiosyncratic alpha is positive in every regime.** Idiosyncratic (beta-hedged) Sharpe: trending 1.63,
choppy 0.78, **stress +1.05**. The books' idiosyncratic bets net positive everywhere, including stress.

**5. The stress loss is the tilt, not the bets — hedging compresses the dispersion.** The stress regime is
net market-up (forced by the algebra: mean(strat)=α+β·mean(mkt) with α>0, β<0, total<0 ⇒ mean(mkt)>0), so
the short tilt bleeds. Beta-hedged vs raw Sharpe: trending 1.77→1.63 (small cost), choppy 0.75→0.78
(≈neutral), **stress −0.48→+1.05 (the win)**. **Regime-Sharpe range 2.25 → 0.85 (~60% compression) at a
higher overall Sharpe (0.93→0.97).** *Caveat:* the stress +1.05 on n=162 with a full-sample beta is an
optimistic upper bound — treat the magnitude as uncertain.

**6. Idiosyncratic IC ≈ raw IC.** Stripping the market barely moves the books' cross-sectional IC (raw vs
idio: tf −0.0014→−0.0026, ct +0.0288→+0.0316, fc +0.0157→+0.0158) — a common factor doesn't change
cross-sectional ranks. CT remains the best book idiosyncratically.

**7. Reconciles Pass-1's transfer-coefficient >1.** The edge is **per-asset time-series (directional)
idiosyncratic alpha** — idiosyncratic (not market-factor) but **not** cross-sectional (not ranking). The
fundamental-law/ICIR lens measures cross-sectional ranking skill, which PRISM lacks, so it understates the
true edge. Consistent with TC>1.

---

## Implied next intervention — the lever (Pass 3)

**Build a causal market-beta-hedge overlay and re-run the failing gates.** Estimate the strategy's market β
with a *causal* rolling/lagged window, hedge it out (short a BTC-perp or the EW basket sized to the
estimated β), apply on top of the existing pipeline, and re-run **DSR, bootstrap-lower, WFCV-10**.
Hypothesis: removing the stress short-tilt flips the stress drag positive, compresses the CPCV path-Sharpe
std (0.51 — the thing that kills DSR) and the WFCV fold spread, moving the gates toward passing — at no
mean-Sharpe cost (idio 0.97 ≥ total 0.93). **Paleologo factor-neutralization as an overlay → Rule-6
compliant** (it does *not* touch the locked template weights). The carry sleeve was rejected and
vol-management is untested vs the dispersion objective; **the beta hedge is the lever the data points to.**

---

## Should this go in the presentation? — Yes, Pass 1 + Pass 2 as a "diagnosis → fix-hypothesis" arc

**Include:** Pass 1 localizes the dispersion (regime composition ~82% of path-Sharpe variance; we lose in
stress) → Pass 2 traces it to a **residual market-beta tilt** (idiosyncratic alpha positive in all regimes;
the stress loss is the short tilt) → identifies **factor-neutralization** as the fix, with the IS
decomposition showing it ~thirds the regime dispersion at no mean cost. This is exactly the language of
Paleologo's *Advanced PM* / *Elements of Quant Investing* (separate factor from idiosyncratic, neutralize
unwanted factor exposure → cut variance → higher Sharpe) and it turns "our DSR fails" into "we diagnosed why
and have a theory-grounded, testable fix." **Pass 2 also confirms the deck's idiosyncratic-alpha claim**
(β≈0, market R² 0.3%, α>0 in all regimes).

**Frame carefully / caveat up front:** IS / descriptive / single-run; stress n=162; the beta-hedged Sharpes
use a full-sample beta and the β estimate is convention-sensitive → present "0.93→0.97 + dispersion
compressed" as the **motivation for the Pass-3 causal test**, not an achieved result.
**Still do NOT claim** cross-sectional stock-selection skill (Pass 1) — the edge is idiosyncratic time-series
alpha.

**Bottom line for the deck:** the two-pass diagnostic is the analytical centerpiece — the most rigorous,
most professor/interviewer-aligned work in the project — led with caveats, with the beta hedge presented as
the *next experiment* (Pass 3), not a finished win.

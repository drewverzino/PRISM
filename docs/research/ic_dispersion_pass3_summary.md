# PRISM — Dispersion Diagnostics, Pass 3 (Causal Beta-Hedge): Summary

**Date:** 2026-06-25 · **Branch:** `feature/ic-dispersion-diagnostics` · **Config:** `combined_e2_bv26`,
**18 assets, SIMPLE returns.** Raw: `docs/research/ic_dispersion_pass3_report.md`,
`analysis/ic_dispersion/beta_hedge_stats.json`.

## Verdict: the beta-hedge lever FAILS causal validation. Honest negative.

Pass 2 found (in-sample, **full-sample** β) that neutralizing the market beta would flip the stress regime
positive and roughly third the cross-regime Sharpe dispersion. Pass 3 estimated β **causally** (90-day
trailing window, lagged — the hedge entering period t uses only data through t−1) and re-ran the failing
gates. **It does not work tradeably.**

| Gate | unhedged | causally hedged | target |
|---|---|---|---|
| Realized Sharpe (wk, W-FRI) | 1.001 | **0.858** | — |
| CPCV mean Sharpe | 1.007 | 0.964 | — |
| **CPCV path-Sharpe std** | 0.515 | **0.319** | lower better |
| CPCV % positive | 15/15 | 15/15 | 15/15 |
| PBO | 0.625 | 0.375 | < 0.30 |
| **Bootstrap CI lower** | 0.378 | **0.380** | > 0.40 ❌ |
| **DSR p-value** | 1.000 | **0.776** | < 0.05 ❌ |

**Per-regime Sharpe (daily):** trending 1.77→1.75, choppy 0.75→0.81, **stress −0.48 → −1.94**.

The causal hedge **does** compress the CPCV path-Sharpe std (0.515→0.319, ~38%) — so the dispersion
*mechanism* is real — but it buys that compression by **lowering the mean Sharpe** (1.00→0.86), so the two
roughly cancel and **the failing gates do not move** (bootstrap-lower 0.378→0.380; DSR still fails). And it
makes the **stress regime dramatically worse** (−0.48 → −1.94), the opposite of the idealization.

## Why the Pass-2 benefit evaporated

The causal trailing β is **stale at regime transitions** — it reflects the regime you were just in, not the
one you're entering. Pass 2's hedge used the *full-sample* β, which implicitly "knew" the stress-period beta;
the tradeable trailing β does not. Entering stress (which Pass 2 showed is net market-**up**), the trailing β
is the wrong size/sign, so `strat − β·market` ends up shorting into the stress rally and **amplifies** the
loss. A beta hedge through regime changes fights the last war. There is no clean *causal* way to know "this
stress will be market-up," so the idealized fix is not realizable.

This is the epistemic apparatus working as designed: a beautiful in-sample hypothesis, killed by proper
causal validation. (Mean unhedged Sharpe here is 1.00 vs the headline 0.95 only because this driver buckets
weeks W-FRI rather than the pipeline's 7-day stride; the hedged-vs-unhedged *comparison* uses the same
bucketing on both sides and is apples-to-apples.)

## What this closes, and the honest bottom line

The dispersion-compression levers tried and closed: **carry sleeve** (rejected), **ML/optimization**
(overfits), **HMM complexity** (unneeded), **universe expansion** (negative), and now **market-beta hedge**
(fails causal validation). No portfolio-layer lever found so far compresses the cross-regime dispersion
enough to pass bootstrap-lower / DSR **without** killing the mean.

**Bottom line (unchanged from the audit, now triply confirmed):** PRISM has a **real but marginal**
directional/idiosyncratic edge — IS Sharpe ~0.95, CPCV all-positive, PBO passes — but it is regime-dispersed,
the bootstrap lower bound (~0.38) and DSR sit on the wrong side of the line, and the obvious fix does not
survive causality. This is a **paper-only** strategy, and the marginality is structural, not a bug.

## What it means for the presentation

**Do NOT add a "beta-hedge fix" slide** — it would be false. The right deck addition is the **diagnosis +
the honest refutation**: "we localized the dispersion to the stress regime (Pass 1), traced it to a market-
beta tilt and showed an in-sample hedge would fix it (Pass 2), then our own *causal* validation killed that
fix (Pass 3) — so we report the edge as marginal and paper-only." Catching your own overfitting **twice**
(the S32 lookahead in the audit, and now the beta-hedge mirage) is a stronger intellectual-honesty signal
than any fix would have been.

**Also reconcile the deck:** slide 20 currently says the strategy is *"net positive through stress."* The
diagnostic disagrees — **stress is the negative regime** (Sharpe −0.48, and worse under the failed hedge).
The deck's stress claim should be corrected to match the diagnostic before these slides go in.

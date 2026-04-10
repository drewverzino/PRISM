# Session 20 — v2 Addendum Autoresearch

**Date:** 2026-04-08
**Branch:** feat/v4-architecture
**Type:** Autonomous autoresearch
**Total experiments:** 6 (0 kept from planned queue, 1 kept from triage)

## Summary

Discovered that the S19 v2 addendum additions caused a catastrophic composite regression
(0.036047 → 0.004094). All additions were individually diagnosed. Four distinct failure
modes identified and reverted. Only the TF convexity_scaler survived. Net result: small
clean improvement over S18 (+0.000794).

---

## S19 Triage — Root Cause Analysis

### Failure 1: Alt mvrv_zscore proxy (catastrophic, avg_corr 0.096 → 0.138+)

The 252d log-price z-score proposed as an MVRV proxy for alts is structurally identical
to `tsmom_63d` — same lookback window, same direction, same asset. This created extreme
TF-CT cross-book correlation because TF already uses ts-momentum signals on the same prices.

**Fix:** Reverted alt mvrv_zscore to NaN. Alts have no on-chain data and should not receive
a price-momentum proxy that directly overlaps TF signals. The "proxy" concept was wrong —
it turned a missing data problem into a correlation problem.

### Failure 2: xs_reversal_7d (avg_corr +0.051)

The negated 7d XS return is structurally close to `btc_leadlag` and `breadth` already in
the TF book — both are cross-sectional transformations of short-horizon returns. The
"reversal" direction did not help; it just added a near-duplicate of existing TF features
into CT, inflating cross-book correlation by 53%.

**Fix:** Ablated (weight=0.0). The Dobrynskaya signal may be valid in isolation but needs
orthogonality redesign before re-entry (e.g., conditioning on funding rate sign to separate
it from pure momentum).

### Failure 3: return_skewness_extreme (SUSPICIOUS_IC = 0.122 > 0.10 threshold)

CT IC jumped to 0.122 when this signal was active — above the MAX_PLAUSIBLE_BOOK_IC gate.
Auto-rejected per overfitting protocol. The signal may have IS-specific edge but the IC
level is implausible with N=10 assets and 200 weekly observations.

**Fix:** Ablated (weight=0.0). Would need a longer OOS sample to validate.

### Failure 4: drawdown_convexity_extreme (composite -0.005 vs S18, avg_corr +0.014)

No IC improvement, positive correlation cost. Net negative in every dimension.

**Fix:** Ablated (weight=0.0).

---

## TF Scaler Analysis (individual tests)

| Scaler | Composite vs S18 | Decision |
|---|---|---|
| ADX only | 0.035289 (−0.000758) | Ablated |
| Skewness only | 0.035884 (−0.000163) | Ablated |
| Convexity only | **0.036841 (+0.000794)** | **Kept** |
| All three combined | (not tested separately — S19 triage showed combined effect negative) | — |

ADX and skewness individually underperform S18. Convexity is the only scaler with a
positive contribution. The multiplicative combination amplified the negative scalers.

---

## Planned Experiment Results

| Step | Experiment | Result | Decision |
|---|---|---|---|
| Step 1 | variance_ratio CT weight=0.5 | SUSPICIOUS_IC = 0.1094 > 0.10 | Auto-reject |
| Step 2 | autocorr_scaler TF `_AUTOCORR_COEFF=0.5` | Composite −0.000404 vs baseline | Reject |
| Step 3 | hurst_scaler TF `_HURST_COEFF=0.4` | 52.5% of H values outside [0,1] | Skip (broken) |
| Step 4 | 52-week high/low TF additive | TF IC −0.010, avg_corr +0.011, composite −0.006752 | Reject |

---

## Final Metrics

| Metric | S18 | S20 | Delta |
|---|---|---|---|
| Composite | 0.036047 | **0.036841** | +0.000794 |
| TF IC (14d) | 0.052 | **0.054** | +0.002 |
| CT IC (21d) | 0.099 | 0.099 | — |
| FC IC (7d) | 0.043 | 0.043 | — |
| Avg pairwise corr | 0.096 | 0.096 | — |
| Portfolio Sharpe | 0.987 | (not re-run, Δ < 0.005 threshold) | — |
| PBO | 0.125 | (not re-run) | — |
| Tests | 870 | 870 | — |

---

## What Survived from the v2 Addendum

| Item | Status | Notes |
|---|---|---|
| TF convexity_scaler | **KEPT** | Only surviving v2 addition. +0.000794 composite, TF IC +0.002. |
| CT xs_reversal_7d | Ablated S20 | Overlaps TF btc_leadlag/breadth; avg_corr +0.051 |
| CT return_skewness_extreme | Ablated S20 | SUSPICIOUS_IC = 0.122 |
| CT drawdown_convexity_extreme | Ablated S20 | Net negative in all metrics |
| CT variance_ratio | Ablated S20 | SUSPICIOUS_IC = 0.109 |
| Alt mvrv_zscore proxy | Ablated S20 | ≈ tsmom_63d; catastrophic corr increase |
| Net exposure cap ±20% | **Retained** | No composite impact (not a signal) |
| Per-position stop-loss | **Retained** | No composite impact (not a signal) |
| Per-book CPCV gate | **Retained** | No composite impact (validation only) |
| TF ADX scaler | Ablated S20 | Composite −0.000758 alone |
| TF skewness scaler | Ablated S20 | Composite −0.000163 alone |
| TF autocorr_scaler stub | Ablated S20 | Composite −0.000404 |
| TF hurst_scaler stub | Deferred | 52.5% of H values outside [0,1]; window too short |

---

## Key Learnings

1. **Log-price z-score ≈ tsmom_63d.** Any signal built from rolling log-price deviation
   with a 252d window is nearly identical to a 63d+ momentum signal. Never use price
   deviation as an MVRV proxy — it adds nothing the TF book doesn't already have.

2. **xs_reversal at short horizons ≈ negated XS momentum.** The Dobrynskaya (2021) signal
   may be valid in crypto, but the raw implementation (negated 7d XS return rank) is too
   correlated with existing TF features to be orthogonal. A redesigned version conditioned
   on funding rate or liquidity regime may be more separable.

3. **Hurst estimation is broken at 63d windows.** 52.5% of H values fall outside [0,1],
   the theoretical range. The R/S method requires ≥180d minimum; or use DFA / Geweke-
   Porter-Hudak estimator. Do not attempt Hurst scalers without a longer window.

4. **The multiplicative scaler interaction is not additive.** Each scaler in isolation
   gave a measured composite delta. But combining scalers multiplies their attenuation
   effects in a way that compounds negatives. Test scalers individually before combining.

5. **SUSPICIOUS_IC gate is working.** Both variance_ratio and return_skewness_extreme
   triggered it correctly. These would have been overfit IS results.

---

## Next Research Directions

- **xs_reversal redesign:** Condition on funding rate sign (only fire when funding
  is elevated on the long side) to decouple from pure momentum. Re-test orthogonality.
- **Hurst via DFA:** Detrended Fluctuation Analysis is more reliable at short windows.
  Target 126d minimum window. Test as autoresearch candidate.
- **CT skewness redesign:** Need a longer sample or lower prior weight (0.2) to avoid
  SUSPICIOUS_IC. Consider running only on BTC/ETH where per-asset IC is more stable.

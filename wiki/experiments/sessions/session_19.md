# Session 19 — v2 Addendum Integration

**Date:** 2026-04-08
**Branch:** feat/v4-architecture
**Type:** Manual architecture update (not autoresearch)

## Summary

Reviewed the PRISM v2 specification addendum against the current v4 architecture.
Mapped naming conventions (Momentum=TF, Reversal=CT, Carry=FC) and identified
the net additions. Implemented confirmed additions; queued the rest for autoresearch.

FC book had no net additions — all v2 carry signals were already present in v4's FC.

---

## Changes Made

### `src/signals/signal_processing.py`
- Added `compute_quadratic_convexity(log_prices, window)` — second derivative of a
  quadratic fit to the log-price path. Positive = accelerating, negative = decelerating.
  Shared utility used by both TF (scaler) and CT (signal) with opposite sign conventions.

### `src/signals/books/ct.py`

**3 new active signals (v2 addendum):**

| Signal | Weight | Rationale |
|---|---|---|
| `xs_reversal_7d` | 1.0 | Dobrynskaya (2021): 7d XS losers outperform over 21d in crypto. Orthogonal to existing cycle-length CT signals. |
| `return_skewness_extreme` | 0.5 | Daniel & Moskowitz (2016): extreme positive skew = parabolic top → short. Negative skew = capitulation → long. |
| `drawdown_convexity_extreme` | 0.5 | Sharp deceleration (negative 2nd deriv) = exhaustion → long. Parabolic acceleration = top → short. |

**1 autoresearch stub (inactive, weight=0.0):**

| Signal | Weight | Reason inactive |
|---|---|---|
| `variance_ratio` | 0.0 | Lo-MacKinlay (1988). Concern: at weekly frequency in crypto, VR estimate dominated by microstructure noise rather than genuine mean-reversion structure. Test IC before activating. |

### `src/signals/books/tf.py`

**3 new active multiplicative scalers (v2 addendum):**

Applied to the IC-weighted additive composite before `np.tanh`. Each scaler
modulates conviction magnitude without changing the direction the additive
signals voted on. Scalers are per-symbol, applied sequentially.

| Scaler | Bounds | Rationale |
|---|---|---|
| `adx_scaler` | [0.5, 1.5] | ADX(14)/25. Amplifies when price is making consistent directional highs/lows. Distinct from autocorrelation — measures DI+ vs DI- divergence, not serial correlation. |
| `skewness_scaler` | [0.7, 1.3] | 63d return skewness. Positive skew (FOMO) → attenuate (crash risk per D&M 2016). Negative skew (genuine trend) → amplify. |
| `convexity_scaler` | [0.7, 1.3] | 21d quadratic convexity. Accelerating trend → amplify. Decelerating → attenuate. |

**2 autoresearch stubs (inactive, coefficient=0.0):**

| Scaler | Activation | Reason inactive |
|---|---|---|
| `autocorr_scaler` | Set `_AUTOCORR_COEFF = 0.5` | 20d lag-1 autocorrelation. Concern: overlaps conceptually with tsmom_7d and btc_leadlag already in the additive layer. Check IC correlation before activating. |
| `hurst_scaler` | Set `_HURST_COEFF = 0.4` | 63d Hurst exponent. Concern: 63-day windows may be too short for reliable Hurst estimation (typically need 100+ obs for stable R/S). Validate estimation stability first. |

**Signals NOT added from v2 (rationale):**
- `52-week high/low`, `EMA cross`, `OBV momentum` — likely correlated with existing tsmom features; skipped pending IC correlation check.
- Approximate entropy scaler — parameter sensitivity (`r_mult`) and window length concerns; too noisy at 63d. Skipped entirely.
- OI/breadth/lead-lag as scalers — already present as additive features in v4; dual-use is architecturally muddy.

---

## Autoresearch Queue

Next autoresearch session should test (in priority order):

1. **variance_ratio (CT)** — Set weight `0.0 → 0.5`. Run IC diagnostic at 21d horizon. Accept if IC > 0.02 and pairwise corr with existing CT signals < 0.70.

2. **autocorr_scaler (TF)** — Set `_AUTOCORR_COEFF = 0.5`. Measure TF composite IC improvement and any increase in avg_pairwise_corr. Reject if corr penalty exceeds IC gain.

3. **hurst_scaler (TF)** — Set `_HURST_COEFF = 0.4`. First validate estimation stability: check rolling Hurst series for outliers and NaN rate before IC testing.

4. **52-week high/low (TF additive)** — Run IC correlation against tsmom_21d and tsmom_63d. Add only if |r| < 0.70 with both.

5. **EMA cross (TF additive)** — Same orthogonality check against tsmom_21d. Low expectation.

---

## Phase 2 Changes (portfolio, risk, validation)

### `src/signals/books/ct.py` — alt MVRV proxy
`mvrv_zscore` previously returned NaN for all non-BTC/ETH assets, giving alts
zero contrarian signal. Now returns `-ts_standardize(log_price, span=252) × 0.6`
for alts — same overextension concept (high price relative to trailing year =
overvalued = short), down-weighted 0.6× since alts lack on-chain coverage depth.

### `src/portfolio/constructor.py` — net exposure cap
Added ±20% net exposure constraint after the gross leverage cap in
`compute_target_weights()`. When net weight sum exceeds ±0.20, the long or
short book is scaled down proportionally (preserving relative sizing within
each side). Not a parameter — 0.20 set from first principles as the threshold
beyond which net directional bias dominates alpha capture.

### `src/validation/cpcv.py` — per-book CPCV gate
Added `run_book_cpcv(book_scores, close_panel, ic_horizon)`. Runs IC-based
CPCV (15 paths) on a single book's signal vs. h-day forward returns.
- Pass threshold: ≥50% positive-IC paths (vs. 60% for portfolio CPCV)
- IC distribution check: ≥60% of assets with positive mean IC
- Concentration flag: top-3 assets ≤50% of total |IC|

Operates on weekly-sampled IC (every 5th daily bar) to reduce autocorrelation
and align with portfolio CPCV's observation cadence.

### `src/portfolio/risk.py` — per-position stop-loss
Added to `RiskManager`:
- `notify_rebalance(weights)` — call every Friday to reset stop-loss tracking.
  Clears cumulative returns and stopped-out set for all positions.
- `apply()` gains `realized_vol` parameter.
- Step 5 in `apply()`: tracks cumulative log-return per asset since last
  `notify_rebalance()`. Zeros a position when:
  `cumret < -3 × |weight| × asset_vol × √(7/252)`
  Position remains zeroed until the next Friday reset.

### `tests/test_signals/test_ct_book.py` — weight invariant update
Updated three CT prior weight tests to know about the new feature categories:
- `conservative` set: `{return_skewness_extreme, drawdown_convexity_extreme}` → 0.5
- `autoresearch` set: `{variance_ratio}` → 0.0
- Feature count: 10 → 14
- Total prior weight: 12.0 → 14.0

**Test result:** 870 passed, 3 skipped, 0 failures.

---

## Starting Metrics (inherited from Session 18)

| Metric | Value |
|---|---|
| Composite | 0.036047 |
| TF IC (14d) | 0.052 |
| CT IC (21d) | 0.099 |
| FC IC (7d) | 0.043 |
| Avg pairwise corr | 0.096 |
| Portfolio Sharpe | 0.987 |
| PBO | 0.125 |

# Adaptive Horizon Blend for TFL-1 TSMOM — Design Spec

**Date:** 2026-04-06
**Purpose:** Replace the fixed 0.25/0.35/0.40 weights in TFL-1 multi-speed TSMOM
with autocorrelation-adaptive weights that automatically down-weight horizons
experiencing momentum decay.

**Priority:** 1 of 6 in the deep research remediation plan.
**Parameters added:** 0 (reuses existing 21d autocorrelation infrastructure).

---

## Problem

TFL-1 TSMOM IC has decayed from +0.159 to +0.059 (p=0.006). The 28d horizon
(currently weighted 0.40, the highest) has crossed zero IC. Fixed weights cannot
adapt to this structural change — they continue allocating 40% of TSMOM authority
to a horizon that is now noise.

## Solution

Replace fixed weights with per-asset, per-day dynamic weights derived from
rolling return autocorrelation at each horizon's characteristic lag. When a
horizon's autocorrelation is positive (trending), it receives more weight.
When autocorrelation drops to zero or negative (mean-reverting / crowded),
the weight collapses.

## Implementation

### What changes

**Single function modified:** `_tfl_tsmom(log_returns)` in `src/signals/books/tfl.py`

**Before (fixed weights):**
```python
return 0.25 * s7 + 0.35 * s14 + 0.40 * s28
```

**After (adaptive weights):**
```python
# Rolling autocorrelation at each horizon's characteristic lag
ac7  = log_returns.rolling(21, min_periods=10).apply(
    lambda x: pd.Series(x).autocorr(lag=1), raw=False
).fillna(0)
ac14 = log_returns.rolling(42, min_periods=20).apply(
    lambda x: pd.Series(x).autocorr(lag=2), raw=False
).fillna(0)
ac28 = log_returns.rolling(56, min_periods=28).apply(
    lambda x: pd.Series(x).autocorr(lag=4), raw=False
).fillna(0)

# Clip to positive (negative autocorr = no momentum signal)
# Floor at 0.10, ceiling at 0.60 (never fully zero or over-concentrate)
raw_w = pd.concat([ac7.clip(0), ac14.clip(0), ac28.clip(0)], axis=1)
row_sum = raw_w.sum(axis=1)

# When all autocorrelations are zero/negative, fall back to equal weights
all_zero = row_sum < 1e-8
w_norm = raw_w.div(row_sum, axis=0)
w_norm[all_zero] = 1/3

# Apply floor/ceiling constraints
w_norm = w_norm.clip(0.10, 0.60)
# Re-normalize after clipping
w_norm = w_norm.div(w_norm.sum(axis=1), axis=0)

w7  = w_norm.iloc[:, 0]
w14 = w_norm.iloc[:, 1]
w28 = w_norm.iloc[:, 2]

return (w7 * s7 + w14 * s14 + w28 * s28)
```

### Design decisions

1. **Autocorrelation windows (21/42/56 days):** Each window is 3x the horizon
   it measures (7×3=21, 14×3=42, 28×2=56). The 28d window uses 2x not 3x
   to avoid requiring 84 days of warm-up. These match the existing
   autocorrelation computation in Track 5 (line 221-225 of tfl.py), which
   uses 20d — zero new parameters.

2. **Characteristic lags (1/2/4):** lag=1 for 7d momentum (does yesterday's
   return predict today's?), lag=2 for 14d (does the return 2 days ago
   predict today?), lag=4 for 28d (4-day persistence). These are structural
   choices tied to the horizon definition, not tunable parameters.

3. **Floor 0.10, ceiling 0.60:** Prevents any horizon from being fully zeroed
   (which would discard information) or dominating (which would collapse back
   to a single-speed TSMOM). The range [0.10, 0.60] is derived from the
   existing weight range — the current fixed weights span [0.25, 0.40], so
   [0.10, 0.60] is a moderate expansion that allows adaptation without
   extreme concentration.

4. **Equal-weight fallback:** When ALL horizons show zero or negative
   autocorrelation (pure mean-reversion regime), fall back to 1/3 each.
   This is conservative — in a fully mean-reverting market, the adaptive IC
   gating at the component level should gate off TSMOM entirely, so the
   internal weights matter less.

### What does NOT change

- The z-score normalization of each horizon signal (s7, s14, s28)
- The autocorrelation scaling on the TSMOM output (line 225: `tsmom_scale`)
- The adaptive IC gating framework (operates on the blended TSMOM output)
- Any other signal component in TFL or other books
- Template weights, exposure scalars, or any other infrastructure

## Validation plan

After implementation:

1. **Unit tests:** Verify adaptive weights sum to 1.0, respect floor/ceiling,
   fall back to equal on all-zero autocorrelation.
2. **Tier 1 (IC):** `uv run python autoresearch/evaluate.py` — TFL IC should
   not decrease. Composite score should not decrease.
3. **Full validation:** `uv run python -m src validate full --trials 1` — all
   gates must pass, PBO must stay ≤ 0.30.
4. **Benchmark:** `uv run python -m src validate benchmark` — compare PRISM
   metrics vs BTC/SPY before and after.

## Risk assessment

- **Low risk:** Change is isolated to one private function. The adaptive IC
  gating provides a second layer of protection — if the adaptive blend produces
  worse TSMOM output, the IC gating will reduce TSMOM's overall weight.
- **Rollback:** Revert `_tfl_tsmom` to the fixed-weight version. One-line change.
- **Failure mode:** If autocorrelation estimates are too noisy, the weights
  will oscillate, increasing signal turnover without improving IC. Monitor
  signal turnover in Tier 2 evaluation.

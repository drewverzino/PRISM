# Implementation Session 9 — v4 Architecture Steps 1 & 2
**Type:** experiments  **Updated:** 2026-04-07  
**Tags:** #session #v4 #implementation #step1 #step2 #signal-processing #fc-book

## Summary
v4 architecture implementation continuation. Steps 1 and 2 of `PRISM_v4_implementation_spec.md`
complete. Infrastructure: EWMA standardization, causal Butterworth IC smoother, pooled panel IC
estimator (Step 1). FC (Funding Carry) book with 9 features (Step 2). Orthogonality check run and
documented; `funding_magnitude` removed. 30 new tests added; full suite 759/760 passing
(1 pre-existing Kraken API integration test excluded from unit suite).

Branch: `feat/v4-architecture`.

---

## Step 1 — Signal Processing Infrastructure

### `src/signals/signal_processing.py` (new)

Three functions replacing v3 rolling-window z-score and ad-hoc IC smoothing:

#### `ts_standardize(x, span=252)`
- EWMA mean and std computed on `x.shift(1)` — ensures mu[t] and sigma[t] depend only
  on `x[0..t-1]`. Uses `adjust=False` for recursive (online-causal) computation.
- Replaces rolling 252-day window z-score. Key difference: no "cliff jump" when an outlier
  ages past the window boundary — EWMA decays smoothly with weight `(1-alpha)^k`.
- Clips output to `[-3, +3]` (consistent with xs_standardize and tanh squashing).

#### `xs_standardize(panel)`
- Row-wise: subtract row mean, divide by row std. Handles NaN columns via `skipna=True`.
- Clips output to `[-3, +3]`. Used for all cross-sectional features (relative_funding,
  funding_momentum, cross-sectional TSMOM, etc.).

#### `causal_butterworth_smooth(ic_series, cutoff_period=13, order=2)`
- 2nd-order Butterworth low-pass filter with `cutoff_period=13` weeks (3× the 4-week
  refit frequency — derived from Nyquist: meaningful frequencies are ≤ half the sample rate).
- Uses `scipy.signal.lfilter` (single-pass causal) NOT `filtfilt` (which looks backward
  through the series and introduces lookahead). Critical distinction.
- Returns the unsmoothed series if `len(valid) < 2 × cutoff_period` (insufficient history
  to reliably initialise filter state). Callers should clip IC to ≥ 0 AFTER calling this
  function — the function itself never clips internally.

**Tests:** `tests/test_signal_processing.py` — 6 tests, all passing.
- EWMA continuity: outlier at t=100 does not produce cliff jump at t=352 (window boundary)
- EWMA lookahead: `mu[t]` is unchanged when `x[t]` is modified (shift(1) verified)
- Butterworth causality: spike at t=50 does not affect smoothed[t=49]
- Frequency attenuation: 4-week oscillation attenuated ≥50% with cutoff=13 weeks
- Insufficient data passthrough: <26 observations → unsmoothed series returned
- Clip-after-filter: function returns negative values when input dips to -0.10 (no internal clip)

---

### `src/signals/ic_estimator.py` (new)

#### `compute_pooled_ic(z_panel, returns, t, h, W)`
Pooled panel Spearman IC estimator replacing the v3 cross-sectional Spearman IC.

**Why pooled panel beats cross-sectional:**
- v3 cross-sectional IC: N=5 assets per estimate → SE ≈ 0.71 (nearly useless)
- v4 pooled panel IC: N×W ≈ 10×70 = 700 obs per estimate → SE ≈ 0.038 (~18× lower)
- Directly measures whether the feature ranks assets correctly over the estimation window

**Window alignment (no-lookahead guarantee):**
```
signal window: [t - W - h,  t - h - 1]   (signal dates — strictly before t-h)
return window: [t - W,      t - 1]        (return dates — last return ends at t-1)
```
The most recent signal-return pair uses signal at `t-h-1` paired with the h-day return
ending at `t-1`. No pair touches data at or after `t`.

Returns `0.0` (neutral, not NaN) when fewer than 30 valid pairs — consistent behavior
for James-Stein weight computation.

**Tests:** `tests/test_pooled_ic.py` — 4 tests, all passing.
- SE comparison: pooled IC std over 20 refit dates ≤ 0.15 (cross-sectional often > 0.40)
- No lookahead: modifying z_panel at t or t+1 does not change IC estimate at t
- NaN handling: scattered NaN in z_panel → finite IC (inner join drops unmatched pairs)
- Fallback: <30 observations → returns 0.0 exactly

---

## Step 2 — FC (Funding Carry) Book

### `src/signals/books/fc.py` (new)

**Design:** Single long-short book. Positive score = long carry (short funding is negative,
earning positive carry). No directional bias in priors — carry is symmetric.

**IC horizon:** h=7d (weekly IC; carry mean-reverts faster than trend)  
**Estimation window:** W=70d (10 weeks × 7 assets ≈ 700 pooled obs)

#### Features (9 after orthogonality check)

| Feature | Type | Sign convention |
|---------|------|-----------------|
| `funding_carry` | TS | `−ts_standardize(14d_avg)`: negative funding → positive (earn carry long) |
| `funding_persistence` | TS | `ts_standardize(frac_same_sign_21d)`: stable sign → durable carry |
| `oi_carry_pressure` | TS | `−ts_standardize(oi_z × sign(funding))`: crowded longs/shorts interact |
| `relative_funding` | XS | `xs_standardize(−funding_14d_panel)`: most-negative-funding asset = best long |
| `funding_momentum` | XS | `xs_standardize(Δfunding_4wk)`: rising funding = building short carry |
| `cme_basis` | TS | `−ts_standardize(basis)`: contango = institutional short carry signal (BTC only) |
| `funding_stability` | TS | `ts_standardize(1/rolling_28d_std)`: low vol in funding = reliable signal |
| `vrp` | TS | `ts_standardize(DVOL_30d − Parkinson_30d_pct)`: high VRP = carry supported (BTC/ETH only) |
| `options_term_structure` | TS | `−ts_standardize(near_iv − far_iv)`: normal term structure = carry durable (BTC/ETH only) |

**All prior weights:** 1.0 (equal; symmetric carry has no long/short directional bias).

#### Orthogonality Check (2026-04-07)

Required by spec Section 3 Step 2 before first backtest.

Checked pairwise IC correlation for all funding-rate-derived features:
- `funding_carry × funding_magnitude: r = -0.951 > 0.70 → REJECT`

All other pairs: |r| < 0.70 → PASS.

**Decision:** Remove `funding_magnitude`. Economic rationale: `|14d_avg|` is always
positive regardless of funding sign. When funding is strongly positive (carry = short),
`funding_carry` is strongly negative but `funding_magnitude` is strongly positive —
they give opposite advice in exactly the cases where the carry signal is strongest,
producing the high negative IC correlation.

**Documentation:** `analysis/v4_ic_diagnostics/fc_orthogonality.txt`

FC book now has **9 features**. Equal-weight baseline w̄ = 1/9 ≈ 0.111.
Floor δ = 0.05 retained (below w̄/2 at 9 features — still appropriately conservative).

#### `_weighted_composite()` — NaN-aware renormalization

Per (date, asset) cell: `sum(w_f × z_f, non-NaN) / sum(w_f, non-NaN)`.
When a feature is NaN for an asset (e.g., `cme_basis` for ETH), its weight is
redistributed proportionally to remaining valid features. When ALL features are NaN,
result is NaN. This is the correct behavior for IC weighting: NaN features have zero
effective weight, not zero signal value.

#### VRP unit conversion (critical)
`dvol` from FeatureStore is annualized IV in percent (e.g., 80 = 80%).
`parkinson_vol()` from FeatureStore is a decimal fraction (e.g., 0.80 = 80%).
VRP: `dvol - parkinson_vol(window=30) * 100` — multiply Parkinson by 100 for unit parity.
Without the conversion, VRP ≈ DVOL (subtracting ~0.003 decimal from ~80 percent) and the
feature is entirely dominated by implied vol level, losing its "excess premium" meaning.

**Tests:** `tests/test_signals/test_fc_book.py` — 20 tests, all passing.
- Output shape, range `[-1, +1]`, non-NaN after burn-in, validate_forecast passes
- Sign conventions: negative funding → positive score; positive funding → negative score
- NaN handling: `cme_basis` NaN for non-BTC; `vrp` NaN for non-BTC/ETH; options table empty → NaN
- Cross-sectional features: `relative_funding` ranks correctly across assets; `funding_momentum`
  uses 4-week delta (not instantaneous)
- VRP: positive when IV > RV; unit-conversion diagnostic confirms correct formula
- Prior weights: all equal (1.0); exactly 9 entries; NaN-aware renormalization verified

---

## File Changes

| File | Status | Description |
|------|--------|-------------|
| `src/signals/signal_processing.py` | new | EWMA ts_standardize, xs_standardize, causal Butterworth |
| `src/signals/ic_estimator.py` | new | Pooled panel Spearman IC estimator |
| `src/signals/books/fc.py` | new | FC book, 9 features, NaN-aware composite |
| `tests/test_signal_processing.py` | new | 6 tests |
| `tests/test_pooled_ic.py` | new | 4 tests |
| `tests/test_signals/test_fc_book.py` | new | 20 tests |
| `analysis/v4_ic_diagnostics/fc_orthogonality.txt` | new | Orthogonality check results |

## Test Summary
```
tests/test_signal_processing.py          6 passed
tests/test_pooled_ic.py                  4 passed
tests/test_signals/test_fc_book.py      20 passed
Full suite (non-integration):          759 passed, 1 pre-existing integration skip
```

## Next Steps
Step 3: `src/signals/books/tf.py` — TF book (replaces TFL + TFS). ~10 features, 2× prior
weight for long-side signals (BTC carry asymmetry). IC horizon h=5d, estimation window W=63d.
Step 4: `src/signals/books/ct.py` — CT book (replaces CTL + CTS).
Step 5: BOCPD hazard_lambda 100 → 252.
Step 6: Regime scalar matrix (3×3).
Step 7: IC weighting module (James-Stein shrinkage, monthly refit).

# Implementation Session 10 — v4 Architecture Steps 3 & 4
**Type:** experiments  **Updated:** 2026-04-07  
**Tags:** #session #v4 #implementation #step3 #step4 #tf-book #ct-book

## Summary
v4 architecture Steps 3 and 4 complete. TF (Trend Following) book replaces TFL+TFS.
CT (Contrarian) book replaces CTL+CTS. `weighted_composite` refactored to shared utility
in `signal_processing.py`. 45 new tests added. Full suite 803/804 passing (1 pre-existing
Kraken API integration test, 3 skipped due to missing fixture data).

Branch: `feat/v4-architecture`.

---

## Step 3 — TF Book

### `src/signals/books/tf.py` (new)

Merges TFL (long-only, 4/4 confirmation gate) and TFS (short-only, 4/4 gate) into a single
long-short trend book. No activation gates — IC weighting replaces them.

**IC horizon:** h=5d. **Estimation window:** W=63d (~630 pooled obs at N=10).

#### Features

| # | Feature | Type | Sign | Notes |
|---|---------|------|------|-------|
| 1 | `tsmom_7d` | TS | `ts_standardize(7d_log_return)` | Long-side 2× prior |
| 2 | `tsmom_21d` | TS | `ts_standardize(21d_log_return)` | Long-side 2× prior |
| 3 | `tsmom_63d` | TS | `ts_standardize(63d_log_return)` | Long-side 2× prior |
| 4 | `oi_momentum` | TS | `ts_standardize(14d_pct_change_OI).clip(-10,10)` | Long-side 2× prior |
| 5 | `xsmom_21d` | XS | `xs_standardize(21d_return_panel)` | 1× prior |
| 6 | `btc_leadlag` | XS | `xs_standardize(BTC_7d_ret → alts; 0 → BTC)` | 1× prior |
| 7 | `breadth` | XS | `xs_standardize(mkt_breadth × sign(own_14d_ret))` | 1× prior |
| 8 | `vol_dispersion` | Mixed | `xs_standardize((park_vol/mean_vol) × sign(tsmom_7d))` | 1× prior |
| 9 | `gex` | TS | `-ts_standardize(gex_unnormalized)` | 1× prior; BTC/ETH only |
| 10 | `options_call_put_volume` | TS | `ts_standardize(5d_rolling_cpv)` | 1× prior; BTC/ETH only |

**Total prior weight:** 4×2.0 + 6×1.0 = 14.0.

#### Key implementation details

- **vol_dispersion (Mixed TS→XS):** Requires tsmom_7d sign from the TS loop before XS
  standardization. Computed after the per-symbol TS loop using `feature_frames["tsmom_7d"]`.
- **btc_leadlag:** BTC gets `0.0` raw (no self-referential signal). Alts get BTC's 7d log
  return. After XS standardization, BTC scores the "outlier" position — intentional.
- **breadth:** market_breadth = fraction of assets with positive 14d return (NaN-aware mean);
  sign-matched to own 14d direction. XS standardizes the breadth_raw panel.
- **OI momentum clip:** `pct_change(14).clip(-10, 10)` — extreme OI spikes (roll events,
  delistings) suppressed before standardization.
- **Options (gex, call_put_volume):** NaN for all non-BTC/ETH assets. NaN-aware composite
  redistributes their weight to the 8 TS/XS features for those assets.
- **GEX note:** Not normalised by BTC market cap (no market_cap table in schema). 
  `ts_standardize` achieves cross-time comparability equivalently.

#### Sign convention test insight

EWMA-standardized TSMOM ≠ absolute return direction. In a persistent monotonic trend,
the EWMA mean adapts (half-life ~87 days at span=252), driving z-scores toward zero as
the trend becomes "expected." The correct test uses a "warm-up + regime shift" fixture:
- Phase 1 (400 days): flat random walk to build EWMA history near zero
- Phase 2 (200 days): sudden trend (+/-0.007/day with 5 assets)
- Check Phase 2 median score is directional (EWMA hasn't fully adapted in 200 days)

**Tests:** `tests/test_signals/test_tf_book.py` — 21 tests, all passing.

---

## Step 4 — CT Book

### `src/signals/books/ct.py` (new)

Merges CTL (long-only, ≥2/4 gate) and CTS (short-only, ≥2/4 gate) into a single
long-short contrarian book. No activation gates.

**IC horizon:** h=21d. **Estimation window:** W=84d (~840 pooled obs at N=10).

#### Features

| # | Feature | Type | Sign | Coverage |
|---|---------|------|------|----------|
| 1 | `mvrv_zscore` | TS | `-ts_standardize(mvrv, span=504)` | BTC/ETH only; long-side 2× |
| 2 | `funding_extreme` | TS | `-ts_standardize(funding_14d_avg)` | All assets; long-side 2× |
| 3 | `dvol_fear` | TS | `ts_standardize(dvol)` | BTC/ETH only; long-side 2× |
| 4 | `liquidation_cascade` | TS | `ts_standardize(rolling_7d_sum(liq_long - liq_short))` | All assets; long-side 2× |
| 5 | `oi_exhaustion` | XS | `xs_standardize((0.5 - pct_rank_90d) × 2)` | All assets; 1× |
| 6 | `funding_divergence` | XS | `xs_standardize(-funding_14d_panel)` | All assets; 1× |
| 7 | `fear_greed` | Market-wide | `-ts_standardize(fg_raw)` broadcast | Market-wide; 1× |
| 8 | `recession_momentum` | Market-wide | `-ts_standardize((vix_z + dxy_mom_z)/2)` broadcast | Market-wide; 1× |
| 9 | `iv_skew_25d` | TS | `-ts_standardize(put_iv - call_iv)` | BTC/ETH only; 1× |
| 10 | `pc_oi_ratio` | TS | `-ts_standardize(put_oi / call_oi)` | BTC/ETH only; 1× |

**Total prior weight:** 4×2.0 + 6×1.0 = 14.0.

#### Key implementation details

- **mvrv_zscore span=504:** 2-year window (504 calendar days). Contrarian positioning
  is a longer-cycle signal than trend (span=252). Consistent with v3 CTL design.
- **oi_exhaustion construction:** `pct_rank_90d = (OI - rolling_90d_min) / (rolling_90d_range + ε)`.
  Maps to [0,1] (own-history normalization). Then `(0.5 - pct_rank) × 2` maps to [-1, +1].
  Then XS standardize for cross-sectional comparison. Extreme high OI = crowded = short signal.
- **liquidation_cascade:** 7-day rolling sum smooths intraday noise before ts_standardize.
  `liq_long - liq_short`: positive net = excess long liquidation = forced selling exhaustion = long.
- **fear_greed / recession_momentum:** Single scalar per date, broadcast identically to all
  asset columns. When VIX/DXY/fear_greed tables are empty, the feature is all-NaN and gets
  dropped by NaN-aware renormalization — the book degrades gracefully.
- **recession_momentum components:** Both VIX z-score and DXY 21d momentum z-score computed
  independently; averaged with NaN-aware mean (if one is absent, uses the other alone).

**Tests:** `tests/test_signals/test_ct_book.py` — 23 passed, 1 skipped (fear_greed broadcast
test requires fear_greed data in conftest, which is absent — test is correct but skipped).

---

## Shared Refactor: `weighted_composite` → `signal_processing.py`

`_weighted_composite` was a private function in `fc.py`. With TF and CT both needing it,
it was promoted to `weighted_composite` in `src/signals/signal_processing.py` (public).

`fc.py` updated to import from `signal_processing`. `test_fc_book.py` import also updated.
`tf.py` and `ct.py` import it from `signal_processing` directly.

---

## File Changes

| File | Status | Description |
|------|--------|-------------|
| `src/signals/signal_processing.py` | modified | Added `weighted_composite` (public) |
| `src/signals/books/fc.py` | modified | Import `weighted_composite` from signal_processing; local def removed |
| `src/signals/books/tf.py` | new | TF book, 10 features, 2× long-side prior |
| `src/signals/books/ct.py` | new | CT book, 10 features, 2× long-side prior |
| `tests/test_signals/test_tf_book.py` | new | 21 tests |
| `tests/test_signals/test_ct_book.py` | new | 23 tests, 1 skipped |
| `tests/test_signals/test_fc_book.py` | modified | Import `_weighted_composite` from signal_processing |
| `wiki/experiments/sessions/session_09.md` | new | Steps 1+2 documentation |

## Test Summary
```
tests/test_signals/test_tf_book.py      21 passed
tests/test_signals/test_ct_book.py      23 passed, 1 skipped
Full suite (non-integration):          803 passed, 3 skipped, 1 pre-existing integration fail
```

## Next Steps
Step 5: `src/regime/bocpd.py` — BOCPD changepoint detection (Adams & MacKay 2007), streaming
update, hazard_lambda=252. Step 6: Update `src/regime/templates.py` scalar matrix (3×3) and
`src/regime/blender.py` for BOCPD posterior blend. Step 6A: Adaptive IC window. Step 7: IC
weighting module (James-Stein shrinkage, Butterworth smoothing, monthly refit).

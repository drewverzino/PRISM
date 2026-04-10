# Session 22 — HMM Feature Redesign (5-Feature Cross-Sectional)

**Date:** 2026-04-10
**Branch:** feat/v4-architecture
**Type:** Architecture — regime classifier redesign
**Total experiments:** 0 (infrastructure session)

## Summary

Redesigned the HMM regime classifier from 3 BTC-only features to 5 cross-sectional
features, and added observation thinning (every 5th day) to the EM fitting step.
Primary motivation: 80.6% of IS time classified as Choppy — abnormally high and
symptomatic of insufficient discriminating power in the BTC-only feature set.

No experiments run. 874/874 tests pass.

---

## Problem Diagnosed

Prior HMM features: `[daily_return, vol_30d, autocorr_20d]` — all BTC-only.

Three failure modes:
1. **BTC-only**: In a 10-asset universe, regime should reflect the full cross-section,
   not just BTC. BTC's regime may lead alts by 1-3 days, creating lag in regime detection.
2. **vol_30d is slow**: 30-day Parkinson vol is already in the CT/TF feature set as a
   signal input. Its low-frequency variation provides weak state separation.
3. **autocorr_20d only uses lag-1**: Lag-1 autocorrelation captures persistence of
   individual daily moves. Lag-5 (weekly) captures whether the *weekly trend* persists.

IS diagnostic: 80.6% Choppy, 13.4% Trending, 3.3% Stress. The FC book dominates
performance (leave-one-out Sharpe contribution +0.351 vs TF +0.206, CT +0.142) —
consistent with a classifier that underweights trending regime exposure.

---

## Changes Made

### `src/regime/hmm.py`

**`build_hmm_features(fs, symbols=None)`** — replaced 3-column BTC-only function with
5-column cross-sectional function:

| Feature | Formula | State separation rationale |
|---------|---------|---------------------------|
| `apmem_innovation` | log(Parkinson_vol / EWM(Parkinson_vol, span=21)), cross-asset mean | Trending: moderate persistent vol (ratio ~1); Stress: vol spike (ratio >> 1); Choppy: low unpredictable vol |
| `autocorr_lag5` | 20d rolling lag-5 autocorr, cross-asset mean | Trending: positive (weekly momentum persists); Choppy: ~0; Stress: negative (mean-reversion after crash) |
| `xs_dispersion` | std(daily log returns across assets) per date | Trending: moderate (leaders/laggards); Stress: high (all crashing with variance); Choppy: low (correlated noise) |
| `funding_level` | mean(funding rates across assets) per date | Trending bull: strongly positive (leverage buildup); Stress: negative or flat; Choppy: near-zero |
| `signed_breadth` | 2 × (fraction of assets with positive 14d return) − 1 | Trending bull: +1; Trending bear: −1; Choppy: mixed ±0.2 |

**Observation thinning** — added `thin_factor: int = 5` to `RegimeHMM.__init__`. The
EM fitting step now uses `X_train_full[::5]` (every 5th day, ~101 obs from 504d window)
while prediction uses the full daily sequence. Standardization statistics are computed
from the full 504-day window before thinning — correct, no lookahead.

**`thin_factor=5` rationale:** Daily crypto returns have autocorrelation half-life ~3-5
days. Thinning to every 5th day gives approximately i.i.d. observations for EM, which
assumes observations are drawn i.i.d. conditional on state. With 504 days / 5 = ~101
thinned obs and 5 features, we have ~20 obs per feature per state — sufficient for
diagonal Gaussian EM.

### Tests updated (`tests/test_regime/test_hmm.py`)

- `test_returns_three_columns` → `test_returns_five_columns` (checks new column names)
- `test_autocorr_bounded` → now checks `autocorr_lag5` (unchanged logic)
- Added `test_signed_breadth_bounded` (breadth is in [-1, 1] by construction)
- Added `test_xs_dispersion_non_negative` (std is always ≥ 0)

17 HMM tests pass. Full suite: 874/874 pass.

---

## State Labeling Redesign

The prior labeling method sorted states by total emission variance (ascending) and
assumed low-variance = trending, high-variance = stress. This assumption breaks with
5 cross-sectional features because `autocorr_lag5` and `xs_dispersion` have **high
variance in choppy regimes** (autocorr oscillates, assets rotate), potentially causing
choppy to be labeled stress.

**New approach: hierarchical single-feature assignment (`_label_states_by_means`)**

States are assigned labels via a two-step hierarchy using the fitted emission means:

1. **STRESS** = state with the highest `apmem_innovation` mean (vol shock is the
   unambiguous stress signature — no other regime has persistently elevated realized
   vol relative to its own EWM baseline)
2. **TRENDING** = of the two remaining states, the one with the higher `autocorr_lag5`
   mean (weekly momentum persistence distinguishes trending from choppy)
3. **CHOPPY** = residual state

After labeling, canonical order is preserved in the output: TRENDING=0, CHOPPY=1,
STRESS=2 (matching constants in `templates.py`).

**Why not composite scoring:** An initial composite approach
(`stress_score = apmem - breadth + |funding| - xs_disp`) was tried and rejected.
On real IS data, capitulation states (negative breadth, low dispersion, moderate APMEM)
consistently outscored genuine vol-shock states on the stress metric — causing ~60/63
refits to fail APMEM ordering checks. The hierarchical approach avoids this by making
APMEM the sole arbiter for STRESS assignment, which is unambiguous: only genuine vol
spikes produce a persistently elevated APMEM mean over a 504-day refit window.

**Post-refit sanity check (`_post_refit_sanity_checks`)**

After each refit, one occupancy check gates acceptance:
- **Min occupancy:** each state ≥ 5% of thinned training sequence (no degenerate solutions)

APMEM and autocorr ordering are guaranteed by construction of the hierarchical labeling
and therefore need not be re-checked. If the occupancy check fails AND a previous
accepted model exists → retain previous model (no prediction gap). First refit always
accepted (no alternative).

`_sort_states_by_variance` retained as fallback (used when feature_names=None).

## Design Constraints Preserved

- `SCALAR_MATRIX` in `templates.py`: **untouched** — previous change reverted
  (2026-04-06) when it degraded PBO from 0.250 → 0.500. The phi = SCALAR_MATRIX @
  posterior multiplication is the correct architecture.
- `_standardize_with`: **untouched** — still uses full training window statistics for
  prediction standardization (lookahead-free).
- Warm-start and 20-restart logic: **untouched**.

---

## Tier 3 Validation Results (IS period 2020-01-01 to 2025-01-04, 247 weeks)

| Metric | S21 (3-feature BTC-only) | S22 (5-feature XS) | Delta |
|--------|--------------------------|---------------------|-------|
| Sharpe (ann) | +0.9531 | **+0.9953** | +0.042 |
| CAGR | 20.6% | 21.0% | +0.4% |
| Max Drawdown | −21.2% | −21.7% | −0.5% |
| Calmar | 0.9684 | 0.9720 | +0.004 |
| CPCV | 15/15 PASS | **15/15 PASS** | — |
| Mean OOS Sharpe | — | +1.022 ± 0.37 | — |
| **PBO** | **0.2500** | **0.1250** | **halved** |
| 4/4 Gates | PASS | **PASS** | — |

**PBO 0.125 matches S18's DXY breakthrough** — the best robustness result in v4 history.
Sanity check rejection rate: 4/63 refits (6%) — all degenerate occupancy solutions, appropriate.

Book ICs unchanged (regime classifier doesn't affect IC computation):
- TF: +0.0135 (14d), CT: +0.0990 (21d), FC: +0.0432 (7d)

**This is the new locked IS baseline for S23+ autoresearch.**

---

## Actual Regime Distribution (post-refit IS)

After refitting the HMM on the 10-asset universe IS period, the cross-sectional features
produced a dramatically better-calibrated distribution:

| State | Old (3-feature BTC-only) | New (5-feature XS) |
|-------|--------------------------|---------------------|
| Trending | ~13% | **42.3%** |
| Choppy | ~81% | **36.3%** |
| Stress | ~3% | **21.4%** |

The old HMM's 81% Choppy was clearly degenerate. The new distribution is more
economically plausible: crypto markets are trending roughly 40% of the time on the
IS period (2020–2025 included two major bull runs and a significant bear market).
Stress at 21% is elevated relative to a prior expectation of ~5–10%, but plausible
given the 2022 bear market (BTC -77%) and the FTX collapse period.

## Next Steps (Session 23)

Tier 3 validation was completed in S22. Signal directions for S23:
- Cross-asset funding dispersion (std of funding rates across assets) — orthogonal to existing `funding_level` mean
- Vol-of-vol gate (30d rolling std of Parkinson vol → reduce TF exposure in vol-of-vol spikes)
- Hurst scaler with trending-regime gate (only active when blended_regime = Trending; S21 ablation was regime-unconditional)

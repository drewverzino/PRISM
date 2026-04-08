# CT Book Signal History
**Type:** experiments  **Updated:** 2026-04-08  
**Tags:** #ct #ic #signal #v4 #experiments

## Summary

CT (Contrarian) book — v4 architecture. Replaces CTL + CTS from v3.
IC horizon: **21 trading days**. Estimation window: W=84d.

**Current status:** Session 17 complete. CT IC at +0.073 (21d). CT is the highest-IC book.
Portfolio-level note: CT marginal Sharpe is negative (-0.251) due to JS-weighting assigning
CT disproportionate weight; CT receives high weight because IC=0.073 is highest, but its
episodic contrarian nature hurts during choppy-dominant periods (80.6% of time).

---

## Book Design

CT answers: *which direction does positioning extreme / valuation cycle favor for this asset?*

10 features. **Post-S16 active features (prior_weight > 0):** 8 of 10.

| Feature | Sign convention | Prior weight | Assets | Notes |
|---------|-----------------|--------------|--------|-------|
| mvrv_zscore | -ts_standardize(mvrv, span=504) × gate | 2× (long-side) | BTC/ETH only | S15-1: gate = level×21d_pct_change > 0 (S16-3: window 14d→21d) |
| funding_extreme | -ts_standardize(funding_14d, span=504) × gate | 2× (long-side) | All | S15-1: gate = level×21d_diff > 0 (S16-4: window 14d→21d); span=504: S17-6 |
| dvol_fear | +ts_standardize(dvol, span=504) | 2× (long-side) | BTC/ETH only | span 252→504: S17-5 (DVOL is multi-year vol cycle indicator) |
| liquidation_cascade | +ts_standardize(liq_long - liq_short, 7d_sum) | 2× (long-side) | All | S17-8b EWM smoothing tested and discarded; S17-14 acceleration gate discarded |
| oi_exhaustion | xs_standardize((0.5-pct_rank_90d)×2) | **0.0 (ABLATED S16-2)** | All | IC=-0.070 at 21d; fires SHORT in bull markets (anti-predictive) |
| funding_divergence | xs_standardize(-funding_14d_panel) | 1× | All | S17-8 ablation → IC 0.124 (SUSPICIOUS_IC gate triggered) |
| fear_greed | — | **0.0 (ABLATED S15-2)** | All | IC=-0.109 at 21d; dvol_fear dominates |
| recession_momentum | ts_standardize((vix_z + dxy_mom_z)/2) | 1× | All | S15-2: sign fixed (was inverted, IC=-0.186) |
| iv_skew_25d | -ts_standardize(put_iv - call_iv) | 1× | BTC/ETH only | |
| pc_oi_ratio | -ts_standardize(put_oi / call_oi) | 1× | BTC/ETH only | |

BTC/ETH-only features (mvrv_zscore, dvol_fear, iv_skew_25d, pc_oi_ratio) return NaN for alts.

---

## IC History (kept experiments)

| Session | Experiment | Description | IC (21d) |
|---------|-----------|-------------|----------|
| 15 | baseline | Day-0 (v4 migration, session 14) | -0.118 |
| 15 | s15-1 | Transition gating: mvrv_zscore + funding_extreme (level×momentum>0) | -0.114 |
| 15 | s15-2 | Bug fix: recession_momentum sign + fear_greed ablation | **+0.057** |
| 16 | s16-2 | Ablation: oi_exhaustion (anti-predictive at 21d; fires short in bull markets) | +0.070 |
| 16 | s16-3 | funding_extreme gate: 14d→21d window (gate horizon = IC horizon) | +0.073 |
| 16 | s16-4 | mvrv_zscore gate: 14d→21d window (same principle as S16-3) | +0.074 |
| 17 | s17-5 | dvol_fear normalization span 252→504 (2yr baseline for vol cycle indicator) | +0.077 |
| 17 | s17-6 | funding_extreme normalization span 252→504 (2yr baseline; reduces TF|CT corr) | **+0.073** |

Note: S17-6 reduced CT IC from +0.077 to +0.073 (direct -0.004) but reduced avg_corr by -0.006.
The diversity effect dominated: composite improved despite slightly lower CT IC.

---

## Discard Summary (notable CT discards)

| Experiment | Description | Result |
|-----------|-------------|--------|
| s17-5v | CT VIX level→21d momentum | CT IC +0.077→+0.057; VIX level better than VIX mom at 21d |
| s17-8 | CT funding_divergence ablation | IC 0.073→0.124 **SUSPICIOUS_IC gate triggered**; discard |
| s17-8b | CT liquidation_cascade EWM smooth (span=3) | CT IC -0.003; event signals lose timing precision |
| s17-9v | CT VIX normalization span 252→504 | CT IC drops; VIX is mean-reverting within 1yr; 252 correct |
| s17-9b | CT mvrv_zscore span 504→756 | Slightly worse; 2yr optimal for mvrv half-cycle |
| s17-14 | CT liquidation_cascade 14d acceleration gate | CT IC -0.001; over-filters valid cascade events |

**SUSPICIOUS_IC finding (S17-8):** Ablating funding_divergence caused CT IC to jump from 0.073 to 0.124.
This IC of 0.124 is above the MAX_PLAUSIBLE_BOOK_IC gate (0.10). The gate correctly rejected this:
funding_divergence has negative IC at 21d, and removing it exposes the positive-IC majority. But
0.124 IC with only 5 assets is implausible — caught by the SUSPICIOUS_IC guard.

---

## v3 Predecessor IC History (CTL + CTS, for reference)

| Book | IC range (kept experiments) | Natural horizon |
|------|-----------------------------|-|
| CTL | 0.0232 → 0.0249 | 7d (flat 3-28d, event-driven) |
| CTS | -0.0629 → 0.1160 | 28d (monotone to 28d) |

Key v3 findings carried forward into CT design:
- **Transition gating** (session 3 discovery): level-based signals fire persistently; gate by DIRECTION CHANGE
- **MVRV/NUPL redundancy**: NUPL dropped (r=0.997 with MVRV after frac-diff). MVRV only.
- **CTS window 252d** (not 63d): annual context prevents persistent firing in sustained bull runs
- **OI exhaustion replaces leverage crowding** (session 2): event-driven (price at 28d high + OI declining)
- **Signal-agreement modulation** (session 5): CTS suppressed to 40% when opposing net direction

---

## Design Constraints

- Activation pattern from v3: at least 2 of N features must fire above threshold for full signal
- Within-book IC weights: James-Stein shrinkage λ=0.30, floor δ=0.05
- Orthogonality gate: |rolling 63d IC corr| < 0.70 with existing features
- IC horizon 21d reflects CTS's biweekly cadence (strongest IC at 28d in v3; 21d is conservative)
- **Cycle indicators** (mvrv_zscore, dvol_fear, funding_extreme, vrp) use span=504 (2yr EWM baseline)
- **Derivative indicators** (funding_stability, VIX) use span=252 (1yr EWM baseline)

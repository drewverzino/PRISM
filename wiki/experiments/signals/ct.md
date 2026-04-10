# CT Book Signal History
**Type:** experiments  **Updated:** 2026-04-10  
**Tags:** #ct #ic #signal #v4 #experiments

## Summary

CT (Contrarian) book — v4 architecture. Replaces CTL + CTS from v3.
IC horizon: **21 trading days** (28d tested S21-pre — rejected; 21d confirmed as true peak).
Estimation window: W=84d.

**Current status:** Session 21 complete (10-asset universe). CT IC at **+0.099** (21d, unchanged from S18). S21 retests of funding-gated xs_reversal_7d and BTC/ETH-only return_skewness_extreme both rejected. CT design is unchanged from S18. The CT IC of 0.099 is stable across 5-asset and 10-asset universes.

---

## Book Design

CT answers: *which direction does positioning extreme / valuation cycle favor for this asset?*

14 features (S19 expanded from 10; all 4 S19 additions ablated in S20). **Active features (prior_weight > 0):** 8 of 14.

| Feature | Sign convention | Prior weight | Assets | Notes |
|---------|-----------------|--------------|--------|-------|
| mvrv_zscore | -(84d percentile rank − 0.5)×2 × ts_std × gate | 2× (long-side) | BTC/ETH only | Alts: NaN (S20 revert — 252d log-price proxy ≈ tsmom_63d, caused avg_corr +0.042) |
| funding_extreme | -ts_standardize(funding_14d, span=504) × gate | 2× (long-side) | All | gate = level×21d_diff > 0; span=504: S17-6 |
| dvol_fear | +ts_standardize(dvol, span=504) | 2× (long-side) | BTC/ETH only | span 252→504: S17-5 |
| liquidation_cascade | +ts_standardize(liq_long − liq_short, 7d_sum) | 2× (long-side) | All | |
| oi_exhaustion | xs_standardize((0.5−pct_rank_90d)×2) | **0.0 (ABLATED S16-2)** | All | IC=−0.070 at 21d; fires SHORT in bull markets |
| funding_divergence | xs_standardize(−EWM(funding_14d_panel, span=3)) | 1× | All | S18-38: EWM pre-smooth |
| fear_greed | — | **0.0 (ABLATED S15-2)** | All | IC=−0.109 at 21d |
| recession_momentum | ts_standardize((EWM(vix,10)_z + log(EWM(dxy,7)/shift(21))_z)/2) | 1× | All | S18-71/74/77/79 |
| iv_skew_25d | -ts_standardize(put_iv − call_iv) | 1× | BTC/ETH only | |
| pc_oi_ratio | -ts_standardize(put_oi / call_oi) | 1× | BTC/ETH only | |
| xs_reversal_7d | -xs_standardize(7d log return panel) | **0.0 (ABLATED S20)** | All | avg_corr +0.051; negated 7d XS return ≈ btc_leadlag + breadth in TF |
| return_skewness_extreme | -ts_standardize(63d rolling skew) | **0.0 (ABLATED S20)** | All | SUSPICIOUS_IC = 0.122 > 0.10 gate; auto-rejected |
| drawdown_convexity_extreme | -ts_standardize(21d quadratic convexity) | **0.0 (ABLATED S20)** | All | Net negative: composite −0.005, avg_corr +0.014, no IC gain |
| variance_ratio | -ts_standardize(VR(1,10)) | **0.0 (ABLATED S20)** | All | SUSPICIOUS_IC = 0.109 > 0.10 gate; auto-rejected |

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
| 17 | s17-6 | funding_extreme normalization span 252→504 (2yr baseline; reduces TF|CT corr) | +0.073 |
| 18 | s18-17 | mvrv_zscore 252d percentile rank (stationarity; recent cycle context) | +0.075 |
| 18 | s18-53/54 | mvrv percentile rank window 252d→126d→84d (3-month recent cycle range) | +0.083 |
| 18 | s18-38 | funding_divergence EWM pre-smooth span=3 before XS ranking (reduces rank-reversal noise) | +0.084 |
| 18 | s18-71/72/73/74 | VIX EWM span=3→5→7→10 before ts_standardize (daily VIX spikes → 10d smooth) | +0.088 |
| 18 | s18-77/79 | DXY EWM span=5→7 before 21d momentum (single largest S18 gain: +0.011 CT IC) | **+0.099** |
| 20 | s20-triage | S19 additions all ablated (xs_reversal_7d, return_skewness_extreme, drawdown_convexity_extreme, variance_ratio, alt mvrv proxy). CT design unchanged from S18. | **+0.099** (unchanged) |
| 21 | s21-pre | CT horizon 28d tested: IC 0.089 < 21d IC 0.099; composite −0.004608 → rejected; 21d confirmed | **+0.099** (unchanged) |
| 21 | s21-xs-reversal | xs_reversal_7d funding-gated (w=0.5): avg_corr +0.042; funding gate insufficient for orthogonality → rejected | **+0.099** (unchanged) |
| 21 | s21-skewness | return_skewness_extreme BTC/ETH only (w=0.5): SUSPICIOUS_IC fires at 0.2 and 0.5 weights → rejected | **+0.099** (unchanged) |

Note: S17-6 reduced CT IC from +0.077 to +0.073 (direct -0.004) but reduced avg_corr by -0.006.
The diversity effect dominated: composite improved despite slightly lower CT IC.
Note: S18-79 DXY EWM improved PBO 0.375→0.125 (gate CLEARED). Pre-smoothing DXY removes daily macro event spikes (FOMC, NFP) not representative of the 21d macro trend.

**S18 PBO diagnostic:** CT funding_extreme 7d avg (S18-57) caused PBO 0.250→0.750 — reverted. The 14d avg window is the correct fundamental window; shortening it creates IS-specific overfit. SUSPICIOUS_IC gate stops further CT IC experiments at span=10 for DXY (CT IC=0.101).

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

**S20 triage discards (all S19 additions):**

| Experiment | Description | Result |
|-----------|-------------|--------|
| s20-xs_reversal | xs_reversal_7d ablation (added S19, weight=1.0) | avg_corr +0.051; negated 7d XS return ≈ btc_leadlag + breadth in TF |
| s20-skewness | return_skewness_extreme ablation (added S19, weight=0.5) | SUSPICIOUS_IC = 0.122 > 0.10 gate; auto-rejected |
| s20-convexity | drawdown_convexity_extreme ablation (added S19, weight=0.5) | Composite −0.005, avg_corr +0.014; net negative in all dimensions |
| s20-vr | variance_ratio CT weight=0.5 | SUSPICIOUS_IC = 0.109 > 0.10 gate; auto-rejected |
| s20-alt-mvrv | alt mvrv_zscore proxy revert (252d log-price z-score) | ≈ tsmom_63d; catastrophic avg_corr 0.096→0.138+; alts reverted to NaN |

**S21 discards (10-asset universe retests):**

| Experiment | Description | Result |
|-----------|-------------|--------|
| s21-horizon-28d | CT IC horizon 21d→28d | CT IC 0.099→0.089; composite −0.005; 21d is true peak |
| s21-xs-reversal-gate | xs_reversal_7d w=0.5, funding>0 gate | avg_corr +0.042; funding gate insufficient; still corr with TF XS signals |
| s21-skewness-btceth | return_skewness_extreme BTC/ETH only, w=0.5 | SUSPICIOUS_IC at w=0.2 and w=0.5; IC > 0.10 gate triggered |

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

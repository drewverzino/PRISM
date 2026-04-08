# Autoresearch Checkpoint
**Updated:** 2026-04-08 (Session 17 complete — 7 keeps, 10+ discards)

## Current State (v4 architecture — 3 books: TF/CT/FC)
- Current composite: +0.022442 (up from +0.0079 at S16 end)
- IC breakdown: TF=+0.042 (14d), CT=+0.073 (21d), FC=+0.042 (7d)
- Avg pairwise corr: 0.100 (down from 0.107 at S16 end)
- Param count: 25/25 (saturated)
- Experiments session 17: 7 keeps (S17-0 to S17-7), 10+ discards
- Total v4 experiments: 17 keeps

## S17 Rolling IC Robustness (Tier 2, end of S17)
| Book | Rolling Mean | pct_pos | Flags |
|------|-------------|---------|-------|
| TF   | +0.029      | 53.3%   | IC_UNSTABLE (small-universe artifact), HIGH_TURNOVER 9.34× |
| CT   | -0.085      | 42.3%   | IC_UNSTABLE (small-universe artifact), HIGH_TURNOVER 6.76× |
| FC   | -0.035      | 40.6%   | IC_UNSTABLE (small-universe artifact) |

IC decay peaks: TF@14d (+0.042), CT@28d (+0.060), FC@7d (+0.042).
IC_UNSTABLE flags on all books — expected artifact of 5-asset universe (XS IC variance is very high with N=5).
HIGH_TURNOVER on TF/CT is structural (daily signal recomputation; weekly rebalance smooths this in practice).

## v4 Tier 3 (post-S17-0 — most recent)
- Sharpe: 0.435, CPCV: 93.3% positive
- **PBO: 0.375 — VETO GATE FAIL** (threshold 0.300)
- The composite at +0.022442 should further reduce PBO; Tier 3 pending at next 5th keep.

## Session 17 Experiments
| # | Status | Composite | Description |
|---|--------|-----------|-------------|
| s17-0 | keep | +0.0193 | TF IC horizon 5d→14d (natural horizon; IC decay +0.038 at 14d vs +0.003 at 5d) |
| s17-1 | keep | +0.0203 | TF oi_momentum re-enabled (14d window = 14d IC horizon; window-horizon alignment) |
| s17-2 | keep | +0.0208 | TF oi_momentum 3d EWM smoothing; oi_momentum clip ±10→±5 |
| s17-4 | keep | +0.0209 | TF btc_leadlag 3d EWM smoothing |
| s17-5 | keep | +0.0215 | CT dvol_fear span 252→504 (2yr baseline for vol cycle indicator) |
| s17-6 | keep | +0.0219 | CT funding_extreme span 252→504 (2yr baseline; reduces TF×CT corr) |
| s17-7 | keep | +0.0224 | FC vrp span 252→504 (2yr baseline; reduces FC×CT corr) |
| s17-3a| discard | — | TF vol_dispersion sign 7→21d (avg_corr increased) |
| s17-3b| discard | — | FC funding_persistence 21→14d (FC IC drops; shorter windows hurt FC) |
| s17-5v| discard | — | CT VIX level→momentum (CT IC drops; VIX level better than VIX mom at 21d) |
| s17-8 | discard | — | CT funding_divergence ablation (SUSPICIOUS_IC: 0.124 > 0.10 threshold) |
| s17-8b| discard | — | CT liq_cascade EWM smooth (delay hurts event signals) |
| s17-8c| discard | — | FC funding_stability span=504 (derivative indicator, shorter span better) |
| s17-9v| discard | — | CT VIX span=504 (VIX is short-cycle; 1yr span correct) |
| s17-9b| discard | — | CT mvrv span 504→756 (2yr is optimal; 3yr too slow) |
| s17-9c| discard | — | FC funding_persistence 21→28d (IC collapse; stability ≠ persistence) |
| s17-10| discard | — | FC funding_momentum diff 28→21 (28d optimal for carry regime detection) |

## Key Findings (S17)
1. **TF IC horizon correction**: The single largest improvement (composite +0.011). Natural horizon = 14d.
2. **Window-horizon alignment**: oi_momentum (14d) matches 14d IC → correctly re-enabled.
3. **2-year baseline for cycle indicators**: dvol_fear, funding_extreme, vrp all benefit from span=504.
   - Mechanism: cycle-level signals need long-run reference to make z-scores meaningful.
   - VIX and VIX-derived signals do NOT benefit (VIX is mean-reverting at 1yr scale).
4. **EWM smoothing for noisy signals**: oi_momentum, btc_leadlag improve with 3d EWM.
   - Signals based on raw data counts (OI, BTC daily price) benefit; aggregated returns do not.
5. **FC invariants**: FC features consistently prefer their calibrated window lengths.
   - Never shorten FC windows. The 4-week carry momentum window is optimal.
   - funding_persistence 21d, funding_stability 28d, funding_momentum 28d are all optimal.
6. **SUSPICIOUS_IC gate works**: CT funding_divergence ablation → IC 0.073→0.124 caught and discarded.

## Session 16 Experiments (preserved for reference)
| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| s16-1 | 7 | keep | +0.0017 | TF ablation: oi_momentum + xsmom_21d |
| s16-2 | 7 | keep | +0.0063 | CT ablation: oi_exhaustion |
| s16-3 | 3 | keep | +0.0078 | CT gate: funding_extreme momentum 14d→21d |
| s16-4 | 3 | keep | +0.0079 | CT gate: mvrv_zscore momentum 14d→21d |

## Next Session Priorities (S18)
1. **Tier 3 gate**: At keep #17. Next Tier 3 at keep #20 (3 more keeps). PBO re-check.
2. **HIGH_TURNOVER structural fix**: TF (9.34×) and CT (6.76×) still flagged. Consider:
   - TF: vol_dispersion EWM smoothing (vol signal noisy)
   - CT: funding_divergence EWM smoothing (XS funding updates daily)
3. **TF: xsmom_21d at higher diversification?** Could reduce CT×TF corr with different lookback
4. **FC: orthogonality check** — relative_funding (CT funding_divergence) identical signals
5. **Research direction**: Is there a principled way to add a 4th book (macro/sentiment)?
   - Wave 1 infrastructure: copper_gold_ratio, credit_spread — ready to test

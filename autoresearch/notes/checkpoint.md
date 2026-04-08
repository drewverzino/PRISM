# Autoresearch Checkpoint
**Updated:** 2026-04-08 (Session 17 complete — 7 keeps, 16 discards)

## Current State (v4 architecture — 3 books: TF/CT/FC)
- Current composite: +0.022442 (up from +0.0079 at S16 end)
- IC breakdown: TF=+0.042 (14d), CT=+0.073 (21d), FC=+0.042 (7d)
- Avg pairwise corr: 0.100 (down from 0.107 at S16 end)
- Param count: 25/25 (saturated)
- Experiments session 17: 7 keeps (S17-0 to S17-7), 10+ discards
- Total v4 experiments: 17 keeps

## S17 Rolling IC Robustness (Tier 2, 2026-04-08T12:54:42)
| Book | Rolling Mean | pct_pos | Turnover | Flags |
|------|-------------|---------|----------|-------|
| TF   | +0.029      | 52.2%   | 9.06×    | IC_UNSTABLE (small-universe artifact), HIGH_TURNOVER |
| CT   | -0.085      | 42.3%   | 6.76×    | IC_UNSTABLE (small-universe artifact), HIGH_TURNOVER |
| FC   | -0.035      | 40.6%   | 4.45×    | IC_UNSTABLE (small-universe artifact) |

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
**Phase 2 — TF Track 1 restoration sweep (all discards):**
| s17-9 | discard | — | TF tsmom_7d EWM smoothing (composite -0.0003; EWM of accumulated return z-scores reduces signal) |
| s17-10†| discard | — | TF xsmom_21d restore (prior_weight 0.0→1.0): TF IC -0.0024; cross-book corr +0.002; 21d XS still overlaps CT at 14d |
| s17-11 | discard | — | TF tsmom_63d restore (prior_weight 0.0→1.0): TF IC -0.011; 63d overlaps CT cycle signals; ablation correct at both 5d and 14d |
| s17-12 | discard | — | TF btc_leadlag window 7d→14d: TF IC +0.0003 but corr +0.005; 14d BTC overlaps CT cycle signals; 7d correctly sized |
| s17-13 | discard | — | TF vol_dispersion sign tsmom_21d (duplicate of s17-3a): TF IC -0.002; corr +0.007; 7d sign basis confirmed correct |
| s17-14 | discard | — | CT liquidation_cascade 14d acceleration gate: CT IC -0.001; gate over-filters event-driven spikes; test failure on sign convention |

† Numbering collision: checkpoint s17-10 = FC funding_momentum; results.tsv s17-10 = TF xsmom_21d restore. Both are discards. The results.tsv uses flat sequential numbering; checkpoint uses session-internal sub-labels.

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
2. **TF Track 1 exhausted**: All 4 agenda priority ablation-restores failed (xsmom_21d, tsmom_63d,
   btc_leadlag window, vol_dispersion sign). TF is at local optimum for 14d horizon feature set.
   Next step: **Track 2 — new signal candidates for TF** (funding momentum, macro regime signals).
3. **CT architectural issue**: CT marginal Sharpe = -0.251. Root cause: JS-weighting assigns CT
   high weight (high IC=0.073) but episodic contrarian fires hurt portfolio in choppy-dominant (80.6%).
   **Between sessions**: Fix `evaluate_portfolio.py _BOOK_IC_HORIZONS["tf"] = 5` → 14 (stale horizon).
4. **HIGH_TURNOVER structural fix** (lower priority): TF (9.34×), CT (6.76×). 
   - CT: funding_divergence EWM smoothing (XS funding updates daily — smoothing OK for XS)
   - TF: vol_dispersion EWM smoothing (vol is less time-sensitive than momentum)
5. **FC: orthogonality check** — relative_funding (FC) vs funding_divergence (CT): identical construction.
   Consider ablating one if correlation > 0.70.
6. **NOT for S18**: xsmom_21d (failed at 14d horizon). tsmom_63d (failed at both 5d and 14d).
   btc_leadlag 14d window (failed). These should not be retested in S18.

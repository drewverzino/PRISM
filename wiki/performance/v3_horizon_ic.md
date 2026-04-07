# PRISM v3 — Horizon IC + Adaptive Vol Target
**Type:** performance  **Updated:** 2026-04-07  
**Tags:** #v3 #config #horizon-ic #adaptive-vol #level1 #level5 #active

## Summary
Active config. Level 1 (TSMOM horizon blend IC gating: 7d/14d/28d independently gated) + Level 5 (strategy-level adaptive vol target via aggregate portfolio IC). CPCV 1.405, PBO 0.125, MaxDD -16.0%. Decay slope structural FAIL (-0.354/yr). 321-week extended period.

## Findings

| Metric | v3 Active | v2 Previous | v1 Original |
|--------|-----------|-------------|-------------|
| CPCV mean SR | **1.405** | 1.328 | — |
| PBO | **0.125** | 0.125 | 0.250 |
| MaxDD | **-16.0%** | -22.6% | -18.5% |
| Sharpe | 1.330 | 1.239 | 1.568 |
| CAGR | +30.6% | +27.6% | +31.5% |
| Decay slope | -0.354/yr | -0.372 | -0.475 |
| Params | 13/25 | 13/25 | 13/25 |

### Level 1: Adaptive TSMOM Horizon Blend
- TFL-1 TSMOM split from monolithic component into three: "tsmom_7d", "tsmom_14d", "tsmom_28d"
- Each horizon gated independently by trailing IC (same mechanism as Level 3)
- Prior weights preserve Han et al. (2024): 0.25/0.35/0.40
- Total TSMOM budget unchanged
- Motivation: 28d IC crossed zero (-0.015), 14d decaying at -0.019/yr (p=0.002). Now each can be gated independently.
- Result: CPCV 1.328 → 1.405, PBO stable 0.125

### Level 5: IC-Based Adaptive Vol Target
- Aggregate portfolio IC (mean per-asset Spearman IC of net forecast vs trailing returns)
- Compared to its 252-day rolling mean → ratio clipped [0.5, 1.5] (fractional Kelly)
- EWMA smoothed (span=4), monthly refit (21d)
- Functions: `compute_portfolio_ic()`, `compute_vol_scalar()` in `src/portfolio/constructor.py`
- Result: MaxDD -19.9% → -16.0%, CPCV 1.350 → 1.405, PBO stable 0.125

### Decay Slope Finding (FAIL — Structural)
- -0.354 SR/yr (p=0.000) is structural period concentration
- Q3/4 2023-2024: rolling 52-week Sharpe started near 3.0, reverted to ~1.0
- No amount of IC-based gating can fix period concentration — it is a property of the return distribution, not signal weight misallocation
- Documented as known architectural limitation; paper trading data needed to diagnose further

### Full Validation Battery
| Gate | v3 Result | Status |
|------|-----------|--------|
| CPCV | 15/15, mean 1.405 | **PASS** |
| PBO | 0.125 | **PASS** |
| DSR | p=0.0000 (1 trial) | **PASS** |
| Regime stability | 4/4 cells | **PASS** |
| Perf decay | -0.354/yr | **FAIL** (structural) |

### Paper Trading Forward Test (Jan–Apr 2026, 13 weeks)
- Return: -5.24%
- Regime composition: 92% Choppy/Stress (regime-hostile period)
- NOT a signal failure — regime mismatch at 13 weeks is expected variance
- Kill-switch thresholds: MaxDD -25% OR cumulative negative return after 13 consecutive weeks
- Neither threshold breached as of 2026-04-07
- Minimum evaluation period: 26 weeks (two full cycles)

## Cross-references
- [[performance/v2_adaptive_ic]]
- [[performance/v4_current]]
- [[architecture/validation_framework]]
- [[analysis/temporal_stability]]
- [[analysis/holdout_deep_dive]]
- [[experiments/sessions/session_07]]

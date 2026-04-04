# Portfolio Understanding
**Last updated:** 2026-04-04 (end of session 5, 20 experiments)

## Known Strengths
- TFL TSMOM is the primary alpha source (+0.47 marginal Sharpe)
- BTC lead-lag improves TFL alt signals by +0.0018 IC (exp 57)
- **Signal-agreement modulation** eliminates short-book drag: Sharpe +0.104 (exp 65-66)
- Choppy exposure increased to 0.80 safely post-modulation (exp 69)
- Transition gating separates books temporally (avg_corr 0.082)
- Zero parameters added across 5 sessions (70 experiments)
- CPCV 93.3% positive paths, CPCV mean Sharpe 1.053, PBO 0.250
- Portfolio Sharpe 0.988, Calmar 1.399

## Known Weaknesses
- TFL turnover 8.7x (persistent flag, costs ~1% NAV/year in transaction costs)
- CTS rolling IC unstable (mean -0.049, 56% positive windows)
- L/S ratio data starts Oct 2023 only — cannot replace VIX in CTL-4 until backfilled to 2022

## Architecture Insights

### Signal-Agreement Modulation (Session 5 Breakthrough)
Short books (CTS, TFS) have positive IC but negative marginal Sharpe through long-short cancellation with TFL. Full CTS ablation fails PBO (0.250→0.500). Solution: suppress short books to 40% when opposing net direction. Preserves OOS diversification (PBO) while eliminating Sharpe drag.

### CTS Is Required for PBO
CTS cannot be removed — PBO doubles without it. CTS provides CPCV path diversification invisible in IS metrics.

### BTC Lead-Lag Asymmetry
Works for trend books (TFL +0.0018 IC), fails for contrarian (CTL -0.0002 IC). Trend = propagation; contrarian = divergence.

### Data Coverage Constraint on CPCV
L/S ratio improved CTL IC by +0.003 and decorrelated books (avg_corr -0.027) but degraded CPCV by -13.3pp because it only covers 60% of IS period. New data sources need full IS coverage for CPCV robustness.

### PBO as Overfitting Detector
Rolling data-adaptive thresholds (median, IC) fail PBO even when they improve IS metrics. Only structural/logical changes (sign comparison, direction gating) survive PBO. This is the de Prado principle: parameter-free > data-fitted.

## Patterns That Don't Work (Don't Repeat)
1-12: [See previous entries — all preserved]
13. **CTS full ablation → PBO fails 0.250→0.500** (session 5, exp 64)
14. **Rolling-median-based conviction → PBO fails 0.375** (session 5, exp 67)
15. **Signal dampening for turnover → small changes are informative for TFL** (session 5, exp 68)
16. **Partial-coverage data sources → CPCV degradation** (session 5, exp 70 — L/S ratio Oct 2023 only)

## Open Questions
- When L/S ratio data is backfilled to 2022, will CTL-4 replacement pass CPCV?
- Can TFL turnover be reduced without losing IC? (dampening failed; cost-aware sizing untested)
- Would Marchenko-Pastur denoised correlation improve the diversification divisor?

## Parameter Budget
- Current: 13/25 used, 12 free
- Zero parameters added across 5 sessions (70 experiments)

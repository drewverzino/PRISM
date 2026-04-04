# Portfolio Understanding
**Last updated:** 2026-04-04 (post-perps-expansion, entering session 6)

## Known Strengths
- TFL TSMOM is the primary alpha source (+0.47 marginal Sharpe)
- BTC lead-lag improves TFL alt signals by +0.0018 IC (exp 57)
- **Signal-agreement modulation** eliminates short-book drag: Sharpe +0.104 (exp 65-66)
- Choppy exposure increased to 0.80 safely post-modulation (exp 69)
- Transition gating separates books temporally (avg_corr 0.079)
- Zero parameters added across 5 sessions (66 experiments)
- **TFS/CTS expanded to SOL/LINK** — full pipeline Sharpe 0.60→0.96, CPCV 93.3%→100%
- CPCV 100% positive paths (15/15), mean Sharpe 1.420, PBO 0.250
- Full pipeline IS: Sharpe 0.96, CAGR 15.8%, MaxDD -14.0%
- Tier 3 eval: Sharpe 1.347, Calmar 2.042

## Known Weaknesses
- TFL turnover 8.7x (persistent flag, costs ~1% NAV/year in transaction costs)
- CTS rolling IC unstable (mean -0.049, 56% positive windows)
- L/S ratio data starts Oct 2023 only — cannot replace VIX in CTL-4 until backfilled
- AVAX excluded from TFS/CTS — only 90 days of funding rate data
- Choppy regime (~75% of days) generates lower Sharpe than Trending
- Conviction scoring is minimal (vol_stability^0.2 ≈ 0.92 constant)
- 6 data sources fetched but unused (F&G, DVOL, TIPS, L/S, Google Trends, breadth)

## Architecture Insights

### Perps Expansion (2026-04-04)
TFS/CTS expanded from BTC/ETH to BTC/ETH/SOL/LINK. AVAX excluded (90d funding data).
CTS for alts uses 3-component mode (no MVRV): activation gate >=2/3.
Diagnostic-first: measured per-asset IC before code changes (all positive).
Full pipeline Sharpe nearly doubled (0.60→0.96). Tier 3→pipeline compression improved
from ~40% to ~71% — more instruments means fewer positions killed by risk layers.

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
17. **Naive TFS expansion to alts without diagnostic → IC collapse** (session 5, exp 74 — TFS IC -0.018 due to AVAX data gap)
18. **Market-wide signals as direct book components → inflate avg_corr** (sessions 1-2)

## Open Questions
- When L/S ratio data is backfilled to 2022, will CTL-4 replacement pass CPCV?
- Can TFL turnover be reduced via cost-aware sizing? (dampening failed)
- Would Marchenko-Pastur denoised correlation improve the diversification divisor?
- Can F&G/DVOL be used as activation gates (not direct components) without inflating corr?
- Does TFS benefit from autocorrelation scaling (pattern proven on TFL and CTS)?
- Is Choppy regime Sharpe improvable without new data sources?
- Can conviction scoring v2 (meta-labeling with different barriers) beat the base rate?

## Parameter Budget
- Current: 13/25 used, 12 free
- Zero parameters added across 5 sessions (66 experiments) + perps expansion

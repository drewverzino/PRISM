# Portfolio Understanding
**Last updated:** 2026-04-04 (end of session 5, post-ablation)

## Known Strengths
- TFL TSMOM is the primary alpha source (+0.47 marginal Sharpe — diagnostic section 4)
- BTC lead-lag improves TFL alt signals by +0.0018 IC (session 5, exp 57)
- Transition gating pattern reliably separates books temporally (avg_corr 0.082)
- Zero parameters added across 5 sessions — all improvements from signal LOGIC changes
- Regime classification correctly identifies Stress within 2 days
- CPCV 93.3% positive paths (14/15 combinations), CPCV mean Sharpe 1.002, PBO 0.250
- CTS IC peaks at 28d (0.097) — strongest single-book IC at natural horizon
- CTL contributes +0.17 marginal Sharpe (solid second contributor)
- Portfolio score 0.905 (Sharpe 0.895, Calmar 1.094)

## Known Weaknesses
- **CTS negative marginal Sharpe (-0.15):** This is a FUNDAMENTAL ARCHITECTURE issue, not fixable at signal or normalization level. CTS has high IC but hurts portfolio through long-short cancellation with TFL. Two Track 4 attempts (target scale reduction, TFL-conflict suppression) both degraded portfolio. CTS provides hedging value (improved drawdowns) that offsets return cost. May need template weight adjustment (Track 6 Tier C, human decision) or acceptance as a trade-off.
- **TFS zero marginal contribution (-0.025):** TFS IC peaks at 3d (0.066) but weekly rebalance misses the timing window. EMA smoothing destroys timing edge. Multi-confirm gate relaxation collapses IC. This is a structural limitation of weekly rebalancing.
- **Choppy regime underperformance:** Sharpe 0.55 over 75% of time. CUSUM zeros 92.3% of CTL/CTS days. Fix requires CUSUM parameter changes (Track 4 Tier B) or regime parameter changes (Track 5 Tier B).
- TFL turnover 8.7x (high, pre-existing)

## Patterns That Don't Work (Don't Repeat)
1. Market-wide macro signals → avg_corr explosion (sessions 1-2)
2. Transition gating on already-sparse event signals → over-filtering (sessions 3, 5)
3. Level-based signals in persistent regimes → anti-predictive (session 3)
4. Autocorrelation/vol scaling on event-driven signals → redundant (session 4)
5. Vol dispersion on contrarian BTC/ETH books → not informative (session 4)
6. Vol-regime ratio (30d/90d) as signal scaling → common factor (session 4)
7. CTS blend changes (min vs weighted avg) → min is better at 28d (session 5)
8. CTS/TFS activation gate relaxation → overfitting or IC collapse (session 5)
9. Continuous carry/vol premium scaling on event-driven books → noise (session 5)
10. BTC lead-lag on CONTRARIAN books → contrarian = divergence, not alignment (session 5)
11. EMA smoothing on event-driven signals → destroys timing edge (session 5)
12. **CTS target_scale reduction → reduces correct fires more than wrong ones** (session 5)
13. **CTS-TFL conflict suppression in combiner → CTS provides hedging value even when opposing** (session 5)

## Key Asymmetries Discovered
- **BTC Lead-Lag:** Works for TREND books (TFL +0.0018 IC), fails for CONTRARIAN books (CTL -0.0002 IC)
- **CTS Paradox:** High IC (0.097 at 28d) + negative marginal Sharpe (-0.15) = portfolio integration issue. Neither reducing magnitude nor suppressing conflicts improves the portfolio. CTS's hedging value on drawdowns partially compensates for return drag.

## Open Questions
- Should CTS Choppy weight be reduced from 0.32? (Track 6, Tier C — human decision)
- Is the CTS return cost worth the drawdown protection? (needs explicit risk budget analysis)
- Can TFS contribute through conditional sub-weekly rebalancing? (Track 9 Tier B)
- Would meta-labeling with tighter barriers capture CTS's value better? (Track 14 Tier B)

## Parameter Budget
- Current: 13/25 used, 12 free
- Zero parameters added across 5 sessions (63 experiments, 22 kept total)

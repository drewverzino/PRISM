# Portfolio Understanding
**Last updated:** 2026-04-04 (end of session 5)

## Known Strengths
- TFL TSMOM is the primary alpha source (contributes +0.47 marginal Sharpe — diagnostic section 4)
- BTC lead-lag improves TFL alt signals by +0.0018 IC (session 5, exp 57)
- Transition gating pattern reliably separates books temporally (avg_corr 0.082)
- Zero parameters added across 5 sessions — all improvements from signal LOGIC changes
- Regime classification correctly identifies Stress within 2 days
- CPCV 93.3% positive paths (14/15 combinations), PBO 0.250
- CTS IC peaks at 28d (0.097) — strongest single-book IC at natural horizon
- CTL contributes +0.17 marginal Sharpe (solid second contributor)
- Portfolio score 0.885 (Tier 3 evaluation)

## Known Weaknesses
- **CTS negative marginal Sharpe (-0.15):** CTS has the highest IC but HURTS the portfolio. This is a PORTFOLIO INTEGRATION problem, not a signal quality problem. 4 signal-level experiments (exp 51-52, 54, 56) confirmed the IC is robust and resistant to modification. Fix must come from Track 4 (portfolio construction) or Track 6 (template weights).
- **TFS zero marginal contribution (-0.025):** TFS IC peaks at 3d (strong: 0.066) but the 7d weekly rebalance misses the timing window. EMA smoothing destroys the edge (exp 60). Fix likely needs more frequent rebalancing (Track 9) or acceptance that TFS provides insurance value not captured by weekly IC.
- **Choppy regime underperformance:** Sharpe 0.55 over 75% of time. CUSUM zeros 92.3% of CTL/CTS days → weight redistribution sends Choppy weight to TFL/TFS which aren't designed for range markets. Track 4 (CUSUM params) or Track 5 (regime parameters) could help.
- Vol utilization 132% — above target (19.9% realized vs 15% target)
- TFL turnover 8.7x (high, pre-existing)

## Patterns That Don't Work (Don't Repeat)
1. **Market-wide macro signals → avg_corr explosion** (sessions 1-2, 7 failures)
2. **Transition gating on already-sparse event signals → over-filtering** (session 3, 3 failures; session 5 exp 58-59: BTC contagion suppression on CTL)
3. **Level-based signals in persistent regimes → anti-predictive** (session 3 breakthrough)
4. **Autocorrelation/vol scaling on event-driven signals → redundant** (session 4, 7 failures)
5. **Vol dispersion on contrarian BTC/ETH books → not informative** (session 4)
6. **Vol-regime ratio (30d/90d) as signal scaling → common factor** (session 4)
7. **DVOL as vol regime → predicts both-direction moves** (session 4)
8. **CTS blend changes (min vs weighted avg) → min is slightly better at 28d** (session 5, exp 51)
9. **CTS/TFS activation gate relaxation → overfitting or IC collapse** (session 5, exp 52-53)
10. **Continuous carry/vol premium scaling on event-driven books → noise** (session 5, exp 55-56)
11. **BTC lead-lag on CONTRARIAN books → contrarian signals are about divergence, not alignment** (session 5, exp 59)
12. **EMA smoothing on event-driven signals → converts event to persistent, destroys timing** (session 5, exp 60)

## Key Asymmetry: BTC Lead-Lag
BTC lead-lag works for TREND books (TFL: +0.0018 IC) but FAILS for CONTRARIAN books (CTL: -0.0002 IC). The mechanism:
- Trend signals benefit from BTC leadership because momentum propagates (BTC leads, alts follow)
- Contrarian signals are about market DIVERGENCE — when BTC is up but an alt capitulates, that's the CTL opportunity. Scaling by BTC alignment suppresses the divergent signals that are CTL's edge.

## Open Questions
- Would fractional differentiation on funding/OI improve stationarity like it did for MVRV?
- Can meta-labeling work with tighter barriers (+3%/-3% vs +12%/-6%)? (Track 14)
- Is the TFS zero-contribution a structural limitation of weekly rebalancing? If so, TFS provides insurance value (short-side risk management) not captured by IC.
- Could CTS contribute positively with a separate, slower rebalance cadence (e.g., biweekly)?
- Would reducing CTS Choppy weight from 0.32 improve portfolio Sharpe? (Track 6, Tier C)

## Parameter Budget
- Current: 13/25 used, 12 free
- Zero parameters added across 5 sessions
- Potential dead weight: CTL-4 (VIX fear) and CTS-4 (recession prob) have lowest component-level contribution (needs component-level ablation to confirm)

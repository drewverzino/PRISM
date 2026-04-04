# Portfolio Understanding
**Last updated:** 2026-04-04 (end of session 5, final)

## Known Strengths
- TFL TSMOM is the primary alpha source (+0.47 marginal Sharpe)
- BTC lead-lag improves TFL alt signals by +0.0018 IC (exp 57)
- **Signal-agreement modulation** eliminates short-book drag while preserving OOS robustness (exp 65-66)
- Transition gating separates books temporally (avg_corr 0.082)
- Zero parameters added across 5 sessions (66 experiments)
- CPCV 93.3% positive paths, CPCV mean Sharpe 1.055, PBO 0.250
- Portfolio Sharpe 0.999, Calmar 1.318
- Realized vol 18.1% (closer to 15% target than before)

## Known Weaknesses
- TFL turnover 8.7x (high, pre-existing)
- CTS rolling IC is unstable (mean -0.049, 56.2% positive windows) — expected for sparse event-driven book
- Vol gap: 18.1% realized vs 15% target (improved from 19.5% by agreement modulation)

## Signal-Agreement Modulation (Session 5 Breakthrough)
Short books (CTS, TFS) have positive IC but negative marginal Sharpe because their short signals oppose TFL's long signals. Full ablation of CTS raises PBO from 0.250 to 0.500 (fails veto gate), proving CTS is needed for OOS diversification.

Solution: suppress short books to 40% weight when they disagree with the net direction of the other books. This preserves the diversification benefit (PBO stays 0.250) while eliminating long-short cancellation.

Combined impact: Sharpe +0.104, MaxDD +2.4pp, Calmar +0.224. Zero new parameters.

## CTS Architecture Resolution
CTS cannot be removed (PBO fails). CTS should be kept with signal-agreement modulation. The paradox is resolved: CTS provides OOS path diversification that is invisible in IS metrics but critical for PBO.

## Patterns That Don't Work (Don't Repeat)
1. Market-wide macro signals → avg_corr explosion (sessions 1-2)
2. Transition gating on event-driven signals → over-filtering (sessions 3, 5)
3. Level-based signals in persistent regimes → anti-predictive (session 3)
4. Autocorrelation/vol scaling on event-driven signals → redundant (session 4)
5. Vol dispersion on contrarian BTC/ETH books → not informative (session 4)
6. CTS blend changes, gate relaxation → either noise or suspicious IC (session 5)
7. BTC lead-lag on CONTRARIAN books → contrarian = divergence (session 5)
8. EMA smoothing on event-driven signals → destroys timing (session 5)
9. CTS target_scale reduction → costs correct fires more than wrong ones (session 5)
10. CTS-TFL conflict suppression → removes hedging value (session 5)
11. **CTS full ablation → PBO fails 0.250→0.500 (session 5)**
12. Continuous carry/vol premium scaling → noise on event-driven books (session 5)

## Parameter Budget
- Current: 13/25 used, 12 free
- Zero parameters added across 5 sessions (66 experiments)

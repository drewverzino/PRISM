# Portfolio Understanding
**Last updated:** 2026-04-04 (end of session 4)

## Known Strengths
- TFL TSMOM is the primary alpha source (contributes most to portfolio Sharpe)
- Transition gating pattern reliably separates books temporally (avg_corr 0.357 → 0.082)
- Zero parameters added across 4 sessions — all improvements from signal LOGIC changes
- Regime classification correctly identifies Stress within 2 days
- CPCV 86.7% positive paths (15/15 combinations), PBO 0.250
- CTS IC peaks at 28d (0.097) — strongest single-book IC at natural horizon

## Known Weaknesses
- Vol utilization gap: realized ~5% vs 15% target (diagnosed but not yet quantified by regime)
  - Primary cause: suspected target_scale too conservative after regime weighting + CUSUM compression
  - Secondary: CUSUM gates CTL/CTS signal to near-zero on ~68% of days
  - Choppy regime (76% of time) likely has worst utilization
- CTL-2 (extreme funding), CTL-4 (VIX fear), CTS-4 (recession) have marginal contribution near zero (needs diagnostic confirmation)
- No cross-asset lead-lag signals exploited (BTC as leading indicator for alts untested)
- Meta-labeling (bet_sizing.py) falling back to default conviction=1.0 due to barriers too wide

## Patterns That Don't Work (Don't Repeat)
1. **Market-wide macro signals → avg_corr explosion** (sessions 1-2, 7 failures): TIPS yield, Fear&Greed, VIX, DXY create common factor across books unless BTC/ETH-scoped or carefully gated
2. **Transition gating on already-sparse event signals → over-filtering** (session 3, 3 failures): Adding regime gates to event-driven signals (CTS-3 OI exhaustion, CTL-3 liquidation, CTL-4 VIX) reduces fire rate below useful level
3. **Level-based signals in persistent regimes → anti-predictive** (session 3 breakthrough): MVRV/funding at elevated level fires persistently during bull markets; direction CHANGE (transition) is the correct gating
4. **Autocorrelation/vol scaling on event-driven signals → redundant** (session 4, 7 failures): Event-driven signals already fire sparsely; additional regime gating is redundant with existing transition gating
5. **Vol dispersion on contrarian BTC/ETH books → not informative** (session 4): Dispersion is driven by alt behavior, not BTC/ETH divergence
6. **Vol-regime ratio (30d/90d) as signal scaling → common factor** (session 4): Creates correlation between books
7. **DVOL as vol regime → predicts both-direction moves** (session 4): Not directional enough for short-side signals

## Open Questions
- Would fractional differentiation on funding/OI improve stationarity like it did for MVRV?
- Is BTC a 1-3 day leading indicator for alt signals? (untested — Track 11)
- Would mutual information capture CTS edge better than Spearman IC? (Track 14)
- Can meta-labeling work with tighter barriers (+3%/-3% vs +12%/-6%)? (Track 14)
- What is the per-book marginal Sharpe contribution? (needs first diagnostic run)
- Is the vol gap primarily a target_scale issue or a structural compression issue?
- Would Marchenko-Pastur denoising improve the Ledoit-Wolf correlation estimate for N=5?
- Are there cross-asset contagion signals worth capturing (BTC DD > 10% → suppress alt longs)?

## Parameter Budget
- Current: 13/25 used, 12 free
- Potential dead weight removal could free 2 params (CTL-4, CTS-4 — needs diagnostic confirmation)
- Net available: potentially 14/25

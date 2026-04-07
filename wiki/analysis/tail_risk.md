# Tail Risk Analysis
**Type:** analysis  **Updated:** 2026-04-07  
**Tags:** #tail-risk #evt #cvar #risk

## Summary
====================================================================== | BACKTEST BASELINE (IN-SAMPLE -- do not trade on this)

## Full Output

```

======================================================================
BACKTEST BASELINE (IN-SAMPLE -- do not trade on this)
======================================================================
  Period:     2022-04-18 -> 2025-12-22
  Weeks:      193
  CAGR:       +23.39%
  Max DD:     -15.62%
  Ann Sharpe: 1.260
  Strat vol:  18.09%
  BTC vol:    52.81%

======================================================================
ANALYSIS 1 -- CVaR / Expected Shortfall
======================================================================
  PRISM  alpha=95%: VaR(hist)=-1.94%  ES(hist)=-4.31%  VaR(norm)=-3.69%  ES(norm)=-4.74%
  PRISM  alpha=99%: VaR(hist)=-3.67%  ES(hist)=-11.74%  VaR(norm)=-5.40%  ES(norm)=-6.25%
  PRISM  mu=0.4385%/wk  sigma=2.5084%/wk  skew=0.474  excess_kurt=9.51
  BTC    alpha=95%: VaR(hist)=-10.15%  ES(hist)=-15.86%  VaR(norm)=-11.36%  ES(norm)=-14.42%
  BTC    alpha=99%: VaR(hist)=-19.50%  ES(hist)=-24.84%  VaR(norm)=-16.35%  ES(norm)=-18.83%
  BTC    mu=0.6850%/wk  sigma=7.3232%/wk  skew=0.193  excess_kurt=3.14

  Tail ratio (PRISM ES95 / BTC ES95): 0.272
  Tail ratio (PRISM ES99 / BTC ES99): 0.473
  (< 1 = strategy truncates left tail relative to BTC)

  -> C:\Users\drewv\Desktop\PRISM\analysis\tail_risk\charts\01_return_distribution.png

======================================================================
ANALYSIS 2 -- Extreme Value Theory (Peaks-Over-Threshold / GPD)
======================================================================

  PRISM: threshold u=1.1398%, exceedances=29/193 (15.0%)
  GPD fit: xi=0.7088 (shape), sigma=0.0047 (scale)
  xi>0 = heavy (Pareto) tail; xi<0 = bounded; xi=0 = Exponential
  -> HEAVY tail. Tail index alpha=1/xi=1.41
  KS test: stat=0.1043, p=0.8784 (PASS at 5%)
  P(weekly loss > 5%) = 0.010035  -> P(at least once in 52 weeks) = 40.8127%
  P(weekly loss > 8%) = 0.004896  -> P(at least once in 52 weeks) = 22.5270%
  P(weekly loss > 10%) = 0.003511  -> P(at least once in 52 weeks) = 16.7157%
  P(weekly loss > 15%) = 0.001936  -> P(at least once in 52 weeks) = 9.5866%
  P(weekly loss > 20%) = 0.001276  -> P(at least once in 52 weeks) = 6.4215%
  P(weekly loss > 30%) = 0.000712  -> P(at least once in 52 weeks) = 3.6346%

  Normal-assumption comparison:
  P(loss > 10%): GPD=3.51e-03  Normal=1.58e-05  ratio=222.1x
  P(loss > 20%): GPD=1.28e-03  Normal=2.22e-16  ratio=5744411285790.4x
  P(loss > 30%): GPD=7.12e-04  Normal=0.00e+00  ratio=nanx

  BTC: threshold u=4.9990%, exceedances=29/193 (15.0%)
  GPD fit: xi=0.1263 (shape), sigma=0.0442 (scale)
  xi>0 = heavy (Pareto) tail; xi<0 = bounded; xi=0 = Exponential
  -> HEAVY tail. Tail index alpha=1/xi=7.92
  KS test: stat=0.0785, p=0.9879 (PASS at 5%)
  P(weekly loss > 5%) = 0.150223  -> P(at least once in 52 weeks) = 99.9789%
  P(weekly loss > 8%) = 0.078372  -> P(at least once in 52 weeks) = 98.5648%
  P(weekly loss > 10%) = 0.052228  -> P(at least once in 52 weeks) = 93.8538%
  P(weekly loss > 15%) = 0.020566  -> P(at least once in 52 weeks)
```

## Cross-references
- [[performance/v4_current]]
- [[architecture/validation_framework]]
## From: project_tail_risk.md

Completed 2026-04-06. Full analysis in `analysis/tail_risk/run_tail_analysis.py` (rerunnable). n=193 IS weekly observations.

**Why:** Needed to understand true tail behavior before paper trading — normal assumption dramatically underestimates extreme losses.

**Key numbers:**
- ES95 hist: PRISM -4.31% / BTC -15.86% → ratio 0.272
- ES99 hist: PRISM -11.74% / BTC -24.84% → ratio 0.473
- PRISM excess kurtosis: 9.51 (vs BTC 3.14) — very fat-tailed despite low vol
- Normal parametric ES99: -6.25% (underestimates hist ES99 by ~1.9x — do NOT use)
- Left tail ratio (1st–5th pct): avg 0.192 (PRISM consistently ~5:1 smaller tail than BTC)

**EVT/GPD results:**
- PRISM: xi=0.709 (heavy Pareto tail), alpha=1/xi=1.41 → theoretically infinite variance in tail
- BTC: xi=0.126 (moderate), alpha=7.92
- P(weekly loss >10%): GPD=3.51e-3 vs Normal=1.58e-5 → 222x underestimate by normal
- P(loss >5%) annual: 40.8%; P(loss >10%) annual: 16.7%; P(loss >20%) annual: 6.4%
- KS test p=0.878 — GPD fit valid

**Correlation stress:**
- High-corr (>0.85): Sharpe 2.02, mean +0.71%/wk, worst -2.85%
- Mid-corr: Sharpe 0.73, worst -11.14%
- Low-corr (<0.686): Sharpe 1.38, mean +0.63%/wk, worst -12.34%
- t-test high vs low: p=0.89 (not significant) — counterintuitive but robust

**Worst 5 weeks — PRIMARY FINDING:**
1. 2023-04-17: -12.34% (BTC -0.70%, Trending regime) — alts crushed while BTC flat
2. 2024-11-04: -11.14% (BTC +26.8%, Choppy regime) — CAUGHT SHORT during BTC pump
3. 2023-02-13: -3.03% (BTC -4.18%, Trending regime) — caught short during rally
4. 2025-03-24: -2.85% (BTC +4.07%, Choppy regime) — caught long during alt drop
5. 2025-05-12: -2.54% (BTC +8.51%, Trending regime) — alts underperformed BTC
AVAX repeatedly worst per-asset contributor.

**Drawdown episodes — ALL 3 occurred while BTC was RISING:**
1. 2023-01: -15.62% max DD, BTC concurrent +20.51%, 84d to trough, 196d recovery
2. 2024-11: -11.14% max DD, BTC concurrent +30.81%, 7d to trough, 63d recovery
3. 2025-07: -8.50% max DD, BTC concurrent +6.23%, 77d to trough, 84d recovery
→ Strategy risk is BTC/alt divergence risk, NOT crypto-crash risk

**Stress scenario replay:**
- Luna (Apr-Jun 2022): PRISM +11.32%, BTC -22.29%, 0/6 down weeks
- FTX (Oct-Dec 2022): PRISM +1.00%, BTC -16.17%, Choppy entire period
- 2023 Recovery: PRISM +12.81%, BTC +77.69% (strategy captured ~16% of BTC upside)
- 2024 Q1 Breakout: PRISM +10.98%, BTC +48.40%

**How to apply:**
- Use hist ES99 (-11.74%) for position sizing margin calculations, NOT parametric (-6.25%)
- Primary monitoring signal for paper trading: BTC vs alt divergence, NOT BTC direction
- Consider hard gross leverage cap at 0.80x in Trending regime (worst-week gross lev was 1.04x)
- xi=0.709 → theoretically infinite variance; fat-tail risk NOT fully captured by vol target alone

# Autoresearch Session 6
**Type:** experiments  **Updated:** 2026-04-07  
**Tags:** #session #autoresearch #session6

## Summary
24 experiments run, 7 kept, 17 discarded. - **Branch:** autoresearch/20260404-2100

## IC Metrics at Session End

| Book | IC |
|------|----|
| TFL  | 0.069803 |
| TFS  | 0.048590 |
| CTL  | 0.024928 |
| CTS  | 0.115994 |
| Composite | 0.039063 |

## Experiments

### Kept (7)

| Description | Track | TFL IC | CTS IC |
|-------------|-------|--------|--------|
| TFS signal-agreement modulation: Tier3 Sharpe +0.015 (0.984->0.999), PBO 0.250 unchanged | 14 | 0.065774 | 0.097500 |
| Choppy exposure 0.70->0.80: CAGR +1.3pp, Calmar +0.081, portfolio_score +0.013, PBO 0.250 unchanged | 5 | 0.065774 | 0.097500 |
| CTL-4 L/S ratio extreme replaces VIX fear: CTL IC +0.003, avg_corr -0.027, composite +0.009 | 3 | 0.065774 | 0.097329 |
| TFL breadth confirmation scaling: TFL IC +0.004, avg_corr -0.003, composite +0.001 vs baseline | 1 | 0.069803 | 0.082922 |
| TFS mean-reversion autocorrelation scaling: TFS IC +0.0002, composite +0.00006 | 1 | 0.069803 | 0.082922 |
| CTL vol term structure inversion scaling: CTL IC +0.0001, composite +0.00002 | 8 | 0.069803 | 0.082922 |
| CTS activation gate 3/4->2/4: CTS IC +0.033, Sharpe +0.231, PBO 0.375->0.250, BREAKTHROUGH | 1 | 0.069803 | 0.115994 |

### Discarded (17)

| Description | Track | Rationale |
|-------------|-------|-----------|
| Forecast confidence conviction: Tier3 Sharpe 1.034 but PBO FAILED 0.375 — rolling median step is IS-adaptive | 14 | Using forecast magnitude relative to rolling median as conviction multiplier is  |
| TFL signal dampening (0.05 threshold): TFL IC -0.0009, small signal changes are informative for TFL | 9 | TFL fires 99.6pct of days; small daily changes carry genuine information at 7d h |
| CTL-4 L/S ratio replaces VIX: signal great (+0.009 composite) but CPCV -13.3pp from incomplete data coverage (starts Oct 2023) | 3 | CTL-4 L/S ratio replaces VIX: signal great (+0.009 composite) but CPCV -13.3pp f |
| TFS expand to SOL/LINK: TFS IC -0.018 (alts noisier), CPCV -6.7pp, portfolio_score -0.077 | 1 | TFS expand to SOL/LINK: TFS IC -0.018 (alts noisier), CPCV -6.7pp, portfolio_sco |
| F&G asymmetric gating CTL/CTS: CTL IC -0.003 (single-component fires dilute), net composite -0.004 | 2 | F&G asymmetric gating CTL/CTS: CTL IC -0.003 (single-component fires dilute), ne |
| CTL-4 DVOL VRP replaces VIX fear: CTL IC unchanged, avg_corr -0.005 but mean_ic -0.008, net composite -0.007 | 2 | CTL-4 DVOL VRP replaces VIX fear: CTL IC unchanged, avg_corr -0.005 but mean_ic  |
| CTS per-asset momentum context scaling: CTS IC -0.002, avg_corr +0.002 (momentum scaler creates TFL|CTS overlap) | 12 | CTS per-asset momentum context scaling: CTS IC -0.002, avg_corr +0.002 (momentum |
| TFL-3 OI acceleration replaces OI delta: TFL IC -0.002, second derivative noisier than first | 1 | TFL-3 OI acceleration replaces OI delta: TFL IC -0.002, second derivative noisie |
| CTL ETH/BTC relative value scaling: CTL IC +0.00007, avg_corr +0.00008, net -0.000006 | 11 | CTL ETH/BTC relative value scaling: CTL IC +0.00007, avg_corr +0.00008, net -0.0 |
| TFS 2/4 gate at 25%: TFS IC halved (noise), avg_corr +0.031 (persistent overlap with TFL) | 1 | TFS 2/4 gate at 25%: TFS IC halved (noise), avg_corr +0.031 (persistent overlap  |
| TFL OI-funding agreement scaling: TFL IC -0.0017, disagreement suppression costs more than agreement amplification | 12 | TFL OI-funding agreement scaling: TFL IC -0.0017, disagreement suppression costs |
| target_scale 0.50->0.40: Sharpe -0.013, strategy benefits from above-target vol | 4 | Extra leverage justified by signal edge |
| dd_full_exit -0.30->-0.20: NO EFFECT -- _pipeline.py doesn't use RiskManager | 10 | Eval pipeline has no risk layer; changes only visible in CLI backtest |
| CTL activation gate 2/4->1/4: CTL IC -0.0002, no signal-agreement modulation for CTL so false positives not protected | 1 | CTL activation gate 2/4->1/4: CTL IC -0.0002, no signal-agreement modulation for |
| CTS weighted-avg blend replaces min-of-components: CTS IC -0.009, min selects strongest conviction (better for contrarian short) | 1 | CTS weighted-avg blend replaces min-of-components: CTS IC -0.009, min selects st |
| CTL signal-agreement modulation: Sharpe -0.088, CTL contrarian fires SHOULD oppose consensus (that's the point) | 14 | Suppressing CTL when it opposes others removes its most valuable fires — contrar |
| TFS full ablation: IS Sharpe +0.033 but PBO FAILED 0.250->0.375 — TFS provides OOS diversification like CTS | 7 | TFS full ablation: IS Sharpe +0.033 but PBO FAILED 0.250->0.375 — TFS provides O |

## Morning Report (excerpt)

```
# Overnight Autoresearch Report — 2026-04-05 (Session 6)

## Session Summary
- **Branch:** autoresearch/20260404-2100
- **Experiments:** 17 run, 4 kept, 13 discarded
- **Stop reason:** Research agenda Tier A exhausted, Tier B experiments producing
  diminishing returns. Session produced one major breakthrough (CTS gate relaxation).

## Score Progression
- Start composite: 0.031740
- End composite: 0.039063
- Net change: +0.007323 (+23.1%)

## IC Breakdown (start vs. end)
| Book | Start IC | End IC | Delta |
|------|----------|--------|-------|
| TFL | 0.066 | 0.070 | +0.004 |
| TFS | 0.048 | 0.049 | +0.001 |
| CTL | 0.025 | 0.025 | +0.000 |
| CTS | 0.083 | 0.116 | +0.033 |

## Tier 3 Comparison (start vs. end)
| Metric | Start | End | Delta |
|--------|-------|-----|-------|
| Sharpe | 1.412 | 1.643 | +0.231 |
| CAGR | 31.0% | 36.9% | +5.9pp |
| MaxDD | -14.6% | -14.7% | -0.1pp |
| Calmar | 2.129 | 2.510 | +0.381 |
| Sortino | 1.742 | 2.079 | +0.337 |
| PBO | 0.375 | 0.250 | -0.125 (improved!) |
| CPCV mean | 1.473 | 1.712 | +0.239 |
| portfolio_score | 1.736 | 2.047 | +0.311 |

## Full Pipeline IS Backtest (with risk layers)
- Sharpe: 0.96 -> 1.33 (+0.37)
- CAGR: 15.8% -> 23.6% (+7.8pp)
- MaxDD: -14.0% -> -13.9%
- $20K -> $44K over 194 weeks

## Experiments Summary
| # | Track | Type | Status | Score | Description |
|---|-------|------|--------|-------|-------------|
| 75 | 2 | single | discard | 0.035 | F&G asymmetric gating |
| 76 | 2 | single | discard | 0.032 | DVOL VRP 
```

## Cross-references
- [[experiments/signals/tfl]]
- [[experiments/signals/tfs]]
- [[experiments/signals/ctl]]
- [[experiments/signals/cts]]
- [[performance/v4_current]]
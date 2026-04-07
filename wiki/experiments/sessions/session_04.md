# Autoresearch Session 4
**Type:** experiments  **Updated:** 2026-04-07  
**Tags:** #session #autoresearch #session4

## Summary
13 experiments run, 5 kept, 8 discarded. - **Branch:** autoresearch/20260404-1342

## IC Metrics at Session End

| Book | IC |
|------|----|
| TFL  | 0.063994 |
| TFS  | 0.049013 |
| CTL  | 0.024605 |
| CTS  | 0.075174 |
| Composite | 0.011987 |

## Experiments

### Kept (5)

| Description | Track | TFL IC | CTS IC |
|-------------|-------|--------|--------|
| TFL-1 autocorrelation trend confirmation: 20d autocorr scales TSMOM, TFL IC +0.0005, avg_corr -0.0007, composite +0.0005 | 5 | 0.062254 | 0.074111 |
| CTS mean-reversion regime scaling: inverse 20d autocorr amplifies CTS in mean-reverting regime, CTS IC +0.001, composite +0.0003 | 5 | 0.062254 | 0.075174 |
| CTL vol-dispersion regime scaling: cross-asset Parkinson vol dispersion amplifies CTL when assets diverge, CTL IC +0.0007, avg_corr -0.0005 | 5 | 0.062254 | 0.075174 |
| TFL vol-dispersion regime scaling: amplifies during cross-asset divergence, TFL IC +0.0017, avg_corr -0.0029, composite +0.0019 | 5 | 0.063994 | 0.075174 |
| TFS vol-dispersion: trend-follow benefits from asset-specific downtrend identification, TFS IC +0.0012, composite +0.0003 | 5 | 0.063994 | 0.075174 |

### Discarded (8)

| Description | Track | Rationale |
|-------------|-------|-----------|
| CTL vol-regime scaling (30d/90d Parkinson): CTL IC +0.0002 but avg_corr +0.0004, net composite -0.001 (vol ratio creates minor common factor) | 5 | CTL vol-regime scaling (30d/90d Parkinson): CTL IC +0.0002 but avg_corr +0.0004, |
| CTL mean-reversion amplification: CTL already event-driven via transition gating, autocorr scaling redundant, CTL IC -0.0001 | 5 | CTL mean-reversion amplification: CTL already event-driven via transition gating |
| TFS autocorrelation trend-break: autocorr scaling conflicts with TFS-1 reversal gating — suppresses signal at fire moment, TFS IC -0.0008 | 5 | TFS autocorrelation trend-break: autocorr scaling conflicts with TFS-1 reversal  |
| TFL-2 XSMOM autocorrelation: TFL IC +0.0016 but avg_corr +0.0015 (momentum common factor amplified), net composite -0.0003 | 5 | TFL-2 XSMOM autocorrelation: TFL IC +0.0016 but avg_corr +0.0015 (momentum commo |
| CTS vol-dispersion: CTS is BTC/ETH-only, dispersion driven by alts (not informative), CTS IC -0.001, double-gating with autocorr too aggressive | 5 | CTS vol-dispersion: CTS is BTC/ETH-only, dispersion driven by alts (not informat |
| CTL-3 F&G gating: over-filters already-sparse liquidation signal, CTL IC -0.003 (large drop), same over-gating-event-driven pattern | 5 | CTL-3 F&G gating: over-filters already-sparse liquidation signal, CTL IC -0.003  |
| XSMOM return dispersion: suppresses XSMOM during correlated trends (when XSMOM is most useful), TFL IC -0.005 | 5 | XSMOM return dispersion: suppresses XSMOM during correlated trends (when XSMOM i |
| TFS DVOL regime scaling: DVOL elevated predicts both-direction moves (not specifically downside), double vol-based scaling, TFS IC -0.0008 | 5 | TFS DVOL regime scaling: DVOL elevated predicts both-direction moves (not specif |

## Morning Report (excerpt)

```
# Autoresearch Report — Session 5 Final (2026-04-04)

## Session Summary
- **Branch:** autoresearch/20260404-1342
- **Experiments:** 16 run, 5 net keeps (6 kept - 1 ablated), 10 discarded
- **Stop reason:** Strong portfolio improvement achieved; signal-agreement modulation pattern fully exploited

## Score Progression
- Signal score: 0.038310 → 0.038864 (+1.4%)
- **Portfolio score: 0.905 → 1.066 (+17.8%)**
- **Sharpe: 0.839 → 0.999 (+0.160)**

## Tier 3 Results (Final)
| Metric | Session 4 Start | Session 5 End | Total Delta |
|--------|----------------|---------------|-------------|
| Sharpe | 0.839 | **0.999** | **+0.160** |
| CAGR | 18.1% | **19.8%** | **+1.7pp** |
| Max DD | -18.0% | **-15.0%** | **+3.0pp** |
| Calmar | 1.009 | **1.318** | **+0.309** |
| Sortino | N/A | **1.131** | N/A |
| Portfolio score | N/A | **1.066** | N/A |
| CPCV % positive | 86.7% | **93.3%** | **+6.7pp** |
| CPCV mean Sharpe | 0.951 | **1.055** | **+0.104** |
| PBO | 0.250 | **0.250** | **0** |
| Realized vol | 19.9% | **18.1%** | **-1.8pp** |

## Experiments Summary
| # | Track | Type | Status | Description |
|---|-------|------|--------|-------------|
| 51 | 1 | single | discard | CTS weighted-avg blend |
| 52 | 1 | single | discard | CTS gate 3/4→2/4 (SUSPICIOUS_IC) |
| 53 | 1 | single | discard | TFS gate 4/4→3/4 (IC collapsed) |
| 54 | 12 | single | **ablated** | CTS momentum suppression |
| 55 | 2 | single | discard | CTL carry scaling |
| 56 | 8 | single | discard | CTS vol premium scalin
```

## Cross-references
- [[experiments/signals/tfl]]
- [[experiments/signals/tfs]]
- [[experiments/signals/ctl]]
- [[experiments/signals/cts]]
- [[performance/v4_current]]
# Autoresearch Session 5
**Type:** experiments  **Updated:** 2026-04-11  
**Tags:** #session #autoresearch #session5

## Summary
16 experiments run, 5 kept, 11 discarded. - **Branch:** autoresearch/20260404-1342

## IC Metrics at Session End

| Book | IC |
|------|----|
| TFL  | 0.065774 |
| TFS  | 0.066214 |
| CTL  | 0.024840 |
| CTS  | 0.097500 |
| Composite | 0.038864 |

## Experiments

### Kept (5)

| Description | Track | TFL IC | CTS IC |
|-------------|-------|--------|--------|
| v2 baseline: re-eval under book-specific IC horizons (tfl:7d tfs:3d ctl:7d cts:28d) | 0 | 0.063994 | 0.097329 |
| CTS momentum suppression gate: suppress during strong uptrends (14d mom_z), composite +0.00007 | 12 | 0.063994 | 0.097500 |
| TFL BTC lead-lag scaling for alts: TFL IC +0.0018, composite +0.00045, zero new params | 11 | 0.065774 | 0.097500 |
| CTL vol dispersion sensitivity 0.5->0.8: CTL IC +0.00024, composite +0.00010 | 1 | 0.065774 | 0.097500 |
| CTS signal-agreement modulation: Tier3 Sharpe +0.089, MaxDD +2.3pp, Calmar +0.199, PBO 0.250 (unchanged) | 14 | 0.065774 | 0.097500 |

### Discarded (11)

| Description | Track | Rationale |
|-------------|-------|-----------|
| CTS weighted-avg blend replaces min-of-components: CTS IC -0.001, composite -0.0003 | 1 | CTS weighted-avg blend replaces min-of-components: CTS IC -0.001, composite -0.0 |
| CTS activation gate 3/4->2/4: CTS IC spiked to 0.147 (SUSPICIOUS_IC flag), too few independent 28d observations to trust | 1 | CTS activation gate 3/4->2/4: CTS IC spiked to 0.147 (SUSPICIOUS_IC flag), too f |
| TFS multi-confirm 4/4->3/4 full: TFS IC collapsed 0.066->0.011, avg_corr +0.030, DXY confirm is load-bearing for timing | 1 | TFS multi-confirm 4/4->3/4 full: TFS IC collapsed 0.066->0.011, avg_corr +0.030, |
| CTL carry scaling from neg funding: CTL IC -0.00006 (carry already captured in CTL-2 extremes), continuous scaling adds noise | 2 | CTL carry scaling from neg funding: CTL IC -0.00006 (carry already captured in C |
| CTS vol premium scaling (DVOL-realized): +0.00001 composite, vol premium too slow-moving for 28d horizon | 8 | CTS vol premium scaling (DVOL-realized): +0.00001 composite, vol premium too slo |
| CTL BTC contagion suppression for alts: CTL IC -0.00025, removes real capitulation events along with noise | 11 | CTL BTC contagion suppression for alts: CTL IC -0.00025, removes real capitulati |
| CTL BTC lead-lag for alts: CTL IC -0.0002 (contrarian signals are about DIVERGENCE from BTC, not alignment) | 11 | CTL BTC lead-lag for alts: CTL IC -0.0002 (contrarian signals are about DIVERGEN |
| TFS EMA smoothing (span=5): TFS IC halved 0.066->0.031, avg_corr +0.027 (signal becomes persistent, overlaps TFL) | 8 | TFS EMA smoothing (span=5): TFS IC halved 0.066->0.031, avg_corr +0.027 (signal  |
| CTS per-book target_scale 0.25: Tier3 Sharpe -0.011 (0.878->0.867), reducing CTS magnitude hurts correct fires more than it helps wrong ones | 4 | CTS signal normalization amplifies rare fires by 5x; reducing target was expecte |
| CTS-TFL conflict suppression in combiner: Tier3 Sharpe -0.013, CTS provides hedging value when opposing TFL | 4 | Suppressing CTS when TFL disagrees reduces drawdowns but costs more in returns |
| CTS full ablation: IS Sharpe 1.05 but PBO FAILED 0.500 (veto gate). CTS provides OOS diversification that keeps PBO at 0.250 | 7 | CTS full ablation: IS Sharpe 1.05 but PBO FAILED 0.500 (veto gate). CTS provides |

## Morning Report (excerpt)

```
# Autoresearch Report — Session 5 (2026-04-04)

## Session Summary
- **Branch:** autoresearch/20260404-1342
- **Experiments:** 13 run, 3 kept, 10 discarded, 1 ablated (net 2 keeps)
- **Stop reason:** Signal-level plateau confirmed across 6 Tier A tracks + Track 4 Tier B. Two portfolio-level experiments (CTS target scale, CTS-TFL suppression) both degraded portfolio_score.

## Score Progression (signal_score)
- Start: 0.038310 (v2 baseline)
- End: **0.038864** (after ablation)
- Net change: **+0.000554 (+1.4%)**

## IC Breakdown (start vs. end)
| Book | Start IC | End IC | Delta |
|------|----------|--------|-------|
| TFL | 0.064 | **0.066** | **+0.002** |
| TFS | 0.066 | 0.066 | 0.000 |
| CTL | 0.025 | **0.025** | **+0.000** |
| CTS | 0.097 | 0.097 | 0.000 |
| **avg_corr** | 0.082 | 0.082 | 0.000 |

## Experiments Summary
| # | Track | Type | Status | Description |
|---|-------|------|--------|-------------|
| 51 | 1 | single | discard | CTS weighted-avg blend |
| 52 | 1 | single | discard | CTS gate 3/4→2/4 (SUSPICIOUS_IC) |
| 53 | 1 | single | discard | TFS gate 4/4→3/4 (IC collapsed) |
| 54 | 12 | single | **ablated** | CTS momentum suppression (+0.00007, ablated as weakest) |
| 55 | 2 | single | discard | CTL carry scaling |
| 56 | 8 | single | discard | CTS vol premium (DVOL-realized) |
| 57 | 11 | single | **KEEP** | TFL BTC lead-lag for alts (+0.00045) |
| 58 | 11 | single | discard | CTL BTC contagion suppression |
| 59 | 11 | single | discard | CTL BTC lead-lag |
| 
```

## Cross-references
- [[experiments/signals/tfl]]
- [[experiments/signals/tfs]]
- [[experiments/signals/ctl]]
- [[experiments/signals/cts]]
- [[performance/v4_current]]
# Autoresearch Session 3
**Type:** experiments  **Updated:** 2026-04-09  
**Tags:** #session #autoresearch #session3

## Summary
13 experiments run, 5 kept, 8 discarded. - **Branch:** autoresearch/20260404-1342

## IC Metrics at Session End

| Book | IC |
|------|----|
| TFL  | 0.061705 |
| TFS  | 0.047851 |
| CTL  | 0.023891 |
| CTS  | 0.074111 |
| Composite | 0.008584 |

## Experiments

### Kept (5)

| Description | Track | TFL IC | CTS IC |
|-------------|-------|--------|--------|
| CTS-4 recession prob momentum replaces DVOL complacency: CTS IC -0.059->-0.011, avg_corr 0.213->0.196 | 2 | 0.061705 | -0.010683 |
| CTS-1 MVRV decline gating: CTS IC -0.011->+0.022, avg_corr 0.196->0.193 | 2 | 0.061705 | 0.021808 |
| CTS-2 funding decline gating: CTS IC 0.022->0.074, avg_corr 0.193->0.187 | 2 | 0.061705 | 0.074111 |
| CTL-1 MVRV recovery gating: avg_corr 0.187->0.112, LARGE_IMPROVEMENT investigated | 2 | 0.061705 | 0.074111 |
| TFS-1 momentum reversal gating (pos->neg transition): TFS IC 0.015->0.048, avg_corr 0.112->0.087, COMPOSITE POSITIVE +0.009! LARGE_IMPROVEMENT investigated: reversal gating pattern. | 2 | 0.061705 | 0.074111 |

### Discarded (8)

| Description | Track | Rationale |
|-------------|-------|-----------|
| CTS-2 TIPS yield momentum replaces sustained funding: TIPS correlates with DXY, avg_corr increased | 2 | CTS-2 TIPS yield momentum replaces sustained funding: TIPS correlates with DXY,  |
| CTL-3 F&G sentiment velocity (all assets): market-wide common factor, avg_corr 0.196->0.257 | 2 | CTL-3 F&G sentiment velocity (all assets): market-wide common factor, avg_corr 0 |
| CTL-3 F&G sentiment velocity (BTC/ETH only): still correlates with price momentum | 2 | CTL-3 F&G sentiment velocity (BTC/ETH only): still correlates with price momentu |
| CTS min()->weighted avg combination: similar rank orderings due to activation gate | 2 | CTS min()->weighted avg combination: similar rank orderings due to activation ga |
| CTL-2 z-score recovery gating: CTL IC +0.003 but avg_corr +0.003, net -0.001 | 2 | CTL-2 z-score recovery gating: CTL IC +0.003 but avg_corr +0.003, net -0.001 |
| CTS-3 OI exhaustion + price reversal gate: CTS IC 0.074->0.059 (too restrictive on already-event-driven signal) | 2 | CTS-3 OI exhaustion + price reversal gate: CTS IC 0.074->0.059 (too restrictive  |
| TFS-3 cross-under MA transition: TFS IC 0.048->0.019 (transition too restrictive for trend-follow book, persistent is correct) | 2 | TFS-3 cross-under MA transition: TFS IC 0.048->0.019 (transition too restrictive |
| TFS-4 DXY remove crypto decline gate: TFS IC 0.048->0.063 but avg_corr 0.087->0.095, net -0.0004 | 2 | TFS-4 DXY remove crypto decline gate: TFS IC 0.048->0.063 but avg_corr 0.087->0. |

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
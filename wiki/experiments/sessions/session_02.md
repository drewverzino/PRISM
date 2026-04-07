# Autoresearch Session 2
**Type:** experiments  **Updated:** 2026-04-07  
**Tags:** #session #autoresearch #session2

## Summary
14 experiments run, 5 kept, 9 discarded. - **Branch:** autoresearch/20260404-0130

## IC Metrics at Session End

| Book | IC |
|------|----|
| TFL  | 0.061014 |
| TFS  | 0.015084 |
| CTL  | 0.030254 |
| CTS  | -0.058839 |
| Composite | -0.094639 |

## Experiments

### Kept (5)

| Description | Track | TFL IC | CTS IC |
|-------------|-------|--------|--------|
| TFS-3 asset-specific price-vs-63dMA: replaces market-wide breadth, TFS IC -0.009->+0.048 (now predicts downtrends correctly), composite +0.017 | 1 | 0.061014 | -0.062868 |
| CTS-3 OI exhaustion at price highs: replaces L/S leverage proxy, avg_corr 0.289->0.248 (persistent signal removed), composite +0.020 | 2 | 0.061014 | -0.064233 |
| CTS-1 window 63d->252d: annual context reduces persistent bull-market firing, CTS IC -0.064->-0.059, composite +0.001 | 1 | 0.061014 | -0.058839 |
| CTL-4 VIX fear (BTC/ETH only) replaces DVOL VRP: CTL IC 0.027->0.030, avg_corr unchanged 0.250, composite +0.001 | 2 | 0.061014 | -0.058839 |
| TFS-4 DXY momentum + 4/4 gate: avg_corr 0.250->0.213 (-0.037), TFS IC 0.048->0.015 (diluted by stricter gate), net composite +0.010 | 2 | 0.061014 | -0.058839 |

### Discarded (9)

| Description | Track | Rationale |
|-------------|-------|-----------|
| CTL-4 Parkinson vol spike (7d/21d ratio) replaces DVOL VRP: CTL IC 0.027->-0.008 — Parkinson vol fires on upward vol too (bull rallies), not directional enough as a contrarian long signal | 1 | CTL-4 Parkinson vol spike (7d/21d ratio) replaces DVOL VRP: CTL IC 0.027->-0.008 |
| CTS-2 peak-and-reversal funding: fires at temporary funding dips during bull market (noise), CTS IC -0.059->-0.063 (worse) | 1 | CTS-2 peak-and-reversal funding: fires at temporary funding dips during bull mar |
| CTS-4 volume exhaustion replaces Google Trends: shares vol z-score with TFL-4 (avg_corr 0.250->0.298), volume at highs is ambiguous (bullish continuation vs FOMO) | 1 | CTS-4 volume exhaustion replaces Google Trends: shares vol z-score with TFL-4 (a |
| CTL-4 VIX fear (all assets) replaces DVOL VRP: CTL IC 0.027->0.038 but avg_corr 0.250->0.270 (market-wide VIX creates common factor across 5 assets) | 2 | CTL-4 VIX fear (all assets) replaces DVOL VRP: CTL IC 0.027->0.038 but avg_corr  |
| TFS-2 pure funding momentum (remove level): TFS IC 0.048->0.043 (level was load-bearing), avg_corr 0.250->0.253 (no benefit) | 1 | TFS-2 pure funding momentum (remove level): TFS IC 0.048->0.043 (level was load- |
| CTS gate 2/4 scaling 0.30->0.10: NO EFFECT — Spearman rank IC is scale-invariant, magnitude changes invisible to evaluation | 1 | CTS gate 2/4 scaling 0.30->0.10: NO EFFECT — Spearman rank IC is scale-invariant |
| CTL alt weight redistribution: NO EFFECT — proportional redistribution is monotonic scaling, preserves rank order, invisible to Spearman IC | 2 | CTL alt weight redistribution: NO EFFECT — proportional redistribution is monoto |
| CTS gate 2/4->0: CTS IC -0.059->-0.088 (selecting for strongest=most wrong signals), avg_corr improved but mean_ic collapsed | 1 | CTS gate 2/4->0: CTS IC -0.059->-0.088 (selecting for strongest=most wrong signa |
| CTL max() combination: NO EFFECT — max and weighted sum produce same rank order for non-negative components (Spearman invariance) | 1 | CTL max() combination: NO EFFECT — max and weighted sum produce same rank order  |

## Morning Report (excerpt)

```
# Overnight Autoresearch Report — 2026-04-04

## Session Summary
- **Branch:** autoresearch/20260404-0130
- **Experiments:** 13 run, 5 kept, 8 discarded
- **Stop reason:** Track 2 (Signal Expansion) exhausted by documented reasoning — transition gating pattern fully exploited (4 successful, 3 failed on already-event-driven signals), market-wide signals consistently inflate avg_corr (3 failures), all remaining signals either correctly persistent or already optimally gated. Track 1 was already exhausted (7+ discards from prior sessions).

## Composite Progression
- Start: -0.094639 (experiment 23)
- End: **+0.008584** (experiment 34)
- Net change: **+0.103223 (composite flipped from negative to positive!)**

## IC Breakdown (start vs. end)
| Book | Start IC | End IC | Delta |
|------|----------|--------|-------|
| TFL | 0.061 | 0.062 | +0.001 |
| TFS | 0.015 | 0.048 | **+0.033** |
| CTL | 0.030 | 0.024 | -0.006 |
| CTS | -0.059 | **+0.074** | **+0.133** |
| **avg_corr** | **0.213** | **0.087** | **-0.126** |

## Experiments Summary
| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| 25 | 2 | **KEEP** | -0.075390 | CTS-4 recession prob momentum replaces DVOL complacency |
| 26 | 2 | DISCARD | -0.082931 | CTS-2 TIPS yield replaces sustained funding |
| 27 | 2 | DISCARD | -0.104758 | CTL-3 F&G sentiment velocity (all assets) |
| 28 | 2 | DISCARD | -0.097144 | CTL-3 F&G sentiment velocity (BTC/ETH only) |
| 29 | 2 | DISCARD | -0.07571
```

## Cross-references
- [[experiments/signals/tfl]]
- [[experiments/signals/tfs]]
- [[experiments/signals/ctl]]
- [[experiments/signals/cts]]
- [[performance/v4_current]]
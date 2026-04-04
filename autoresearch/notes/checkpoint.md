# Autoresearch Checkpoint
**Updated:** 2026-04-04 23:02 (after experiment 79, session 6)

## Current State
- Best composite: 0.032820 (experiment 79)
- Baseline composite (session start): 0.031740
- IC breakdown: TFL=0.070 TFS=0.049 CTL=0.025 CTS=0.083
- Avg pairwise corr: 0.079
- Param count: 13/25
- Experiments this session: 5 run, 3 kept, 2 discarded

## Last 5 Experiments
| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| 75 | 2 | discard | 0.035299 | F&G asymmetric gating — CTL IC diluted by single-component fires |
| 76 | 2 | discard | 0.032362 | DVOL VRP replaces VIX fear — no improvement, mean_ic dropped |
| 77 | 1 | keep | 0.032741 | TFL breadth confirmation scaling — TFL IC +0.004 |
| 78 | 1 | keep | 0.032799 | TFS mean-reversion autocorrelation scaling — TFS IC +0.0002 |
| 79 | 8 | keep | 0.032820 | CTL vol term structure inversion scaling — CTL IC +0.0001 |

## Track Status
| Track | Experiments | Keeps | Consecutive Discards | Status |
|-------|-------------|-------|----------------------|--------|
| 1 | 2 | 2 | 0 | active |
| 2 | 2 | 0 | 2 | active |
| 3 | 0 | 0 | 0 | active |
| 4 | 0 | 0 | 0 | active |
| 5 | 0 | 0 | 0 | active |
| 6 | 0 | 0 | 0 | active |
| 7 | 0 | 0 | 0 | active |
| 8 | 1 | 1 | 0 | active |
| 9 | 0 | 0 | 0 | active |
| 10 | 0 | 0 | 0 | active |
| 11 | 0 | 0 | 0 | active |
| 12 | 0 | 0 | 0 | active |
| 13 | 0 | 0 | 0 | active |
| 14 | 0 | 0 | 0 | active |
| 15 | 0 | 0 | 0 | active |

## Held Experiments
None

## Failure Patterns (do NOT repeat)
- F&G asymmetric gating: relaxing activation gates allows low-conviction fires that dilute IC
- DVOL VRP: replacing VIX with DVOL VRP doesn't improve CTL, and unexplained CTS IC drop

## Important Baseline Discovery
The current baseline composite is 0.031740 — NOT the 0.038864 or 0.047864 from results.tsv.
The IS/OOS split date shifted after perps expansion. All session 6 experiments are measured
against this 0.031740 baseline. The improvements are: +0.001 (breadth), +0.00006 (TFS autocorr),
+0.00002 (CTL vol TS). Net session improvement: +0.00108 composite.

## Next Hypotheses (ranked)
1. CTS momentum suppression refinement: CTS fires against strong trends — add asymmetric momentum suppression (existing in combiner, but can signal-level suppression help IC?)
2. Funding rate carry as TFS confirmation: funding declining + neg TSMOM = stronger short signal
3. Cost-aware position sizing (Track 4, Tier B): reduce TFL 9x turnover
4. CTL drawdown analysis (Track 13): diagnose the 3 DD episodes for targeted fix

# Autoresearch Checkpoint
**Updated:** 2026-04-04 23:48 (after experiment 89, session 6)

## Current State
- Best composite: 0.039063 (experiment 87, CTS gate relaxation)
- Baseline composite (session start): 0.031740
- IC breakdown: TFL=0.070 TFS=0.049 CTL=0.025 CTS=0.116
- Avg pairwise corr: 0.086
- Param count: 13/25
- Experiments this session: 15 run, 4 kept, 11 discarded

## Tier 3 (post-exp 87)
- Sharpe: 1.643, CAGR: 36.9%, MaxDD: -14.7%, Calmar: 2.510
- Sortino: 2.079, CPCV: 100% (mean 1.712), PBO: 0.250
- portfolio_score: 2.047

## Last 5 Experiments
| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| 85 | 4 | discard | 0.033 | target_scale 0.50->0.40 |
| 86 | 10 | discard | 0.033 | dd_full_exit (no effect in eval) |
| 87 | 1 | KEEP | 0.039 | CTS gate relaxation 3/4->2/4 BREAKTHROUGH |
| 88 | 1 | discard | 0.039 | CTL gate 2/4->1/4 |
| 89 | 1 | discard | 0.037 | CTS weighted-avg blend |

## Track Status
| Track | Experiments | Keeps | Consecutive Discards | Status |
|-------|-------------|-------|----------------------|--------|
| 1 | 7 | 4 | 2 | active |
| 2 | 2 | 0 | 2 | active |
| 4 | 1 | 0 | 1 | active |
| 8 | 1 | 1 | 0 | active |
| 10 | 1 | 0 | 1 | active |
| 11 | 1 | 0 | 1 | active |
| 12 | 2 | 0 | 2 | active |

## Next Hypotheses
1. Signal-agreement modulation for CTL (enable CTL gate relaxation)
2. CTS AVAX inclusion (requires funding rate backfill check)
3. Walk-forward OOS test (Tier B, analysis)
4. Bootstrap confidence intervals on Sharpe (analysis)

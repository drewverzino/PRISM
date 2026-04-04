# Autoresearch Checkpoint
**Updated:** 2026-04-04 04:48 (after experiment 34)
**Branch:** autoresearch/20260404-0130

## Current State
- Best composite: +0.008584 (experiment 34) — POSITIVE for first time!
- IC breakdown: TFL=0.062 TFS=0.048 CTL=0.024 CTS=+0.074
- Avg pairwise corr: 0.087
- Param count: 13/25
- Experiments this session: 10 run, 5 kept, 5 discarded
- Tier 3: Sharpe 0.741, CAGR 15.7%, MaxDD -19.6%, PBO 0.250

## Last 5 Experiments
| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| 30 | 2 | KEEP | -0.065503 | CTS-1 MVRV decline gating (+0.010) |
| 31 | 2 | KEEP | -0.049801 | CTS-2 funding decline gating (+0.016) |
| 32 | 2 | KEEP | -0.012469 | CTL-1 MVRV recovery gating (+0.037) |
| 33 | 2 | DISCARD | -0.013063 | CTL-2 z-score recovery gating (marginal negative) |
| 34 | 2 | KEEP | +0.008584 | TFS-1 momentum reversal gating (+0.021) |

## Key Discovery: Transition Gating Pattern
Level-based signals (MVRV elevated, funding elevated, MVRV depressed,
momentum negative) PERSIST during market regimes, making them anti-predictive
at 7d horizon. Gating by DIRECTION CHANGE (elevated→declining, depressed→recovering,
positive→negative) converts them to event-driven transition signals.

Applied to: CTS-1, CTS-2, CTL-1, TFS-1. All improved.

## Track Status
| Track | Experiments | Consecutive Discards | Status |
|-------|-------------|---------------------|--------|
| 1 | 15 | 7+ | exhausted |
| 2 | 20 (10 this session) | 0 (keep at exp 34) | active |
| 3-6 | 0 | 0 | N/A |

## Next Hypotheses (ranked)
1. **TFL-1 TSMOM multi-speed: apply transition gating** — but TFL is the TREND book; persistent positive momentum IS the signal. Transition gating may hurt TFL.
2. **CTL-3 liquidation cascade: decline gating?** — already uses event-driven pattern (large liq + price fall). Probably no room.
3. **Accept structural ceiling** — composite at +0.009, all validation gates pass. Further experiments risk overfitting.

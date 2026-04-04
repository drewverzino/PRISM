# Autoresearch Checkpoint
**Updated:** 2026-04-04 23:25 (after experiment 84, session 6)

## Current State
- Best composite: 0.032820 (experiment 79)
- Baseline composite (session start): 0.031740
- IC breakdown: TFL=0.070 TFS=0.049 CTL=0.025 CTS=0.083
- Avg pairwise corr: 0.079
- Param count: 13/25
- Experiments this session: 10 run, 3 kept, 7 discarded

## Tier 3 Results
- Sharpe: 1.412, CAGR: 31.0%, MaxDD: -14.6%, Calmar: 2.129
- Sortino: 1.742, CPCV: 100% (15/15), mean Sharpe: 1.473
- PBO: 0.375 (ABOVE THRESHOLD 0.30 — PRE-EXISTING, not from session 6)
- portfolio_score: 1.736

## PBO Investigation
PBO was 0.375 even WITHOUT session 6 changes. The checkpoint.md cited
PBO=0.250 from perps expansion, but evaluate_portfolio.py produces 0.375
for the same codebase at session start. Possible causes:
1. PBO is stochastic (CSCV splits vary)
2. IS period boundary may have shifted
3. Perps expansion itself may have moved PBO
This is a pre-existing condition. Flagged for user review.

## Last 10 Experiments
| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| 75 | 2 | discard | 0.035299 | F&G asymmetric gating |
| 76 | 2 | discard | 0.032362 | DVOL VRP replaces VIX |
| 77 | 1 | keep | 0.032741 | TFL breadth scaling |
| 78 | 1 | keep | 0.032799 | TFS autocorr scaling |
| 79 | 8 | keep | 0.032820 | CTL vol TS inversion |
| 80 | 12 | discard | 0.031737 | CTS momentum context |
| 81 | 1 | discard | 0.032610 | TFL-3 OI acceleration |
| 82 | 11 | discard | 0.032814 | CTL ETH/BTC scaling |
| 83 | 1 | discard | 0.017776 | TFS 2/4 gate |
| 84 | 12 | discard | 0.032615 | TFL OI-funding interaction |

## Track Status
| Track | Experiments | Keeps | Consecutive Discards | Status |
|-------|-------------|-------|----------------------|--------|
| 1 | 4 | 2 | 2 | active |
| 2 | 2 | 0 | 2 | active |
| 8 | 1 | 1 | 0 | active |
| 11 | 1 | 0 | 1 | active |
| 12 | 2 | 0 | 2 | active |

## Pattern: Diminishing Returns on Signal Scaling
After 5 sessions + perps expansion, signal-level improvements are tiny (max +0.001).
The architecture is well-optimized for Tier 1 metrics. Remaining alpha likely at:
- Portfolio construction level (Tier B)
- Genuinely new signal families (not scaling existing ones)
- Validation improvements (walk-forward, bootstrap CIs)

## Next Plan
1. Move to Tier B experiments (portfolio construction, regime parameters)
2. First target: vol over-utilization (130% of target)
3. Second target: cost-aware sizing for TFL turnover

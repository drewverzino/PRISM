# Autoresearch Checkpoint
**Updated:** 2026-04-06 (after session 7, 8 experiments — 0 kept)

## Current State
- Best composite: 0.039063 (unchanged — session 6 experiment 87 still best)
- Baseline composite (session 7 start): 0.039063
- IC breakdown: TFL=0.070 TFS=0.049 CTL=0.025 CTS=0.116
- Avg pairwise corr: 0.086
- Param count: 13/25
- Experiments session 7: 8 run, 0 kept, 8 discarded
- Total experiments: 89 across 7 sessions

## Tier 3 (unchanged from session 6)
- Sharpe: 1.643, CAGR: 36.9%, MaxDD: -14.7%, Calmar: 2.510
- Sortino: 2.079, CPCV: 100% (mean 1.712), PBO: 0.250
- portfolio_score: 2.047

## Session 7 Experiments
| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| s7-1 | A.1 | discard | 0.0389 | Alt TSMOM weights — TFL IC -0.0006 |
| s7-2 | B.3 | discard | 0.0390 | Copper/gold TFL scaler — zero effect |
| s7-3 | B.2 | discard | 0.0391 | Credit spread TFS scaler — zero effect |
| s7-4 | B.4 | discard | 0.0391 | VRP CTL scaler — CTL IC -0.0001 |
| s7-5 | D.1 | discard | 0.0390 | Amihud TFS scaler — TFS IC -0.00006 |
| s7-6 | structural | discard | — | CTL modulation — Sharpe -0.088 |
| s7-7 | structural | discard | 0.0242 | TFS gate relax — IC CRASHED -0.021 |
| s7-8 | structural | discard | — | Directional CUSUM — Sharpe -0.088 |

## Architecture Stability Conclusion
After 89 experiments (0 parameters added), the architecture has reached clear
diminishing returns. Macro scalers, structural gate changes, and CUSUM modifications
all show zero or negative improvement. The signal architecture is well-optimized.

## Next Hypotheses (revised)
1. Walk-forward OOS test — most important next validation step
2. Paper trading — all gates pass, architecture stable
3. Credit spread backfill to 2012+ (unblocks HY OAS percentile)
4. AVAX funding rate backfill (expands TFS/CTS universe)
5. Adaptive CUSUM k=1.5-2.0 (lower than failed k=2.5)

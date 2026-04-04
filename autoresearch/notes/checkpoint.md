# Autoresearch Checkpoint
**Updated:** 2026-04-04 18:50 (after experiment 63 + ablation — SESSION COMPLETE)
**Branch:** autoresearch/20260404-1342

## Current State
- Best signal_score: 0.038864 (after ablation of exp 54)
- IC breakdown: TFL=0.066 TFS=0.066 CTL=0.025 CTS=0.097
- Avg pairwise corr: 0.082
- Param count: 13/25
- Experiments this session: 13 run, 3 kept, 10 discarded, 1 ablated
- Final keeps: exp 57 (TFL BTC lead-lag) + exp 63 (CTL vol dispersion)
- Tier 3: Sharpe 0.895, CAGR 19.1%, MaxDD -17.4%, Calmar 1.094, CPCV 93.3%, PBO 0.250, portfolio_score 0.905

## Session Stop Reason
Signal-level plateau + Track 4 exhaustion (2 Tier B discards).

## Track Status (FINAL)
| Track | Experiments | Keeps | Status |
|-------|-------------|-------|--------|
| 1  | 4 | 1 (exp 63) | active |
| 2  | 1 | 0 | active |
| 4  | 2 | 0 | active (Tier B discards) |
| 8  | 2 | 0 | active |
| 11 | 3 | 1 (exp 57) | active |
| 12 | 1 | 0 (ablated) | active |

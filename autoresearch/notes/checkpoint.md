# Autoresearch Checkpoint
**Updated:** 2026-04-04 15:40 (after experiment 50 — SESSION COMPLETE)
**Branch:** autoresearch/20260404-2230

## Current State
- Best composite: +0.011987 (experiment 47)
- IC breakdown: TFL=0.064 TFS=0.049 CTL=0.025 CTS=+0.075
- Avg pairwise corr: 0.082
- Param count: 13/25
- Experiments this session: 13 run, 5 kept, 8 discarded
- Tier 3: Sharpe 0.839, CAGR 18.1%, MaxDD -18.0%, PBO 0.250, Calmar 1.009

## Session Stop Reason
All composite-affecting tracks exhausted:
- Track 1: exhausted (session 1, 7+ consecutive discards)
- Track 2: exhausted (session 3, documented reasoning)
- Track 5: exhausted (this session, 5 consecutive discards after 5 keeps)
- Tracks 3/4/6: N/A (infrastructure already built, don't affect composite)

## Mechanisms Discovered This Session
1. Autocorrelation scaling: works on persistent signals (TFL, CTS), not event-driven
2. Vol dispersion scaling: works on all-asset + trend books (TFL, CTL, TFS), not contrarian BTC/ETH (CTS)

## Track Status (FINAL)
| Track | Experiments | Keeps | Status |
|-------|-------------|-------|--------|
| 1 | 15 | 8 | exhausted |
| 2 | 22 | 7 | exhausted |
| 3 | 0 | 0 | N/A |
| 4 | 0 | 0 | N/A |
| 5 | 13 | 5 | exhausted |
| 6 | 0 | 0 | N/A |

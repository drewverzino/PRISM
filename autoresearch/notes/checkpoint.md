# Autoresearch Checkpoint
**Updated:** 2026-04-04 18:30 (after experiment 60 — SESSION COMPLETE)
**Branch:** autoresearch/20260404-1342

## Current State
- Best signal_score: 0.038832 (experiment 57)
- IC breakdown: TFL=0.066 TFS=0.066 CTL=0.025 CTS=0.098
- Avg pairwise corr: 0.082
- Param count: 13/25
- Experiments this session: 10 run, 2 kept, 8 discarded
- Tier 3: Sharpe 0.878, CAGR 18.6%, MaxDD -17.4%, Calmar 1.067, CPCV 93.3%, PBO 0.250

## Session Stop Reason
Signal-level plateau reached. 10 experiments across 6 tracks (1, 2, 8, 11, 12) with
only 2 keeps totaling +0.00052 composite improvement. Portfolio-level Tier 3 shows
strong results (+0.038 Sharpe, +6.7pp CPCV vs previous). Further signal improvements
require Track 4 (Tier B) portfolio construction changes or new data sources — not
Tier A signal experiments.

## Last 5 Experiments
| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| 56 | 8 | discard | 0.038392 | CTS vol premium scaling (DVOL-realized) |
| 57 | 11 | **KEEP** | 0.038832 | TFL BTC lead-lag for alts (+0.00045) |
| 58 | 11 | discard | 0.038789 | CTL BTC contagion suppression (removes real events) |
| 59 | 11 | discard | 0.038798 | CTL BTC lead-lag (contrarian = divergence, not alignment) |
| 60 | 8 | discard | 0.022002 | TFS EMA smoothing (destroys 3d timing edge) |

## Track Status
| Track | Experiments | Keeps | Consecutive Discards | Status |
|-------|-------------|-------|----------------------|--------|
| 1  | 3 | 0 | 3/5 | active |
| 2  | 1 | 0 | 1/5 | active |
| 3  | 0 | 0 | 0/5 | active |
| 4  | 0 | 0 | 0/5 | active |
| 5  | 0 | 0 | 0/5 | active |
| 6  | 0 | 0 | 0/5 | active |
| 7  | 0 | 0 | 0/5 | active |
| 8  | 2 | 0 | 2/5 | active |
| 9  | 0 | 0 | 0/5 | active |
| 10 | 0 | 0 | 0/5 | active |
| 11 | 3 | 1 | 2/5 | active |
| 12 | 1 | 1 | 0/5 | active |
| 13 | 0 | 0 | 0/5 | active |
| 14 | 0 | 0 | 0/5 | active |
| 15 | 0 | 0 | 0/5 | active |

## Mechanisms Discovered This Session
1. **BTC lead-lag**: Works for TREND books (TFL +0.0018 IC), fails for CONTRARIAN books (CTL -0.0002 IC). Trend signals benefit from BTC leadership (alts follow); contrarian signals are about divergence.
2. **CTS signal quality is not the problem**: 4 experiments on CTS signal level yielded zero meaningful improvement. IC 0.097 at 28d is genuine and robust. The -0.15 marginal Sharpe is a portfolio integration issue.
3. **TFS timing is its edge**: EMA smoothing destroyed TFS IC by converting a sharp event-driven signal into a persistent one that overlaps with TFL.

## Failure Patterns (do NOT repeat)
- CTS min→weighted avg blend: min is better for 28d IC (exp 51)
- CTS 3/4→2/4 gate: suspicious IC spike from too few observations (exp 52)
- TFS 4/4→3/4 gate: DXY is load-bearing for timing (exp 53)
- Continuous carry scaling on event-driven books: noise (exp 55)
- Vol premium (DVOL-realized) on 28d signal: too slow-moving (exp 56)
- BTC contagion suppression on CTL: removes real capitulation events (exp 58)
- BTC lead-lag on contrarian books: contrarian = divergence (exp 59)
- EMA smoothing on event-driven signals: destroys timing edge (exp 60)

## Next Hypotheses (for future sessions)
1. Track 4 (Tier B): Investigate CTS portfolio integration — may need CTS to contribute at a different rebalance cadence or with reduced allocation
2. Track 9 (Tier B): TFS rebalance cadence investigation — 3d IC suggests TFS benefits from more frequent rebalancing
3. Track 6 (Tier C): If CTS keeps hurting at portfolio level, consider reducing CTS Choppy weight from 0.32 to lower

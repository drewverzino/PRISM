# Autoresearch Checkpoint
**Updated:** 2026-04-04 15:10 (after experiment 42)
**Branch:** autoresearch/20260404-2230

## Current State
- Best composite: +0.009362 (experiment 40)
- IC breakdown: TFL=0.062 TFS=0.048 CTL=0.024 CTS=+0.075
- Avg pairwise corr: 0.086
- Param count: 13/25
- Experiments this session: 5 run, 2 kept, 3 discarded

## Last 5 Experiments
| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| 38 | 5 | DISCARD | 0.008468 | CTL vol-regime scaling (30d/90d ratio) |
| 39 | 5 | KEEP | 0.009051 | TFL autocorrelation trend confirmation (+0.0005) |
| 40 | 5 | KEEP | 0.009362 | CTS mean-reversion regime scaling (+0.0003) |
| 41 | 5 | DISCARD | 0.009309 | CTL mean-reversion amplification |
| 42 | 5 | DISCARD | 0.009137 | TFS autocorrelation trend-break |

## Key Discovery: Autocorrelation Regime Scaling
20d return autocorrelation is a useful regime metric for scaling book-level signals.
Works on PERSISTENT signals (TFL TSMOM, CTS min-of-components) where it changes
which dates rank highest. Does NOT work on EVENT-DRIVEN signals (CTL transition
gating, TFS reversal gating) — those already have temporal sparsity.

## Failure Patterns (do NOT repeat)
- Vol-regime scaling: common vol_ratio factor creates shared signal between books
- Autocorrelation on event-driven signals: redundant with transition gating
- Same autocorrelation direction on TFS: conflicts with reversal gating timing

## Track Status
| Track | Experiments | Consecutive Discards | Status |
|-------|-------------|---------------------|--------|
| 1 | 15 (prior) | 7+ | exhausted |
| 2 | 22 (prior) | 3+ | exhausted |
| 3 | 0 | 0 | active |
| 4 | 0 | 0 | active |
| 5 | 5 | 2 | active |
| 6 | 0 | 0 | active |

## Next Hypotheses (ranked)
1. TFL-2 XSMOM autocorrelation scaling (persistent signal, should work)
2. Track 3/4: correlation-adjusted divisor (Tier 3 only, not composite)
3. Track 5: ADX-based TFL scaling (different regime metric)

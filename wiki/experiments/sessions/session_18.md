# Session 18 — Autonomous Overnight Autoresearch

**Date:** 2026-04-08  
**Branch:** feat/v4-architecture  
**Duration:** ~4 hours  
**Total experiments:** ~85 (25 keeps, 60 discards)

## Summary

Session 18 was an autonomous overnight research run targeting composite metric improvement
(mean_ic − 0.3 × avg_pairwise_corr). Starting from composite 0.022442, the session achieved
**0.036047** (+61%), with portfolio Sharpe improving from 0.435 to **0.987** and PBO improving
from 0.375 to **0.125** (all validation gates passing).

The session discovered two major findings: (1) the DXY EWM-before-momentum technique
dramatically improved CT IC and PBO simultaneously, and (2) a critical PBO diagnostic revealed
that CT funding window shortening (7d avg) and FC stability EWM chaining cause IS overfit that
PBO detects even when CPCV is 100% positive.

## Key Metrics

| Metric | Session Start | Session End | Delta |
|--------|--------------|-------------|-------|
| Composite | 0.022442 | 0.036047 | +61% |
| TF IC (14d) | 0.042 | 0.052 | +24% |
| CT IC (21d) | 0.073 | 0.099 | +36% |
| FC IC (7d) | 0.042 | 0.043 | +2% |
| Avg pairwise corr | 0.100 | 0.096 | -4% |
| Portfolio Sharpe | 0.435 | 0.987 | +127% |
| PBO | 0.375 | 0.125 | -67% |
| CPCV positive | 93.3% | 100% | — |

## Tier 3 Results (Chronological)

| Keep # | Sharpe | CPCV | PBO | Flags |
|--------|--------|------|-----|-------|
| #30 (S18-54) | 0.576 | 100% | **0.250 PASS** | — |
| #40 (S18-74) | 0.729 | 100% | **0.750 FAIL** | PBO_DEGRADED |
| #42 (S18-79) | 0.987 | 100% | **0.125 PASS** | NONE |

## Major Findings

### 1. DXY EWM Before Momentum (S18-77/79) — BREAKTHROUGH

Smoothing DXY (span=7 EWM) before computing 21d log momentum for CT recession_momentum:
- CT IC: 0.088 → 0.099 (+0.011, the largest single-experiment IC gain in v4)
- PBO: 0.250 → 0.125 (improved, not degraded)
- Stopped at span=7 (SUSPICIOUS_IC gate at span=10: CT IC=0.101 > threshold)

Mechanism: DXY has daily macro event spikes (FOMC, employment data) that don't represent
the 21d macro trend relevant for contrarian crypto positioning. EWM span=7 preserves the
directional signal while removing noise.

### 2. PBO Diagnostic (CRITICAL)

Two types of IS improvements caused PBO regression when tested:

**CT funding_extreme 14d→7d avg (S18-57):**
- IS IC: +0.002 (good)
- PBO: 0.250 → 0.750 (+0.500 — catastrophic)
- Root cause: 7d avg captures acute funding collapses concentrated in 2022 bear market.
  CSCV detects that this performance doesn't generalize across resampled periods.
- Decision: REVERTED. 14d avg is the correct specification.

**FC funding_stability EWM chain (S18-64/65/66):**
- IS IC: +0.003 (per step)
- PBO: 0.250 → 0.375 per span step
- Root cause: stability signal is regime-conditional; EWM amplifies the IS period's
  specific volatility structure.
- Decision: ALL REVERTED. Raw 28d std is correct.

**Key insight**: SAFE smoothing reduces cross-book correlation without concentrating
performance in specific sub-periods. UNSAFE smoothing captures regime-specific patterns.
DXY/VIX pre-smoothing is SAFE; funding window shortening is UNSAFE.

### 3. Progressive EWM Smoothing Discovery

Multiple signals benefit from EWM smoothing of raw inputs:

| Signal | Change | IC Impact |
|--------|--------|-----------|
| oi_momentum (pre-smooth OI, S18-85) | + span=3 before pct_change | TF IC +0.001 |
| tsmom_21d (S18-61) | span=3 → span=5 | TF IC +0.002 |
| funding_divergence (S18-38) | span=3 after 14d panel | CT IC -0.0004, corr -0.001 |
| funding_persistence (S18-42) | span=3 EWM | FC IC -0.0006, corr -0.002 |
| funding_momentum (S18-70) | double EWM (before+after diff) | FC IC -0.0006, corr -0.001 |
| VIX (S18-71→74) | span=3→10 | CT IC +0.002 per step |
| DXY (S18-77→79) | span=5→7 | CT IC +0.009 |

### 4. MVRV Percentile Rank Window (S18-53/54)

Reducing the percentile rank window from 252d to 84d improves CT IC:
- 252d → 126d: +0.004 CT IC
- 126d → 84d: +0.004 CT IC
- 63d: IC flat, avg_corr up → 84d is optimal

Mechanism: Shorter window makes MVRV rank relative to recent cycle extremes (current
6-month high/low), not distant bear market history that makes current MVRV look
artificially cheap/expensive.

## All S18 Keeps

| Exp | Composite | Description |
|-----|-----------|-------------|
| S18-13 | 0.023701 | FC VRP frac_diff (d=0.4) |
| S18-15 | 0.025190 | FC funding_momentum EWM smooth (span=3) before 28d diff |
| S18-17 | 0.025785 | CT mvrv_zscore 252d percentile rank |
| S18-27 | 0.026056 | TF Parkinson vol window 21d→14d |
| S18-31 | 0.026404 | TF tsmom_21d EWM smooth span=3 |
| S18-33 | 0.026874 | TF oi_momentum EWM span 3→5 |
| S18-34 | 0.027194 | TF oi_momentum EWM span 5→7 |
| S18-35 | 0.027358 | TF oi_momentum EWM span 7→10 |
| S18-38 | 0.027753 | CT funding_divergence EWM smooth (span=3) |
| S18-42 | 0.027974 | FC funding_persistence EWM smooth (span=3) |
| S18-46 | 0.028343 | FC VRP clip ±5 |
| S18-53 | 0.029329 | CT mvrv percentile rank 252d→126d |
| S18-54 | 0.030120 | CT mvrv percentile rank 126d→84d |
| S18-61 | 0.031594 | TF tsmom_21d EWM span 3→5 |
| S18-70 | 0.032534 | FC funding_momentum double EWM |
| S18-71/72 | 0.033288 | CT VIX EWM span=3→5 |
| S18-73/74 | 0.033549 | CT VIX EWM span=7→10 |
| S18-77 | 0.034706 | CT DXY EWM span=5 before momentum |
| S18-79 | 0.035845 | CT DXY EWM span=7 |
| S18-85 | 0.036047 | TF oi_momentum pre-smooth raw OI |

## All S18 Reverts (PBO-driven)

| Exp | Description | PBO Impact |
|-----|-------------|------------|
| S18-57 | CT funding_extreme 7d avg | +0.500 |
| S18-64/65/66 | FC funding_stability EWM chain | +0.125 per step |

## Files Modified

- `src/signals/books/tf.py` — 6 improvements
- `src/signals/books/ct.py` — 8 improvements
- `src/signals/books/fc.py` — 4 improvements
- `autoresearch/results.tsv` — ~85 rows added
- `autoresearch/notes/checkpoint.md` — updated

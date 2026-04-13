# Session 32 — Walk-Forward CV & IC Leakage Fix

**Date:** 2026-04-12/13
**Branch:** `feat/v4-architecture`
**Objective:** Implement WFCV as supplementary validation gate; fix IC weight
lookahead leakage discovered during implementation.

## Result

**Critical discovery:** Static full-period IC weights (`compute_book_ic_weights`)
were the primary lookahead leak in the v4 pipeline, inflating IS Sharpe by 38%
(1.68 -> 1.04). Switched to causal expanding-window IC
(`compute_rolling_book_ic_weights`) as the daily mode default.

**WFCV with causal pipeline: PASS** — 3/3 folds positive, mean Sharpe 1.17.

## IC Leakage Discovery

`compute_book_ic_weights` computes Spearman correlation between book signals and
forward 7-day returns over the FULL FeatureStore date range. This tells the
pipeline at t=0 which books will perform best at t=T — a lookahead oracle.

Three WFCV runs exposed the leak:

| Version | Mean Sharpe | Issue |
|---------|------------|-------|
| Leaked IC (original) | +1.96 | Pipeline knows future book performance |
| Static train-only IC fix | +0.35 | Too aggressive — IC weights stale for test year |
| Causal expanding-window IC | **+1.17** | Correct — monthly refit, only past data |

## Impact on IS/CPCV

| Metric | Leaked | Causal | Change |
|--------|--------|--------|--------|
| IS Sharpe | 1.68 | **1.04** | -38% |
| CPCV mean | 1.76 | **1.10** | -37% |
| CPCV positive | 15/15 | **15/15** | same |
| PBO | 0.375 | **0.500** | worse |
| Max DD | -8.0% | **-8.0%** | same |

PBO worsened because the leaked IC was masking rank instability.

## WFCV Results (causal pipeline)

| Fold | Period | Sharpe | Sortino | CAGR | MaxDD | BTC B&H | SPY B&H |
|------|--------|--------|---------|------|-------|---------|---------|
| 1 | 2022 (bear) | +0.90 | +1.21 | +18.6% | -18.9% | -1.24 | -1.02 |
| 2 | 2023 (recovery) | +1.60 | +2.47 | +25.7% | -9.2% | +2.48 | +1.53 |
| 3 | 2024 (bull) | +1.01 | +1.12 | +13.8% | -7.0% | +2.04 | +1.61 |

Aggregate: Sharpe +1.14, Sortino +1.54, CAGR +19.3%, 159 OOS obs.
Positive Jensen alpha vs both benchmarks in all folds. Near-zero beta.
Beats SPY 2/3 folds. Beats BTC only in bear market (1/3).

## Strategy characterization

Risk-managed crypto allocation with genuine diversification. Near-zero beta,
positive alpha, strong bear market protection. Not an alpha machine — trails
BTC B&H in trending/bull markets. Value is drawdown protection and uncorrelated
returns.

Fundamental Law ceiling: IC 0.065 x sqrt(520 bets/yr) = Sharpe ~1.48.
Current 1.04 is ~70% of ceiling. Needs more breadth (25 assets) and/or
better signals to push higher.

## Infrastructure

- `src/validation/walk_forward.py` — WFCV with full active mgmt metrics + SPY benchmark
- `tests/test_validation/test_walk_forward.py` — 27 tests
- `ic_weights_override` + `blended_posterior_override` on `run_v4_pipeline`
- `compute_rolling_book_ic_weights` wired as daily mode default
- Weekly mode unchanged (golden regression test passes)

## Files

- `autoresearch/notes/morning_report_s32.md`
- `autoresearch/notes/session32_results/walk_forward_results.json`
- `autoresearch/notes/session32_results/walk_forward_report.txt`

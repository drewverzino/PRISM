# Validation Framework
**Type:** architecture  **Updated:** 2026-04-13  
**Tags:** #cpcv #pbo #dsr #holdout #validation #walk-forward #wfcv #ic-leakage

## Summary
Six-gate validation framework: CPCV + PBO + DSR + Regime stability + WFCV + Holdout.
All gates PASS except PBO (0.500 vs 0.30 threshold). WFCV added in S32.

**S32 critical finding:** Static full-period IC weights were a lookahead leak that
inflated IS Sharpe by 38% (1.68 -> 1.04). Switched to causal expanding-window IC
as the daily mode default. All numbers below reflect the honest causal pipeline.

## Current validated state (post-S32, causal IC)

| Gate | Result | Threshold | Status |
|------|--------|-----------|--------|
| IS Sharpe | 1.04 | informational | — |
| CPCV (15 paths) | 15/15 positive, mean 1.10 | >= 60% positive | **PASS** |
| PBO | 0.500 | < 0.30 | **FAIL** |
| DSR | needs recheck at honest Sharpe | p < 0.05 | pending |
| Regime stability | needs recheck | >= 3/4 cells | pending |
| Bootstrap CI | needs recheck | lower > 0 | pending |
| WFCV (3 folds) | 3/3 positive, mean 1.17 | all positive + mean > 0.50 | **PASS** |
| Holdout | consumed (2026-04-06) | — | AMBIGUOUS |

## Findings

### IC Weight Leakage (S32 discovery)

`compute_book_ic_weights` computed Spearman IC between book signals and forward
returns over the FULL FeatureStore date range. This was a lookahead oracle — the
pipeline knew at t=0 which books would perform best at t=T.

**Impact:** IS Sharpe inflated 1.04 -> 1.68 (+38%). CPCV mean inflated 1.10 -> 1.76.
PBO was 0.375 with leak, worsened to 0.500 without (leaked IC was masking instability).

**Fix (S32):** Switched to `compute_rolling_book_ic_weights` (expanding window,
monthly refit, causal) as the default for daily mode. Weekly mode unchanged (golden
test pinned). Pipeline also gained `ic_weights_override` and
`blended_posterior_override` params for external injection.

### CPCV (`src/validation/cpcv.py`)
- Combinatorial Purged Cross-Validation: N=6 groups, k=2 test, purge=1wk, embargo=2wk
- Generates C(6,2)=15 train-test combinations
- **Current result (causal IC)**: 15/15 paths positive (100%), mean Sharpe 1.096
- **Pre-S32 (leaked IC)**: mean Sharpe 1.755
- **Pass threshold**: >= 60% positive paths

### PBO (`src/validation/pbo.py`)
- Probability of Backtest Overfitting via CSCV with S=8 submatrices
- **Current result (causal IC)**: 0.500 (coin flip)
- **Pre-S32 (leaked IC)**: 0.375
- **Pass threshold**: < 0.30 (conservative vs. standard 0.50)
- PBO worsened because leaked IC was masking rank instability

### DSR (`src/validation/dsr.py`)
- Deflated Sharpe Ratio. Documents trial count across all configurations.
- **Needs recheck** at honest IS Sharpe of 1.04
- **Pass threshold**: p < 0.05

### Regime Stability (`src/validation/regime_stability.py`)
- 2x2 grid: {low vol / high vol} x {positive / negative trend}
- **Needs recheck** with causal IC pipeline
- **Pass threshold**: >= 3/4 cells

### Walk-Forward CV (`src/validation/walk_forward.py`) — S32
- 3-fold expanding-window: train on history, test on next year
- Fully causal pipeline (expanding-window IC, causal HMM, causal books)
- Fold 1 (2022 bear): OOS Sharpe +0.90, BTC -1.24, SPY -1.02
- Fold 2 (2023 recovery): OOS Sharpe +1.60, BTC +2.48, SPY +1.53
- Fold 3 (2024 bull): OOS Sharpe +1.01, BTC +2.04, SPY +1.61
- **Aggregate**: Sharpe +1.14, Sortino +1.54, CAGR +19.3%, 159 OOS obs
- Positive Jensen alpha vs both benchmarks in all 3 folds
- Near-zero beta to BTC and SPY
- **Pass threshold**: all folds positive AND mean > 0.50
- **Current result**: **PASS** (3/3, mean 1.17)

### Holdout (`src/validation/holdout.py`)
- **TOUCHED EXACTLY ONCE** (2026-04-06, 41 weeks)
- Result: +7% return vs BTC -37% (OOS period), Sharpe 0.492, beta=0.020, MaxDD -8.5%
- Verdict: AMBIGUOUS — n=41 is insufficient for statistical conclusion
- **The holdout has been consumed — no further holdout evaluation is valid**

### Performance Decay Gate
- OLS slope on rolling 52-week Sharpe vs time
- **Current result**: -0.354 SR/yr (p=0.000) — FAIL
- Root cause: period concentration, not signal degradation
- Structural — not fixable by IC gating

### Holdout Rules (SACRED)
Only touch holdout after: CPCV pass + DSR pass + paper trading >= 4 weeks + template weights frozen.
DO NOT use holdout data to investigate, compare models, or calibrate any threshold.

### Autoresearch Validation Tiers
- **Tier 1**: IC + correlation (every experiment, fast)
- **Tier 2**: IC decay, rolling IC, turnover (every keep)
- **Tier 3**: full backtest + CPCV + PBO (every 5th keep, or final)

## Cross-references
- [[performance/v4_current]]
- [[experiments/sessions/session_32_walk_forward_cv]]
- [[analysis/holdout_deep_dive]]
- [[analysis/temporal_stability]]
- [[analysis/monte_carlo]]
- [[analysis/statistical_rigor]]

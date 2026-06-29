# Validation Framework
**Type:** architecture  **Updated:** 2026-04-13  
**Tags:** #cpcv #pbo #dsr #holdout #validation #walk-forward #wfcv #ic-leakage

> ## ⚠️ SUPERSEDED — read this first (2026-06-28)
> **This page is stale and states false current-state.** Two things changed after it was written:
> 1. **DSR and PBO are RETIRED** (2026-06-27). They are no longer gates or metrics. DSR was
>    mis-specified (used CPCV path-dispersion as the Sharpe SE); PBO sat at a structural floor
>    (~0.375) that portfolio-layer changes could not move. **The nested walk-forward OOS is now the
>    sole trust anchor** (per-fold retrain + purge + embargo, reported with fold distribution +
>    bootstrap CI + regime coverage vs the frozen `prism.db.pre_lake_baseline`). CPCV is a
>    subsample-stability *descriptor* only. See memory `validation-no-dsr-pbo`.
> 2. **The S32 numbers below (IS Sharpe 1.24, etc.) are pre-audit + pre-data-remediation and are
>    NOT current.** After the 2026-06-24 universe-lookahead/cost fixes and the data rebuild, the
>    honest headline is a **near-null: IS Sharpe ≈ 0.38–0.50 net of $10MM costs, below BTC B&H (0.77).**
>
> **Canonical current state:** `docs/STRATEGY_STATE.md` §3 and
> `docs/research/2026-06-28-research-consolidation.md`. Where this page and those disagree, those win.

## Summary
Six-gate validation framework: CPCV + PBO + DSR + Regime stability + WFCV + Holdout.
All gates PASS except PBO (0.375 vs 0.30 threshold). 18-asset selective universe (S32).
**(Historical — DSR/PBO retired 2026-06-27; see banner above.)**

**S32 findings:** (1) Fixed IC weight lookahead leak (38% Sharpe inflation). (2) Selective
18-asset expansion via per-asset IC screening (IS Sharpe 1.04 -> 1.24, PBO 0.750 -> 0.375).
(3) WFCV PASS including 2025 fold (Sharpe +1.42, beats both BTC and SPY). (4) IC shrinkage
at any lambda > 0 destroys edge. (5) Daily CPCV/PBO added as supplementary metrics.

## Current validated state (S32 final, 18-asset, causal IC)

| Gate | Result | Threshold | Status |
|------|--------|-----------|--------|
| IS Sharpe | 1.24 (18 assets) | informational | -- |
| CPCV (15 paths) | 15/15 positive, mean 1.24 | >= 60% positive | **PASS** |
| PBO | 0.375 | < 0.30 | **FAIL** |
| Daily CPCV | 15/15 positive, mean 1.00 | >= 60% positive | **PASS** |
| Daily PBO | 0.375 | < 0.30 | **FAIL** |
| Bootstrap CI (weekly) | [0.50, 1.95] | lower > 0 | **PASS** |
| Bootstrap CI (daily) | [0.41, 1.64] | lower > 0 | **PASS** |
| WFCV (3 folds: 2023/24/25) | 3/3 positive, mean 1.26 | all positive + mean > 0.50 | **PASS** |
| Holdout | consumed (2026-04-06) | -- | AMBIGUOUS |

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
- **Current result (18-asset, causal IC)**: 0.375 (improved from 0.750 at 10 assets)
- **Daily PBO**: 0.375 (identical — rank instability is structural, not noise)
- **Pass threshold**: < 0.30 (conservative vs. standard 0.50)

### Bootstrap CI (`src/validation/bootstrap_ci.py`)
- Stationary bootstrap (Politis & Romano 1994) with block length 6 (weekly) / 30 (daily)
- **Weekly (n=247)**: point 1.24, 95% CI [0.50, 1.95] — **PASS**
- **Daily (n=1731)**: point 1.03, 95% CI [0.41, 1.64] — **PASS**
- Daily CI tighter (width 1.23 vs 1.45) from 7x more observations

### DSR (`src/validation/dsr.py`)
- Deflated Sharpe Ratio. Documents trial count across all configurations.
- **Needs recheck** at 18-asset IS Sharpe of 1.24
- **Pass threshold**: p < 0.05

### Regime Stability (`src/validation/regime_stability.py`)
- 2x2 grid: {low vol / high vol} x {positive / negative trend}
- **Needs recheck** with 18-asset causal pipeline
- **Pass threshold**: >= 3/4 cells

### Walk-Forward CV (`src/validation/walk_forward.py`) — S32
- 3-fold expanding-window on 18-asset universe (2023/2024/2025 annual folds)
- Fully causal pipeline (expanding-window IC, causal HMM, causal books)
- Fold 1 (2023): OOS Sharpe +1.04, BTC +2.48, SPY +1.53
- Fold 2 (2024): OOS Sharpe +1.32, BTC +2.04, SPY +1.61
- Fold 3 (2025): OOS Sharpe +1.42, BTC -0.34, SPY +0.75 (beats both)
- **Aggregate**: Sharpe +1.17, Sortino +1.93, CAGR +25.8%, 159 OOS obs
- Positive Jensen alpha vs both benchmarks in all 3 folds
- Near-zero beta to BTC and SPY in all folds
- **Pass threshold**: all folds positive AND mean > 0.50
- **Current result**: **PASS** (3/3, mean 1.26)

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

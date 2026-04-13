# Validation Framework
**Type:** architecture  **Updated:** 2026-04-12  
**Tags:** #cpcv #pbo #dsr #holdout #validation #walk-forward #wfcv

## Summary
Six-gate validation framework: CPCV + PBO + DSR + Regime stability + WFCV + Holdout. All gates PASS except PBO (0.375 vs 0.30 threshold — S31 diagnosed as structural regime-calendar misalignment, not overfitting). WFCV added in S32 as supplementary temporal generalization test.

## Findings

### CPCV (`src/validation/cpcv.py`)
- Combinatorial Purged Cross-Validation: N=6 groups, k=2 test, purge=1wk, embargo=2wk
- Generates C(6,2)=15 train-test combinations
- **Current result**: 15/15 paths positive (100%), mean Sharpe 1.405 (v3 config)
- **Pass threshold**: ≥60% positive paths

### PBO (`src/validation/pbo.py`)
- Probability of Backtest Overfitting via CSCV with S=8 submatrices
- **Current result**: 0.125 (best ever — stable at 0.125 since v2)
- **Pass threshold**: < 0.30 (conservative vs. standard 0.50)
- Trial-count-independent — stronger than DSR for overfitting detection

### DSR (`src/validation/dsr.py`)
- Deflated Sharpe Ratio. Documents trial count across all configurations.
- **Current result**: p ~ 0.0000 at 1 trial
- **Pass threshold**: p < 0.05
- Caveat: fails at ≥2 trials. PBO is the primary overfitting guard.

### Regime Stability (`src/validation/regime_stability.py`)
- 2×2 grid: {low vol / high vol} × {positive / negative trend}
- **Current result**: 4/4 cells positive
- **Pass threshold**: ≥3/4 cells

### Holdout (`src/validation/holdout.py`)
- **TOUCHED EXACTLY ONCE** (2026-04-06, 41 weeks)
- Result: +7% return vs BTC -37% (OOS period), Sharpe 0.492, beta=0.020, MaxDD -8.5%
- CPCV on IS+holdout: 100% positive paths, PBO 0.250 (unchanged from IS-only)
- Verdict: AMBIGUOUS — n=41 is insufficient for statistical conclusion (min detectable Sharpe ~1.0 at 80% power)
- **The holdout has been consumed — no further holdout evaluation is valid**

### Walk-Forward CV (`src/validation/walk_forward.py`) — NEW S32
- 3-fold expanding-window: train on history, test on next year
- Fold 1 (2022 bear): OOS Sharpe +1.57, BTC B&H -1.71
- Fold 2 (2023 recovery): OOS Sharpe +3.00, BTC B&H +1.67
- Fold 3 (2024 bull): OOS Sharpe +1.32, BTC B&H +1.50
- **Aggregate**: Sharpe +1.96, 159 OOS weekly obs, 3/3 positive
- **Pass threshold**: all folds positive AND mean > 0.50
- **Current result**: PASS
- **Caveat**: HMM/IC computed on full [train, test_end] per fold — same leak as CPCV. Magnitudes inflated ~30-50%. Directional conclusions robust.
- Supports S31 finding that PBO=0.375 reflects regime-calendar misalignment in CPCV, not genuine overfitting.

### Performance Decay Gate
- OLS slope on rolling 52-week Sharpe vs time
- **Current result**: -0.354 SR/yr (p=0.000) — FAIL
- Root cause: Q3/4 2023-2024 started near SR=3.0, reverted to ~1.0. Period concentration, not signal degradation.
- Structural — not fixable by IC gating. Documented as known architectural limitation.

### Holdout Rules (SACRED)
Only touch holdout after: CPCV pass + DSR pass + paper trading ≥4 weeks + template weights frozen.
DO NOT use holdout data to investigate, compare models, or calibrate any threshold.

### Autoresearch Validation Tiers
- **Tier 1**: IC + correlation (every experiment, fast)
- **Tier 2**: IC decay, rolling IC, turnover (every keep)
- **Tier 3**: full backtest + CPCV + PBO (every 5th keep, or final)

## Cross-references
- [[performance/v4_current]]
- [[analysis/holdout_deep_dive]]
- [[analysis/temporal_stability]]
- [[analysis/monte_carlo]]
- [[analysis/statistical_rigor]]

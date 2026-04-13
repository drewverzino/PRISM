# Session 32 — Walk-Forward CV, IC Leakage Fix, and Universe Expansion

**Date:** 2026-04-12/13
**Branch:** `feat/v4-architecture`
**Objective:** Implement WFCV, fix IC weight lookahead, expand universe via
per-asset IC screening.

## Key Results

1. **IC leakage fix:** Static full-period IC weights inflated IS Sharpe by 38%.
   Switched to causal expanding-window IC as daily mode default.
2. **18-asset selective expansion:** Per-asset IC screening found 18-asset sweet
   spot (10 Phase 1 + 8 Phase 2). IS Sharpe 1.04 -> 1.24, PBO 0.750 -> 0.375.
3. **WFCV PASS:** 3/3 folds positive (2023/2024/2025), mean Sharpe 1.26.
   2025 fold strongest: Sharpe +1.42, beating both BTC (-0.34) and SPY (+0.75).
4. **IC shrinkage harmful:** Any lambda > 0 destroys edge. IC routing IS the alpha.
5. **Macro signals neutral:** Copper/gold + credit spread at 0.05 weight — no impact.
6. **Daily CPCV:** 100% positive paths, PBO 0.375 (same as weekly).
7. **Bootstrap CI:** Weekly [0.50, 1.95], daily [0.41, 1.64] — both PASS.

## Final State (18-asset, causal IC)

| Metric | Value |
|--------|-------|
| IS Sharpe | 1.24 |
| IS CAGR | 24.3% |
| IS Max DD | -8.0% |
| CPCV mean | 1.24 (15/15 positive) |
| Daily CPCV mean | 1.00 (15/15 positive) |
| PBO (weekly + daily) | 0.375 |
| WFCV mean (2023-2025) | 1.26 (3/3 positive) |
| Bootstrap 95% CI lower | 0.50 (weekly), 0.41 (daily) |

## Phase 2 Universe Expansion

Per-asset IC screening across 15 Phase 2 candidates:

| Rank | Asset | TF IC | CT IC | FC IC | Total |
|------|-------|-------|-------|-------|-------|
| 1 | BCH | -0.04 | +0.13 | +0.12 | 0.25 |
| 2 | UNI | -0.13 | +0.13 | +0.10 | 0.22 |
| 3 | NEAR | +0.08 | +0.11 | +0.02 | 0.21 |
| 4 | RUNE | +0.07 | +0.13 | -0.11 | 0.20 |
| 5 | ICP | +0.02 | +0.06 | +0.09 | 0.17 |
| 6 | AAVE | -0.04 | +0.15 | +0.00 | 0.15 |
| 7 | FIL | -0.02 | +0.10 | +0.03 | 0.13 |
| 8 | INJ | +0.03 | +0.07 | -0.01 | 0.10 |

Progressive expansion: 10 (1.04) -> 13 (0.25) -> 15 (1.03) -> **18 (1.24)** -> 20 (0.79) -> 25 (0.54).

## Ablation Results

| Config | Sharpe | CPCV mean | PBO |
|--------|--------|-----------|-----|
| Baseline (no shrinkage, no macro) | 1.04 | 1.10 | 0.750 |
| Shrinkage only (lambda=0.20) | 0.33 | 0.37 | 0.750 |
| Macro only | 1.04 | 1.10 | 0.750 |
| Shrinkage lambda=0.05 | 0.24 | 0.27 | 0.750 |

## WFCV Per-Fold (2023/2024/2025)

| Fold | Period | Sharpe | Sortino | Calmar | CAGR | BTC B&H | SPY B&H |
|------|--------|--------|---------|--------|------|---------|---------|
| 1 | 2023 | +1.04 | +1.95 | +2.68 | +32.2% | +2.48 | +1.53 |
| 2 | 2024 | +1.32 | +2.13 | +2.21 | +24.2% | +2.04 | +1.61 |
| 3 | 2025 | +1.42 | +1.93 | +3.65 | +21.1% | -0.34 | +0.75 |

## Infrastructure Delivered

- `src/validation/walk_forward.py` — WFCV with full active mgmt metrics + SPY
- `src/validation/bootstrap_ci.py` — daily support via `periods_per_year`
- `src/validation/cpcv.py` — daily support via `periods_per_year`
- `src/data/fetchers/kraken.py` — KrakenFuturesFetcher for Phase 2 data
- `src/portfolio/combiner.py` — `shrinkage_lambda` param, raw IC preservation
- `src/portfolio/pipeline_v4.py` — `ic_shrinkage_lambda`, `ic_weights_override`, `blended_posterior_override`
- `src/signals/books/tf.py` — copper/gold + credit spread macro signals
- `scripts/s32_walk_forward.py`, `s32_daily_cpcv.py`, `s32_ablation.py`, `s32_phase2_ic_screen.py`
- 27+ tests across walk_forward, combiner, pipeline, cpcv

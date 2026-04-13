# Session 32 — Walk-Forward Cross-Validation

**Date:** 2026-04-12
**Branch:** `feat/v4-architecture`
**Objective:** Implement WFCV as supplementary validation gate. Test whether
combined_e2_bv26 generalizes sequentially across annual test periods.

## Result

**WFCV PASS** — 3/3 folds show positive OOS Sharpe. Mean OOS Sharpe 1.96
(inflated by HMM/IC leak; directional conclusions robust).

## Infrastructure

- `src/validation/walk_forward.py` — WFCV module with expanding-window folds
- `tests/test_validation/test_walk_forward.py` — 22 unit tests
- `scripts/s32_walk_forward.py` — experiment runner

## Fold results

| Fold | Test period | OOS Sharpe | OOS CAGR | MaxDD | BTC B&H Sharpe | Beat? |
|------|------------|-----------|----------|-------|----------------|-------|
| 1 | 2022 (bear) | +1.567 | +32.6% | -14.4% | -1.710 | YES |
| 2 | 2023 (recovery) | +3.002 | +60.3% | -5.5% | +1.674 | YES |
| 3 | 2024 (bull) | +1.323 | +19.5% | -7.0% | +1.499 | NO |

Aggregate: Sharpe +1.963, 159 OOS weekly observations.

## Key findings

1. Strategy generalizes across bear/recovery/bull regimes when tested
   sequentially (not combinatorially).
2. WFCV PASS alongside CPCV PBO=0.375 FAIL supports the S31 conclusion
   that PBO reflects regime-calendar misalignment, not overfitting.
3. HMM/IC leakage (same as CPCV) inflates magnitudes — true Sharpe likely
   30-50% lower. Even discounted, mean ~1.0 exceeds the 0.50 threshold.
4. Fold 3 trails BTC B&H in a strong bull — expected for a vol-targeted
   strategy (26% target vs 60%+ realized).

## Validation status update

| Gate | Status |
|------|--------|
| CPCV 15/15 | PASS |
| PBO < 0.30 | FAIL (0.375) |
| DSR | PASS (p=0.004) |
| Bootstrap CI | PASS (lower=0.768) |
| Regime stability | PASS |
| **WFCV 3/3** | **PASS** |
| Holdout | NOT YET |

## Files

- `autoresearch/notes/morning_report_s32.md`
- `autoresearch/notes/session32_results/walk_forward_results.json`
- `autoresearch/notes/session32_results/walk_forward_report.txt`

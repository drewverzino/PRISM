# Temporal Stability Analysis
**Type:** analysis  **Updated:** 2026-04-07  
**Tags:** #temporal #stability #walk-forward #structural-break

## Summary
======================================================================== | PRISM TEMPORAL STABILITY & WALK-FORWARD REPORT

## Full Output

```
========================================================================
PRISM TEMPORAL STABILITY & WALK-FORWARD REPORT
Generated : 2026-04-07T02:53:38 UTC
IS Period : 2022-04-11 -> 2025-03-03
N obs     : 152 weekly periods
Full-period: Sharpe 1.638 | CAGR 36.9% | MaxDD -14.7%
========================================================================

────────────────────────────────────────────────────────────────────────
1. ROLLING SHARPE
────────────────────────────────────────────────────────────────────────
  26-week window:
    % periods SR > 0 : 96.1%
    % periods SR > 1 : 66.1%
    Mean rolling SR  : 1.702
    Worst rolling SR : -0.424  (2023-07-24)
    Best rolling SR  : 3.726

  52-week window:
    % periods SR > 0 : 100.0%
    % periods SR > 1 : 72.3%
    Mean rolling SR  : 1.614
    Worst rolling SR : 0.539  (2023-05-29)
    Best rolling SR  : 2.981

────────────────────────────────────────────────────────────────────────
2. SUBSAMPLE STABILITY
────────────────────────────────────────────────────────────────────────
  H1 Sharpe: +1.214  95%CI [-0.46, +3.02]
  H2 Sharpe: +2.023  95%CI [+0.42, +3.75]
  CI overlap: True  (NOT statistically different at 95%)

  H1/2      SR=+1.214 [-0.46,+3.02]  CAGR=+24.8%  MaxDD=-14.7%  Calmar=1.69  n=76wks
  H2/2      SR=+2.023 [+0.42,+3.75]  CAGR=+50.2%  MaxDD=-10.5%  Calmar=4.76  n=76wks
  T1/3      SR=+2.014 [+0.36,+3.42]  CAGR=+37.3%  MaxDD=-6.1%  Calmar=6.07  n=50wks
  T2/3      SR=+1.663 [-0.35,+4.26]  CAGR=+41.7%  MaxDD=-12.1%  Calmar=3.45  n=51wks
  T3/3      SR=+1.338 [-0.59,+3.43]  CAGR=+31.9%  MaxDD=-10.5%  Calmar=3.03  n=51wks
  Q1/4      SR=+2.547 [+0.52,+4.29]  CAGR=+28.3%  MaxDD=-2.3%  Calmar=12.42  n=38wks
  Q2/4      SR=+0.804 [-1.41,+3.29]  CAGR=+21.3%  MaxDD=-14.7%  Calmar=1.45  n=38wks
  Q3/4      SR=+2.973 [+1.26,+4.54]  CAGR=+82.6%  MaxDD=-3.0%  Calmar=27.64  n=38wks
  Q4/4      SR=+1.065 [-1.13,+3.88]  CAGR=+23.5%  MaxDD=-10.5%  Calmar=2.23  n=38wks

────────────────────────────────────────────────────────────────────────
3. WALK-FORWARD OOS  (return-series splits, fixed parameters)
────────────────────────────────────────────────────────────────────────
  N folds              : 7  (13-wk folds, min 52-wk training)
  Total OOS weeks      : 91
  % folds SR > 0       : 86%
  Mean per-fold SR     : 1.618
  Cumulative OOS SR    : 1.359

  Per-fold detail (note: 13-obs SR has SE≈2 — individual folds are very noisy):
    Fold  1: 2023-04-10->2023-07-03  IS_SR=+2.03  OOS_SR=-0.74  OOS_CAGR=-18.8%
    Fold  2: 2023-07-10->2023-10-02  IS_SR=+1.12  OOS_SR=+2.04  OOS_CAGR=+39.9%
    Fold  3: 2023-10-09->2024-01-01  IS_SR=+1.26  OOS_SR=+3.20  OOS_CAGR=+105.1%
    Fold  4: 2024-01-08->2024-04-01  IS_SR=+1.59  OOS_SR=+3.22  OOS_CAGR=+54.5%
    Fold  5: 2024-04-08->2024-07-01  IS_SR=+1.74  OOS_SR=+2.00  OOS_CAGR=+62.3%
    Fold  6: 2024-07-08->2024-09-30  IS_SR=+1.78  OOS_SR=+1.43  OOS_CAGR=+27.0%
    Fold  7: 2024-10-07->2024-12-30  IS_SR=+1.75  OOS_SR=+0.16  OOS_CAGR=+4.6%

───────────────────
```

## Cross-references
- [[performance/v4_current]]
- [[architecture/validation_framework]]
## From: project_temporal_stability.md

Script: `analysis/temporal_stability/run_temporal_stability.py`
Data: 152 weekly IS returns, 2022-04-11 to 2025-03-03. Full-period: Sharpe 1.638, CAGR 36.9%, MaxDD -14.7%.

**Why:** Required adversarial validation before paper-trading evaluation. Tests whether IS Sharpe is temporally concentrated or structurally fragile.
**How to apply:** When interpreting any performance number, apply the Q3/4 concentration caveat and Fold-7 deceleration caveat before citing IS headline.

## Test results (all PASS)

| Test | Key Stat | Critical / Threshold | Result |
|------|----------|---------------------|--------|
| Rolling Sharpe 52w | 100% windows SR>0; worst 0.539 (2023-05-29) | SR>0 | PASS |
| Rolling Sharpe 26w | 96.1% SR>0; worst -0.424 (2023-07-24) | SR>0 most periods | PASS |
| Subsample halves | H1=+1.21, H2=+2.03; CIs overlap (not stat. diff.) | All positive | PASS |
| Subsample thirds | T1=+2.01, T2=+1.66, T3=+1.34 | All positive | PASS |
| Subsample quarters | Q1=+2.55, Q2=+0.80, Q3=+2.97, Q4=+1.07 | All positive | PASS |
| Walk-forward OOS | 6/7 folds positive; cumul. OOS SR=1.359; mean fold SR=1.618 | ≥50% positive | PASS |
| CUSUM scaled max | 0.468 (peak 2023-10-16) | 5% crit=1.36, 1% crit=1.63 | PASS |
| Chow SupF (Q-A) | 0.876 at 2023-10-23 | Andrews 5% crit=8.68 | PASS |
| Decay OLS slope | -0.080 SR/yr, p=0.568, R²=0.003 | p<0.05 | PASS |
| Decay half-life | 1,166 weeks (22.4 years) | — | PASS |
| Drawdown events | 13 events (>0.5%); all recovered; max recovery 28wk | All recover | PASS |
| Seasonality months | KW H=10.57, p=0.480 | p<0.05 | PASS |
| Seasonality quarters | KW H=0.46, p=0.928 | p<0.05 | PASS |

## Walk-forward fold detail (13-week folds, expanding window from 52-wk min)

| Fold | OOS Period | IS SR | OOS SR | OOS CAGR |
|------|-----------|-------|--------|----------|
| 1 | 2023-04-10→2023-07-03 | +2.03 | -0.74 | -18.8% |
| 2 | 2023-07-10→2023-10-02 | +1.12 | +2.04 | +39.9% |
| 3 | 2023-10-09→2024-01-01 | +1.26 | +3.20 | +105.1% |
| 4 | 2024-01-08→2024-04-01 | +1.59 | +3.22 | +54.5% |
| 5 | 2024-04-08→2024-07-01 | +1.74 | +2.00 | +62.3% |
| 6 | 2024-07-08→2024-09-30 | +1.78 | +1.43 | +27.0% |
| 7 | 2024-10-07→2024-12-30 | +1.75 | +0.16 | +4.6% |

Note: individual 13-obs fold SRs have SE≈2 (very noisy). Use cumulative OOS SR and % positive as the signal.

## Drawdown events (all recovered)

- 13 events with depth >0.5%
- Worst: peak 2023-01-23 → trough 2023-04-17 (-14.7%) → recovery 2023-10-30
- Max peak-to-trough: 12 weeks | Max trough-to-recovery: 28 weeks
- Avg depth: -3.5% | Avg peak-to-trough: 3.9 weeks | Avg trough-to-recovery: 5.2 weeks

## Flags

**Q3/4 concentration (primary):** Mid-2023 to mid-2024 quarter is the exceptional sub-period
(SR=2.97, CAGR=82.6%). This regime dominated IS performance. If this window had been
average (SR=1.3), the full-period IS SR would be materially lower. Not an overfitting issue
(structural breaks don't trigger, CUSUM stable) — a favorable regime concentration.

**Fold-7 deceleration (leading indicator):** Q4 2024 OOS SR dropped to +0.16 vs +1.43 to +3.22
for folds 2–6. This is the most recent data and the most predictive of near-term live performance.
Monitor paper trading Jan–Mar 2025 closely. If paper trading SR consistently below 0.5, revisit.

## Seasonality (n=3/month — descriptive only)

Best months: Jan (+9.46%), Oct (+5.42%), Jul (+3.45%) — all 100% positive.
Worst month: Dec (-0.84%, 33% positive).
No statistical significance at n=3. Do not trade seasonal patterns.

## Files

- analysis/temporal_stability/run_temporal_stability.py (script)
- analysis/temporal_stability/charts/ (7 PNG charts, DPI=200)
- analysis/temporal_stability/data/ (6 CSV data files)
- analysis/temporal_stability/temporal_stability_report.txt (full text report)
- analysis/temporal_stability/data/_weekly_returns_cache.parquet (pipeline output cache)

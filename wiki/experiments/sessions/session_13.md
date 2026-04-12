# Implementation Session 13 -- v4 Architecture Steps 9 & 10
**Type:** experiments  **Updated:** 2026-04-08  
**Tags:** #session #v4 #implementation #step9 #step10 #cli #backtest

## Summary
Steps 9 and 10 complete. CLI wired for v4 commands. IS backtest comparison run:
v3 Sharpe=1.421, v4 Sharpe=0.329 (day-0 baseline, expected gap --- v3 has 7 sessions
of autoresearch, v4 uses uniform IC weights). 855 tests passing.

Branch: `feat/v4-architecture`.

---

## Step 9 -- CLI wiring

### `src/cli.py` (modified)

**New subcommands:**

| Command | Description |
|---------|-------------|
| `signals run-book --book tf/ct/fc` | Run a single v4 book (extended choices) |
| `signals ic-report --book tf/ct/fc` | IC report for v4 books |
| `portfolio backtest-v4` | IS backtest using TF/CT/FC pipeline |
| `portfolio compare` | Side-by-side v3 vs v4 IS comparison |

**Bug fix:** `_run_pipeline()` referenced `bocpd_changepoint_prob` (nonexistent).
Fixed to `compute_bocpd()` from `src.regime.bocpd`.

**New helpers:**
- `_run_pipeline_v4()` -- mirrors `_run_pipeline()` for TF/CT/FC books; uses
  `blend_v4()` + `compute_net_forecast_v4()` + uniform IC weights; BOCPD pi_t
  from `compute_bocpd(BTC_returns)`.
- `_compute_backtest_metrics(weekly_rets)` -- shared metric computation (CAGR,
  Sharpe, max DD, Calmar, total return) to avoid repeating the math in each handler.
- `_handle_portfolio_backtest_v4()` -- single-pipeline v4 IS backtest output.
- `_handle_portfolio_compare()` -- runs both pipelines sequentially, prints
  a side-by-side comparison table with deltas.

---

## Step 10 -- IS Backtest Comparison

**Period:** 321 weeks, BTC/ETH/SOL/AVAX/LINK, costs included, 15% vol target.
**WARNING:** All IS numbers. Not predictive of live performance.

### Results

| Metric | v3 (TFL/TFS/CTL/CTS) | v4 (TF/CT/FC) | Delta |
|--------|---------------------|----------------|-------|
| CAGR | +25.1% | +2.6% | -22.5% |
| Sharpe | 1.421 | 0.329 | -1.09 |
| Max DD | -13.5% | -17.0% | -3.5% |
| Calmar | 1.85 | 0.15 | -1.70 |
| Total return | +296.4% | +17.0% | -279.5% |

### Interpretation (Rule 3 checklist applied)

**Lookahead:** None identified. Both pipelines use identical data and window alignment.
**Survivorship:** Same 5-asset universe throughout.
**Overfitting flags:** v3 Sharpe=1.421 is within the "possible but scrutinize" range
(< 3.5 threshold). Has 7 sessions of autoresearch history. v4 is underfitted, not overfit.

**Why the gap is expected:**

1. **Uniform IC weights (1/3 each):** v4 IC weights have never been estimated. The
   James-Stein module exists but runs once at the start with uniform priors. All
   within-book differentiation comes from the scalar matrix M alone.

2. **Brand-new books -- day-0 baseline:** v3 had ~100 experiments across sessions 1-7
   selecting features and tuning IC windows. v4's TF/CT/FC books have had zero
   autoresearch. The expected IS baseline for a new book family is near-zero.

3. **TF book = TFL + TFS merged:** The long+short signals partially cancel on ambiguous
   trend days. v3's 4/4 confirmation gate on TFS prevented short signals from firing
   in choppy/trending periods. v4 replaces this with IC weighting -- which will require
   historical IC data to learn the same selectivity.

4. **EWMA standardization:** `ts_standardize()` adapts to recent levels with half-life
   ~87 days. In persistent trends, z-scores decay toward zero -- the signal is correct
   in direction but attenuated in magnitude compared to raw returns used in v3.

### Path forward

The correct benchmark is **v4-after-autoresearch vs v3-at-session-7**. The v4
architecture is designed for better OOS robustness (fewer parameters, IC-driven
weights, BOCPD stress detection) -- it should be evaluated after the autoresearch
cycle fills in the IC weight estimates.

Next: run autoresearch on TF/CT/FC books to find feature combinations with
empirically validated IC. The v4 architecture will then have IC-estimated weights
instead of uniform 1/3.

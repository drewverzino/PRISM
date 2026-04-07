# Benchmark Validation Suite — Design Spec

**Date:** 2026-04-06
**Purpose:** Add a full institutional-grade active portfolio management benchmark
suite to PRISM's validation infrastructure, comparing PRISM against BTC buy-and-hold
and SPY buy-and-hold across 40+ metrics.

**Integration points:** CLI `validate benchmark` subcommand + autoresearch Tier 3
evaluator + `validate full` terminal step.

**Gate policy:** All benchmark metrics are diagnostic (reported, never blocking).
Existing hard gates (CPCV/PBO/DSR/regime) remain the gatekeepers.

---

## Architecture

```
src/validation/benchmarks.py    <-- NEW: reusable benchmark module
        |
        +-- src/cli.py              (validate benchmark subcommand)
        +-- autoresearch/evaluate_portfolio.py  (Tier 3 enhancement)
        +-- analysis/active_management/run_analysis.py  (refactored to use module)
```

The benchmark module is a **pure computation layer**: it accepts PRISM weekly returns
and rebalance dates, loads benchmark data, computes all metrics, and returns structured
results. It does NOT run the signal pipeline — callers pass in returns.

---

## Component 1: `src/validation/benchmarks.py`

### Public API

```python
def load_btc_benchmark(
    rebalance_dates: pd.DatetimeIndex,
    db_path: Path | None = None,
) -> pd.Series:
    """Load BTC B&H weekly returns aligned to PRISM rebalance dates.

    Sources BTC close from prism.db ohlcv_spot table.
    Returns pd.Series with same index as rebalance_dates[:-1].
    """

def load_spy_benchmark(
    rebalance_dates: pd.DatetimeIndex,
) -> pd.Series:
    """Load SPY B&H weekly returns aligned to PRISM rebalance dates.

    Sources SPY close from yfinance (cached per session).
    Returns pd.Series with same index as rebalance_dates[:-1].
    """

def compute_strategy_metrics(
    returns: pd.Series,
    rf_annual: float = 0.05,
) -> dict[str, float]:
    """Compute standalone risk-return metrics for a single return series.

    Returns dict with 27 keys:
    - N Weeks, Total Return, CAGR, Ann Vol
    - Sharpe Ratio, Sortino Ratio, Calmar Ratio
    - Max Drawdown, Max DD Duration (wks), Time to Recovery (wks)
    - % Positive Weeks, % Positive Months
    - Best Week, Worst Week, Best Month, Worst Month
    - Skewness, Excess Kurtosis
    - VaR 95% (weekly), VaR 99% (weekly)
    - CVaR 95% (weekly), CVaR 99% (weekly)
    - Omega Ratio, Tail Ratio
    - Ulcer Index, Pain Index, Gain-to-Pain Ratio
    """

def compute_active_metrics(
    returns: pd.Series,
    benchmark: pd.Series,
    benchmark_label: str,
    rf_annual: float = 0.05,
) -> dict[str, float]:
    """Compute active management metrics vs one benchmark.

    Returns dict with 11 keys (each prefixed with benchmark_label):
    - Information Ratio
    - Tracking Error (annualized)
    - Jensen Alpha (annualized)
    - Beta
    - R-squared
    - Alpha t-stat, Alpha p-value
    - Treynor Ratio
    - Up Capture, Down Capture, Capture Ratio
    """

def compute_full_benchmark_report(
    prism_returns: pd.Series,
    btc_returns: pd.Series,
    spy_returns: pd.Series,
    rf_annual: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Compute the full metric suite for all 3 strategies.

    Returns:
        {
            "PRISM": {standalone metrics + active vs BTC + active vs SPY},
            "BTC B&H": {standalone metrics},
            "SPY B&H": {standalone metrics},
        }
    """

def compute_drawdown_episodes(
    returns: pd.Series,
    label: str,
    threshold: float = 0.001,
) -> pd.DataFrame:
    """Compute all drawdown episodes for a return series.

    Returns DataFrame with columns:
    Strategy, Start, Trough, End, Max Depth, Duration (wks), Recovered
    """

def format_benchmark_table(
    report: dict[str, dict[str, float]],
) -> str:
    """Render the full benchmark report as a formatted console table.

    Three columns: PRISM | BTC B&H | SPY B&H
    Sections:
    1. Risk-Return Metrics (25 rows)
    2. Active Management vs BTC (11 rows)
    3. Active Management vs SPY (11 rows)

    Returns a multi-line string ready for print().
    """

def format_compact_summary(
    report: dict[str, dict[str, float]],
) -> str:
    """Render a compact 1-page summary for quick scanning.

    Key metrics only: Sharpe, CAGR, MaxDD, Alpha (BTC/SPY), IR (BTC/SPY),
    Beta (BTC/SPY), Up/Down Capture (BTC/SPY).
    ~15 rows. Used in Tier 3 output block.
    """
```

### Internal helpers (extracted from analysis/active_management/run_analysis.py)

All metric computation functions are extracted verbatim:
- `_cagr()`, `_max_drawdown()`, `_max_dd_duration()`, `_time_to_recovery()`
- `_sortino()`, `_calmar()`, `_omega()`, `_tail_ratio()`
- `_ulcer_index()`, `_pain_index()`, `_gain_to_pain()`
- `_capm_regression()` — OLS regression for alpha/beta/R²/t-stat
- `_align_returns()` — aligns daily close to weekly rebalance dates

### Benchmark data loading

- **BTC:** Query `ohlcv_spot` from `prism.db` (same as existing analysis script).
  Uses `DataStore` for consistency. Falls back gracefully if DB unavailable.
- **SPY:** `yfinance.download("SPY", ...)`. Session-cached (download once per run).
  Falls back to empty Series with warning if download fails (network issues).

### Risk-free rate

Default `rf_annual = 0.05` (5%, matching existing analysis). All excess return
calculations use weekly-compounded rf: `rf_weekly = (1 + rf_annual)^(1/52) - 1`.

---

## Component 2: CLI `validate benchmark` subcommand

### Handler: `_handle_validate_benchmark(args)`

1. Load data via `FeatureStore` (existing pattern from other validate handlers)
2. Run `_run_pipeline(fs, symbols)` to get PRISM weekly returns and rebalance dates
3. Call `load_btc_benchmark()` and `load_spy_benchmark()`
4. Call `compute_full_benchmark_report()`
5. Print `format_benchmark_table()` to stdout
6. Print drawdown episodes table for PRISM
7. Return (no pass/fail — diagnostic only)

### CLI arguments

```
python -m src validate benchmark [--start DATE] [--end DATE] [--rf FLOAT]
```

- `--start`, `--end`: Override default IS period (default: full available data)
- `--rf`: Risk-free rate (default: 0.05)

---

## Component 3: Tier 3 evaluator enhancement

### Changes to `autoresearch/evaluate_portfolio.py`

After the existing IS backtest metrics are computed (line ~250), add:

```python
# Benchmark comparison (diagnostic, not gated)
from src.validation.benchmarks import (
    load_btc_benchmark, load_spy_benchmark,
    compute_full_benchmark_report, format_compact_summary,
)

btc_bench = load_btc_benchmark(rebalance_dates, DB_PATH)
spy_bench = load_spy_benchmark(rebalance_dates)
bench_report = compute_full_benchmark_report(prism_returns, btc_bench, spy_bench)
```

Add to the `--- AUTORESEARCH TIER3 ---` output block:
- `alpha_vs_btc`: Jensen alpha (annualized) vs BTC
- `alpha_vs_spy`: Jensen alpha (annualized) vs SPY
- `ir_vs_btc`: Information Ratio vs BTC
- `ir_vs_spy`: Information Ratio vs SPY
- `beta_to_btc`: CAPM beta to BTC
- `beta_to_spy`: CAPM beta to SPY
- `up_capture_btc`, `down_capture_btc`
- `up_capture_spy`, `down_capture_spy`
- `btc_sharpe`: BTC B&H Sharpe over same period (for comparison)
- `spy_sharpe`: SPY B&H Sharpe over same period

Print `format_compact_summary()` after the main Tier 3 block.

Add all benchmark metrics to `results_detail.jsonl` entry for historical tracking.

---

## Component 4: `validate full` integration

### Changes to `_handle_validate_full(args)` in `src/cli.py`

After the existing sequential gates (CPCV → PBO → DSR → Regime Grid), add:

```python
# Final step: benchmark comparison (always runs, never blocks)
print("\n═══ Benchmark Comparison (diagnostic) ═══")
# ... call benchmark module ...
```

This runs regardless of whether prior gates passed or failed, since it's
diagnostic information useful for understanding ANY result.

---

## Component 5: Refactor `analysis/active_management/run_analysis.py`

Replace inline metric functions with imports from `src/validation/benchmarks.py`.
The analysis script retains:
- Pipeline execution (section 2)
- Chart generation (all matplotlib code)
- CSV/report file writing
- Period slicing logic (IS/Holdout/Paper/Year-by-year)

Metric computation delegates to the shared module.

---

## Metric Reference Table

### Standalone Metrics (computed for PRISM, BTC B&H, SPY B&H)

| # | Metric | Formula | Unit |
|---|--------|---------|------|
| 1 | N Weeks | len(returns) | count |
| 2 | Total Return | prod(1+r) - 1 | fraction |
| 3 | CAGR | (1+total)^(1/years) - 1 | fraction |
| 4 | Ann Vol | std(r) × sqrt(52) | fraction |
| 5 | Sharpe Ratio | (CAGR - rf) / vol | ratio |
| 6 | Sortino Ratio | (CAGR - rf) / downside_vol | ratio |
| 7 | Calmar Ratio | CAGR / |MaxDD| | ratio |
| 8 | Max Drawdown | min(eq/cummax - 1) | fraction |
| 9 | Max DD Duration | longest streak below HWM | weeks |
| 10 | Time to Recovery | longest peak-to-recovery | weeks |
| 11 | % Positive Weeks | mean(r > 0) | fraction |
| 12 | % Positive Months | mean(monthly_r > 0) | fraction |
| 13 | Best Week | max(r) | fraction |
| 14 | Worst Week | min(r) | fraction |
| 15 | Best Month | max(monthly_r) | fraction |
| 16 | Worst Month | min(monthly_r) | fraction |
| 17 | Skewness | skew(r) | unitless |
| 18 | Excess Kurtosis | kurtosis(r) | unitless |
| 19 | VaR 95% | percentile(r, 5) | fraction |
| 20 | VaR 99% | percentile(r, 1) | fraction |
| 21 | CVaR 95% | mean(r | r <= VaR95) | fraction |
| 22 | CVaR 99% | mean(r | r <= VaR99) | fraction |
| 23 | Omega Ratio | sum(gains) / sum(losses) | ratio |
| 24 | Tail Ratio | |p95| / |p5| | ratio |
| 25 | Ulcer Index | sqrt(mean(dd²)) | fraction |
| 26 | Pain Index | mean(dd) | fraction |
| 27 | Gain-to-Pain | sum(pos_r) / |sum(neg_r)| | ratio |

### Active Management Metrics (PRISM vs each benchmark)

| # | Metric | Formula | Unit |
|---|--------|---------|------|
| 28 | Information Ratio | mean(active) × 52 / TE | ratio |
| 29 | Tracking Error | std(active) × sqrt(52) | fraction |
| 30 | Jensen Alpha | OLS intercept × 52 | fraction |
| 31 | Beta | OLS slope | unitless |
| 32 | R-squared | r² from CAPM regression | fraction |
| 33 | Alpha t-stat | intercept / SE | unitless |
| 34 | Alpha p-value | p from regression | fraction |
| 35 | Treynor Ratio | (CAGR - rf) / |beta| | ratio |
| 36 | Up Capture | mean(r|bench>0) / mean(bench|bench>0) | ratio |
| 37 | Down Capture | mean(r|bench<0) / mean(bench|bench<0) | ratio |
| 38 | Capture Ratio | up_capture / down_capture | ratio |

**Total: 27 standalone × 3 strategies + 11 active × 2 benchmarks = 103 metric values per run.**

---

## Output Format

### Console table (full)

```
══════════════════════════════════════════════════════════════════════
  PRISM Benchmark Comparison — Active Portfolio Management Suite
  Period: 2022-04-11 to 2026-03-30 (208 weeks)
  Risk-free rate: 5.00% annual
══════════════════════════════════════════════════════════════════════

  Risk-Return Metrics            PRISM      BTC B&H    SPY B&H
  ─────────────────────────────  ─────────  ─────────  ─────────
  Total Return                    +128.8%    +68.7%     +52.1%
  CAGR                            +23.0%    +14.1%     +11.2%
  Ann Vol                          18.7%     62.3%      16.1%
  Sharpe Ratio                      1.20      0.51       0.39
  Sortino Ratio                     1.72      0.68       0.52
  ...

  Active Management vs BTC       PRISM
  ─────────────────────────────  ─────────
  Information Ratio                 0.48
  Tracking Error                   54.2%
  Jensen Alpha (ann)              +18.9%
  Beta to BTC                       0.02
  ...

  Active Management vs SPY       PRISM
  ─────────────────────────────  ─────────
  Information Ratio                 0.62
  ...
```

### Tier 3 compact summary (appended to autoresearch block)

```
--- BENCHMARK SUMMARY ---
btc_sharpe: 0.510
spy_sharpe: 0.390
alpha_vs_btc: 0.189
alpha_vs_spy: 0.142
ir_vs_btc: 0.480
ir_vs_spy: 0.620
beta_to_btc: 0.020
beta_to_spy: 0.150
up_capture_btc: 0.227
down_capture_btc: 0.192
up_capture_spy: 0.850
down_capture_spy: 0.420
--- END BENCHMARK ---
```

---

## Testing

New test file: `tests/test_benchmarks.py`

1. **test_strategy_metrics** — Feed known return series, verify Sharpe/CAGR/MaxDD
   against hand-calculated values.
2. **test_active_metrics** — Feed PRISM + benchmark series with known alpha/beta,
   verify CAPM regression output.
3. **test_format_table** — Verify table renders without errors, contains expected sections.
4. **test_load_btc_benchmark** — Integration test using actual prism.db.
5. **test_load_spy_fallback** — Verify graceful degradation when yfinance unavailable.
6. **test_drawdown_episodes** — Known drawdown series, verify episode detection.

---

## Implementation Notes

- **No new parameters** — this is infrastructure, not a signal change.
- **No pipeline changes** — benchmark module is a post-hoc analysis layer.
- **Backward compatible** — existing `validate full` behavior unchanged; benchmark
  report is appended as a final diagnostic step.
- **SPY download caching** — yfinance is called once per process; result stored in
  module-level variable to avoid repeated downloads during `validate full` runs.
- **Encoding safety** — all print output uses `errors="replace"` to handle Windows
  console encoding issues (matching existing pattern in analysis scripts).

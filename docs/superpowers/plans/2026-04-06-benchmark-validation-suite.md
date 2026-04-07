# Benchmark Validation Suite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a reusable benchmark comparison module (PRISM vs BTC B&H vs SPY B&H) with 103 active portfolio management metrics, wired into both the CLI validation workflow and the autoresearch Tier 3 evaluator.

**Architecture:** Extract metric computation from `analysis/active_management/run_analysis.py` into `src/validation/benchmarks.py`. Wire this module into the CLI (`validate benchmark` + `validate full`) and the Tier 3 evaluator. The module is a pure computation layer — callers pass in PRISM weekly returns; the module loads benchmark data and computes all metrics.

**Tech Stack:** pandas, numpy, scipy.stats (for CAPM regression), yfinance (SPY data), existing `DataStore` (BTC data from prism.db).

**Spec:** `docs/superpowers/specs/2026-04-06-benchmark-validation-suite-design.md`

---

## File Structure

| Action | File | Responsibility |
|--------|------|---------------|
| Create | `src/validation/benchmarks.py` | All metric helpers, benchmark loaders, report formatters |
| Create | `tests/test_benchmarks.py` | Unit tests for metric functions, loaders, formatters |
| Modify | `src/validation/__init__.py` | Export new public functions |
| Modify | `src/cli.py` | `validate benchmark` subcommand + `validate full` integration |
| Modify | `autoresearch/evaluate_portfolio.py` | Add benchmark summary to Tier 3 output block |

---

### Task 1: Core metric helpers — standalone risk-return metrics

**Files:**
- Create: `src/validation/benchmarks.py`
- Create: `tests/test_benchmarks.py`

- [ ] **Step 1: Write failing tests for standalone metric helpers**

Create `tests/test_benchmarks.py` with tests that use a known return series:

```python
"""Tests for src/validation/benchmarks.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation.benchmarks import compute_strategy_metrics


@pytest.fixture
def known_returns() -> pd.Series:
    """52-week return series with known properties.

    Weekly returns: +1% for 40 weeks, -2% for 12 weeks.
    Total: 0.01*40 + (-0.02)*12 = 0.16 (simple sum).
    """
    rets = [0.01] * 40 + [-0.02] * 12
    idx = pd.date_range("2024-01-05", periods=52, freq="7D")
    return pd.Series(rets, index=idx, name="test")


def test_strategy_metrics_keys(known_returns):
    """compute_strategy_metrics returns all 27 expected keys."""
    m = compute_strategy_metrics(known_returns)
    expected_keys = {
        "N Weeks", "Total Return", "CAGR", "Ann Vol",
        "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio",
        "Max Drawdown", "Max DD Duration (wks)", "Time to Recovery (wks)",
        "% Positive Weeks", "% Positive Months",
        "Best Week", "Worst Week", "Best Month", "Worst Month",
        "Skewness", "Excess Kurtosis",
        "VaR 95% (weekly)", "VaR 99% (weekly)",
        "CVaR 95% (weekly)", "CVaR 99% (weekly)",
        "Omega Ratio", "Tail Ratio",
        "Ulcer Index", "Pain Index", "Gain-to-Pain Ratio",
    }
    assert set(m.keys()) == expected_keys


def test_strategy_metrics_n_weeks(known_returns):
    m = compute_strategy_metrics(known_returns)
    assert m["N Weeks"] == 52


def test_strategy_metrics_positive_weeks(known_returns):
    m = compute_strategy_metrics(known_returns)
    assert abs(m["% Positive Weeks"] - 40 / 52) < 1e-6


def test_strategy_metrics_best_worst(known_returns):
    m = compute_strategy_metrics(known_returns)
    assert abs(m["Best Week"] - 0.01) < 1e-9
    assert abs(m["Worst Week"] - (-0.02)) < 1e-9


def test_strategy_metrics_total_return(known_returns):
    m = compute_strategy_metrics(known_returns)
    expected = float(np.prod(1 + known_returns.values) - 1)
    assert abs(m["Total Return"] - expected) < 1e-6


def test_strategy_metrics_sharpe_positive(known_returns):
    """With 40 up weeks and 12 down weeks, Sharpe should be positive."""
    m = compute_strategy_metrics(known_returns, rf_annual=0.0)
    assert m["Sharpe Ratio"] > 0


def test_strategy_metrics_omega_gt_one(known_returns):
    """Omega > 1 means gains exceed losses (net positive returns)."""
    m = compute_strategy_metrics(known_returns)
    assert m["Omega Ratio"] > 1.0


def test_strategy_metrics_empty():
    """Empty series returns empty dict."""
    empty = pd.Series(dtype=float)
    m = compute_strategy_metrics(empty)
    assert m == {}


def test_strategy_metrics_short_series():
    """Series with < 4 obs returns empty dict."""
    short = pd.Series([0.01, 0.02, -0.01], index=pd.date_range("2024-01-01", periods=3, freq="7D"))
    m = compute_strategy_metrics(short)
    assert m == {}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run pytest tests/test_benchmarks.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.validation.benchmarks'`

- [ ] **Step 3: Implement standalone metric helpers**

Create `src/validation/benchmarks.py`:

```python
"""Benchmark comparison suite for PRISM validation.

Computes the full institutional-grade active portfolio management metric suite:
PRISM vs BTC buy-and-hold vs SPY buy-and-hold across 103 metrics.

All functions are pure computation — callers pass in return series.
This module does NOT run the signal pipeline.

Reference: docs/superpowers/specs/2026-04-06-benchmark-validation-suite-design.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Risk-free rate default
# ---------------------------------------------------------------------------

RF_ANNUAL_DEFAULT: float = 0.05


# ---------------------------------------------------------------------------
# Standalone metric helpers
# ---------------------------------------------------------------------------

def _cagr(returns: pd.Series) -> float:
    n = len(returns)
    if n == 0:
        return 0.0
    years = n * 7 / 365
    total = float(np.prod(1 + returns.values) - 1)
    if (1 + total) <= 0 or years <= 0:
        return 0.0
    return float((1 + total) ** (1 / years) - 1)


def _max_drawdown(returns: pd.Series) -> float:
    if len(returns) == 0:
        return 0.0
    eq = (1 + returns).cumprod()
    return float((eq / eq.cummax() - 1).min())


def _max_dd_duration(returns: pd.Series) -> int:
    eq = (1 + returns).cumprod()
    dd = eq / eq.cummax() - 1
    in_dd = dd < -1e-6
    max_dur = cur_dur = 0
    for v in in_dd:
        if v:
            cur_dur += 1
            max_dur = max(max_dur, cur_dur)
        else:
            cur_dur = 0
    return max_dur


def _time_to_recovery(returns: pd.Series) -> int:
    eq = (1 + returns).cumprod()
    hwm = eq.cummax()
    dd = eq / hwm - 1

    in_dd = False
    peak_idx = 0
    max_recovery = 0

    for i, (d, e, h) in enumerate(zip(dd, eq, hwm)):
        if not in_dd and d < -1e-6:
            in_dd = True
            peak_idx = i
        elif in_dd and e >= h * (1 - 1e-6):
            max_recovery = max(max_recovery, i - peak_idx)
            in_dd = False

    return -1 if in_dd else max_recovery


def _sortino(returns: pd.Series, rf_annual: float = RF_ANNUAL_DEFAULT) -> float:
    rf_w = (1 + rf_annual) ** (1 / 52) - 1
    excess = returns - rf_w
    downside = np.minimum(excess, 0)
    downside_vol = float(np.sqrt(np.mean(downside**2)) * np.sqrt(52))
    ann_ret = _cagr(returns)
    return float((ann_ret - rf_annual) / max(downside_vol, 1e-10))


def _calmar(returns: pd.Series) -> float:
    max_dd = _max_drawdown(returns)
    if max_dd >= 0:
        return float("nan")
    return float(_cagr(returns) / abs(max_dd))


def _omega(returns: pd.Series, threshold: float = 0.0) -> float:
    gains = float((returns[returns > threshold] - threshold).sum())
    losses = float((threshold - returns[returns <= threshold]).sum())
    return float(gains / losses) if losses > 1e-10 else float("inf")


def _tail_ratio(returns: pd.Series) -> float:
    p95 = float(np.percentile(returns, 95))
    p5 = float(np.percentile(returns, 5))
    return float(abs(p95) / abs(p5)) if abs(p5) > 1e-10 else float("inf")


def _ulcer_index(returns: pd.Series) -> float:
    eq = (1 + returns).cumprod()
    dd = eq / eq.cummax() - 1
    return float(np.sqrt(np.mean(dd**2)))


def _pain_index(returns: pd.Series) -> float:
    eq = (1 + returns).cumprod()
    dd = eq / eq.cummax() - 1
    return float(dd.mean())


def _gain_to_pain(returns: pd.Series) -> float:
    gains = float(returns[returns > 0].sum())
    losses = float(abs(returns[returns < 0].sum()))
    return float(gains / losses) if losses > 1e-10 else float("inf")


# ---------------------------------------------------------------------------
# Public: standalone strategy metrics
# ---------------------------------------------------------------------------

def compute_strategy_metrics(
    returns: pd.Series,
    rf_annual: float = RF_ANNUAL_DEFAULT,
) -> dict[str, float]:
    """Compute 27 standalone risk-return metrics for a return series."""
    if len(returns) < 4:
        return {}

    ann_vol = float(returns.std() * np.sqrt(52))
    cagr_val = _cagr(returns)
    sharpe = float((cagr_val - rf_annual) / max(ann_vol, 1e-10))
    max_dd = _max_drawdown(returns)

    eq = (1 + returns).cumprod()
    monthly = eq.resample("ME").last().pct_change().dropna()
    pct_pos_months = float((monthly > 0).mean()) if len(monthly) > 0 else float("nan")
    best_month = float(monthly.max()) if len(monthly) > 0 else float("nan")
    worst_month = float(monthly.min()) if len(monthly) > 0 else float("nan")

    var_95 = float(np.percentile(returns, 5))
    var_99 = float(np.percentile(returns, 1))
    tail_95 = returns[returns <= var_95]
    tail_99 = returns[returns <= var_99]
    cvar_95 = float(tail_95.mean()) if len(tail_95) > 0 else var_95
    cvar_99 = float(tail_99.mean()) if len(tail_99) > 0 else var_99

    return {
        "N Weeks": len(returns),
        "Total Return": float(np.prod(1 + returns.values) - 1),
        "CAGR": cagr_val,
        "Ann Vol": ann_vol,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": _sortino(returns, rf_annual),
        "Calmar Ratio": _calmar(returns),
        "Max Drawdown": max_dd,
        "Max DD Duration (wks)": _max_dd_duration(returns),
        "Time to Recovery (wks)": _time_to_recovery(returns),
        "% Positive Weeks": float((returns > 0).mean()),
        "% Positive Months": pct_pos_months,
        "Best Week": float(returns.max()),
        "Worst Week": float(returns.min()),
        "Best Month": best_month,
        "Worst Month": worst_month,
        "Skewness": float(returns.skew()),
        "Excess Kurtosis": float(returns.kurtosis()),
        "VaR 95% (weekly)": var_95,
        "VaR 99% (weekly)": var_99,
        "CVaR 95% (weekly)": cvar_95,
        "CVaR 99% (weekly)": cvar_99,
        "Omega Ratio": _omega(returns),
        "Tail Ratio": _tail_ratio(returns),
        "Ulcer Index": _ulcer_index(returns),
        "Pain Index": _pain_index(returns),
        "Gain-to-Pain Ratio": _gain_to_pain(returns),
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run pytest tests/test_benchmarks.py -v`
Expected: All 10 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/validation/benchmarks.py tests/test_benchmarks.py
git commit -m "feat(validation): add benchmark module with standalone metric helpers"
```

---

### Task 2: Active management metrics (CAPM, IR, capture ratios)

**Files:**
- Modify: `src/validation/benchmarks.py`
- Modify: `tests/test_benchmarks.py`

- [ ] **Step 1: Write failing tests for active metrics**

Append to `tests/test_benchmarks.py`:

```python
from src.validation.benchmarks import compute_active_metrics


@pytest.fixture
def benchmark_returns() -> pd.Series:
    """Benchmark with known beta relationship to known_returns."""
    # Benchmark goes up 2% every week (monotone uptrend)
    rets = [0.02] * 52
    idx = pd.date_range("2024-01-05", periods=52, freq="7D")
    return pd.Series(rets, index=idx, name="bench")


def test_active_metrics_keys(known_returns, benchmark_returns):
    m = compute_active_metrics(known_returns, benchmark_returns, "BTC")
    expected_keys = {
        "IR vs BTC", "Tracking Error vs BTC",
        "Jensen Alpha vs BTC (ann)", "Beta to BTC",
        "R-squared vs BTC", "Alpha t-stat vs BTC", "Alpha p-value vs BTC",
        "Treynor Ratio vs BTC",
        "Up Capture vs BTC", "Down Capture vs BTC", "Capture Ratio vs BTC",
    }
    assert set(m.keys()) == expected_keys


def test_active_metrics_ir_sign(known_returns, benchmark_returns):
    """With lower returns than benchmark, IR should be negative."""
    m = compute_active_metrics(known_returns, benchmark_returns, "BTC", rf_annual=0.0)
    # known_returns: ~16% total, benchmark: ~104% total => active return is negative
    assert m["IR vs BTC"] < 0


def test_active_metrics_beta_finite(known_returns, benchmark_returns):
    m = compute_active_metrics(known_returns, benchmark_returns, "BTC")
    assert np.isfinite(m["Beta to BTC"])


def test_active_metrics_capture_finite(known_returns, benchmark_returns):
    m = compute_active_metrics(known_returns, benchmark_returns, "BTC")
    assert np.isfinite(m["Up Capture vs BTC"])


def test_active_metrics_short_series():
    """Fewer than 5 observations returns empty dict."""
    short_r = pd.Series([0.01, 0.02], index=pd.date_range("2024-01-01", periods=2, freq="7D"))
    short_b = pd.Series([0.02, 0.01], index=pd.date_range("2024-01-01", periods=2, freq="7D"))
    m = compute_active_metrics(short_r, short_b, "X")
    assert m == {}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run pytest tests/test_benchmarks.py -v -k "active"`
Expected: FAIL — `ImportError: cannot import name 'compute_active_metrics'`

- [ ] **Step 3: Implement CAPM regression and active metrics**

Append to `src/validation/benchmarks.py`:

```python
# ---------------------------------------------------------------------------
# CAPM regression
# ---------------------------------------------------------------------------

def _capm_regression(
    returns: pd.Series,
    benchmark: pd.Series,
    rf_annual: float = RF_ANNUAL_DEFAULT,
) -> dict[str, float]:
    rf_w = (1 + rf_annual) ** (1 / 52) - 1
    excess_r = returns - rf_w
    excess_b = benchmark - rf_w
    mask = excess_r.notna() & excess_b.notna()
    er = excess_r[mask].values
    eb = excess_b[mask].values
    if len(er) < 5:
        return dict(alpha=float("nan"), beta=float("nan"), r2=float("nan"),
                    t_stat=float("nan"), p_value=float("nan"))
    slope, intercept, r_value, p_value, std_err = stats.linregress(eb, er)
    alpha_ann = float(intercept * 52)
    t_stat = float(intercept / std_err) if std_err > 1e-10 else float("nan")
    return dict(
        alpha=alpha_ann,
        beta=float(slope),
        r2=float(r_value**2),
        t_stat=t_stat,
        p_value=float(p_value),
    )


# ---------------------------------------------------------------------------
# Public: active management metrics vs one benchmark
# ---------------------------------------------------------------------------

def compute_active_metrics(
    returns: pd.Series,
    benchmark: pd.Series,
    benchmark_label: str,
    rf_annual: float = RF_ANNUAL_DEFAULT,
) -> dict[str, float]:
    """Compute 11 active management metrics vs one benchmark."""
    common = returns.index.intersection(benchmark.index)
    r = returns.reindex(common).dropna()
    b = benchmark.reindex(common).dropna()
    common2 = r.index.intersection(b.index)
    r, b = r.loc[common2], b.loc[common2]

    if len(r) < 5:
        return {}

    active = r - b
    tracking_error = float(active.std() * np.sqrt(52))
    ir = float(active.mean() * 52 / max(tracking_error, 1e-10))
    capm = _capm_regression(r, b, rf_annual)

    treynor = (
        float((_cagr(r) - rf_annual) / abs(capm["beta"]))
        if np.isfinite(capm["beta"]) and abs(capm["beta"]) > 1e-6
        else float("nan")
    )

    up_mask = b > 0
    down_mask = b < 0
    bench_up_avg = float(b[up_mask].mean()) if up_mask.any() else 1e-10
    bench_dn_avg = float(b[down_mask].mean()) if down_mask.any() else -1e-10
    up_capture = (
        float(r[up_mask].mean() / bench_up_avg) if abs(bench_up_avg) > 1e-10 else float("nan")
    )
    dn_capture = (
        float(r[down_mask].mean() / bench_dn_avg) if abs(bench_dn_avg) > 1e-10 else float("nan")
    )
    capture_ratio = (
        float(up_capture / dn_capture)
        if (np.isfinite(up_capture) and np.isfinite(dn_capture) and abs(dn_capture) > 1e-6)
        else float("nan")
    )

    lbl = benchmark_label
    return {
        f"IR vs {lbl}": ir,
        f"Tracking Error vs {lbl}": tracking_error,
        f"Jensen Alpha vs {lbl} (ann)": capm["alpha"],
        f"Beta to {lbl}": capm["beta"],
        f"R-squared vs {lbl}": capm["r2"],
        f"Alpha t-stat vs {lbl}": capm["t_stat"],
        f"Alpha p-value vs {lbl}": capm["p_value"],
        f"Treynor Ratio vs {lbl}": treynor,
        f"Up Capture vs {lbl}": up_capture,
        f"Down Capture vs {lbl}": dn_capture,
        f"Capture Ratio vs {lbl}": capture_ratio,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run pytest tests/test_benchmarks.py -v`
Expected: All 15 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/validation/benchmarks.py tests/test_benchmarks.py
git commit -m "feat(validation): add CAPM regression and active management metrics"
```

---

### Task 3: Benchmark data loaders and full report

**Files:**
- Modify: `src/validation/benchmarks.py`
- Modify: `tests/test_benchmarks.py`

- [ ] **Step 1: Write failing tests for loaders and full report**

Append to `tests/test_benchmarks.py`:

```python
from src.validation.benchmarks import (
    load_btc_benchmark,
    compute_full_benchmark_report,
    compute_drawdown_episodes,
)
from src.config import DB_PATH


def test_load_btc_benchmark():
    """BTC loader returns a Series aligned to given dates."""
    dates = pd.date_range("2023-01-06", periods=53, freq="7D")
    btc = load_btc_benchmark(dates, db_path=DB_PATH)
    assert isinstance(btc, pd.Series)
    assert len(btc) == 52  # one fewer than input dates (periods between fenceposts)
    assert btc.name == "BTC B&H"


def test_full_benchmark_report_structure(known_returns, benchmark_returns):
    """Full report has correct top-level keys and PRISM has active metrics."""
    spy = benchmark_returns.copy()
    spy.name = "SPY"
    report = compute_full_benchmark_report(
        known_returns, benchmark_returns, spy, rf_annual=0.0,
    )
    assert "PRISM" in report
    assert "BTC B&H" in report
    assert "SPY B&H" in report
    # PRISM should have standalone + active metrics
    assert "Sharpe Ratio" in report["PRISM"]
    assert "IR vs BTC" in report["PRISM"]
    assert "IR vs SPY" in report["PRISM"]
    # Benchmarks have standalone only
    assert "Sharpe Ratio" in report["BTC B&H"]
    assert "IR vs BTC" not in report["BTC B&H"]


def test_drawdown_episodes(known_returns):
    """Drawdown episode detector finds the 12-week losing streak."""
    eps = compute_drawdown_episodes(known_returns, "TEST")
    assert isinstance(eps, pd.DataFrame)
    assert "Max Depth" in eps.columns
    # The 12 consecutive -2% weeks should produce at least one episode
    assert len(eps) >= 1
    assert eps["Max Depth"].min() < 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run pytest tests/test_benchmarks.py -v -k "load_btc or full_benchmark or drawdown"`
Expected: FAIL — `ImportError`

- [ ] **Step 3: Implement loaders, full report, and drawdown episodes**

Append to `src/validation/benchmarks.py`:

```python
# ---------------------------------------------------------------------------
# Benchmark data loaders
# ---------------------------------------------------------------------------

def _align_returns(close: pd.Series, rebal_idx: pd.DatetimeIndex) -> pd.Series:
    """Weekly simple returns aligned to rebalance fenceposts."""
    rets = []
    for i in range(len(rebal_idx) - 1):
        dt, next_dt = rebal_idx[i], rebal_idx[i + 1]
        i0 = close.index.searchsorted(dt, side="right") - 1
        i1 = close.index.searchsorted(next_dt, side="right") - 1
        if 0 <= i0 < len(close) and 0 <= i1 < len(close) and close.iloc[i0] > 0:
            rets.append(float(close.iloc[i1] / close.iloc[i0] - 1))
        else:
            rets.append(0.0)
    return pd.Series(rets, index=rebal_idx[:-1])


def load_btc_benchmark(
    rebalance_dates: pd.DatetimeIndex,
    db_path: Path | None = None,
) -> pd.Series:
    """Load BTC B&H weekly returns aligned to PRISM rebalance dates.

    Parameters
    ----------
    rebalance_dates:
        Full set of rebalance fenceposts (N+1 dates for N periods).
    db_path:
        Path to prism.db. Defaults to project DB_PATH.
    """
    from src.data.store import DataStore
    from src.config import DB_PATH as DEFAULT_DB

    db = db_path or DEFAULT_DB
    store = DataStore(db)
    try:
        start = str(rebalance_dates[0].date() if hasattr(rebalance_dates[0], "date") else rebalance_dates[0])
        end = str(rebalance_dates[-1].date() if hasattr(rebalance_dates[-1], "date") else rebalance_dates[-1])
        ohlcv = store.query("ohlcv_spot", symbol="BTC", start=start, end=end)
    finally:
        store.close()

    if ohlcv.empty:
        import warnings
        warnings.warn("No BTC OHLCV data found — returning zeros.", stacklevel=2)
        return pd.Series(0.0, index=rebalance_dates[:-1], name="BTC B&H")

    close = ohlcv["close"].sort_index()
    close.index = pd.to_datetime(close.index).normalize()
    rets = _align_returns(close, rebalance_dates)
    rets.name = "BTC B&H"
    return rets


# Module-level cache for SPY data (download once per process)
_spy_cache: pd.Series | None = None


def load_spy_benchmark(
    rebalance_dates: pd.DatetimeIndex,
) -> pd.Series:
    """Load SPY B&H weekly returns aligned to PRISM rebalance dates."""
    global _spy_cache

    if _spy_cache is None:
        try:
            import yfinance as yf
            start = str(rebalance_dates[0].date() if hasattr(rebalance_dates[0], "date") else rebalance_dates[0])
            end_dt = rebalance_dates[-1] + pd.Timedelta(days=7)
            end = str(end_dt.date() if hasattr(end_dt, "date") else end_dt)
            spy_raw = yf.download("SPY", start=start, end=end, progress=False, auto_adjust=True)
            _spy_cache = spy_raw["Close"].squeeze()
            _spy_cache.index = pd.to_datetime(_spy_cache.index).normalize()
        except Exception:
            import warnings
            warnings.warn("SPY download failed — returning zeros.", stacklevel=2)
            rets = pd.Series(0.0, index=rebalance_dates[:-1], name="SPY B&H")
            return rets

    rets = _align_returns(_spy_cache, rebalance_dates)
    rets.name = "SPY B&H"
    return rets


# ---------------------------------------------------------------------------
# Drawdown episode detection
# ---------------------------------------------------------------------------

def compute_drawdown_episodes(
    returns: pd.Series,
    label: str,
    threshold: float = 0.001,
) -> pd.DataFrame:
    """Compute all drawdown episodes for a return series."""
    if len(returns) < 2:
        return pd.DataFrame()

    eq = (1 + returns).cumprod()
    dd = eq / eq.cummax() - 1

    episodes = []
    in_dd = False
    start_i = 0

    for i, d in enumerate(dd):
        if not in_dd and d < -threshold:
            in_dd = True
            start_i = i
        elif in_dd and d >= -threshold:
            seg = dd.iloc[start_i:i]
            trough_i = seg.idxmin()
            episodes.append({
                "Strategy": label,
                "Start": dd.index[start_i].date(),
                "Trough": trough_i.date(),
                "End": dd.index[i].date(),
                "Max Depth": float(seg.min()),
                "Duration (wks)": i - start_i,
                "Recovered": True,
            })
            in_dd = False

    if in_dd:
        seg = dd.iloc[start_i:]
        trough_i = seg.idxmin()
        episodes.append({
            "Strategy": label,
            "Start": dd.index[start_i].date(),
            "Trough": trough_i.date(),
            "End": dd.index[-1].date(),
            "Max Depth": float(seg.min()),
            "Duration (wks)": len(dd) - start_i,
            "Recovered": False,
        })

    return pd.DataFrame(episodes)


# ---------------------------------------------------------------------------
# Public: full benchmark report
# ---------------------------------------------------------------------------

def compute_full_benchmark_report(
    prism_returns: pd.Series,
    btc_returns: pd.Series,
    spy_returns: pd.Series,
    rf_annual: float = RF_ANNUAL_DEFAULT,
) -> dict[str, dict[str, float]]:
    """Compute the full metric suite for all 3 strategies.

    Returns dict with keys "PRISM", "BTC B&H", "SPY B&H".
    PRISM includes active management metrics vs both benchmarks.
    """
    common = (
        prism_returns.index
        .intersection(btc_returns.index)
        .intersection(spy_returns.index)
    )
    p = prism_returns.reindex(common)
    b = btc_returns.reindex(common)
    s = spy_returns.reindex(common)

    prism_m = compute_strategy_metrics(p, rf_annual)
    btc_m = compute_strategy_metrics(b, rf_annual)
    spy_m = compute_strategy_metrics(s, rf_annual)

    # Active metrics for PRISM vs each benchmark
    prism_m.update(compute_active_metrics(p, b, "BTC", rf_annual))
    prism_m.update(compute_active_metrics(p, s, "SPY", rf_annual))

    return {
        "PRISM": prism_m,
        "BTC B&H": btc_m,
        "SPY B&H": spy_m,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run pytest tests/test_benchmarks.py -v`
Expected: All 18 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/validation/benchmarks.py tests/test_benchmarks.py
git commit -m "feat(validation): add benchmark loaders, drawdown episodes, full report"
```

---

### Task 4: Report formatting functions

**Files:**
- Modify: `src/validation/benchmarks.py`
- Modify: `tests/test_benchmarks.py`

- [ ] **Step 1: Write failing tests for formatters**

Append to `tests/test_benchmarks.py`:

```python
from src.validation.benchmarks import format_benchmark_table, format_compact_summary


def test_format_benchmark_table(known_returns, benchmark_returns):
    spy = benchmark_returns.copy()
    spy.name = "SPY"
    report = compute_full_benchmark_report(known_returns, benchmark_returns, spy, rf_annual=0.0)
    table = format_benchmark_table(report)
    assert isinstance(table, str)
    assert "PRISM" in table
    assert "BTC B&H" in table
    assert "SPY B&H" in table
    assert "Sharpe Ratio" in table
    assert "Information Ratio" in table
    assert "Jensen Alpha" in table


def test_format_compact_summary(known_returns, benchmark_returns):
    spy = benchmark_returns.copy()
    spy.name = "SPY"
    report = compute_full_benchmark_report(known_returns, benchmark_returns, spy, rf_annual=0.0)
    summary = format_compact_summary(report)
    assert isinstance(summary, str)
    assert "btc_sharpe:" in summary
    assert "spy_sharpe:" in summary
    assert "alpha_vs_btc:" in summary
    assert "ir_vs_btc:" in summary
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run pytest tests/test_benchmarks.py -v -k "format"`
Expected: FAIL — `ImportError`

- [ ] **Step 3: Implement formatters**

Append to `src/validation/benchmarks.py`:

```python
# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------

def _fmt(v: float, as_pct: bool = False, decimals: int = 2) -> str:
    """Format a float for display."""
    if isinstance(v, (int, np.integer)) and not as_pct:
        return str(int(v))
    if not np.isfinite(v):
        return "N/A"
    if as_pct:
        return f"{v:+.{decimals}%}" if v != 0 else f"{v:.{decimals}%}"
    return f"{v:.{decimals}f}"


_STANDALONE_ROWS: list[tuple[str, bool, int]] = [
    # (key, as_pct, decimals)
    ("N Weeks", False, 0),
    ("Total Return", True, 1),
    ("CAGR", True, 1),
    ("Ann Vol", True, 1),
    ("Sharpe Ratio", False, 3),
    ("Sortino Ratio", False, 3),
    ("Calmar Ratio", False, 3),
    ("Max Drawdown", True, 1),
    ("Max DD Duration (wks)", False, 0),
    ("Time to Recovery (wks)", False, 0),
    ("% Positive Weeks", True, 1),
    ("% Positive Months", True, 1),
    ("Best Week", True, 2),
    ("Worst Week", True, 2),
    ("Best Month", True, 2),
    ("Worst Month", True, 2),
    ("Skewness", False, 3),
    ("Excess Kurtosis", False, 3),
    ("VaR 95% (weekly)", True, 2),
    ("VaR 99% (weekly)", True, 2),
    ("CVaR 95% (weekly)", True, 2),
    ("CVaR 99% (weekly)", True, 2),
    ("Omega Ratio", False, 3),
    ("Tail Ratio", False, 3),
    ("Ulcer Index", False, 4),
    ("Pain Index", False, 4),
    ("Gain-to-Pain Ratio", False, 3),
]

_ACTIVE_ROWS: list[tuple[str, bool, int]] = [
    ("IR vs {lbl}", False, 3),
    ("Tracking Error vs {lbl}", True, 1),
    ("Jensen Alpha vs {lbl} (ann)", True, 1),
    ("Beta to {lbl}", False, 4),
    ("R-squared vs {lbl}", False, 4),
    ("Alpha t-stat vs {lbl}", False, 3),
    ("Alpha p-value vs {lbl}", False, 4),
    ("Treynor Ratio vs {lbl}", False, 3),
    ("Up Capture vs {lbl}", False, 3),
    ("Down Capture vs {lbl}", False, 3),
    ("Capture Ratio vs {lbl}", False, 3),
]


def format_benchmark_table(
    report: dict[str, dict[str, float]],
) -> str:
    """Render the full benchmark report as a formatted console table."""
    prism = report.get("PRISM", {})
    btc = report.get("BTC B&H", {})
    spy = report.get("SPY B&H", {})

    n_weeks = prism.get("N Weeks", 0)
    lines = [
        "",
        "=" * 72,
        "  PRISM Benchmark Comparison - Active Portfolio Management Suite",
        f"  Period: {n_weeks} weeks | Rf: {RF_ANNUAL_DEFAULT:.0%}",
        "=" * 72,
        "",
        f"  {'Risk-Return Metrics':<32} {'PRISM':>10} {'BTC B&H':>10} {'SPY B&H':>10}",
        f"  {'-' * 32} {'-' * 10} {'-' * 10} {'-' * 10}",
    ]

    for key, as_pct, dec in _STANDALONE_ROWS:
        pv = prism.get(key, float("nan"))
        bv = btc.get(key, float("nan"))
        sv = spy.get(key, float("nan"))
        lines.append(
            f"  {key:<32} {_fmt(pv, as_pct, dec):>10} {_fmt(bv, as_pct, dec):>10} {_fmt(sv, as_pct, dec):>10}"
        )

    for lbl in ("BTC", "SPY"):
        lines.append("")
        lines.append(f"  {'Active Management vs ' + lbl:<32} {'PRISM':>10}")
        lines.append(f"  {'-' * 32} {'-' * 10}")
        for key_tmpl, as_pct, dec in _ACTIVE_ROWS:
            key = key_tmpl.format(lbl=lbl)
            pv = prism.get(key, float("nan"))
            lines.append(f"  {key:<32} {_fmt(pv, as_pct, dec):>10}")

    lines.append("")
    return "\n".join(lines)


def format_compact_summary(
    report: dict[str, dict[str, float]],
) -> str:
    """Machine-parseable compact summary for Tier 3 output block."""
    prism = report.get("PRISM", {})
    btc = report.get("BTC B&H", {})
    spy = report.get("SPY B&H", {})

    def _g(d: dict, k: str) -> str:
        v = d.get(k, float("nan"))
        return f"{v:.6f}" if np.isfinite(v) else "N/A"

    lines = [
        "--- BENCHMARK SUMMARY ---",
        f"btc_sharpe: {_g(btc, 'Sharpe Ratio')}",
        f"spy_sharpe: {_g(spy, 'Sharpe Ratio')}",
        f"alpha_vs_btc: {_g(prism, 'Jensen Alpha vs BTC (ann)')}",
        f"alpha_vs_spy: {_g(prism, 'Jensen Alpha vs SPY (ann)')}",
        f"ir_vs_btc: {_g(prism, 'IR vs BTC')}",
        f"ir_vs_spy: {_g(prism, 'IR vs SPY')}",
        f"beta_to_btc: {_g(prism, 'Beta to BTC')}",
        f"beta_to_spy: {_g(prism, 'Beta to SPY')}",
        f"up_capture_btc: {_g(prism, 'Up Capture vs BTC')}",
        f"down_capture_btc: {_g(prism, 'Down Capture vs BTC')}",
        f"up_capture_spy: {_g(prism, 'Up Capture vs SPY')}",
        f"down_capture_spy: {_g(prism, 'Down Capture vs SPY')}",
        "--- END BENCHMARK ---",
    ]
    return "\n".join(lines)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run pytest tests/test_benchmarks.py -v`
Expected: All 20 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/validation/benchmarks.py tests/test_benchmarks.py
git commit -m "feat(validation): add benchmark report formatters (table + compact)"
```

---

### Task 5: Update validation `__init__.py` exports

**Files:**
- Modify: `src/validation/__init__.py`

- [ ] **Step 1: Add benchmark exports**

Add to `src/validation/__init__.py`:

```python
from src.validation.benchmarks import (
    compute_active_metrics,
    compute_drawdown_episodes,
    compute_full_benchmark_report,
    compute_strategy_metrics,
    format_benchmark_table,
    format_compact_summary,
    load_btc_benchmark,
    load_spy_benchmark,
)
```

And extend `__all__` with those 8 names.

- [ ] **Step 2: Verify import works**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run python -c "from src.validation import compute_full_benchmark_report; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add src/validation/__init__.py
git commit -m "feat(validation): export benchmark module in __init__"
```

---

### Task 6: Wire CLI `validate benchmark` subcommand

**Files:**
- Modify: `src/cli.py`

- [ ] **Step 1: Add the handler function**

Add after `_handle_validate_full` (~line 745) in `src/cli.py`:

```python
def _handle_validate_benchmark(args: argparse.Namespace) -> int:
    """Run benchmark comparison: PRISM vs BTC B&H vs SPY B&H."""
    from src.validation.benchmarks import (
        compute_drawdown_episodes,
        compute_full_benchmark_report,
        format_benchmark_table,
        load_btc_benchmark,
        load_spy_benchmark,
    )

    store, fs, symbols = _open_store_and_fs(args)
    try:
        log.info("Running PRISM pipeline...")
        weekly_rets, _, _ = _run_pipeline(fs, symbols)
    finally:
        store.close()

    if weekly_rets.empty:
        print("ERROR: Pipeline returned no weekly returns.")
        return 1

    # Build fencepost dates: index + one final boundary (7 days after last)
    last_boundary = weekly_rets.index[-1] + pd.Timedelta(days=7)
    rebal_fenceposts = weekly_rets.index.append(pd.DatetimeIndex([last_boundary]))

    log.info("Loading BTC and SPY benchmarks...")
    btc = load_btc_benchmark(rebal_fenceposts)
    spy = load_spy_benchmark(rebal_fenceposts)

    report = compute_full_benchmark_report(weekly_rets, btc, spy)
    print(format_benchmark_table(report))

    # Drawdown episodes for PRISM
    eps = compute_drawdown_episodes(weekly_rets, "PRISM")
    if not eps.empty:
        print("\n  PRISM Drawdown Episodes")
        print(f"  {'-' * 70}")
        for _, row in eps.iterrows():
            print(
                f"  {row['Start']} -> {row['Trough']} -> {row['End']}  "
                f"Depth: {row['Max Depth']:+.1%}  Dur: {row['Duration (wks)']}wk  "
                f"{'Recovered' if row['Recovered'] else 'OPEN'}"
            )

    return 0
```

- [ ] **Step 2: Register the subcommand in `_build_parser`**

Add after the `vf` (validate full) parser registration (~line 929):

```python
    vbm = val_sub.add_parser("benchmark", help="PRISM vs BTC B&H vs SPY B&H comparison")
    _add_common(vbm)
    vbm.set_defaults(handler=_handle_validate_benchmark)
```

- [ ] **Step 3: Add benchmark to `validate full`**

Modify `_handle_validate_full` — after the `if all_passed:` / `else:` block and before `return`, add:

```python
    # Benchmark comparison (diagnostic, always runs)
    print("\n--- Benchmark Comparison (diagnostic) ---")
    _handle_validate_benchmark(args)
```

- [ ] **Step 4: Smoke test the CLI**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run python -m src validate benchmark --symbols BTC ETH 2>&1 | head -40`
Expected: Formatted table output with PRISM / BTC B&H / SPY B&H columns.

- [ ] **Step 5: Commit**

```bash
git add src/cli.py
git commit -m "feat(cli): add validate benchmark subcommand + wire into validate full"
```

---

### Task 7: Wire Tier 3 evaluator

**Files:**
- Modify: `autoresearch/evaluate_portfolio.py`

- [ ] **Step 1: Add benchmark comparison after existing metrics**

After the `flag_str` assignment (~line 461) and before the `print("--- AUTORESEARCH TIER3 ---")` block (~line 464) in `evaluate_portfolio()`, add:

```python
    # --- Benchmark comparison (diagnostic) ---
    try:
        from src.validation.benchmarks import (
            load_btc_benchmark,
            load_spy_benchmark,
            compute_full_benchmark_report,
            format_compact_summary,
        )

        last_boundary = weekly_rets.index[-1] + pd.Timedelta(days=7)
        rebal_fenceposts = weekly_rets.index.append(pd.DatetimeIndex([last_boundary]))

        btc_bench = load_btc_benchmark(rebal_fenceposts, DB_PATH)
        spy_bench = load_spy_benchmark(rebal_fenceposts)
        bench_report = compute_full_benchmark_report(weekly_rets, btc_bench, spy_bench)

        prism_bench = bench_report.get("PRISM", {})
        btc_bench_m = bench_report.get("BTC B&H", {})
        spy_bench_m = bench_report.get("SPY B&H", {})
    except Exception:
        prism_bench = btc_bench_m = spy_bench_m = {}
        bench_report = {}
```

- [ ] **Step 2: Add benchmark lines to the output block**

After the existing `print(f"flags: {flag_str}")` line (~line 489), add:

```python
    # Benchmark metrics (diagnostic, not gated)
    def _bg(d, k):
        v = d.get(k, float("nan"))
        return f"{v:.6f}" if isinstance(v, float) and np.isfinite(v) else "N/A"

    print(f"btc_sharpe: {_bg(btc_bench_m, 'Sharpe Ratio')}")
    print(f"spy_sharpe: {_bg(spy_bench_m, 'Sharpe Ratio')}")
    print(f"alpha_vs_btc: {_bg(prism_bench, 'Jensen Alpha vs BTC (ann)')}")
    print(f"alpha_vs_spy: {_bg(prism_bench, 'Jensen Alpha vs SPY (ann)')}")
    print(f"ir_vs_btc: {_bg(prism_bench, 'IR vs BTC')}")
    print(f"ir_vs_spy: {_bg(prism_bench, 'IR vs SPY')}")
    print(f"beta_to_btc: {_bg(prism_bench, 'Beta to BTC')}")
    print(f"beta_to_spy: {_bg(prism_bench, 'Beta to SPY')}")
    print(f"up_capture_btc: {_bg(prism_bench, 'Up Capture vs BTC')}")
    print(f"down_capture_btc: {_bg(prism_bench, 'Down Capture vs BTC')}")
    print(f"up_capture_spy: {_bg(prism_bench, 'Up Capture vs SPY')}")
    print(f"down_capture_spy: {_bg(prism_bench, 'Down Capture vs SPY')}")
```

- [ ] **Step 3: Verify the Tier 3 evaluator still runs**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run python autoresearch/evaluate_portfolio.py 2>&1 | tail -20`
Expected: Output block includes both existing metrics AND new benchmark lines.

- [ ] **Step 4: Commit**

```bash
git add autoresearch/evaluate_portfolio.py
git commit -m "feat(autoresearch): add benchmark comparison to Tier 3 evaluator output"
```

---

### Task 8: Run full test suite and integration smoke test

**Files:** (no modifications — verification only)

- [ ] **Step 1: Run all benchmark tests**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run pytest tests/test_benchmarks.py -v`
Expected: All 20 tests PASS

- [ ] **Step 2: Run the full existing test suite to check for regressions**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run pytest tests/ -v --timeout=120 2>&1 | tail -30`
Expected: All existing tests still pass (567+ tests)

- [ ] **Step 3: Integration smoke test — validate benchmark**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run python -m src validate benchmark 2>&1 | head -60`
Expected: Full benchmark table printed to console with all 3 strategy columns.

- [ ] **Step 4: Integration smoke test — validate full includes benchmark**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run python -m src validate full --trials 1 2>&1 | tail -40`
Expected: After the existing gate results, a "Benchmark Comparison" section appears.

- [ ] **Step 5: Final commit with all passing**

```bash
git add -A
git commit -m "test: verify benchmark validation suite integration (all tests pass)"
```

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
    """Compute 27 standalone risk-return metrics for a return series.

    Parameters
    ----------
    returns:
        Weekly return series (float). Must have a DatetimeIndex for monthly
        aggregation. Returns empty dict if len < 4.
    rf_annual:
        Annual risk-free rate used for Sharpe and Sortino. Default 5%.

    Returns
    -------
    dict[str, float]
        Mapping of metric name to scalar value. Empty dict if series is too
        short (< 4 observations) to produce meaningful estimates.
    """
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
    if np.ptp(eb) < 1e-10:
        # Benchmark has zero variance — beta = 0 by convention; alpha = mean excess return
        alpha_ann = float(np.mean(er) * 52)
        return dict(alpha=alpha_ann, beta=0.0, r2=0.0,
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
        warnings.warn("No BTC OHLCV data found - returning zeros.", stacklevel=2)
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
            warnings.warn("SPY download failed - returning zeros.", stacklevel=2)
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

    prism_m.update(compute_active_metrics(p, b, "BTC", rf_annual))
    prism_m.update(compute_active_metrics(p, s, "SPY", rf_annual))

    return {
        "PRISM": prism_m,
        "BTC B&H": btc_m,
        "SPY B&H": spy_m,
    }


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
        lines.append(f"  Active Management vs {lbl} (Information Ratio, Jensen Alpha, Capture Ratios)")
        lines.append(f"  {'Metric':<32} {'PRISM':>10}")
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

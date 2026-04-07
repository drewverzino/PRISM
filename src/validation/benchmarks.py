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

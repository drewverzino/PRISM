"""Monetize an OOS prediction panel through PRISM's real pipeline + idle cash.

Maps predictions -> [-1,+1] forecast (cross-sectional z-score -> tanh), runs
run_v4_pipeline with net_forecast_override (so the ML forecast is the alpha but
vol-targeting / correlation / caps / CUSUM-no-trade-band / costs are production),
adds idle-cash yield, and reports net-of-cost metrics over the OOS sub-window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.portfolio.idle_cash import add_idle_cash
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.signals.ml.daily_harness.metrics import bootstrap_sharpe_ci, sharpe


def _smooth_predictions(pred_panel: pd.DataFrame, span: int) -> pd.DataFrame:
    """Causal EWMA smoothing of the prediction panel along time (past-only).

    ``span <= 1`` returns the panel unchanged. Larger spans damp day-to-day signal
    noise so the downstream book re-trades less (lower turnover) at the cost of some
    responsiveness. pandas-3 ewm has no ``axis`` arg — it smooths each column (asset)
    along the row (date) index, which is what we want.
    """
    if span <= 1:
        return pred_panel
    return pred_panel.ewm(span=span, min_periods=1).mean()


def predictions_to_forecast(pred_panel: pd.DataFrame) -> pd.DataFrame:
    """Per-date cross-sectional z-score -> tanh, mapped to [-1, +1].

    Constant rows (sigma == 0) produce z=0 -> tanh(0) = 0, preserving the
    [-1, +1] bound and yielding a flat (zero) forecast rather than NaN.
    """
    mu = pred_panel.mean(axis=1)
    sigma = pred_panel.std(axis=1).replace(0, np.nan)
    z = pred_panel.sub(mu, axis=0).div(sigma, axis=0).fillna(0.0)
    return np.tanh(z)


def _cagr(returns: pd.Series, ppy: int = 365) -> float:
    r = returns.dropna()
    if len(r) == 0:
        return float("nan")
    total = float((1.0 + r).prod())
    yrs = len(r) / ppy
    return total ** (1.0 / yrs) - 1.0 if yrs > 0 and total > 0 else float("nan")


def _max_drawdown(returns: pd.Series) -> float:
    r = returns.dropna()
    if len(r) == 0:
        return float("nan")
    eq = (1.0 + r).cumprod()
    return float((eq / eq.cummax() - 1.0).min())


def _metrics_from_result(result, fs, oos_start) -> dict:
    """Apply idle cash, restrict to [oos_start, end], compute net metrics."""
    daily_rets = result.daily_returns
    daily_w = result.daily_weights
    rf = fs.risk_free_rate()
    econ = add_idle_cash(daily_rets, daily_w, rf_series=(rf if rf is not None and len(rf) else None))
    econ.index = pd.to_datetime(econ.index)
    econ = econ[econ.index >= pd.Timestamp(oos_start)]
    tpr = result.turnover_per_rebal
    if tpr is not None and len(tpr):
        tpr = tpr.copy()
        tpr.index = pd.to_datetime(tpr.index)
        tpr = tpr[tpr.index >= pd.Timestamp(oos_start)]
    return {
        "net_sharpe": sharpe(econ, periods_per_year=365),
        "net_ci": bootstrap_sharpe_ci(econ),
        "mean_turnover": float(tpr.mean()) if tpr is not None and len(tpr) else float("nan"),
        "n_rebals": int(len(tpr)) if tpr is not None else 0,
        "cagr": _cagr(econ),
        "max_dd": _max_drawdown(econ),
        "n_days": int(len(econ)),
        "oos_start": str(pd.Timestamp(oos_start).date()),
    }


def evaluate_via_pipeline(fs, symbols, pred_panel: pd.DataFrame, smooth_span: int = 1, **pipeline_kwargs) -> dict:
    """Monetize OOS predictions through the real pipeline + idle cash."""
    pred_panel = _smooth_predictions(pred_panel, smooth_span)
    forecast = predictions_to_forecast(pred_panel)
    oos_start = pred_panel.index.min()
    result = run_v4_pipeline(
        fs, symbols, enable_daily_mode=True,
        net_forecast_override=forecast, **pipeline_kwargs,
    )
    return _metrics_from_result(result, fs, oos_start)


def evaluate_books_baseline(fs, symbols, oos_start, **pipeline_kwargs) -> dict:
    """Production books over the full window; metrics restricted to the same OOS sub-window."""
    result = run_v4_pipeline(fs, symbols, enable_daily_mode=True, **pipeline_kwargs)
    return _metrics_from_result(result, fs, oos_start)

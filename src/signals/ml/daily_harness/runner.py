"""Orchestrate the daily pooled harness end-to-end and return summary metrics."""
from __future__ import annotations

import numpy as np

from src.signals.ml.daily_harness.dataset import build_pooled_dataset
from src.signals.ml.daily_harness.evaluate import oos_predictions, rank_ic
from src.signals.ml.daily_harness.metrics import (
    book_pnl,
    bootstrap_sharpe_ci,
    long_short_weights,
    sharpe,
)
from src.signals.ml.feature_pool.library import build_daily_feature_library


def run_daily_harness(
    fs,
    model: str = "linear",
    n_folds: int = 5,
    embargo_days: int = 2,
    target: str = "demeaned",
) -> dict:
    """Build library -> pooled dataset -> OOS predictions -> net-of-cost metrics.

    Chains together the full daily harness pipeline:
    1. ``build_daily_feature_library(fs)`` — compute all registered daily recipes.
    2. ``build_pooled_dataset(library, returns_panel, h=1)`` — stack into (date,asset)
       MultiIndex, align targets, demean cross-sectionally.
    3. ``oos_predictions(X, y, model, n_folds, embargo_days)`` — expanding-window
       walk-forward CV with purge + embargo; predicts out-of-sample for every fold.
    4. ``rank_ic(pred, returns_panel, h=1)`` — per-date cross-sectional Spearman IC.
    5. ``long_short_weights(pred)`` — dollar-neutral weights (∑w=0, ∑|w|=1).
    6. ``book_pnl(weights, returns_panel)`` — gross/net P&L with canonical PRISM costs.

    Parameters
    ----------
    fs:
        ``FeatureStore`` instance providing price/signal data.
    model:
        "linear" for Ridge(alpha=1.0) or "gbt" for HistGradientBoostingRegressor.
    n_folds:
        Number of expanding walk-forward folds for OOS evaluation.
    embargo_days:
        Days of embargo between train tail and test start to prevent label leakage.
    target:
        Target construction method passed to ``build_pooled_dataset``.
        ``"demeaned"`` (default) or ``"vol_scaled"`` (uses Parkinson 21-day vol panel).

    Returns
    -------
    dict with keys:
        n_obs : int — number of (date, asset) observations in the pooled dataset.
        n_features : int — number of feature columns.
        ic_mean : float — mean cross-sectional Spearman IC (NaN if <6 assets for IC).
        ic_ir : float — IC information ratio = ic_mean / ic_std (NaN if degenerate).
        gross_sharpe : float — annualised Sharpe of gross daily P&L.
        net_sharpe : float — annualised Sharpe of net daily P&L (after costs).
        mean_turnover : float — mean daily ∑|Δw|.
        net_ci : tuple[float, float] — bootstrap 95% CI for net Sharpe.

    Notes
    -----
    With fewer than 6 assets (e.g. the synthetic 3-asset test fixture), the
    ``cross_sectional_ic`` function returns an empty Series and ``ic_mean`` /
    ``ic_ir`` will be NaN. This is expected, not a bug.

    Net Sharpe is the headline metric. A positive gross IC with a negative net
    Sharpe indicates that turnover × cost consumed the edge — the expected failure
    mode at the daily horizon.
    """
    library = build_daily_feature_library(fs)
    returns_panel = fs.log_returns_panel(1)
    vol_panel = fs.parkinson_vol_panel(21) if target == "vol_scaled" else None
    X, y = build_pooled_dataset(library, returns_panel, h=1, target=target, vol_panel=vol_panel)
    pred = oos_predictions(X, y, model=model, n_folds=n_folds, embargo_days=embargo_days)
    ic = rank_ic(pred, returns_panel, h=1)
    weights = long_short_weights(pred)
    gross, turnover, net = book_pnl(weights, returns_panel)

    ic_mean = float(ic.mean()) if len(ic) > 0 else float("nan")
    ic_std = float(ic.std(ddof=1)) if len(ic) > 1 else float("nan")
    ic_ir = (
        float(ic_mean / ic_std)
        if np.isfinite(ic_mean) and np.isfinite(ic_std) and ic_std > 1e-12
        else float("nan")
    )

    return {
        "n_obs": int(len(X)),
        "n_features": int(X.shape[1]),
        "ic_mean": ic_mean,
        "ic_ir": ic_ir,
        "gross_sharpe": sharpe(gross),
        "net_sharpe": sharpe(net),
        "mean_turnover": float(turnover.mean()) if len(turnover) > 0 else float("nan"),
        "net_ci": bootstrap_sharpe_ci(net),
    }

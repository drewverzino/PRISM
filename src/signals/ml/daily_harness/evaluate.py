"""Per-fold pooled fit (linear-first, then GBT) producing an OOS prediction panel."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from src.signals.ml.daily_harness.cv import purged_walk_forward_folds
from src.validation.ic_diagnostics import cross_sectional_ic, forward_returns


def _fit_predict(model: str, Xtr: pd.DataFrame, ytr: pd.Series, Xte: pd.DataFrame) -> np.ndarray:
    """Fit model on train set and predict on test set.

    Parameters
    ----------
    model:
        "linear" for Ridge(alpha=1.0) with NaN filled to 0, or
        "gbt" for HistGradientBoostingRegressor which handles NaN natively.
    Xtr, ytr:
        Training features and targets.
    Xte:
        Test features.

    Returns
    -------
    np.ndarray of predictions aligned to Xte rows.
    """
    if model == "linear":
        est = Ridge(alpha=1.0)
        est.fit(Xtr.fillna(0.0).to_numpy(), ytr.to_numpy())
        return est.predict(Xte.fillna(0.0).to_numpy())
    if model == "gbt":
        est = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.05,
            max_iter=300,
            l2_regularization=1.0,
        )
        est.fit(Xtr.to_numpy(), ytr.to_numpy())  # NaN handled natively
        return est.predict(Xte.to_numpy())
    if model == "elastic_net":
        # Sparse linear with causal per-fit alpha selection (ElasticNetCV does an internal
        # CV on the TRAIN rows only — no test leakage). L1 gives built-in feature selection,
        # complementary to the per-fold ICIR filter. NaN filled to 0 (z-scored features → neutral).
        from sklearn.linear_model import ElasticNetCV
        est = ElasticNetCV(l1_ratio=0.5, n_alphas=10, cv=3, max_iter=3000, n_jobs=-1)
        est.fit(Xtr.fillna(0.0).to_numpy(), ytr.to_numpy())
        return est.predict(Xte.fillna(0.0).to_numpy())
    raise ValueError(f"unknown model {model!r}; expected 'linear', 'gbt', or 'elastic_net'")


def oos_predictions(
    X: pd.DataFrame,
    y: pd.Series,
    model: str = "linear",
    n_folds: int = 5,
    embargo_days: int = 2,
) -> pd.DataFrame:
    """Out-of-sample predictions as a (dates x assets) panel via walk-forward CV.

    For each expanding walk-forward fold (with purge + embargo), fits the chosen
    model on the training rows and predicts the test rows. Assembles all test
    predictions into a (dates × assets) panel by unstacking the "asset" level.

    Parameters
    ----------
    X:
        Feature matrix with a MultiIndex of (date, asset). Features may contain NaN.
    y:
        Target series with the same MultiIndex.
    model:
        "linear" (Ridge, NaN→0) or "gbt" (HistGradientBoostingRegressor, NaN native).
    n_folds:
        Number of expanding walk-forward folds passed to ``purged_walk_forward_folds``.
    embargo_days:
        Days to drop from the train tail to prevent label leakage across the fold boundary.

    Returns
    -------
    pd.DataFrame of shape (n_oos_dates, n_assets) with OOS predictions. Empty DataFrame
    if no valid folds could be produced.
    """
    dates = sorted({d for d, _ in X.index})
    folds = purged_walk_forward_folds(dates, n_folds=n_folds, embargo_days=embargo_days)
    preds: list[pd.Series] = []
    for train_dates, test_dates in folds:
        train_mask = X.index.get_level_values("date").isin(train_dates)
        test_mask = X.index.get_level_values("date").isin(test_dates)
        if train_mask.sum() == 0 or test_mask.sum() == 0:
            continue
        yhat = _fit_predict(model, X[train_mask], y[train_mask], X[test_mask])
        preds.append(pd.Series(yhat, index=X[test_mask].index))
    if not preds:
        return pd.DataFrame()
    all_pred = pd.concat(preds)
    return all_pred.unstack("asset").sort_index()


def rank_ic(
    pred_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    h: int = 1,
) -> pd.Series:
    """Per-date cross-sectional Spearman IC of predictions vs h-period forward returns.

    Parameters
    ----------
    pred_panel:
        (dates × assets) OOS prediction panel from ``oos_predictions``.
    returns_panel:
        (dates × assets) simple returns panel.
    h:
        Forward return horizon in periods.

    Returns
    -------
    pd.Series of per-date Spearman rank correlations (IC).
    """
    fwd = forward_returns(returns_panel, h)
    return cross_sectional_ic(pred_panel, fwd)

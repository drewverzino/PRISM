"""Nested walk-forward: select the smoothing span per OUTER fold (inner CV) so the
span is never tuned on the OOS path. Produces an unbiased OOS prediction panel."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.ml.daily_harness.cv import purged_walk_forward_folds
from src.signals.ml.daily_harness.evaluate import _fit_predict
from src.signals.ml.daily_harness.metrics import book_pnl, long_short_weights, sharpe
from src.signals.ml.daily_harness.pipeline_eval import _smooth_predictions


def feature_icir(X_train: pd.DataFrame, y_train: pd.Series) -> pd.Series:
    """Per-feature cross-sectional ICIR on the TRAIN block (causal feature ranking).

    For each date, cross-sectionally rank each feature and the target across assets,
    z-score the ranks within the date, and take the per-date IC as the mean product
    (= Pearson corr of ranks = Spearman). ICIR = mean / std of the per-date IC across
    train dates. Returns features sorted by descending ICIR. Constant/empty features → 0.
    Used only to RANK features for the per-fold filter, so a monotone proxy of Spearman
    suffices (the exact normalisation constant does not change the ordering).
    """
    y = y_train.reindex(X_train.index)

    def _zrank(obj):
        r = obj.groupby(level="date").rank()
        mu = r.groupby(level="date").transform("mean")
        sd = r.groupby(level="date").transform("std").replace(0.0, np.nan)
        return (r - mu) / sd

    xz = _zrank(X_train)
    yz = _zrank(y)
    ic_by_date = xz.mul(yz, axis=0).groupby(level="date").mean()   # (dates x features)
    mu = ic_by_date.mean()
    sd = ic_by_date.std(ddof=1).replace(0.0, np.nan)
    icir = (mu / sd).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return icir.sort_values(ascending=False)


def _predict_panel(model, X, y, train_mask, test_mask) -> pd.DataFrame:
    yhat = _fit_predict(model, X[train_mask], y[train_mask], X[test_mask])
    return pd.Series(yhat, index=X[test_mask].index).unstack("asset").sort_index()


def nested_wf_oos(
    X: pd.DataFrame,
    y: pd.Series,
    returns_panel: pd.DataFrame,
    *,
    model: str,
    spans: list[int],
    n_outer: int = 5,
    embargo_days: int = 2,
    k_grid: tuple[int | None, ...] = (None,),
) -> tuple[pd.DataFrame, list[tuple[int | None, int]]]:
    """Assemble OOS predictions with (feature-count K, smoothing span) chosen per outer fold.

    Per outer fold: rank features by TRAIN-only ICIR, then inner-CV over the (K, span) grid
    (K = top-K features by ICIR; None = keep all) scored by naive-book net Sharpe on the
    inner-val; pick the best (K, span); refit on the full outer-train with the top-K features
    and predict the outer-test, smoothing with the chosen span. Neither K nor span ever sees
    outer-test data. ``k_grid=(None,)`` reproduces the prior span-only behavior bit-for-bit
    (no ICIR computed). Returns (OOS panel, list of (K, span) per fold).
    """
    date_lvl = X.index.get_level_values("date")
    dates = sorted(set(date_lvl))
    outer = purged_walk_forward_folds(dates, n_folds=n_outer, embargo_days=embargo_days)
    needs_rank = any(k is not None for k in k_grid)
    pieces: list[pd.DataFrame] = []
    chosen: list[tuple[int | None, int]] = []
    for tr, te in outer:
        tr_m = date_lvl.isin(tr)
        ranked = feature_icir(X[tr_m], y[tr_m]) if needs_rank else None

        def cols_for(k: int | None):
            if k is None:
                return X.columns
            return ranked.index[:k]

        best, best_score = (k_grid[0], spans[0]), float("-inf")
        inner = purged_walk_forward_folds(tr, n_folds=1, embargo_days=embargo_days)
        if inner:
            itr, iva = inner[0]
            itr_m = date_lvl.isin(itr)
            iva_m = date_lvl.isin(iva)
            if itr_m.sum() and iva_m.sum():
                for k in k_grid:
                    cols = cols_for(k)
                    pva = _predict_panel(model, X[cols], y, itr_m, iva_m)
                    for sp in spans:
                        _, _, net = book_pnl(long_short_weights(_smooth_predictions(pva, sp)), returns_panel)
                        sc = sharpe(net)
                        if pd.notna(sc) and sc > best_score:
                            best_score, best = sc, (k, sp)
        chosen.append(best)
        te_m = date_lvl.isin(te)
        if tr_m.sum() == 0 or te_m.sum() == 0:
            continue
        k_best, span_best = best
        pte = _predict_panel(model, X[cols_for(k_best)], y, tr_m, te_m)
        pieces.append(_smooth_predictions(pte, span_best))
    if not pieces:
        return pd.DataFrame(), chosen
    return pd.concat(pieces).sort_index(), chosen

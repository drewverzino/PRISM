"""Mean-Decrease-Accuracy feature importance (López de Prado, *AFML* Ch. 8).

MDA is the causal, model-based complement to the ICIR ranking: fit the model, score it
OOS, then *permute* each feature in the test block and measure how much the OOS score
drops. A feature whose shuffling hurts the score carries real predictive information; one
whose shuffling does nothing (or helps) does not. Unlike in-sample MDI, MDA is computed on
held-out data (here: purged walk-forward test blocks), so it cannot reward overfit.

Used as a *diagnostic* (which features/families drive the sleeve's OOS rank-IC), not as a
selector — the per-fold ICIR top-K filter already selects, and E2 showed a second selector
(elastic-net L1) did not help.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from src.signals.ml.daily_harness.cv import purged_walk_forward_folds
from src.signals.ml.daily_harness.evaluate import _fit_predict, rank_ic
from src.signals.ml.daily_harness.nested_wf import feature_icir


def permutation_importance_oos(
    X: pd.DataFrame,
    y: pd.Series,
    returns_panel: pd.DataFrame,
    *,
    model: str = "linear",
    n_folds: int = 5,
    embargo_days: int = 2,
    k: int | None = 50,
    h: int = 1,
    seed: int = 0,
) -> pd.DataFrame:
    """Per-fold MDA: OOS rank-IC drop when each (top-k ICIR) feature is permuted.

    For each purged walk-forward fold: rank features by TRAIN ICIR, take the top-k (or all
    if ``k is None``), fit the model, and record the baseline OOS mean rank-IC. Then, for
    each selected feature, permute that column within the test block (breaking its
    feature↔target alignment while preserving its marginal), refit-predict, and record the
    rank-IC. Importance = baseline − permuted (mean over folds, with the per-fold std).

    Returns a DataFrame indexed by feature with columns ``importance`` (mean drop, sorted
    descending), ``std`` (across folds), and ``n_folds`` (folds the feature was selected in).
    """
    date_lvl = X.index.get_level_values("date")
    dates = sorted(set(date_lvl))
    folds = purged_walk_forward_folds(dates, n_folds=n_folds, embargo_days=embargo_days)
    rng = np.random.default_rng(seed)
    drops: dict[str, list[float]] = defaultdict(list)

    for tr, te in folds:
        tr_m = date_lvl.isin(tr)
        te_m = date_lvl.isin(te)
        if tr_m.sum() == 0 or te_m.sum() == 0:
            continue
        ranked = feature_icir(X[tr_m], y[tr_m])
        cols = list(ranked.index[:k]) if k is not None else list(X.columns)
        Xtr, ytr, Xte = X.loc[tr_m, cols], y[tr_m], X.loc[te_m, cols]
        base_pred = pd.Series(_fit_predict(model, Xtr, ytr, Xte), index=Xte.index).unstack("asset").sort_index()
        base_ic = rank_ic(base_pred, returns_panel, h=h).mean()
        for f in cols:
            Xte_perm = Xte.copy()
            Xte_perm[f] = rng.permutation(Xte_perm[f].to_numpy())
            perm_pred = pd.Series(_fit_predict(model, Xtr, ytr, Xte_perm), index=Xte.index).unstack("asset").sort_index()
            perm_ic = rank_ic(perm_pred, returns_panel, h=h).mean()
            drops[f].append(float(base_ic - perm_ic))

    rows = {
        f: {"importance": float(np.mean(v)), "std": float(np.std(v)), "n_folds": len(v)}
        for f, v in drops.items()
    }
    out = pd.DataFrame.from_dict(rows, orient="index")
    if out.empty:
        return out
    return out.sort_values("importance", ascending=False)

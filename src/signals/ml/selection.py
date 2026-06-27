"""Inner-loop model selection by OOS rank IC + turnover tiebreaker (Decision 4).

Forward-chaining CV inside a single outer training window. For each candidate
model we fit on an inner-train prefix and score the inner-test slice, accumulate
rank IC (Spearman, cross-sectional) and signal turnover. Selection = highest mean
IC; ties within IC_TIE are broken by lower turnover so we never pick a high-churn
model that would die net-of-cost."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.ml.models import MODEL_NAMES
from src.signals.ml.pipeline import MLBookPipeline
from src.validation.ic_diagnostics import cross_sectional_ic, forward_returns

IC_TIE = 0.005  # IC differences below this are "ties" -> use turnover


def _turnover(scores: pd.DataFrame) -> float:
    """Mean absolute week-over-week change of the score panel (annualized-free)."""
    return float(scores.diff().abs().mean().mean())


def _select_best(results: list[dict], ic_tie: float = IC_TIE) -> dict:
    """Highest-mean-IC model; near-ties (within ``ic_tie``) broken by lower turnover."""
    best_ic = max(r["mean_ic"] for r in results)
    contenders = [r for r in results if best_ic - r["mean_ic"] <= ic_tie]
    return min(contenders, key=lambda r: r["turnover"])


def select_model(
    panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    horizon: int,
    train_dates: pd.Index,
    n_inner: int = 3,
) -> dict:
    """Return {model_name, mean_ic, turnover} chosen on inner forward-chaining CV."""
    fwd = forward_returns(returns_panel, horizon)  # spans full window; read only via fwd.loc[inner_test] (inner_test ⊂ train_dates)
    # Forward-chaining splits over the train window: growing prefix -> next slice.
    fold_size = len(train_dates) // (n_inner + 1)
    results = []
    for name in MODEL_NAMES:
        ics, turns = [], []
        for k in range(1, n_inner + 1):
            inner_train_end = train_dates[fold_size * k - 1]
            inner_test = train_dates[fold_size * k: fold_size * (k + 1)]
            if len(inner_test) == 0:
                continue
            try:
                pipe = MLBookPipeline(model_name=name, horizon=horizon).fit(
                    {f: p.loc[: inner_train_end] for f, p in panels.items()},
                    returns_panel.loc[: inner_train_end],
                    train_end=inner_train_end,
                )
                scores = pipe.predict({f: p.loc[inner_test] for f, p in panels.items()})
            except ValueError:
                continue
            ic = cross_sectional_ic(scores, fwd.loc[inner_test])
            if len(ic):
                ics.append(float(ic.mean()))
                turns.append(_turnover(scores))
        if ics:
            results.append({"model_name": name,
                            "mean_ic": float(np.mean(ics)),
                            "turnover": float(np.mean(turns))})

    if not results:
        # Degenerate fallback: no fold produced a usable IC.
        return {"model_name": "elastic_net", "mean_ic": float("nan"), "turnover": float("nan")}
    return _select_best(results)

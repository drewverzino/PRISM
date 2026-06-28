"""Per-book meta-labeling: triple-barrier labels + a linear P(act) classifier.

Spec: docs/superpowers/specs/2026-06-27-meta-labeling-target-design.md. The hand-built book
gives direction (primary); this learns a confidence/conviction gate. Causal: labels use only the
asset's forward path realized within the train window (purged by horizon); features use the
existing causal panels. Linear-first (logistic); no GBT.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.signals.ml.coverage import select_covered_columns, zero_impute


def label_from_path(cum_signed: np.ndarray, barrier: float) -> int:
    """Triple-barrier label on a direction-signed cumulative-return path.

    Returns 1 if the path reaches +barrier before -barrier (profit-take first); 0 if -barrier
    first (stop first); on time-out (neither touched), 1 if the final signed return > 0 else 0.
    """
    for v in cum_signed:
        if v >= barrier:
            return 1
        if v <= -barrier:
            return 0
    return 1 if cum_signed[-1] > 0 else 0


def triple_barrier_label_matrix(book_signal, returns_panel, vol_panel, horizon, k, train_dates):
    """{(date, asset): 0/1} for train cells with a non-flat signal and a full realized h-path."""
    dates = returns_panel.index
    pos_of = {d: i for i, d in enumerate(dates)}
    arr = returns_panel.to_numpy()
    out: dict[tuple, int] = {}
    scale = math.sqrt(horizon / 365.0)
    for d in train_dates:
        i = pos_of.get(d)
        if i is None or i + 1 + horizon > len(dates):
            continue                                   # no full forward window -> not realized -> skip (purge)
        for j, a in enumerate(returns_panel.columns):
            s = book_signal.at[d, a] if a in book_signal.columns else np.nan
            v = vol_panel.at[d, a] if a in vol_panel.columns else np.nan
            if not np.isfinite(s) or s == 0 or not np.isfinite(v) or v <= 0:
                continue
            path = arr[i + 1: i + 1 + horizon, j]
            if np.isnan(path).any():
                continue
            cum_signed = (1.0 if s > 0 else -1.0) * np.cumsum(path)
            out[(d, a)] = label_from_path(cum_signed, k * v * scale)
    return out


class MetaLabelPipeline:
    """Linear logistic secondary model: features -> P(act). Causal, per-fold refit."""

    def __init__(self, horizon: int, k: float = 1.0, min_coverage: float = 0.60,
                 min_obs: int = 50, embargo: int = 0, C: float = 1.0) -> None:
        self.horizon, self.k = horizon, k
        self.min_coverage, self.min_obs, self.embargo, self.C = min_coverage, min_obs, embargo, C
        self.feature_names_: list[str] = []
        self.last_train_date_: str | None = None
        self.train_base_rate_: float = float("nan")
        self._scaler: StandardScaler | None = None
        self._model = None

    def _stack(self, panels, names, dates):
        return pd.DataFrame({f: panels[f].reindex(index=dates).stack() for f in names})

    def fit(self, book_signal, returns_panel, vol_panel, panels, train_end):
        dates = next(iter(panels.values())).index
        end_pos = int(dates.get_indexer([train_end])[0])
        last_pos = end_pos - self.horizon - self.embargo            # purge: labels realized <= train_end
        if last_pos < 0:
            raise ValueError("train window shorter than horizon")
        train_dates = dates[: last_pos + 1]
        self.last_train_date_ = str(train_dates[-1])[:10]           # ISO date str (annotated str | None)
        labels = triple_barrier_label_matrix(
            book_signal, returns_panel, vol_panel, self.horizon, self.k, train_dates)
        if len(labels) < self.min_obs:
            raise ValueError(f"insufficient labeled rows: {len(labels)} < {self.min_obs}")
        mask = pd.Series(dates.isin(train_dates), index=dates)
        self.feature_names_ = select_covered_columns(panels, mask, self.min_coverage)
        if not self.feature_names_:
            raise ValueError("no panels meet min_coverage on the train window")
        y = pd.Series(labels)                                       # MultiIndex (date, asset)
        X = zero_impute(self._stack(panels, self.feature_names_, train_dates))
        # Align label-index level names to X's. When real callers grid-align panels with a
        # *named* index (_to_grid sets name="date") but y comes from a tuple-keyed dict
        # (unnamed), the name mismatch makes pandas attempt a partial level-join on the
        # repeating `date` level -> NotImplementedError. Matching names forces a full
        # (date, asset) tuple-join. (Synthetic unnamed-index tests do not hit this.)
        y.index = y.index.set_names(X.index.names)
        joined = X.join(y.rename("__y__"), how="inner").dropna(subset=["__y__"])
        if joined["__y__"].nunique() < 2:
            raise ValueError("only one label class present on the train window")
        self.train_base_rate_ = float(joined["__y__"].mean())
        self._scaler = StandardScaler().fit(joined[self.feature_names_].to_numpy())
        Xs = self._scaler.transform(joined[self.feature_names_].to_numpy())
        self._model = LogisticRegression(
            C=self.C, max_iter=2000, class_weight="balanced", solver="lbfgs"
        ).fit(Xs, joined["__y__"].astype(int).to_numpy())
        return self

    def predict(self, panels):
        if self._model is None:
            raise RuntimeError("call fit() first")
        ref = next(iter(panels.values()))
        dates, cols = ref.index, ref.columns
        X = zero_impute(self._stack(panels, self.feature_names_, dates))
        p = pd.Series(self._model.predict_proba(self._scaler.transform(X.to_numpy()))[:, 1],
                      index=X.index)
        return p.unstack().reindex(index=dates, columns=cols).fillna(0.0)

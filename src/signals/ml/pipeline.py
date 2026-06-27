"""Per-book ML pipeline: panels -> causal scale -> linear model -> [-1,+1] score.

Validation/fit-once mode. The expanding-window production wrapper lives in
``book_ml.py`` and reuses this fit/predict. Causality: training rows are only
those (asset, date) pairs whose forward target window is realized by
``train_end`` (mirrors ``signal_weight_opt.learn_signal_weights_at``)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.signals.ml.coverage import select_covered_columns, zero_impute
from src.signals.ml.models import make_model
from src.signals.ml.target import demeaned_forward_return, winsorize_causal


class MLBookPipeline:
    """Fit a linear aggregation of a book's per-signal panels, causally."""

    def __init__(
        self,
        model_name: str = "elastic_net",
        horizon: int = 21,
        min_coverage: float = 0.60,
        winsor_q: float = 0.01,
        min_obs: int = 200,
        embargo: int = 0,
    ) -> None:
        self.model_name = model_name
        self.horizon = horizon
        self.min_coverage = min_coverage
        self.winsor_q = winsor_q
        self.min_obs = min_obs
        self.embargo = embargo               # extra purge days after the horizon (spec §6 embargo)
        self.feature_names_: list[str] = []
        self.last_train_date_: str | None = None
        self._scaler: StandardScaler | None = None
        self._model = None

    def _stack(self, panels: dict[str, pd.DataFrame], names: list[str],
               dates: pd.Index) -> pd.DataFrame:
        """Stack selected *panels* at *dates* into a long ``(date, asset) × feature`` frame.

        *dates* is the subset to reindex to — training dates in ``fit``, all dates
        in ``predict``.
        """
        return pd.DataFrame({f: panels[f].reindex(index=dates).stack() for f in names})

    def fit(self, panels: dict[str, pd.DataFrame], returns_panel: pd.DataFrame,
            train_end: str) -> "MLBookPipeline":
        ref = next(iter(panels.values()))
        dates = ref.index
        end_pos = int(dates.get_indexer([train_end])[0])
        last_train_pos = end_pos - self.horizon - self.embargo   # purge horizon + embargo (spec §6)
        if last_train_pos < 0:
            raise ValueError("train window shorter than horizon")
        train_dates = dates[: last_train_pos + 1]
        self.last_train_date_ = train_dates[-1]

        train_mask = pd.Series(dates.isin(train_dates), index=dates)
        self.feature_names_ = select_covered_columns(panels, train_mask, self.min_coverage)
        if not self.feature_names_:
            raise ValueError(
                f"no panels meet min_coverage={self.min_coverage}; "
                "all signals are too sparse on the training window"
            )

        target = demeaned_forward_return(returns_panel, self.horizon)
        X = zero_impute(self._stack(panels, self.feature_names_, train_dates))
        y = target.reindex(index=dates).loc[train_dates].stack()
        long = X.join(y.rename("__y__")).dropna(subset=["__y__"])
        if len(long) < self.min_obs:
            raise ValueError(f"insufficient training rows: {len(long)} < {self.min_obs}")

        y_w, _, _ = winsorize_causal(
            long["__y__"], pd.Series(True, index=long.index), q=self.winsor_q)
        self._scaler = StandardScaler().fit(long[self.feature_names_].to_numpy())
        Xs = self._scaler.transform(long[self.feature_names_].to_numpy())
        self._model = make_model(self.model_name).fit(Xs, y_w.to_numpy())
        return self

    def predict(self, panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
        if self._model is None or self._scaler is None:
            raise RuntimeError("call fit() before predict()")
        ref = next(iter(panels.values()))
        dates, cols = ref.index, ref.columns
        X = zero_impute(self._stack(panels, self.feature_names_, dates))
        raw = pd.Series(self._model.predict(self._scaler.transform(X.to_numpy())),
                        index=X.index)
        pred = raw.unstack()                      # (dates × assets)
        pred = pred.reindex(index=dates, columns=cols)
        # Causal cross-sectional z then tanh squash to [-1, +1].
        mu = pred.mean(axis=1)
        sd = pred.std(axis=1).clip(lower=1e-8)
        z = pred.sub(mu, axis=0).div(sd, axis=0).clip(-3, 3)
        return np.tanh(z / 2).clip(-1.0, 1.0)

"""MLBook: expanding-window production scoring for a per-book ML model.

Wraps a BaseBook's compute_panels() and a FROZEN model_name in a monthly-refit
expanding-window loop (mirrors signal_weight_opt.rolling_signal_weights). At each
refit date the model is refit on data <= cutoff (purged by horizon); scores
between refits use the last fitted model. Output is the (dates × assets) [-1,+1]
panel consumed by pipeline_v4 via book_scores_override."""
from __future__ import annotations

import pandas as pd

from src.signals.base import BaseBook
from src.signals.ml.pipeline import MLBookPipeline


class MLBook(BaseBook):
    """Per-book ML score with causal expanding-window refit."""

    name: str = "ml"

    def __init__(self, base_book: BaseBook, model_name: str, horizon: int,
                 refit_freq: int = 21, min_obs: int = 150,
                 score_end: str | None = None) -> None:
        self.base_book = base_book
        self.name = f"{base_book.name}_ml"
        self.model_name = model_name
        self.horizon = horizon
        self.refit_freq = refit_freq
        self.min_obs = min_obs
        self.score_end = score_end

    def compute(self, fs) -> pd.DataFrame:
        panels = self.base_book.compute_panels(fs)
        returns_panel = fs.log_returns_panel(horizon=1)
        ref = next(iter(panels.values()))
        dates = ref.index
        if self.score_end is not None:
            dates = dates[dates <= self.score_end]

        out = pd.DataFrame(index=dates, columns=ref.columns, dtype=float)
        pipe: MLBookPipeline | None = None
        # Refit on an expanding window every refit_freq days; first refit once
        # enough realized rows exist (min_obs + horizon).
        for i in range(0, len(dates), self.refit_freq):
            cutoff = dates[i]
            if i < self.min_obs + self.horizon:
                continue
            try:
                pipe = MLBookPipeline(model_name=self.model_name, horizon=self.horizon,
                                      min_obs=self.min_obs).fit(
                    {f: p.loc[:cutoff] for f, p in panels.items()},
                    returns_panel.loc[:cutoff], train_end=cutoff)
            except ValueError:
                continue
            # Score the block up to the next refit with this frozen model.
            block_end = dates[min(i + self.refit_freq, len(dates)) - 1]
            block = {f: p.loc[:block_end] for f, p in panels.items()}
            scores = pipe.predict(block)
            seg = scores.loc[cutoff:block_end]
            out.loc[seg.index] = seg
        return out.fillna(0.0).clip(-1.0, 1.0)

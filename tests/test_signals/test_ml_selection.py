import numpy as np
import pandas as pd

from src.signals.ml.selection import select_model


def _signal_panels(n=400, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    cols = ["BTC", "ETH", "SOL", "LINK"]
    rp = pd.DataFrame(rng.normal(0, 0.02, (n, 4)), index=dates, columns=cols)
    fwd = rp.rolling(7).sum().shift(-7)
    # `good` intentionally carries signal (built from forward returns) so selection
    # has something to find — this is TEST data, not production. The leakage guard
    # under test is that select_model only consumes train_dates.
    good = fwd.sub(fwd.mean(axis=1), axis=0).fillna(0.0).clip(-3, 3)
    panels = {"good": (good + rng.normal(0, 0.3, (n, 4))).clip(-3, 3),
              "noise": pd.DataFrame(rng.normal(0, 1, (n, 4)), index=dates, columns=cols)}
    return panels, rp, dates


class TestSelection:
    def test_returns_a_known_model_and_score(self):
        panels, rp, dates = _signal_panels()
        choice = select_model(panels, rp, horizon=7,
                              train_dates=dates[: 300], n_inner=3)
        assert choice["model_name"] in ("elastic_net", "pls")
        assert "mean_ic" in choice and "turnover" in choice

    def test_does_not_use_dates_after_train(self):
        panels, rp, dates = _signal_panels()
        # Corrupt all panel data after index 300 with NaN; selection must still
        # work using only train_dates -> proves it never reads panels beyond train.
        for p in panels.values():
            p.iloc[300:] = np.nan
        choice = select_model(panels, rp, horizon=7,
                              train_dates=dates[: 300], n_inner=3)
        assert choice["model_name"] in ("elastic_net", "pls")

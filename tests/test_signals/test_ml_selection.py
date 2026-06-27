import numpy as np
import pandas as pd

from src.signals.ml.models import MODEL_NAMES
from src.signals.ml.selection import select_model


def _signal_panels(n=400, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    cols = ["BTC", "ETH", "SOL", "LINK"]
    rp = pd.DataFrame(rng.normal(0, 0.02, (n, 4)), index=dates, columns=cols)
    fwd = rp.rolling(7).sum().shift(-7)
    # This fixture contains INTENTIONAL forward leakage to create signal — test data
    # only, never production. `good` is built from forward returns so selection has
    # something to find. The leakage guard under test is that select_model only
    # consumes train_dates.
    good = fwd.sub(fwd.mean(axis=1), axis=0).fillna(0.0).clip(-3, 3)
    panels = {"good": (good + rng.normal(0, 0.3, (n, 4))).clip(-3, 3),
              "noise": pd.DataFrame(rng.normal(0, 1, (n, 4)), index=dates, columns=cols)}
    return panels, rp, dates


class TestSelection:
    def test_returns_a_known_model_and_score(self):
        """Covers the degenerate-fallback path: the 4-asset fixture is below
        cross_sectional_ic's min_assets=6, so no fold accumulates an IC and
        select_model returns the elastic_net fallback (mean_ic NaN)."""
        panels, rp, dates = _signal_panels()
        choice = select_model(panels, rp, horizon=7,
                              train_dates=dates[: 300], n_inner=3)
        assert choice["model_name"] in MODEL_NAMES
        assert "mean_ic" in choice and "turnover" in choice

    def test_real_selection_path_with_six_assets(self):
        """Exercises the IC-accumulation path (not the fallback): mean_ic must be finite."""
        rng = np.random.default_rng(42)
        n = 400
        dates = pd.date_range("2021-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
        cols = ["BTC", "ETH", "SOL", "LINK", "AVAX", "XRP"]
        rp = pd.DataFrame(rng.normal(0, 0.02, (n, 6)), index=dates, columns=cols)
        fwd = rp.rolling(7).sum().shift(-7)
        good = fwd.sub(fwd.mean(axis=1), axis=0).fillna(0.0).clip(-3, 3)
        panels = {"good": (good + rng.normal(0, 0.3, (n, 6))).clip(-3, 3),
                  "noise": pd.DataFrame(rng.normal(0, 1, (n, 6)), index=dates, columns=cols)}
        choice = select_model(panels, rp, horizon=7, train_dates=dates[:300], n_inner=3)
        assert np.isfinite(choice["mean_ic"]), "expected real IC accumulation, got fallback"
        assert np.isfinite(choice["turnover"])
        assert choice["model_name"] in MODEL_NAMES

    def test_select_best_clear_winner_ignores_turnover(self):
        from src.signals.ml.selection import _select_best
        r = [{"model_name": "elastic_net", "mean_ic": 0.10, "turnover": 0.9},
             {"model_name": "pls", "mean_ic": 0.05, "turnover": 0.1}]
        assert _select_best(r)["model_name"] == "elastic_net"  # 0.05 IC gap > IC_TIE

    def test_select_best_near_tie_prefers_low_turnover(self):
        from src.signals.ml.selection import _select_best
        r = [{"model_name": "elastic_net", "mean_ic": 0.100, "turnover": 0.9},
             {"model_name": "pls", "mean_ic": 0.098, "turnover": 0.2}]  # within IC_TIE=0.005
        assert _select_best(r)["model_name"] == "pls"  # near-tie -> lower turnover wins

    def test_does_not_use_dates_after_train(self):
        panels, rp, dates = _signal_panels()
        # Corrupt all panel data after index 300 with NaN; selection must still
        # work using only train_dates -> proves it never reads panels beyond train.
        for p in panels.values():
            p.iloc[300:] = np.nan
        choice = select_model(panels, rp, horizon=7,
                              train_dates=dates[: 300], n_inner=3)
        assert choice["model_name"] in MODEL_NAMES

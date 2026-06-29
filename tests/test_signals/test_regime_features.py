from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from src.signals.ml.daily_harness.regime_features import augment_with_regime


def _panel(dates, assets, val):
    return pd.DataFrame(val, index=dates, columns=assets)


def test_augment_with_regime_no_interactions():
    dates = ["2022-01-01", "2022-01-02", "2022-01-03"]
    assets = ["BTC", "ETH"]
    lib = {"f1": _panel(dates, assets, 1.0)}
    post = pd.DataFrame(
        {"p_trending": [0.7, 0.6, 0.5], "p_choppy": [0.2, 0.3, 0.3], "p_stress": [0.1, 0.1, 0.2]},
        index=dates,
    )
    out = augment_with_regime(lib, post, assets, interactions=False)
    # base + 3 broadcast posteriors
    assert set(out) == {"f1", "regime_p_trending", "regime_p_choppy", "regime_p_stress"}
    # posterior broadcast to every asset column
    assert out["regime_p_trending"].loc["2022-01-01", "ETH"] == pytest.approx(0.7)
    assert list(out["regime_p_trending"].columns) == assets


def test_augment_with_regime_interactions():
    dates = ["2022-01-01", "2022-01-02"]
    assets = ["BTC", "ETH"]
    lib = {"f1": _panel(dates, assets, 2.0)}
    post = pd.DataFrame(
        {"p_trending": [0.5, 0.4], "p_choppy": [0.3, 0.4], "p_stress": [0.2, 0.2]}, index=dates,
    )
    out = augment_with_regime(lib, post, assets, interactions=True)
    # base + 3 posteriors + (1 feature × 3 regimes) interactions
    assert "f1_x_p_trending" in out
    assert out["f1_x_p_trending"].loc["2022-01-01", "BTC"] == pytest.approx(2.0 * 0.5)
    assert len(out) == 1 + 3 + 3
    assert out["f1_x_p_trending"].shape == (2, 2)


@pytest.mark.skipif(not os.path.exists(__import__("src.config", fromlist=["DB_PATH"]).DB_PATH),
                    reason="needs real prism.db")
def test_regime_posterior_panel_smoke():
    from src.config import DB_PATH, DEFAULT_SYMBOLS
    from src.data.features import FeatureStore
    from src.data.store import DataStore
    from src.signals.ml.daily_harness.regime_features import regime_posterior_panel
    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, "2022-01-01", "2023-06-01")
    post = regime_posterior_panel(fs, DEFAULT_SYMBOLS)
    assert set(["p_trending", "p_choppy", "p_stress"]).issubset(post.columns)
    assert len(post) > 0 and isinstance(post.index[0], str)
    # posteriors are probabilities in [0,1]
    sub = post[["p_trending", "p_choppy", "p_stress"]].to_numpy()
    assert np.nanmin(sub) >= -1e-9 and np.nanmax(sub) <= 1 + 1e-9

import numpy as np
import pandas as pd

from src.signals.ml.pipeline import MLBookPipeline


def _toy(n=200, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    cols = ["BTC", "ETH", "SOL", "LINK"]
    rp = pd.DataFrame(rng.normal(0, 0.02, (n, 4)), index=dates, columns=cols)
    # intentionally uses future returns to guarantee signal-target correlation in this toy fixture (not a lookahead)
    sig = rp.shift(-7).rolling(7).sum().shift(0).sub(
        rp.shift(-7).rolling(7).sum().mean(axis=1), axis=0).fillna(0.0)
    panels = {"good": (sig + rng.normal(0, 0.5, (n, 4))).clip(-3, 3),
              "noise": pd.DataFrame(rng.normal(0, 1, (n, 4)), index=dates, columns=cols)}
    return panels, rp, dates


class TestPipeline:
    def test_fit_does_not_use_unrealized_rows(self):
        panels, rp, dates = _toy()
        pipe = MLBookPipeline(model_name="elastic_net", horizon=7)
        train_end = dates[100]
        pipe.fit(panels, rp, train_end=train_end)
        assert pipe.last_train_date_ <= dates[100 - 7]

    def test_predict_interface_contract(self):
        panels, rp, dates = _toy()
        pipe = MLBookPipeline(model_name="elastic_net", horizon=7).fit(
            panels, rp, train_end=dates[150])
        scores = pipe.predict(panels)
        from src.signals.base import validate_forecast
        assert list(scores.columns) == list(rp.columns)
        assert scores.index.equals(rp.index)
        valid = scores.stack().dropna()
        assert (valid.abs() <= 1.0 + 1e-6).all()
        validate_forecast(scores, book_name="ct_ml")  # must not raise

    def test_drops_sparse_columns(self):
        panels, rp, dates = _toy()
        panels["allnan"] = panels["good"] * np.nan
        pipe = MLBookPipeline(model_name="elastic_net", horizon=7).fit(
            panels, rp, train_end=dates[150])
        assert "allnan" not in pipe.feature_names_

    def test_fit_raises_when_too_few_rows(self):
        import pytest
        panels, rp, dates = _toy()
        pipe = MLBookPipeline(model_name="elastic_net", horizon=7, min_obs=100000)
        with pytest.raises(ValueError, match="insufficient training rows"):
            pipe.fit(panels, rp, train_end=dates[150])

    def test_fit_raises_when_all_panels_sparse(self):
        import pytest
        panels, rp, dates = _toy()
        sparse = {k: v * np.nan for k, v in panels.items()}
        pipe = MLBookPipeline(model_name="elastic_net", horizon=7)
        with pytest.raises(ValueError, match="min_coverage|sparse"):
            pipe.fit(sparse, rp, train_end=dates[150])

    def test_predict_before_fit_raises(self):
        import pytest
        panels, rp, dates = _toy()
        pipe = MLBookPipeline(model_name="elastic_net", horizon=7)
        with pytest.raises(RuntimeError, match="fit"):
            pipe.predict(panels)

import numpy as np

from src.signals.ml.models import MODEL_NAMES, make_model


class TestModels:
    def test_known_names(self):
        assert set(MODEL_NAMES) == {"elastic_net", "ridge", "lasso", "pls"}

    def test_fit_predict_shape_and_determinism(self):
        rng = np.random.default_rng(0)
        X = rng.normal(0, 1, (200, 5))
        y = X[:, 0] * 0.3 + rng.normal(0, 0.1, 200)
        for name in MODEL_NAMES:
            m1 = make_model(name).fit(X, y)
            m2 = make_model(name).fit(X, y)
            p1, p2 = m1.predict(X), m2.predict(X)
            assert p1.shape == (200,)
            assert np.allclose(p1, p2), f"{name} not deterministic"

    def test_unknown_name_raises(self):
        import pytest
        with pytest.raises(ValueError, match="unknown model"):
            make_model("xgboost")

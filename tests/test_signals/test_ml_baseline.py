import numpy as np
import pandas as pd

from src.signals.ml.baseline import equal_weight_book_score


class TestBaseline:
    def test_equal_weight_mean_then_tanh(self):
        idx = pd.RangeIndex(5)
        a = pd.DataFrame(np.ones((5, 2)), index=idx, columns=["BTC", "ETH"])
        b = pd.DataFrame(-np.ones((5, 2)), index=idx, columns=["BTC", "ETH"])
        out = equal_weight_book_score({"a": a, "b": b})
        # equal-weight mean of +1 and -1 = 0 -> tanh(0)=0
        assert np.allclose(out.values, 0.0)

    def test_output_in_range_and_nan_aware(self):
        idx = pd.RangeIndex(5)
        a = pd.DataFrame(np.full((5, 2), 3.0), index=idx, columns=["BTC", "ETH"])
        a.iloc[0, 0] = np.nan
        out = equal_weight_book_score({"a": a})
        valid = out.stack().dropna()
        assert (valid.abs() <= 1.0 + 1e-6).all()

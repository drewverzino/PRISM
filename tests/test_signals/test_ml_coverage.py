import numpy as np
import pandas as pd

from src.signals.ml.coverage import select_covered_columns, zero_impute


def _panels():
    idx = pd.RangeIndex(10)
    full = pd.DataFrame(np.ones((10, 2)), index=idx, columns=["BTC", "ETH"])
    sparse = full.copy()
    sparse.iloc[:8] = np.nan  # 20% coverage
    return {"good": full, "bad": sparse}


class TestCoverage:
    def test_drops_low_coverage_columns(self):
        panels = _panels()
        train_mask = pd.Series(True, index=panels["good"].index)
        kept = select_covered_columns(panels, train_mask, min_coverage=0.60)
        assert "good" in kept and "bad" not in kept

    def test_zero_impute_fills_nan_only(self):
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
        out = zero_impute(df)
        assert out["a"].tolist() == [1.0, 0.0, 3.0]

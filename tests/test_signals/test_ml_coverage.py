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

    def test_late_arriving_dense_feature_kept(self):
        # A feature whose data starts 60% into the window but is dense afterward
        # (40% available) is KEPT — judged on its post-inception coverage, not the
        # whole anchored window (where it'd be 40% < 60% and the old gate dropped it).
        # This is the liquidations/DVOL/OI case on the anchored-2020 expanding folds.
        idx = pd.RangeIndex(100)
        late = pd.DataFrame(np.ones((100, 3)), index=idx, columns=["BTC", "ETH", "SOL"])
        late.iloc[:60] = np.nan  # data begins at row 60
        train_mask = pd.Series(True, index=idx)
        kept = select_covered_columns({"late": late}, train_mask, min_coverage=0.60)
        assert "late" in kept

    def test_too_briefly_available_dropped(self):
        # A feature available for < min_avail_frac of the window (just appeared, no
        # usable history) is dropped even if dense over its short available span.
        idx = pd.RangeIndex(100)
        brief = pd.DataFrame(np.ones((100, 3)), index=idx, columns=["BTC", "ETH", "SOL"])
        brief.iloc[:90] = np.nan  # only the last 10% is available
        train_mask = pd.Series(True, index=idx)
        kept = select_covered_columns({"brief": brief}, train_mask, min_coverage=0.60)
        assert "brief" not in kept

    def test_zero_impute_fills_nan_only(self):
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
        out = zero_impute(df)
        assert out["a"].tolist() == [1.0, 0.0, 3.0]

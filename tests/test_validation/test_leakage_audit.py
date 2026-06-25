import numpy as np
import pandas as pd
import pytest
from src.validation.leakage_audit import causality_max_diff, assert_causal


def _series(vals):
    idx = pd.date_range("2020-01-01", periods=len(vals), freq="D")
    return pd.Series(vals, index=idx)


def test_causal_component_zero_diff():
    # expanding mean shifted by 1 is causal: value at t uses only data < t
    full = _series(np.arange(100.0))
    short = full.iloc[:60].expanding().mean().shift(1)
    long = full.expanding().mean().shift(1)
    cut = short.index[-1]
    assert causality_max_diff(short, long, cut) == pytest.approx(0.0, abs=1e-12)
    assert_causal(short, long, cut, name="expanding_mean")


def test_noncausal_component_detected():
    # full-sample z-score: value at t depends on the WHOLE sample -> leaks
    full = _series(np.arange(100.0))
    short = (full.iloc[:60] - full.iloc[:60].mean()) / full.iloc[:60].std()
    long = (full - full.mean()) / full.std()
    cut = short.index[-1]
    assert causality_max_diff(short, long, cut) > 1e-6
    with pytest.raises(AssertionError):
        assert_causal(short, long, cut, name="full_zscore")


@pytest.mark.slow
def test_rolling_ic_weights_are_causal():
    from src.config import DB_PATH, DEFAULT_SYMBOLS
    from src.data.store import DataStore
    from src.data.features import FeatureStore
    from src.portfolio.pipeline_v4 import _compute_books_parallel
    from src.portfolio.combiner import compute_rolling_book_ic_weights

    def ic_for(end):
        s = DataStore(DB_PATH)
        fs = FeatureStore(store=s, symbols=DEFAULT_SYMBOLS, start="2019-11-01", end=end)
        bs = _compute_books_parallel(fs)
        rp = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in DEFAULT_SYMBOLS})
        icw = compute_rolling_book_ic_weights(bs, rp, lookback=None, refit_freq=21, ic_horizon=7, min_obs=90)
        s.close()
        return icw

    short = ic_for("2024-09-30")
    long = ic_for("2026-06-13")
    cut = pd.Timestamp("2024-06-30")
    for book in short:
        d = assert_causal(short[book], long[book], cut, name=f"rolling_ic[{book}]")
        assert d == 0.0

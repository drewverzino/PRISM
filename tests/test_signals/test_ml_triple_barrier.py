"""Hermetic tests for triple-barrier labeling + average uniqueness (AFML Ch. 3 & 4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.ml.daily_harness.triple_barrier import average_uniqueness, triple_barrier_target


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2022-01-01", periods=n, freq="D")


def test_triple_barrier_early_touch_and_time_barrier():
    d = _dates(6)
    cols = ["A", "B"]
    # A: big +10% on day after t0 -> crosses +pt*sigma at k=1. B: tiny drifts -> time barrier.
    rets = pd.DataFrame(
        {
            "A": [0.0, 0.10, 0.01, 0.01, 0.01, 0.0],
            "B": [0.0, 0.001, 0.001, 0.001, 0.001, 0.0],
        },
        index=d,
    )
    vol = pd.DataFrame(0.02, index=d, columns=cols)  # up barrier = +0.02, dn = -0.02
    tgt, hor = triple_barrier_target(rets, vol, pt=1.0, sl=1.0, max_h=3, demean=False)
    # A at t0: cumret_1 = 0.10 >= 0.02 -> touch at horizon 1, realized 0.10
    assert hor.loc[d[0], "A"] == 1.0
    assert tgt.loc[d[0], "A"] == pytest.approx(0.10 / 0.02)
    # B at t0: cum over 3 days = 0.003 < 0.02, never touches -> time barrier h=3
    assert hor.loc[d[0], "B"] == 3.0


def test_triple_barrier_demean_zero_mean_rows():
    d = _dates(8)
    cols = ["A", "B", "C"]
    rng = np.random.default_rng(0)
    rets = pd.DataFrame(rng.normal(0, 0.03, (8, 3)), index=d, columns=cols)
    vol = pd.DataFrame(0.03, index=d, columns=cols)
    tgt, _ = triple_barrier_target(rets, vol, pt=1.0, sl=1.0, max_h=3, demean=True)
    row_means = tgt.dropna(how="all").mean(axis=1).dropna()
    np.testing.assert_allclose(row_means.to_numpy(), 0.0, atol=1e-12)


def test_triple_barrier_bad_horizon():
    d = _dates(3)
    rets = pd.DataFrame({"A": [0.0, 0.0, 0.0]}, index=d)
    vol = pd.DataFrame({"A": [0.02, 0.02, 0.02]}, index=d)
    with pytest.raises(ValueError):
        triple_barrier_target(rets, vol, max_h=0)


def test_triple_barrier_bad_scale():
    d = _dates(3)
    rets = pd.DataFrame({"A": [0.0, 0.0, 0.0]}, index=d)
    vol = pd.DataFrame({"A": [0.02, 0.02, 0.02]}, index=d)
    with pytest.raises(ValueError):
        triple_barrier_target(rets, vol, max_h=2, barrier_scale="nope")


def test_triple_barrier_sqrt_widens_barriers_delays_touch():
    # cumulative path rises slowly: cum1=0.015, cum2=0.025, cum3=0.025; sigma=0.02.
    # flat up-barrier = 0.02 -> cum2 (0.025) >= 0.02 touches at k=2.
    # sqrt up-barrier at k=2 = 0.02*sqrt2 = 0.0283 -> cum2 (0.025) < 0.0283, k=3 barrier
    # 0.02*sqrt3 = 0.0346 -> cum3 (0.025) < 0.0346 -> no touch -> time barrier h=3.
    d = _dates(6)
    rets = pd.DataFrame({"A": [0.0, 0.015, 0.010, 0.0, 0.0, 0.0],
                         "B": [0.0, 0.015, 0.010, 0.0, 0.0, 0.0]}, index=d)
    vol = pd.DataFrame(0.02, index=d, columns=["A", "B"])
    _, hflat = triple_barrier_target(rets, vol, pt=1.0, sl=1.0, max_h=3, demean=False, barrier_scale="flat")
    _, hsqrt = triple_barrier_target(rets, vol, pt=1.0, sl=1.0, max_h=3, demean=False, barrier_scale="sqrt")
    assert hflat.loc[d[0], "A"] == 2.0   # flat touches earlier
    assert hsqrt.loc[d[0], "A"] == 3.0   # sqrt gives the path room -> time barrier


def test_average_uniqueness_isolated_vs_overlapping():
    d = _dates(5)
    # Single asset. t0 spans [0,3) overlapping t1 [1,2) and t2 [2,3); t3 [3,4) is isolated.
    hor = pd.DataFrame({"A": [3.0, 1.0, 1.0, 1.0, np.nan]}, index=d)
    uniq = average_uniqueness(hor)
    # all finite weights in (0,1]
    vals = uniq["A"].dropna()
    assert (vals > 0).all() and (vals <= 1.0 + 1e-9).all()
    # t0 shares its span with t1/t2 -> uniqueness < 1 (= mean(1/[1,2,2]) = 0.667)
    assert uniq.loc[d[0], "A"] == pytest.approx((1 + 0.5 + 0.5) / 3)
    # t3 spans [3,4) with no other live label -> uniqueness 1.0
    assert uniq.loc[d[3], "A"] == pytest.approx(1.0)
    # NaN horizon -> NaN weight
    assert np.isnan(uniq.loc[d[4], "A"])


def test_average_uniqueness_all_isolated_equals_one():
    d = _dates(4)
    hor = pd.DataFrame({"A": [1.0, 1.0, 1.0, 1.0]}, index=d)  # non-overlapping single-day labels
    uniq = average_uniqueness(hor)
    np.testing.assert_allclose(uniq["A"].to_numpy(), 1.0)

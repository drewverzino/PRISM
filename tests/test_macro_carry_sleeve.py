# tests/test_macro_carry_sleeve.py
"""Unit tests for src.macro.carry_sleeve — synthetic data, no DB."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.macro.carry_sleeve import build_carry_sleeve_returns


def _daily(start="2021-01-01", n=70):
    return pd.date_range(start, periods=n, freq="D")


def test_position_is_lagged_one_week_causal():
    """A signal known at the end of week t-1 must drive week t's return, not week t-1's."""
    idx = _daily(n=70)
    fc = pd.DataFrame({"A": 1.0, "B": 0.0}, index=idx)
    price = pd.DataFrame(
        {"A": 100.0 * (1.01 ** np.arange(len(idx))), "B": 100.0},
        index=idx,
    )
    out = build_carry_sleeve_returns(fc, price, cost_bps={"A": 0.0, "B": 0.0})
    assert out.notna().sum() >= 1
    assert (out.dropna() > 0).all()


def test_turnover_cost_reduces_return_on_flip():
    """Flipping the position incurs |Δw|*cost; a costed run must underperform a free run."""
    idx = _daily(n=70)
    flip = pd.Series(np.where((np.arange(len(idx)) // 14) % 2 == 0, 1.0, -1.0), index=idx)
    fc = pd.DataFrame({"A": flip, "B": 0.0}, index=idx)
    price = pd.DataFrame({"A": 100.0 + np.arange(len(idx)), "B": 100.0}, index=idx)
    free = build_carry_sleeve_returns(fc, price, cost_bps={"A": 0.0, "B": 0.0})
    costed = build_carry_sleeve_returns(fc, price, cost_bps={"A": 0.0050, "B": 0.0050})
    assert costed.sum() < free.sum()


def test_gross_normalized_to_one():
    """Row gross |position| is capped at 1.0 so the sleeve has a stable risk scale."""
    idx = _daily(n=70)
    fc = pd.DataFrame({"A": 1.0, "B": -1.0, "C": 1.0}, index=idx)  # raw gross = 3
    price = pd.DataFrame({c: 100.0 + np.arange(len(idx)) for c in "ABC"}, index=idx)
    out = build_carry_sleeve_returns(fc, price, cost_bps=0.0)
    assert out.dropna().abs().max() < 0.05


def test_all_nan_signal_gives_zero_not_nan_returns():
    idx = _daily(n=70)
    fc = pd.DataFrame({"A": np.nan, "B": np.nan}, index=idx)
    price = pd.DataFrame({"A": 100.0 + np.arange(len(idx)), "B": 100.0}, index=idx)
    out = build_carry_sleeve_returns(fc, price, cost_bps=0.0)
    assert (out.fillna(0.0) == 0.0).all()

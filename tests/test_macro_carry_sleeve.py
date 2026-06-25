# tests/test_macro_carry_sleeve.py
"""Unit tests for src.macro.carry_sleeve — synthetic data, no DB."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.macro.carry_sleeve import build_carry_sleeve_returns


def _daily(start="2021-01-01", n=70):
    return pd.date_range(start, periods=n, freq="D")


def test_position_is_lagged_one_week_causal():
    """Signal known at end of week t-1 drives week t — verify the lag DIRECTION.

    Asset A rises 1%/day; its signal is OFF for the first weeks then turns ON. The
    return in the week the signal first turns on must be ~0 (position still reflects
    the prior, off week), and the FOLLOWING week must be positive. This fails for a
    non-lagged (shift(0)) or lookahead (shift(-1)) implementation.
    """
    idx = _daily(n=70)
    arr = np.arange(len(idx))
    sig_a = pd.Series(np.where(arr >= 35, 1.0, 0.0), index=idx)  # turns on mid-sample
    fc = pd.DataFrame({"A": sig_a, "B": 0.0}, index=idx)
    price = pd.DataFrame({"A": 100.0 * (1.01 ** arr), "B": 100.0}, index=idx)
    out = build_carry_sleeve_returns(fc, price, cost_decimal={"A": 0.0, "B": 0.0})

    w_sig = fc["A"].resample("W-FRI").last()
    first_on = w_sig[w_sig > 0].index[0]
    later_weeks = out.index[out.index > first_on]

    # Week the signal first turns on: position is still the prior (off) week → ~0 return.
    val = out.loc[first_on]
    assert np.isnan(val) or abs(val) < 1e-9
    # The following week: position now reflects the on-signal → positive return.
    assert out.loc[later_weeks[0]] > 0


def test_turnover_cost_reduces_return_on_flip():
    """Flipping the position incurs |Δw|*cost; a costed run must underperform a free run."""
    idx = _daily(n=70)
    flip = pd.Series(np.where((np.arange(len(idx)) // 14) % 2 == 0, 1.0, -1.0), index=idx)
    fc = pd.DataFrame({"A": flip, "B": 0.0}, index=idx)
    price = pd.DataFrame({"A": 100.0 + np.arange(len(idx)), "B": 100.0}, index=idx)
    free = build_carry_sleeve_returns(fc, price, cost_decimal={"A": 0.0, "B": 0.0})
    costed = build_carry_sleeve_returns(fc, price, cost_decimal={"A": 0.0050, "B": 0.0050})
    assert costed.sum() < free.sum()


def test_gross_normalized_to_one():
    """Row gross |position| is capped at 1.0 so the sleeve has a stable risk scale."""
    idx = _daily(n=70)
    fc = pd.DataFrame({"A": 1.0, "B": -1.0, "C": 1.0}, index=idx)  # raw gross = 3
    price = pd.DataFrame({c: 100.0 + np.arange(len(idx)) for c in "ABC"}, index=idx)
    out = build_carry_sleeve_returns(fc, price, cost_decimal=0.0)
    assert out.dropna().abs().max() < 0.05


def test_all_nan_signal_gives_zero_not_nan_returns():
    idx = _daily(n=70)
    fc = pd.DataFrame({"A": np.nan, "B": np.nan}, index=idx)
    price = pd.DataFrame({"A": 100.0 + np.arange(len(idx)), "B": 100.0}, index=idx)
    out = build_carry_sleeve_returns(fc, price, cost_decimal=0.0)
    assert (out.dropna() == 0.0).all()   # no signal → exactly zero return, never spurious nonzero
    assert out.notna().any()             # and not degenerate all-NaN


from src.macro.carry_sleeve import build_xs_funding_carry_returns


def test_xs_funding_carry_longs_most_negative_funding():
    """Long the lowest-funding asset, short the highest — dollar-neutral."""
    idx = _daily(n=70)
    funding = pd.DataFrame({"A": -0.01, "B": 0.01}, index=idx)  # A cheap to be long
    price = pd.DataFrame(
        {"A": 100.0 + np.arange(len(idx)), "B": 100.0 - 0.5 * np.arange(len(idx))},
        index=idx,
    )
    out = build_xs_funding_carry_returns(funding, price, cost_decimal=0.0)
    assert out.dropna().sum() > 0

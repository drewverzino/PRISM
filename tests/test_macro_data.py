"""Tests for the yfinance macro fetcher's pure normalization (no network)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.fetchers.macro import _normalize_close


def _flat_df() -> pd.DataFrame:
    idx = pd.to_datetime(["2020-01-03", "2020-01-02"])  # deliberately unsorted
    return pd.DataFrame({"Open": [1.0, 1.0], "High": [1.0, 1.0], "Low": [1.0, 1.0],
                         "Close": [322.41, 324.87], "Volume": [1, 1]}, index=idx)


def _multiindex_df() -> pd.DataFrame:
    df = _flat_df()
    df.columns = pd.MultiIndex.from_product([df.columns, ["SPY"]])
    return df


def test_normalize_close_sorts_ascending_and_names_series():
    s = _normalize_close(_flat_df())
    assert list(s.index) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]
    assert s.loc[pd.Timestamp("2020-01-03")] == 322.41
    assert s.name == "close"
    assert s.dtype == float


def test_normalize_close_handles_multiindex_columns():
    s = _normalize_close(_multiindex_df())
    assert s.loc[pd.Timestamp("2020-01-02")] == 324.87
    assert s.name == "close"


def test_normalize_close_strips_timezone():
    df = _flat_df()
    df.index = df.index.tz_localize("UTC")
    s = _normalize_close(df)
    assert s.index.tz is None


def test_normalize_close_raises_on_empty():
    with pytest.raises(ValueError):
        _normalize_close(pd.DataFrame())

"""Tests for the allocated-panels provider (the nested-WF panel_source design matrix)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.signals.ml.feature_pool.provider import allocated_panels
from src.signals.ml.partition import Partition


def test_allocated_panels_returns_book_subset():
    idx = pd.date_range("2020-01-01", periods=10, freq="D")
    lib = {n: pd.DataFrame(1.0, index=idx, columns=["BTC", "ETH"]) for n in ("a", "b", "c")}
    part = Partition({"tf": ["a", "c"], "ct": ["b"], "fc": []}, {"a": 0, "b": 1, "c": 0})
    out = allocated_panels(lib, part, "tf")
    assert set(out) == {"a", "c"}
    assert out["a"] is lib["a"]


def test_allocated_panels_empty_book_raises():
    lib = {"a": pd.DataFrame()}
    part = Partition({"tf": ["a"], "ct": [], "fc": []}, {"a": 0})
    with pytest.raises(ValueError, match="no features allocated"):
        allocated_panels(lib, part, "ct")

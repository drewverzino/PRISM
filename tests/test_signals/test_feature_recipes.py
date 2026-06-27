"""Tests for the Phase-2 causal recipe primitives (RecipeSpec + builders)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.signals.ml.feature_pool.recipes import (
    RecipeSpec, broadcast_ts, interaction, panel_xs, per_symbol_ts,
)


class _FakeFS:
    """Minimal FeatureStore stand-in: deterministic close + a market-wide series."""

    def __init__(self) -> None:
        self._symbols = ["BTC", "ETH", "SOL"]
        idx = pd.date_range("2020-01-01", periods=400, freq="D")
        rng = np.random.default_rng(0)
        self._close = {s: pd.Series(100 + np.cumsum(rng.normal(0, 1, 400)), index=idx)
                       for s in self._symbols}
        self._macro = pd.DataFrame(
            {"eth_btc": pd.Series(np.cumsum(rng.normal(0, 0.5, 400)) + 50, index=idx)})

    def close(self, s: str) -> pd.Series:
        return self._close[s]

    def crypto_macro(self) -> pd.DataFrame:
        return self._macro


def test_per_symbol_ts_shape_and_columns():
    fs = _FakeFS()
    panel = per_symbol_ts(fs, lambda fs, s: fs.close(s).pct_change())
    assert list(panel.columns) == fs._symbols
    assert panel.shape[0] == 400


def test_panel_xs_is_cross_sectionally_centered():
    fs = _FakeFS()
    panel = panel_xs(fs, lambda fs, s: fs.close(s).pct_change(7))
    row = panel.dropna().iloc[-1]
    assert abs(row.mean()) < 1e-9  # xs_standardize centers each row


def test_broadcast_ts_same_value_all_assets():
    fs = _FakeFS()
    panel = broadcast_ts(fs, lambda fs: fs.crypto_macro()["eth_btc"].pct_change(14))
    last = panel.dropna().iloc[-1]
    assert last.nunique() == 1  # market-wide value identical across assets


def test_interaction_elementwise_product():
    fs = _FakeFS()
    a = per_symbol_ts(fs, lambda fs, s: fs.close(s).pct_change(7))
    b = per_symbol_ts(fs, lambda fs, s: fs.close(s).pct_change(14))
    pd.testing.assert_frame_equal(interaction(a, b), a * b)


def test_recipespec_is_frozen():
    spec = RecipeSpec(name="x", book="tf", kind="ts", coverage="full18",
                      build=lambda fs: pd.DataFrame())
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.name = "y"

"""Tests for triple-barrier labeling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.labels import (
    BOOK_BARRIERS,
    BarrierParams,
    label_book,
    triple_barrier_labels,
)


class TestTripleBarrierLabels:
    def _make_prices(self, values: list[float]) -> pd.Series:
        dates = [f"2024-01-{i+1:02d}" for i in range(len(values))]
        return pd.Series(values, index=dates)

    def test_returns_dataframe_with_correct_columns(self):
        close = self._make_prices([100.0] * 50)
        result = triple_barrier_labels(close, 0.12, -0.06, max_hold=10, side=1)
        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) == {"label", "hit_barrier", "return"}

    def test_output_length(self):
        """Output has n - max_hold rows (can't label the last max_hold bars)."""
        close = self._make_prices([100.0] * 50)
        result = triple_barrier_labels(close, 0.12, -0.06, max_hold=10)
        assert len(result) == 40  # 50 - 10

    def test_long_profit_target_hit(self):
        """Price rises 15% on day 2 — should hit +12% upper barrier."""
        prices = [100.0, 100.0, 115.0] + [115.0] * 30
        close = self._make_prices(prices)
        result = triple_barrier_labels(close, 0.12, -0.06, max_hold=28, side=1)
        assert result.iloc[0]["label"] == 1
        assert result.iloc[0]["hit_barrier"] == "upper"

    def test_long_stop_loss_hit(self):
        """Price drops 8% on day 2 — should hit -6% lower barrier."""
        prices = [100.0, 100.0, 92.0] + [92.0] * 30
        close = self._make_prices(prices)
        result = triple_barrier_labels(close, 0.12, -0.06, max_hold=28, side=1)
        assert result.iloc[0]["label"] == -1
        assert result.iloc[0]["hit_barrier"] == "lower"

    def test_vertical_barrier_no_decision(self):
        """Price stays flat — should hit vertical barrier (label=0)."""
        prices = [100.0] * 40
        close = self._make_prices(prices)
        result = triple_barrier_labels(close, 0.12, -0.06, max_hold=10, side=1)
        assert result.iloc[0]["label"] == 0
        assert result.iloc[0]["hit_barrier"] == "vertical"

    def test_short_profit_target_hit(self):
        """Short trade: price drops 15% — should hit upper (profit) barrier."""
        prices = [100.0, 100.0, 83.0] + [83.0] * 25
        close = self._make_prices(prices)
        result = triple_barrier_labels(close, 0.12, -0.06, max_hold=14, side=-1)
        assert result.iloc[0]["label"] == 1
        assert result.iloc[0]["hit_barrier"] == "upper"

    def test_short_stop_loss_hit(self):
        """Short trade: price rises 8% — should hit lower (stop) barrier."""
        prices = [100.0, 100.0, 108.0] + [108.0] * 25
        close = self._make_prices(prices)
        result = triple_barrier_labels(close, 0.12, -0.06, max_hold=14, side=-1)
        assert result.iloc[0]["label"] == -1
        assert result.iloc[0]["hit_barrier"] == "lower"

    def test_upper_hit_before_lower(self):
        """Price rises to target before dropping to stop — label = +1."""
        prices = [100.0, 113.0, 90.0] + [90.0] * 30
        close = self._make_prices(prices)
        result = triple_barrier_labels(close, 0.12, -0.06, max_hold=28, side=1)
        assert result.iloc[0]["label"] == 1

    def test_lower_hit_before_upper(self):
        """Price drops to stop before rising to target — label = -1."""
        prices = [100.0, 93.0, 115.0] + [115.0] * 30
        close = self._make_prices(prices)
        result = triple_barrier_labels(close, 0.12, -0.06, max_hold=28, side=1)
        assert result.iloc[0]["label"] == -1

    def test_labels_in_valid_set(self):
        """All labels should be -1, 0, or +1."""
        rng = np.random.default_rng(0)
        prices = 100.0 * np.cumprod(1 + rng.normal(0, 0.03, 200))
        close = self._make_prices(prices.tolist())
        result = triple_barrier_labels(close, 0.12, -0.06, max_hold=28, side=1)
        assert set(result["label"].unique()).issubset({-1, 0, 1})

    def test_return_sign_matches_label_for_long(self):
        """For long trades: label=+1 should have positive return."""
        rng = np.random.default_rng(1)
        prices = 100.0 * np.cumprod(1 + rng.normal(0.001, 0.03, 200))
        close = self._make_prices(prices.tolist())
        result = triple_barrier_labels(close, 0.12, -0.06, max_hold=28, side=1)
        wins = result[result["label"] == 1]
        if not wins.empty:
            assert (wins["return"] > 0).all()


class TestLabelBook:
    def test_all_books_have_params(self):
        for book in ["tfl", "tfs", "ctl", "cts"]:
            assert book in BOOK_BARRIERS

    def test_label_book_runs(self, fs):
        close = fs.close("BTC")
        result = label_book(close, "tfl")
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_tfs_uses_short_side(self):
        assert BOOK_BARRIERS["tfs"].side == -1
        assert BOOK_BARRIERS["cts"].side == -1

    def test_tfl_uses_long_side(self):
        assert BOOK_BARRIERS["tfl"].side == 1
        assert BOOK_BARRIERS["ctl"].side == 1

    def test_label_distribution_reasonable(self, fs):
        """On real-ish data, expect a mix of +1, 0, -1 (not all one class)."""
        close = fs.close("BTC")
        result = label_book(close, "tfl")
        labels = result["label"]
        assert len(labels.unique()) >= 2  # at least 2 of 3 outcomes

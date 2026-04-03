"""Tests for regime template constants."""

from __future__ import annotations

import pytest

from src.regime.templates import (
    BOOK_WEIGHTS, BOOKS, CHOPPY, EXPOSURE_SCALAR, STRESS, TRENDING,
)

_REGIMES = [TRENDING, CHOPPY, STRESS]


class TestTemplateStructure:
    def test_all_three_regimes_defined(self):
        for r in _REGIMES:
            assert r in BOOK_WEIGHTS
            assert r in EXPOSURE_SCALAR

    def test_all_books_present_in_each_regime(self):
        for r in _REGIMES:
            for b in BOOKS:
                assert b in BOOK_WEIGHTS[r], f"Book {b!r} missing from regime {r}"

    def test_book_weights_sum_to_one_per_regime(self):
        for r in _REGIMES:
            total = sum(BOOK_WEIGHTS[r].values())
            assert abs(total - 1.0) < 1e-9, f"Regime {r} weights sum to {total}"

    def test_all_weights_positive(self):
        for r in _REGIMES:
            for b, w in BOOK_WEIGHTS[r].items():
                assert w > 0, f"Book {b!r} weight is non-positive in regime {r}"

    def test_exposure_scalars_in_range(self):
        for r in _REGIMES:
            s = EXPOSURE_SCALAR[r]
            assert 0.0 < s <= 1.0, f"Exposure scalar {s} out of (0, 1] for regime {r}"

    def test_trending_has_highest_tfl_weight(self):
        """TFL should dominate in trending regime."""
        assert BOOK_WEIGHTS[TRENDING]["tfl"] > BOOK_WEIGHTS[CHOPPY]["tfl"]
        assert BOOK_WEIGHTS[TRENDING]["tfl"] > BOOK_WEIGHTS[STRESS]["tfl"]

    def test_choppy_has_highest_ctl_cts_weight(self):
        """Contrarian books should dominate in choppy regime."""
        choppy_contrarian = BOOK_WEIGHTS[CHOPPY]["ctl"] + BOOK_WEIGHTS[CHOPPY]["cts"]
        trending_contrarian = BOOK_WEIGHTS[TRENDING]["ctl"] + BOOK_WEIGHTS[TRENDING]["cts"]
        assert choppy_contrarian > trending_contrarian

    def test_stress_has_lowest_exposure(self):
        assert EXPOSURE_SCALAR[STRESS] < EXPOSURE_SCALAR[CHOPPY]
        assert EXPOSURE_SCALAR[STRESS] < EXPOSURE_SCALAR[TRENDING]

    def test_trending_has_highest_exposure(self):
        assert EXPOSURE_SCALAR[TRENDING] >= EXPOSURE_SCALAR[CHOPPY]
        assert EXPOSURE_SCALAR[TRENDING] >= EXPOSURE_SCALAR[STRESS]

    def test_state_codes_are_distinct_integers(self):
        assert len({TRENDING, CHOPPY, STRESS}) == 3
        for r in _REGIMES:
            assert isinstance(r, int)

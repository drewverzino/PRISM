"""Tests for Probability of Backtest Overfitting."""

from __future__ import annotations

import numpy as np
import pytest

from src.validation.pbo import compute_pbo


class TestComputePBO:
    def test_returns_required_keys(self):
        result = compute_pbo([0.5, 0.8, 1.2, 0.3, 0.9, 0.7, 1.0, 0.4, 0.6, 0.5,
                              0.8, 1.1, 0.2, 0.7, 0.9])
        assert "pbo" in result
        assert "passed" in result
        assert "n_submatrices" in result

    def test_pbo_in_zero_one(self):
        sharpes = [0.5, 0.8, 1.2, 0.3, 0.9, 0.7, 1.0, 0.4, 0.6, 0.5,
                   0.8, 1.1, 0.2, 0.7, 0.9]
        result = compute_pbo(sharpes)
        assert 0.0 <= result["pbo"] <= 1.0

    def test_strong_consistent_paths_low_pbo(self):
        """All paths with similar positive Sharpe → PBO should be low."""
        rng = np.random.default_rng(0)
        sharpes = rng.normal(1.0, 0.1, 15)  # tight cluster around 1.0
        result = compute_pbo(sharpes.tolist())
        assert result["pbo"] <= 0.50  # should be relatively low

    def test_random_paths_moderate_pbo(self):
        """Random Sharpes centered at zero → PBO should be high."""
        rng = np.random.default_rng(1)
        sharpes = rng.normal(0.0, 1.0, 15)  # noise
        result = compute_pbo(sharpes.tolist())
        assert result["pbo"] >= 0.10  # not trivially zero

    def test_too_few_paths_returns_fail(self):
        result = compute_pbo([0.5, 0.8])
        assert result["passed"] is False
        assert result["pbo"] == 1.0

    def test_pass_threshold_030(self):
        """Verify the 0.30 pass threshold is applied."""
        # Create sharpes that should give low PBO
        result = compute_pbo([1.0] * 15)  # all identical → PBO depends on random partition
        # With all identical values, OOS rank is arbitrary → PBO ≈ 0.5
        # This test just verifies the threshold check works
        assert result["passed"] == (result["pbo"] < 0.30)

"""Tests for Deflated Sharpe Ratio."""

from __future__ import annotations

import numpy as np
import pytest

from src.validation.dsr import deflated_sharpe_ratio


class TestDeflatedSharpeRatio:
    def test_returns_required_keys(self):
        result = deflated_sharpe_ratio(
            observed_sharpe=1.0, n_trials=1, n_obs=200
        )
        for key in ["expected_max_sharpe", "deflated_sharpe", "p_value", "passed"]:
            assert key in result

    def test_p_value_in_zero_one(self):
        result = deflated_sharpe_ratio(
            observed_sharpe=1.0, n_trials=5, n_obs=200
        )
        assert 0.0 <= result["p_value"] <= 1.0

    def test_single_trial_no_inflation(self):
        """With 1 trial, E[max] = 0, so DSR ≈ observed Sharpe."""
        result = deflated_sharpe_ratio(
            observed_sharpe=2.0, n_trials=1, n_obs=200
        )
        assert result["expected_max_sharpe"] == 0.0
        assert result["deflated_sharpe"] > 0

    def test_more_trials_harder_to_pass(self):
        """More trials → higher E[max] → lower DSR → higher p-value."""
        r1 = deflated_sharpe_ratio(observed_sharpe=1.5, n_trials=1, n_obs=200)
        r10 = deflated_sharpe_ratio(observed_sharpe=1.5, n_trials=10, n_obs=200)
        r100 = deflated_sharpe_ratio(observed_sharpe=1.5, n_trials=100, n_obs=200)
        assert r10["p_value"] >= r1["p_value"]
        assert r100["p_value"] >= r10["p_value"]

    def test_high_sharpe_passes(self):
        """A genuinely strong Sharpe should pass even with several trials."""
        result = deflated_sharpe_ratio(
            observed_sharpe=2.5, n_trials=5, n_obs=200
        )
        assert result["passed"]

    def test_weak_sharpe_fails_with_many_trials(self):
        """A marginal Sharpe should fail when trial count is high."""
        result = deflated_sharpe_ratio(
            observed_sharpe=0.5, n_trials=50, n_obs=200
        )
        assert not result["passed"]

    def test_insufficient_obs_returns_fail(self):
        result = deflated_sharpe_ratio(
            observed_sharpe=2.0, n_trials=1, n_obs=3
        )
        assert result["p_value"] == 1.0
        assert not result["passed"]

    def test_trial_count_preserved(self):
        result = deflated_sharpe_ratio(
            observed_sharpe=1.0, n_trials=7, n_obs=200
        )
        assert result["n_trials"] == 7
        assert result["n_obs"] == 200

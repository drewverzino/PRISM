"""Tests for Combinatorial Purged Cross-Validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation.cpcv import generate_cpcv_splits, run_cpcv


class TestGenerateSplits:
    def test_correct_number_of_paths(self):
        """C(6, 2) = 15 splits."""
        splits = generate_cpcv_splits(n_obs=200)
        assert len(splits) == 15

    def test_train_test_non_overlapping(self):
        splits = generate_cpcv_splits(n_obs=200)
        for train, test in splits:
            assert len(set(train) & set(test)) == 0

    def test_all_indices_in_range(self):
        n = 200
        splits = generate_cpcv_splits(n_obs=n)
        for train, test in splits:
            assert train.min() >= 0
            assert test.max() < n

    def test_purge_creates_gap(self):
        """With purge=2, indices adjacent to test boundaries should be excluded from train."""
        splits = generate_cpcv_splits(n_obs=120, n_groups=6, k_test=2, purge=2, embargo=0)
        for train, test in splits:
            test_set = set(test)
            train_set = set(train)
            for t in test:
                # Index immediately before test start should be purged
                if t > 0 and t - 1 not in test_set:
                    # t-1 and t-2 should NOT be in train (purge=2)
                    for p in range(1, 3):
                        if t - p >= 0 and t - p not in test_set:
                            assert t - p not in train_set, (
                                f"Index {t-p} should be purged (adjacent to test {t})"
                            )

    def test_test_set_sizes_reasonable(self):
        splits = generate_cpcv_splits(n_obs=200, n_groups=6, k_test=2)
        for _, test in splits:
            # Each test = 2 groups ≈ 2/6 of data ≈ 66 obs
            assert len(test) >= 30


class TestRunCPCV:
    def test_returns_dict_with_required_keys(self, weekly_returns):
        result = run_cpcv(weekly_returns)
        assert "path_sharpes" in result
        assert "positive_paths" in result
        assert "total_paths" in result
        assert "pass_rate" in result
        assert "passed" in result

    def test_fifteen_path_sharpes(self, weekly_returns):
        result = run_cpcv(weekly_returns)
        assert len(result["path_sharpes"]) == 15

    def test_strong_signal_passes(self, positive_returns):
        result = run_cpcv(positive_returns)
        assert result["pass_rate"] >= 0.60
        assert result["passed"]

    def test_pass_rate_is_fraction(self, weekly_returns):
        result = run_cpcv(weekly_returns)
        assert 0.0 <= result["pass_rate"] <= 1.0

    def test_cost_reduces_sharpe(self, weekly_returns):
        no_cost = run_cpcv(weekly_returns, cost_per_period=0.0)
        with_cost = run_cpcv(weekly_returns, cost_per_period=0.005)
        assert with_cost["mean_sharpe"] < no_cost["mean_sharpe"]

    def test_cpcv_daily_returns(self):
        """CPCV should work with daily returns and correct annualization."""
        rng = np.random.default_rng(42)
        daily_rets = pd.Series(rng.normal(0.001, 0.015, 750))
        result = run_cpcv(daily_rets, periods_per_year=252.0, purge=5, embargo=10)
        assert len(result["path_sharpes"]) == 15
        assert result["mean_sharpe"] > 0  # positive drift should give positive Sharpe
        # Daily annualization should give different Sharpe than weekly
        result_weekly = run_cpcv(daily_rets, periods_per_year=52.0, purge=5, embargo=10)
        assert abs(result["mean_sharpe"] - result_weekly["mean_sharpe"]) > 0.01

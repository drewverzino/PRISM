"""Tests for walk-forward cross-validation (WFCV).

Tests structural properties of the WFCV implementation: fold geometry,
metric computation, and report formatting. Full pipeline integration is
tested via the s32_walk_forward.py experiment script (too slow for CI).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation.walk_forward import (
    DEFAULT_FOLDS,
    WalkForwardFold,
    WalkForwardResult,
    _annualized_sharpe,
    _annualized_cagr,
    _max_drawdown,
    _hit_rate,
    _downside_vol,
    format_wfcv_report,
)


# ---------------------------------------------------------------------------
# Test fold geometry
# ---------------------------------------------------------------------------


class TestFoldStructure:
    """Verify expanding-window fold definitions are correct."""

    def test_default_folds_count(self):
        assert len(DEFAULT_FOLDS) == 3

    def test_folds_are_non_overlapping_oos(self):
        """OOS periods must not overlap across folds."""
        for i in range(len(DEFAULT_FOLDS) - 1):
            _, _, _, test_end_i = DEFAULT_FOLDS[i]
            _, _, test_start_j, _ = DEFAULT_FOLDS[i + 1]
            assert test_end_i < test_start_j, (
                f"Fold {i} test_end ({test_end_i}) overlaps fold {i+1} "
                f"test_start ({test_start_j})"
            )

    def test_train_does_not_overlap_test(self):
        """Train period must end before test period starts (within each fold)."""
        for i, (train_start, train_end, test_start, test_end) in enumerate(DEFAULT_FOLDS):
            assert train_end < test_start, (
                f"Fold {i}: train_end ({train_end}) >= test_start ({test_start})"
            )

    def test_expanding_window_property(self):
        """Each fold's training set should be a superset of the previous one."""
        for i in range(1, len(DEFAULT_FOLDS)):
            prev_train_start, prev_train_end, _, _ = DEFAULT_FOLDS[i - 1]
            curr_train_start, curr_train_end, _, _ = DEFAULT_FOLDS[i]
            assert curr_train_start == prev_train_start, (
                f"Fold {i}: train_start ({curr_train_start}) != "
                f"fold {i-1} train_start ({prev_train_start})"
            )
            assert curr_train_end >= prev_train_end, (
                f"Fold {i}: train_end ({curr_train_end}) < "
                f"fold {i-1} train_end ({prev_train_end})"
            )

    def test_annual_test_periods(self):
        """Each test period should be approximately 1 year."""
        for i, (_, _, test_start, test_end) in enumerate(DEFAULT_FOLDS):
            start = pd.Timestamp(test_start)
            end = pd.Timestamp(test_end)
            days = (end - start).days
            assert 360 <= days <= 370, (
                f"Fold {i}: test period is {days} days (expected ~365)"
            )


# ---------------------------------------------------------------------------
# Test metric helpers
# ---------------------------------------------------------------------------


class TestMetricHelpers:
    """Unit tests for OOS metric computation functions."""

    def test_annualized_sharpe_positive(self):
        """Positive drift returns should have positive Sharpe."""
        rng = np.random.default_rng(42)
        rets = pd.Series(rng.normal(0.005, 0.03, 52))
        sharpe = _annualized_sharpe(rets, periods_per_year=52.0)
        assert sharpe > 0

    def test_annualized_sharpe_zero_vol(self):
        """Constant returns should return 0 (not inf)."""
        rets = pd.Series([0.001] * 52)
        sharpe = _annualized_sharpe(rets)
        # std is 0, should return 0.0
        assert sharpe == 0.0

    def test_annualized_sharpe_empty(self):
        """Empty series should return 0."""
        assert _annualized_sharpe(pd.Series(dtype=float)) == 0.0

    def test_cagr_positive_drift(self):
        """Positive drift should give positive CAGR."""
        rets = pd.Series([0.005] * 52)
        cagr = _annualized_cagr(rets, periods_per_year=52.0)
        assert cagr > 0

    def test_cagr_empty(self):
        assert _annualized_cagr(pd.Series(dtype=float)) == 0.0

    def test_max_drawdown_always_nonpositive(self):
        """Max drawdown should be <= 0."""
        rng = np.random.default_rng(42)
        rets = pd.Series(rng.normal(0.001, 0.03, 200))
        dd = _max_drawdown(rets)
        assert dd <= 0.0

    def test_max_drawdown_no_loss(self):
        """All positive returns → drawdown is 0."""
        rets = pd.Series([0.01, 0.02, 0.03])
        assert _max_drawdown(rets) == 0.0

    def test_hit_rate_all_positive(self):
        assert _hit_rate(pd.Series([0.01, 0.02, 0.03])) == 1.0

    def test_hit_rate_half(self):
        assert _hit_rate(pd.Series([0.01, -0.01, 0.01, -0.01])) == 0.5

    def test_hit_rate_empty(self):
        assert _hit_rate(pd.Series(dtype=float)) == 0.0

    def test_downside_vol_positive(self):
        """Returns with negative entries should have positive downside vol."""
        rng = np.random.default_rng(42)
        rets = pd.Series(rng.normal(0.0, 0.03, 52))
        dv = _downside_vol(rets)
        assert dv > 0

    def test_downside_vol_all_positive(self):
        """All positive returns should have zero downside vol."""
        rets = pd.Series([0.01, 0.02, 0.03, 0.01])
        assert _downside_vol(rets) == 0.0


# ---------------------------------------------------------------------------
# Test aggregate Sharpe consistency
# ---------------------------------------------------------------------------


class TestAggregateConsistency:
    """Verify that aggregate metrics are consistent with fold data."""

    @pytest.fixture
    def mock_result(self) -> WalkForwardResult:
        """Create a mock WalkForwardResult with known values."""
        rng = np.random.default_rng(123)
        folds = []
        all_weekly = []

        for fold_id in range(3):
            weekly = pd.Series(
                rng.normal(0.003, 0.03, 52),
                index=pd.date_range(
                    f"{2022 + fold_id}-01-07", periods=52, freq="W-FRI"
                ),
            )
            all_weekly.append(weekly)
            folds.append(WalkForwardFold(
                fold_id=fold_id + 1,
                train_start="2020-01-01",
                train_end=f"{2021 + fold_id}-12-31",
                test_start=f"{2022 + fold_id}-01-01",
                test_end=f"{2022 + fold_id}-12-31",
                oos_sharpe=_annualized_sharpe(weekly),
                oos_cagr=_annualized_cagr(weekly),
                oos_max_dd=_max_drawdown(weekly),
                oos_realized_vol=0.20,
                oos_hit_rate=_hit_rate(weekly),
                n_rebalances=26,
                oos_return_series=weekly,
                oos_sortino=1.2,
                oos_calmar=1.5,
                oos_omega=1.3,
                btc_bh_sharpe=0.5,
                btc_bh_cagr=0.10,
                spy_bh_sharpe=0.8,
                spy_bh_cagr=0.12,
            ))

        concat_weekly = pd.concat(all_weekly).sort_index()
        return WalkForwardResult(
            fold_results=folds,
            aggregate_sharpe=_annualized_sharpe(concat_weekly),
            aggregate_cagr=_annualized_cagr(concat_weekly),
            aggregate_max_dd=_max_drawdown(concat_weekly),
            aggregate_return_series=concat_weekly,
            pct_folds_positive=float(np.mean([f.oos_sharpe > 0 for f in folds])),
            mean_fold_sharpe=float(np.mean([f.oos_sharpe for f in folds])),
            min_fold_sharpe=float(np.min([f.oos_sharpe for f in folds])),
            benchmark_comparison=[
                {"fold_id": f.fold_id, "strategy_sharpe": f.oos_sharpe,
                 "btc_bh_sharpe": f.btc_bh_sharpe, "strategy_cagr": f.oos_cagr,
                 "btc_bh_cagr": f.btc_bh_cagr,
                 "strategy_beats_btc": f.oos_sharpe > f.btc_bh_sharpe,
                 "spy_bh_sharpe": f.spy_bh_sharpe,
                 "strategy_beats_spy": f.oos_sharpe > f.spy_bh_sharpe}
                for f in folds
            ],
        )

    def test_aggregate_sharpe_consistent_with_concatenated(self, mock_result):
        """Aggregate Sharpe must match the Sharpe of concatenated OOS returns."""
        recomputed = _annualized_sharpe(mock_result.aggregate_return_series)
        assert abs(mock_result.aggregate_sharpe - recomputed) < 1e-10

    def test_mean_fold_sharpe(self, mock_result):
        """Mean fold Sharpe must equal the arithmetic mean of per-fold Sharpes."""
        expected = float(np.mean([f.oos_sharpe for f in mock_result.fold_results]))
        assert abs(mock_result.mean_fold_sharpe - expected) < 1e-10

    def test_min_fold_sharpe(self, mock_result):
        """Min fold Sharpe must equal the minimum of per-fold Sharpes."""
        expected = float(np.min([f.oos_sharpe for f in mock_result.fold_results]))
        assert abs(mock_result.min_fold_sharpe - expected) < 1e-10

    def test_total_oos_observations(self, mock_result):
        """Total OOS obs should equal sum of per-fold obs."""
        total = sum(len(f.oos_return_series) for f in mock_result.fold_results)
        assert len(mock_result.aggregate_return_series) == total


# ---------------------------------------------------------------------------
# Test report formatting
# ---------------------------------------------------------------------------


class TestReportFormatting:
    """Verify the report formatter produces valid output."""

    @pytest.fixture
    def mock_result(self) -> WalkForwardResult:
        rng = np.random.default_rng(456)
        folds = []
        all_weekly = []
        for fold_id in range(3):
            weekly = pd.Series(
                rng.normal(0.005, 0.03, 52),
                index=pd.date_range(
                    f"{2022 + fold_id}-01-07", periods=52, freq="W-FRI"
                ),
            )
            all_weekly.append(weekly)
            folds.append(WalkForwardFold(
                fold_id=fold_id + 1,
                train_start="2020-01-01",
                train_end=f"{2021 + fold_id}-12-31",
                test_start=f"{2022 + fold_id}-01-01",
                test_end=f"{2022 + fold_id}-12-31",
                oos_sharpe=_annualized_sharpe(weekly),
                oos_cagr=_annualized_cagr(weekly),
                oos_max_dd=_max_drawdown(weekly),
                oos_realized_vol=0.20,
                oos_hit_rate=_hit_rate(weekly),
                n_rebalances=26,
                oos_return_series=weekly,
                oos_sortino=1.5,
                oos_calmar=2.0,
                btc_bh_sharpe=0.3,
                btc_bh_cagr=0.05,
                spy_bh_sharpe=0.6,
                spy_bh_cagr=0.08,
            ))
        concat = pd.concat(all_weekly).sort_index()
        return WalkForwardResult(
            fold_results=folds,
            aggregate_sharpe=_annualized_sharpe(concat),
            aggregate_cagr=_annualized_cagr(concat),
            aggregate_max_dd=_max_drawdown(concat),
            aggregate_return_series=concat,
            pct_folds_positive=1.0,
            mean_fold_sharpe=float(np.mean([f.oos_sharpe for f in folds])),
            min_fold_sharpe=float(np.min([f.oos_sharpe for f in folds])),
            benchmark_comparison=[
                {"fold_id": f.fold_id, "strategy_sharpe": f.oos_sharpe,
                 "btc_bh_sharpe": f.btc_bh_sharpe, "strategy_cagr": f.oos_cagr,
                 "btc_bh_cagr": f.btc_bh_cagr,
                 "strategy_beats_btc": f.oos_sharpe > f.btc_bh_sharpe,
                 "spy_bh_sharpe": f.spy_bh_sharpe,
                 "strategy_beats_spy": f.oos_sharpe > f.spy_bh_sharpe}
                for f in folds
            ],
        )

    def test_report_contains_all_folds(self, mock_result):
        report = format_wfcv_report(mock_result)
        for i in range(1, 4):
            assert f"Fold {i}" in report

    def test_report_contains_pass_fail(self, mock_result):
        report = format_wfcv_report(mock_result)
        assert "PASS" in report or "FAIL" in report

    def test_report_contains_aggregate_section(self, mock_result):
        report = format_wfcv_report(mock_result)
        assert "Aggregate" in report
        assert "Mean Fold Sharpe" in report

    def test_report_contains_spy_benchmark(self, mock_result):
        report = format_wfcv_report(mock_result)
        assert "SPY B&H" in report

    def test_report_contains_active_management(self, mock_result):
        report = format_wfcv_report(mock_result)
        assert "Active Mgmt" in report or "Sortino" in report

    def test_report_contains_sortino(self, mock_result):
        report = format_wfcv_report(mock_result)
        assert "Sortino" in report

    def test_report_contains_idle_cash_lines(self, mock_result):
        """The idle-cash total-economic overlay is reported per-fold and in aggregate."""
        report = format_wfcv_report(mock_result)
        assert "+ idle cash" in report                 # per-fold + aggregate lines
        assert "total economic" in report

    def test_report_idle_cash_is_not_a_gate(self, mock_result):
        """Report must state idle cash never enters a pass/fail decision (it is rf carry)."""
        report = format_wfcv_report(mock_result)
        assert "never enters a pass/fail" in report

    def test_idle_cash_does_not_change_pass_fail_gates(self):
        """Folds with large idle-cash uplift must NOT flip the strategy-based gates."""
        rng = np.random.default_rng(7)
        folds = []
        for fold_id in range(3):
            weekly = pd.Series(
                rng.normal(0.004, 0.03, 52),
                index=pd.date_range(f"{2022 + fold_id}-01-07", periods=52, freq="W-FRI"),
            )
            folds.append(WalkForwardFold(
                fold_id=fold_id + 1, train_start="2020-01-01", train_end=f"{2021 + fold_id}-12-31",
                test_start=f"{2022 + fold_id}-01-01", test_end=f"{2022 + fold_id}-12-31",
                oos_sharpe=_annualized_sharpe(weekly), oos_cagr=_annualized_cagr(weekly),
                oos_max_dd=_max_drawdown(weekly), oos_realized_vol=0.20,
                oos_hit_rate=_hit_rate(weekly), n_rebalances=26, oos_return_series=weekly,
                # huge idle uplift baked in — must NOT influence any gate
                oos_total_sharpe=_annualized_sharpe(weekly) + 5.0, oos_total_cagr=0.99,
                oos_total_return_series=weekly,
            ))
        result = WalkForwardResult(
            fold_results=folds, aggregate_sharpe=_annualized_sharpe(folds[0].oos_return_series),
            aggregate_cagr=0.1, aggregate_max_dd=-0.2,
            aggregate_return_series=folds[0].oos_return_series, pct_folds_positive=1.0,
            mean_fold_sharpe=float(np.mean([f.oos_sharpe for f in folds])),
            min_fold_sharpe=float(np.min([f.oos_sharpe for f in folds])),
            aggregate_total_sharpe=99.0, aggregate_total_cagr=0.99,
        )
        report = format_wfcv_report(result)
        # The OVERALL verdict is computed from strategy mean_fold_sharpe (~0.7-1.x here),
        # not the inflated +idle 99.0 — a >0.50 strategy mean passes regardless of idle.
        mean_strat = float(np.mean([f.oos_sharpe for f in folds]))
        expected = "PASS" if (mean_strat > 0.50) else "FAIL"
        assert f"OVERALL: {expected}" in report

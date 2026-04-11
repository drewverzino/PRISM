"""Tests for src.portfolio.pipeline_v4.

Phase 2 gate: test_legacy_weekly_mode_matches_cli_baseline pins the
Sharpe/CAGR/DD/n_weeks numbers to their pre-v5 cli.py values to prove the
extraction is behavior-preserving.

Phase 3 will add daily-mode unit tests.
Phase 4 will pin new v5 default-mode numbers.

Reference: docs/superpowers/plans/2026-04-11-v5-pipeline-refactor.md Task 10
Baseline source: autoresearch/notes/pre_v5_baselines.md (captured on commit 83b9f01)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import PipelineResult, run_v4_pipeline


# ---------------------------------------------------------------------------
# Golden values — pinned from autoresearch/notes/pre_v5_cli_run.log
# Captured from cli.py._run_pipeline_v4 on IS window (first 80% of data)
# before the Phase 2 extraction. These must match bit-exact after the refactor.
# ---------------------------------------------------------------------------

GOLDEN_N_WEEKS = 247
GOLDEN_SHARPE = 1.246381
GOLDEN_CAGR = 0.216656
GOLDEN_MAX_DD = -0.175639
GOLDEN_REALIZED_VOL = 0.157341

# Metric comparisons use 1e-5 tolerance because the capture script rounds to
# 6 decimal places; the underlying float precision is tighter.
GOLDEN_TOLERANCE_METRIC = 1e-5


@pytest.fixture(scope="module")
def is_window_fs():
    """Build a FeatureStore for the IS window (first 80% of data)."""
    store = DataStore(DB_PATH)
    try:
        ohlcv = store.query(
            "ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01"
        )
        all_dates = sorted(ohlcv.index.unique())
        is_cutoff_idx = int(len(all_dates) * 0.80)
        is_start = (
            str(all_dates[0].date())
            if hasattr(all_dates[0], "date") else str(all_dates[0])
        )
        is_end = (
            str(all_dates[is_cutoff_idx].date())
            if hasattr(all_dates[is_cutoff_idx], "date") else str(all_dates[is_cutoff_idx])
        )
        fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)
        yield fs
    finally:
        store.close()


def _compute_metrics(rets: pd.Series) -> dict:
    """Compute Sharpe / CAGR / Max DD / realized vol from a weekly return series."""
    arr = np.asarray(rets.values, dtype=float)
    n_weeks = len(arr)
    if n_weeks < 2:
        return {
            "n_weeks": n_weeks,
            "sharpe": 0.0,
            "cagr": 0.0,
            "max_dd": 0.0,
            "realized_vol": 0.0,
        }

    mean = float(np.mean(arr))
    std = float(np.std(arr))
    sharpe = mean / std * np.sqrt(52.0) if std > 1e-10 else 0.0

    n_years = n_weeks / 52.0
    cum = float(np.exp(np.sum(arr)))
    cagr = cum ** (1.0 / n_years) - 1.0 if n_years > 0 and cum > 0 else 0.0

    cum_series = np.exp(np.cumsum(arr))
    running_max = np.maximum.accumulate(cum_series)
    dd = cum_series / running_max - 1.0
    max_dd = float(np.min(dd))

    realized_vol = std * np.sqrt(52.0)

    return {
        "n_weeks": n_weeks,
        "sharpe": sharpe,
        "cagr": cagr,
        "max_dd": max_dd,
        "realized_vol": realized_vol,
    }


class TestWeeklyModeGolden:
    """Phase 2 gate — pin the extracted pipeline to pre-v5 cli.py numbers."""

    def test_legacy_weekly_mode_matches_cli_baseline(self, is_window_fs):
        """run_v4_pipeline with all enable_* flags False must produce the same
        Sharpe/CAGR/Max DD as the pre-v5 cli._run_pipeline_v4 baseline.

        This is the Phase 2 exit gate — if this test passes, the extraction
        is provably behavior-preserving.
        """
        result = run_v4_pipeline(
            is_window_fs,
            list(DEFAULT_SYMBOLS),
            enable_daily_mode=False,
            enable_risk_manager=False,
            enable_cusum_gating=False,
        )

        assert isinstance(result, PipelineResult)
        metrics = _compute_metrics(result.weekly_returns)

        assert metrics["n_weeks"] == GOLDEN_N_WEEKS, (
            f"n_weeks drift: got {metrics['n_weeks']}, expected {GOLDEN_N_WEEKS}"
        )
        assert abs(metrics["sharpe"] - GOLDEN_SHARPE) < GOLDEN_TOLERANCE_METRIC, (
            f"Sharpe drift: got {metrics['sharpe']:.8f}, expected {GOLDEN_SHARPE:.8f}"
        )
        assert abs(metrics["cagr"] - GOLDEN_CAGR) < GOLDEN_TOLERANCE_METRIC, (
            f"CAGR drift: got {metrics['cagr']:.8f}, expected {GOLDEN_CAGR:.8f}"
        )
        assert abs(metrics["max_dd"] - GOLDEN_MAX_DD) < GOLDEN_TOLERANCE_METRIC, (
            f"Max DD drift: got {metrics['max_dd']:.8f}, expected {GOLDEN_MAX_DD:.8f}"
        )
        assert abs(metrics["realized_vol"] - GOLDEN_REALIZED_VOL) < GOLDEN_TOLERANCE_METRIC, (
            f"Realized vol drift: got {metrics['realized_vol']:.8f}, "
            f"expected {GOLDEN_REALIZED_VOL:.8f}"
        )

    def test_pipeline_result_shape(self, is_window_fs):
        """PipelineResult fields are populated correctly in weekly mode."""
        result = run_v4_pipeline(
            is_window_fs,
            list(DEFAULT_SYMBOLS),
            enable_daily_mode=False,
        )

        # Core outputs
        assert isinstance(result.weekly_returns, pd.Series)
        assert isinstance(result.rule_states, pd.Series)
        assert isinstance(result.trading_symbols, list)
        assert len(result.trading_symbols) > 0

        # Weekly-mode specific diagnostics (added in Phase 2 Task 9)
        assert isinstance(result.net_forecast, pd.DataFrame)
        assert isinstance(result.conviction, pd.DataFrame)
        assert isinstance(result.weekly_weights, list)
        assert len(result.weekly_weights) == GOLDEN_N_WEEKS
        assert isinstance(result.sizing_diagnostics, dict)
        assert "mean_abs_forecast" in result.sizing_diagnostics
        assert "mean_conviction" in result.sizing_diagnostics
        assert "mean_exposure_scalar" in result.sizing_diagnostics
        assert "mean_abs_weight" in result.sizing_diagnostics
        assert "pct_granularity_killed" in result.sizing_diagnostics

        # Config echoed
        assert result.config["mode"] == "weekly"
        assert result.config["nav_start"] == 20_000
        assert result.config["rebal_threshold"] == 0.02

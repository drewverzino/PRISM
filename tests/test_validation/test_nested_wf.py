"""Tests for the nested walk-forward harness (Task 9 — per-book ML gate).

Uses the synthetic `fs` fixture (5 symbols, 1 year) defined in conftest.py.
With only 5 assets, cross_sectional_ic's min_assets=6 threshold is not met,
so oos_ic_ml / oos_ic_baseline will be NaN — that is expected and the tests
only assert on structural properties (keys present, n_folds_positive in {0,1},
fold status == "ok").
"""

from __future__ import annotations

import inspect

import pytest

from src.validation.nested_wf import run_nested_wf, NestedWFResult


@pytest.fixture(scope="module")
def ct_wf_result(fs):
    """Run the CT nested-WF harness once and share across the module's tests."""
    folds = [("2022-01-01", "2022-09-30", "2022-10-01", "2022-12-31")]
    return run_nested_wf(fs=fs, symbols=list(fs._symbols), book_name="ct",
                         folds=folds, cost_model="flat", cost_nav=None, n_inner=2, min_obs=80)


def test_nested_wf_runs_and_reports(ct_wf_result):
    assert isinstance(ct_wf_result, NestedWFResult)
    assert len(ct_wf_result.fold_results) == 1
    fr = ct_wf_result.fold_results[0]
    for key in ("oos_sharpe_net", "oos_ic_ml", "oos_ic_baseline", "btc_bh_sharpe", "status"):
        assert key in fr
    assert ct_wf_result.n_folds_positive in (0, 1)


def test_train_window_excludes_test_dates(ct_wf_result):
    fr = ct_wf_result.fold_results[0]
    assert fr["status"] == "ok", fr.get("error", "no error recorded")
    assert fr["last_train_date"] <= "2022-09-30"


# ---------------------------------------------------------------------------
# Phase-2 panel_source seam (Task B5): default unchanged; custom source consumed.
# ---------------------------------------------------------------------------

def test_panel_source_default_is_none():
    """panel_source param exists and defaults to None (-> base_book.compute_panels)."""
    sig = inspect.signature(run_nested_wf)
    assert "panel_source" in sig.parameters
    assert sig.parameters["panel_source"].default is None


def test_panel_source_injection_is_consumed(fs):
    """A custom panel_source must be invoked as the panel source.

    The spy raises a sentinel; run_nested_wf wraps each fold in try/except and records
    status='error' with the message — proving the provider was called (cheaply, before the
    pipeline runs). This is the seam contract Phase-2 relies on.
    """
    folds = [("2022-01-01", "2022-09-30", "2022-10-01", "2022-12-31")]

    def spy(fold_fs):
        raise RuntimeError("SPY_PANEL_SOURCE_CALLED")

    result = run_nested_wf(fs=fs, symbols=list(fs._symbols), book_name="tf",
                           folds=folds, cost_model="flat", cost_nav=None,
                           n_inner=2, min_obs=80, panel_source=spy)
    fr = result.fold_results[0]
    assert fr["status"] == "error"
    assert "SPY_PANEL_SOURCE_CALLED" in fr["error"]

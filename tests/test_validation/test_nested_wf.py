"""Tests for the nested walk-forward harness (Task 9 — per-book ML gate).

Uses the synthetic `fs` fixture (5 symbols, 1 year) defined in conftest.py.
With only 5 assets, cross_sectional_ic's min_assets=6 threshold is not met,
so oos_ic_ml / oos_ic_baseline will be NaN — that is expected and the tests
only assert on structural properties (keys present, n_folds_positive in {0,1},
fold status == "ok").
"""

from __future__ import annotations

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

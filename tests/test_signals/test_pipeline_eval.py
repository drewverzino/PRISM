from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from src.signals.ml.daily_harness.pipeline_eval import (
    evaluate_books_baseline,
    evaluate_via_pipeline,
    predictions_to_forecast,
)


def test_predictions_to_forecast_bounds_and_sign():
    dates = ["2022-01-01", "2022-01-02"]
    assets = ["A", "B", "C", "D"]
    pred = pd.DataFrame([[3.0, 1.0, -1.0, -3.0], [0.0, 0.0, 0.0, 0.0]], index=dates, columns=assets)
    f = predictions_to_forecast(pred)
    arr = f.to_numpy()
    assert np.nanmax(arr) <= 1.0 + 1e-9 and np.nanmin(arr) >= -1.0 - 1e-9
    # row 0: highest pred -> most positive forecast; lowest -> most negative
    assert f.loc["2022-01-01", "A"] > f.loc["2022-01-01", "D"]
    # row 1: all equal -> z-score 0 -> tanh 0
    assert np.allclose(f.loc["2022-01-02"].to_numpy(), 0.0, atol=1e-9)


@pytest.mark.skipif(
    not os.path.exists(__import__("src.config", fromlist=["DB_PATH"]).DB_PATH),
    reason="needs real prism.db for the daily pipeline",
)
def test_evaluate_via_pipeline_and_books_smoke():
    from src.config import DB_PATH, DEFAULT_SYMBOLS
    from src.data.features import FeatureStore
    from src.data.store import DataStore

    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, "2022-01-01", "2023-06-01")
    # synthetic OOS predictions on the back half of the window
    rp = fs.log_returns_panel(1)
    oos_dates = rp.index[len(rp) // 2:]
    rng = np.random.default_rng(0)
    pred = pd.DataFrame(rng.normal(0, 1, (len(oos_dates), len(DEFAULT_SYMBOLS))),
                        index=oos_dates, columns=DEFAULT_SYMBOLS)
    res = evaluate_via_pipeline(fs, DEFAULT_SYMBOLS, pred)
    for k in ("net_sharpe", "net_ci", "mean_turnover", "cagr", "max_dd", "n_days", "oos_start"):
        assert k in res
    assert res["n_days"] > 0
    books = evaluate_books_baseline(fs, DEFAULT_SYMBOLS, res["oos_start"])
    assert "net_sharpe" in books and books["n_days"] > 0


def test_smooth_predictions():
    import numpy as np
    import pandas as pd
    from src.signals.ml.daily_harness.pipeline_eval import _smooth_predictions
    dates = pd.date_range("2022-01-01", periods=20).strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(0)
    pred = pd.DataFrame(rng.normal(0, 1, (20, 3)), index=dates, columns=["A", "B", "C"])
    # span<=1 is identity
    pd.testing.assert_frame_equal(_smooth_predictions(pred, 1), pred)
    # span>1 reduces day-to-day churn
    sm = _smooth_predictions(pred, 5)
    assert sm.shape == pred.shape
    assert sm.diff().abs().mean().mean() < pred.diff().abs().mean().mean()


def test_format_matrix_table():
    from scripts.run_daily_harness_matrix import format_matrix_table
    rows = [
        {"label": "books", "net_sharpe": 0.40, "net_ci": (0.1, 0.7),
         "mean_turnover": 0.3, "cagr": 0.12, "max_dd": -0.2, "n_days": 900},
        {"label": "linear / vol_scaled", "net_sharpe": -1.2, "net_ci": (-1.8, -0.6),
         "mean_turnover": 0.9, "cagr": -0.1, "max_dd": -0.4, "n_days": 900},
    ]
    md = format_matrix_table(rows)
    assert "books" in md and "net Sharpe" in md and "-1.2" in md


def test_format_frontier_table():
    from scripts.run_turnover_frontier import format_frontier_table
    rows = [
        {"label": "books (baseline)", "net_sharpe": 0.54, "net_ci": (-0.3, 1.4),
         "mean_turnover": 0.55, "zero_cost_sharpe": 1.06, "cagr": 0.10, "max_dd": -0.26},
        {"label": "combined h1 (first fix)", "net_sharpe": -0.40, "net_ci": (-1.3, 0.5),
         "mean_turnover": 1.10, "zero_cost_sharpe": 0.78, "cagr": -0.12, "max_dd": -0.5},
    ]
    md = format_frontier_table(rows)
    assert "books (baseline)" in md and "net Sharpe" in md and "zero-cost" in md and "-0.40" in md


def test_format_validation_table():
    from scripts.run_nested_wf_validation import format_validation_table
    rows = [
        {"label": "books (cvx, empirical $10MM)", "net_sharpe": 0.31, "net_ci": (-0.5, 1.1),
         "mean_turnover": 0.55, "cagr": 0.06, "max_dd": -0.28, "spans": "—"},
        {"label": "linear (regime, nested-WF)", "net_sharpe": 0.12, "net_ci": (-0.7, 0.9),
         "mean_turnover": 0.7, "cagr": 0.02, "max_dd": -0.45, "spans": "[21, 42, 21, 10, 21]"},
    ]
    md = format_validation_table(rows)
    assert "books" in md and "net Sharpe" in md and "spans" in md and "0.12" in md


def test_format_filter_table():
    from scripts.run_icir_filter_validation import format_filter_table
    rows = [
        {"label": "books", "net_sharpe": 0.74, "net_ci": (-0.1, 1.6), "mean_turnover": 0.99,
         "cagr": 0.21, "max_dd": -0.47, "choices": "—"},
        {"label": "linear (regime, IC-filtered)", "net_sharpe": 0.31, "net_ci": (-0.6, 1.2),
         "mean_turnover": 0.55, "cagr": 0.04, "max_dd": -0.27, "choices": "[(50,42),(150,42)]"},
    ]
    md = format_filter_table(rows)
    assert "books" in md and "net Sharpe" in md and "(K,span)" in md and "0.31" in md

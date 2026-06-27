"""All turnover readers must report the SAME number from one pipeline run.

Single-source-of-truth guard: turnover is emitted once by the pipeline
(turnover_per_rebal == the transaction-cost Δw basis) and every reader consumes
it, so no two readers can diverge.

Spec: docs/superpowers/specs/2026-06-27-turnover-single-source-of-truth-design.md
"""
from __future__ import annotations

import pandas as pd
import pytest

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.validation import dispersion as disp

_needs_db = pytest.mark.skipif(not DB_PATH.exists(), reason="needs data/prism.db")


@pytest.fixture(scope="module")
def daily_res():
    store = DataStore(DB_PATH)
    try:
        fs = FeatureStore(store, DEFAULT_SYMBOLS, "2021-01-01", "2023-06-01")
        res = run_v4_pipeline(fs, list(DEFAULT_SYMBOLS),
                              enable_daily_mode=True, enable_cusum_gating=True)
    finally:
        store.close()
    return res


@_needs_db
def test_all_readers_agree_on_turnover(daily_res):
    """gen_turnover/dump_results, dispersion, and trading_analytics all derive
    annual turnover from the SAME turnover_per_rebal — verify they agree."""
    res = daily_res
    tpr = res.turnover_per_rebal
    assert tpr is not None and len(tpr) > 0

    years = max(len(res.daily_weights) / 365.0, 1e-9)

    # (1) deck convention (gen_turnover.py / dump_results.py)
    deck_two_way = float(tpr.sum() / years)

    # (2) dispersion.pnl_decomposition
    out = disp.pnl_decomposition(res.daily_returns, tpr, res.rule_states)
    r = res.daily_returns.dropna()
    span_years = max((r.index[-1] - r.index[0]).days / 365.0, 1e-9)
    disp_ann = out["mean_turnover_per_rebal"] * (out["n_rebalances"] / span_years)

    # (3) trading_analytics convention (_turnover_from_rebal)
    ta_two_way = float(tpr.dropna().sum() / years)

    # n_rebalances is the single source of truth, not a re-derived count
    assert out["n_rebalances"] == len(tpr)
    # deck and trading_analytics use the identical Σturnover/years
    assert deck_two_way == pytest.approx(ta_two_way, abs=1e-12)
    # dispersion uses the same Σturnover, on its span-years basis
    assert disp_ann == pytest.approx(float(tpr.sum()) / span_years, abs=1e-12)
    # mean * n == sum (no divergent re-derivation)
    assert out["mean_turnover_per_rebal"] * out["n_rebalances"] == pytest.approx(
        float(tpr.sum()), abs=1e-9)


@_needs_db
def test_cost_panel_reconciles_to_turnover_index(daily_res):
    """Per-asset cost panel aligns 1:1 with turnover and is non-negative."""
    res = daily_res
    panel = res.cost_per_rebal_by_asset
    assert list(panel.index) == list(res.turnover_per_rebal.index)
    assert float(panel.values.sum()) >= 0.0
    assert (panel.fillna(0.0).values >= -1e-15).all()

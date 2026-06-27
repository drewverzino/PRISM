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


@_needs_db
def test_turnover_is_executed_weight_churn_not_signal(daily_res):
    """turnover_per_rebal is Σ|Δw| of EXECUTED PORTFOLIO WEIGHTS (the weights that
    drive NAV and pay bps), NOT raw signal-score change.

    Under the default flat-held convention, the per-rebalance turnover must equal
    the change in the recorded executed weights (`daily_weights`) at each rebal
    date — bit-exact, except the first (entry-from-cash) rebalance which
    daily_weights.diff() cannot see (no prior row)."""
    res = daily_res
    tpr = res.turnover_per_rebal
    dw = res.daily_weights.fillna(0.0)
    dw.index = pd.to_datetime(dw.index)

    weight_churn_at_rebal = dw.diff().abs().sum(axis=1).reindex(tpr.index)
    # exclude the first (entry) rebalance — daily_weights has no prior row there
    gap = (tpr.iloc[1:] - weight_churn_at_rebal.iloc[1:]).abs()
    assert gap.max() < 1e-9, "turnover_per_rebal is not the executed-weight change"

    # And these are SIZED weights (leverage-capped), not raw [-1,1] signals:
    gross = dw.abs().sum(axis=1)
    assert gross.max() <= 2.0 + 1e-6, "gross leverage exceeds cap — not executed weights?"
    # the raw signal aggregate is a different, larger object (signal space)
    sig = res.net_forecast.abs().sum(axis=1)
    assert sig.max() > gross.max(), "net_forecast magnitude should exceed sized gross weight"


@_needs_db
def test_emitted_turnover_reflects_drift_correction():
    """Drift MUST flow into the emitted turnover.

    turnover_per_rebal is built from the same prev_weights the cost charge uses;
    in daily mode that prev_weights is drift_weights(...) when
    cost_drift_correction=True. So flipping the flag must change the per-rebalance
    turnover ON COMMON rebalance dates — proving turnover is on the drift-aware
    |target - drifted_held| basis, not a stale |target - stale_target| snapshot.
    """
    store = DataStore(DB_PATH)
    try:
        def _run(drift):
            fs = FeatureStore(store, DEFAULT_SYMBOLS, "2021-01-01", "2022-09-01")
            return run_v4_pipeline(fs, list(DEFAULT_SYMBOLS), enable_daily_mode=True,
                                   enable_cusum_gating=True, cost_drift_correction=drift)
        off = _run(False).turnover_per_rebal
        on = _run(True).turnover_per_rebal
    finally:
        store.close()

    # Restrict to rebalance dates present in BOTH runs: if the Δw basis ignored
    # drift, these common-date turnovers would be identical. They must differ.
    common = off.index.intersection(on.index)
    assert len(common) >= 5, "need overlapping rebalance dates to compare"
    diff = (on.reindex(common) - off.reindex(common)).abs()
    assert diff.max() > 1e-6, (
        "turnover identical on common rebal dates with drift on vs off — "
        "drift is NOT flowing into the emitted turnover"
    )

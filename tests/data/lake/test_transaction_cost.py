"""Tests for the total transaction-cost model."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.data.lake.transaction_cost import (
    EmpiricalCostModel,
    book_walk_impact_frac,
    estimate_cost,
    fee_bps,
    sqrt_impact_bps,
)
from src.data.store import DataStore


def test_sqrt_impact_scales_with_sqrt_notional():
    a = sqrt_impact_bps(1e4, 0.04, 1e9, eta=1.0)
    b = sqrt_impact_bps(4e4, 0.04, 1e9, eta=1.0)   # 4x notional -> 2x impact
    assert b == pytest.approx(2 * a, rel=1e-9)


def test_sqrt_impact_small_at_retail_but_scales():
    # $2.5K vs $1B ADV, 4% daily vol, eta=1 -> sub-bp (small vs ~10bps fees, not 0).
    retail = sqrt_impact_bps(2500.0, 0.04, 1e9, eta=1.0)
    institutional = sqrt_impact_bps(25e6, 0.04, 1e9, eta=1.0)
    assert retail < 1.0, f"retail impact should be sub-bp, got {retail:.3f}"
    assert institutional > 10 * retail, "impact must grow with size (size-aware)"


def test_sqrt_impact_zero_when_no_liquidity():
    assert sqrt_impact_bps(1e4, 0.04, 0.0) == 0.0
    assert sqrt_impact_bps(0.0, 0.04, 1e9) == 0.0


def test_book_walk_interpolates_within_band():
    # cumulative depth: $1M within 1%, $3M within 2%
    bands = {1.0: 1_000_000.0, 2.0: 3_000_000.0}
    # $2M is halfway (in depth) between the 1% and 2% bands -> 1.5%
    assert book_walk_impact_frac(bands, 2_000_000.0) == pytest.approx(0.015)
    # below first band -> sub-1%
    assert book_walk_impact_frac(bands, 500_000.0) == pytest.approx(0.005)


def test_book_walk_extrapolates_beyond_deepest_band():
    bands = {1.0: 1_000_000.0, 5.0: 5_000_000.0}
    # $10M is 2x the deepest band depth -> beyond 5%
    assert book_walk_impact_frac(bands, 10_000_000.0) > 0.05


def test_fee_bps_by_venue():
    # BTC routes to CFM, a Phase-2 asset routes to Kraken (different fee)
    assert fee_bps("BTC") > 0
    assert fee_bps("UNI") > 0


def _seed_cost_db(path) -> DataStore:
    """Minimal DB with the four cost-input tables for BTC over 60 days."""
    store = DataStore(str(path))
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    d = [x.date().isoformat() for x in dates]
    # realized_vol.n_bars and order_flow.{taker_buy_ratio,net_taker_base} are
    # NOT NULL in the schema, so they are supplied here even though estimate_cost
    # only reads rv_5m and quote_volume.
    store.upsert("realized_vol", pd.DataFrame(
        {"symbol": "BTC", "date": d, "rv_5m": 0.60, "n_bars": 288}))  # 60% annualized
    store.upsert("order_flow", pd.DataFrame(
        {"symbol": "BTC", "date": d, "taker_buy_ratio": 0.5,
         "net_taker_base": 0.0, "quote_volume": 1.0e10}))             # $10B/day
    store.upsert("spread_estimate", pd.DataFrame(
        {"symbol": "BTC", "date": d, "ar_spread_bps": 2.0}))   # 2 bps eff. spread
    store.upsert("funding_rate", pd.DataFrame(
        {"symbol": "BTC", "date": d, "rate": 0.0001}))         # 1 bp / 8h
    return store


def test_estimate_cost_components_and_total(tmp_path):
    store = _seed_cost_db(tmp_path / "c.db")
    try:
        r = estimate_cost("BTC", "2024-02-01", trade_notional=1.0e7, store=store)
    finally:
        store.close()
    assert r["fee_bps"] == 10.0                 # BTC -> CFM taker
    assert r["half_spread_bps"] == pytest.approx(1.0)   # 0.5 * 2.0
    assert r["impact_bps"] > 0.0                 # $10M trade is non-trivial
    assert r["total_bps"] == pytest.approx(
        r["fee_bps"] + r["half_spread_bps"] + r["impact_bps"])
    assert r["funding_bps"] == pytest.approx(0.0001 * 7 * 1e4)  # holding cost, reported


def test_estimate_cost_impact_scales_with_size(tmp_path):
    store = _seed_cost_db(tmp_path / "c.db")
    try:
        small = estimate_cost("BTC", "2024-02-01", 2_500.0, store=store)
        big = estimate_cost("BTC", "2024-02-01", 25_000_000.0, store=store)
    finally:
        store.close()
    assert small["impact_bps"] < 0.1            # retail ~ 0
    assert big["impact_bps"] > 50 * small["impact_bps"]  # size-aware


def test_estimate_cost_is_causal(tmp_path):
    """A future ADV spike must NOT change the estimate at an earlier date."""
    store = _seed_cost_db(tmp_path / "c.db")
    try:
        base = estimate_cost("BTC", "2024-01-20", 1.0e7, store=store)
        store.upsert("order_flow", pd.DataFrame(
            {"symbol": "BTC", "date": ["2024-02-15"], "taker_buy_ratio": [0.5],
             "net_taker_base": [0.0], "quote_volume": [1.0e15]}))
        after = estimate_cost("BTC", "2024-01-20", 1.0e7, store=store)
    finally:
        store.close()
    assert after["impact_bps"] == pytest.approx(base["impact_bps"])


def test_cost_model_turnover_matches_estimate_cost(tmp_path):
    """Vectorized turnover charge must match the per-point estimate_cost (ex-funding)."""
    store = _seed_cost_db(tmp_path / "c.db")
    try:
        cm = EmpiricalCostModel(store, ["BTC"], "2024-01-01", "2024-03-01", cost_nav=1.0e7)
        dt = pd.Timestamp("2024-02-01")
        dw = pd.Series({"BTC": 1.0})            # |Δw| = 1.0  -> Q = cost_nav * 1.0 = $10M
        charge = cm.turnover_cost(dt, dw)       # fraction of NAV
        ref = estimate_cost("BTC", dt, trade_notional=1.0e7, store=store)
    finally:
        store.close()
    # charge = |dw| * total_bps/1e4 = 1.0 * total/1e4
    assert charge == pytest.approx(ref["total_bps"] / 1e4, rel=1e-6)


def test_turnover_cost_breakdown_sums_to_turnover_cost(tmp_path):
    """Per-asset breakdown sums to the scalar turnover_cost (within float eps)."""
    store = _seed_cost_db(tmp_path / "c.db")
    try:
        cm = EmpiricalCostModel(store, ["BTC"], "2024-01-01", "2024-03-01", cost_nav=1.0e7)
        dt = pd.Timestamp("2024-02-01")
        adw = pd.Series({"BTC": 0.05})
        total = cm.turnover_cost(dt, adw)
        breakdown = cm.turnover_cost_breakdown(dt, adw)
    finally:
        store.close()
    assert float(breakdown.sum()) == pytest.approx(total, abs=1e-12)
    assert (breakdown >= 0).all()
    assert breakdown["BTC"] == pytest.approx(total, abs=1e-12)  # single asset


def test_cost_model_impact_zero_at_retail_nav(tmp_path):
    store = _seed_cost_db(tmp_path / "c.db")
    try:
        retail = EmpiricalCostModel(store, ["BTC"], "2024-01-01", "2024-03-01", cost_nav=20_000)
        inst = EmpiricalCostModel(store, ["BTC"], "2024-01-01", "2024-03-01", cost_nav=1.0e7)
        dt = pd.Timestamp("2024-02-01")
        dw = pd.Series({"BTC": 0.3})
        c_retail = retail.turnover_cost(dt, dw)
        c_inst = inst.turnover_cost(dt, dw)
    finally:
        store.close()
    # retail ~ fee+half_spread only (impact sub-bp); institutional strictly higher.
    assert c_inst > c_retail


def test_cost_model_adv_at_is_trailing_mean(tmp_path):
    store = _seed_cost_db(tmp_path / "c.db")
    try:
        cm = EmpiricalCostModel(store, ["BTC"], "2024-01-01", "2024-03-01", cost_nav=1.0e7)
        adv = cm.adv_at(pd.Timestamp("2024-02-01"))["BTC"]
    finally:
        store.close()
    assert adv == pytest.approx(1.0e10, rel=1e-6)

"""Tests for the 8 Phase-2 FeatureStore accessors (6 symbol-table, 2 market-wide).

Self-contained: builds an in-memory DataStore, upserts synthetic rows into the
not-yet-wired tables, and asserts each accessor returns the documented columns,
correct caching, and a well-typed empty frame for a symbol with no data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.features import FeatureStore
from src.data.store import DataStore

_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
_START, _END = "2024-01-01", "2024-01-31"
_N = 20


@pytest.fixture
def store() -> DataStore:
    s = DataStore(":memory:")
    dates = pd.date_range(_START, periods=_N, freq="D").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(7)
    # Symbol tables — populate BTC/ETH (exchange_flow BTC/ETH only by design).
    for sym in ("BTC", "ETH"):
        s.upsert("order_flow", pd.DataFrame({
            "symbol": sym, "date": dates,
            "taker_buy_ratio": rng.uniform(0.4, 0.6, _N),
            "net_taker_base": rng.normal(0, 1e3, _N),
            "quote_volume": rng.uniform(1e8, 5e8, _N),
            "n_trades": rng.integers(1e4, 1e5, _N), "source": "binance_global"}))
        s.upsert("perp_basis", pd.DataFrame({
            "symbol": sym, "date": dates,
            "perp_close": rng.uniform(100, 200, _N),
            "spot_close": rng.uniform(100, 200, _N),
            "basis": rng.normal(0, 0.001, _N), "source": "binance_global"}))
        s.upsert("book_depth", pd.DataFrame({
            "symbol": sym, "date": dates,
            "bid_notional": rng.uniform(1e6, 5e6, _N),
            "ask_notional": rng.uniform(1e6, 5e6, _N),
            "depth_imbalance": rng.normal(0, 0.1, _N), "source": "binance_global"}))
        s.upsert("spread_estimate", pd.DataFrame({
            "symbol": sym, "date": dates,
            "cs_spread_bps": rng.uniform(1, 10, _N),
            "ar_spread_bps": rng.uniform(1, 10, _N), "source": "estimator"}))
        s.upsert("realized_vol", pd.DataFrame({
            "symbol": sym, "date": dates,
            "rv_5m": rng.uniform(0.3, 0.9, _N),
            "n_bars": rng.integers(250, 289, _N), "source": "binance_global"}))
        s.upsert("exchange_flow", pd.DataFrame({
            "symbol": sym, "date": dates,
            "flow_in_usd": rng.uniform(1e6, 5e6, _N),
            "flow_out_usd": rng.uniform(1e6, 5e6, _N), "source": "coinmetrics"}))
    # Market-wide tables (date PK, no symbol).
    s.upsert("stablecoin_supply", pd.DataFrame({
        "date": dates, "usdt": rng.uniform(8e10, 9e10, _N),
        "usdc": rng.uniform(2e10, 3e10, _N), "total": rng.uniform(1.1e11, 1.2e11, _N),
        "source": "coinmetrics"}))
    s.upsert("crypto_macro", pd.DataFrame({
        "date": dates, "btc_mcap_usd": rng.uniform(8e11, 9e11, _N),
        "btc_dominance_proxy": rng.uniform(0.4, 0.6, _N),
        "eth_btc": rng.uniform(0.04, 0.07, _N), "source": "coinmetrics"}))
    yield s
    s.close()


@pytest.fixture
def fs(store: DataStore) -> FeatureStore:
    return FeatureStore(store, _SYMBOLS, _START, _END)


class TestSymbolAccessors:
    def test_order_flow_columns_and_data(self, fs):
        df = fs.order_flow("BTC")
        assert isinstance(df, pd.DataFrame)
        for c in ("taker_buy_ratio", "net_taker_base", "quote_volume"):
            assert c in df.columns
        assert not df.empty and df.index.is_monotonic_increasing

    def test_perp_basis_series(self, fs):
        s = fs.perp_basis("BTC")
        assert isinstance(s, pd.Series) and s.name == "basis" and not s.empty

    def test_book_depth_columns(self, fs):
        df = fs.book_depth("BTC")
        for c in ("bid_notional", "ask_notional", "depth_imbalance"):
            assert c in df.columns

    def test_spread_estimate_columns(self, fs):
        df = fs.spread_estimate("BTC")
        for c in ("cs_spread_bps", "ar_spread_bps"):
            assert c in df.columns

    def test_realized_vol_columns(self, fs):
        df = fs.realized_vol_5m("BTC")
        for c in ("rv_5m", "n_bars"):
            assert c in df.columns

    def test_exchange_flow_empty_for_alt(self, fs):
        # exchange_flow is BTC/ETH only — an alt must return an empty, well-typed frame.
        df = fs.exchange_flow("SOL")
        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == ["flow_in_usd", "flow_out_usd"] and df.empty

    def test_accessor_is_cached(self, fs):
        assert fs.order_flow("BTC") is fs.order_flow("BTC")


class TestMarketWideAccessors:
    def test_stablecoin_supply(self, fs):
        df = fs.stablecoin_supply()
        assert isinstance(df, pd.DataFrame)
        assert "total" in df.columns and df.index.is_monotonic_increasing

    def test_crypto_macro(self, fs):
        df = fs.crypto_macro()
        for c in ("btc_dominance_proxy", "eth_btc"):
            assert c in df.columns

    def test_market_wide_cached(self, fs):
        assert fs.stablecoin_supply() is fs.stablecoin_supply()

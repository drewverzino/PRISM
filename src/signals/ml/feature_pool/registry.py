"""Registered RecipeSpecs — the computable subset of docs/research/2026-06-27-feature-pool-per-book.md.

Transcribe each pool-doc feature into ONE RecipeSpec. Group by data family. Every recipe is
gated by the universal causality/range/coverage tests in tests/test_signals/test_feature_library.py
— a recipe that leaks future data or explodes fails the suite. ts_standardize applies .shift(1)
internally (causal).

Append-only: Task A6 adds remaining family members. The seed set below covers every data FAMILY
so the partition (Part B) has at least one feature per family to cluster.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.ml.feature_pool.masks import CoverageClass as C
from src.signals.ml.feature_pool.recipes import (
    RecipeSpec, broadcast_ts, panel_xs, per_symbol_ts, ts_standardize,
)


def _log(s: pd.Series) -> pd.Series:
    return np.log(s.replace(0, np.nan))


# ---- price / momentum (TF, full18) ----
def _tsmom(h):
    return lambda fs: per_symbol_ts(
        fs, lambda fs, s: ts_standardize(_log(fs.close(s)) - _log(fs.close(s).shift(h))))


def _xsmom(h):
    return lambda fs: panel_xs(
        fs, lambda fs, s: _log(fs.close(s)) - _log(fs.close(s).shift(h)))


# ---- funding (FC/CT, full18) ----
def _funding_carry(h):
    return lambda fs: per_symbol_ts(
        fs, lambda fs, s: ts_standardize(
            -fs.funding_rate(s).rolling(h, min_periods=h // 2).mean()))


def _relative_funding(h):
    return lambda fs: panel_xs(
        fs, lambda fs, s: -fs.funding_rate(s).rolling(h, min_periods=h // 2).mean())


# ---- order_flow (full18) ----
def _taker_buy_ratio_z(h):
    return lambda fs: per_symbol_ts(
        fs, lambda fs, s: ts_standardize(
            (fs.order_flow(s)["taker_buy_ratio"] - 0.5).rolling(h, min_periods=h // 2).mean())
        if not fs.order_flow(s).empty else pd.Series(dtype=float))


# ---- perp_basis (full18 -> 2026-05) ----
def _perp_basis_level(h):
    return lambda fs: per_symbol_ts(
        fs, lambda fs, s: ts_standardize(
            fs.perp_basis(s).rolling(h, min_periods=h // 2).mean())
        if not fs.perp_basis(s).empty else pd.Series(dtype=float))


# ---- book_depth (book_depth_2023) ----
def _depth_imbalance_z(h):
    return lambda fs: per_symbol_ts(
        fs, lambda fs, s: ts_standardize(
            fs.book_depth(s)["depth_imbalance"].rolling(h, min_periods=h // 2).mean())
        if not fs.book_depth(s).empty else pd.Series(dtype=float))


# ---- spread_estimate (full18) ----
def _spread_bps_z(h):
    return lambda fs: per_symbol_ts(
        fs, lambda fs, s: ts_standardize(
            fs.spread_estimate(s)["cs_spread_bps"].rolling(h, min_periods=h // 2).mean())
        if not fs.spread_estimate(s).empty else pd.Series(dtype=float))


# ---- realized_vol (full18); n_bars<200 gate -> NaN ----
def _rv_level(h):
    def fn(fs, s):
        df = fs.realized_vol(s)
        if df.empty:
            return pd.Series(dtype=float)
        rv = df["rv_5m"].where(df["n_bars"] >= 200)
        return ts_standardize(rv.rolling(h, min_periods=h // 2).mean())
    return lambda fs: per_symbol_ts(fs, fn)


# ---- liquidations (full18, 2021-09+) ----
def _liq_net_z(h):
    def fn(fs, s):
        df = fs.liquidations(s)
        if df.empty:
            return pd.Series(dtype=float)
        net = (df["liq_long"] - df["liq_short"]).rolling(h, min_periods=h // 2).sum()
        return ts_standardize(net)
    return lambda fs: per_symbol_ts(fs, fn)


# ---- open_interest (full18, 2020-09+) ----
def _oi_momentum(h):
    return lambda fs: per_symbol_ts(
        fs, lambda fs, s: ts_standardize(fs.open_interest(s).pct_change(h).clip(-5, 5))
        if not fs.open_interest(s).empty else pd.Series(dtype=float))


# ---- mvrv (onchain_12) ----
def _mvrv_z(span):
    return lambda fs: per_symbol_ts(
        fs, lambda fs, s: ts_standardize(fs.mvrv(s), span=span)
        if not fs.mvrv(s).empty else pd.Series(dtype=float))


# ---- dvol (btc_eth_only) ----
def _dvol_z():
    return lambda fs: per_symbol_ts(
        fs, lambda fs, s: ts_standardize(fs.dvol(s), span=504)
        if not fs.dvol(s).empty else pd.Series(dtype=float))


# ---- exchange_flow (btc_eth_only) ----
def _exchange_netflow_z(h):
    def fn(fs, s):
        df = fs.exchange_flow(s)
        if df.empty:
            return pd.Series(dtype=float)
        net = (df["flow_in_usd"].fillna(0) - df["flow_out_usd"].fillna(0))
        return ts_standardize(net.rolling(h, min_periods=h // 2).sum())
    return lambda fs: per_symbol_ts(fs, fn)


# ---- crypto_macro / rotation (xbook, market_wide) ----
def _eth_btc_mom(h):
    return lambda fs: broadcast_ts(
        fs, lambda fs: ts_standardize(fs.crypto_macro()["eth_btc"].pct_change(h)))


def _btc_dominance_change(h):
    return lambda fs: broadcast_ts(
        fs, lambda fs: ts_standardize(fs.crypto_macro()["btc_dominance_proxy"].diff(h)))


# ---- stablecoin_supply (xbook, market_wide) ----
def _stablecoin_growth(h):
    return lambda fs: broadcast_ts(
        fs, lambda fs: ts_standardize(_log(fs.stablecoin_supply()["total"]).diff(h)))


# ---- macro risk-on/off (xbook, market_wide) ----
def _vix_mom(h):
    return lambda fs: broadcast_ts(
        fs, lambda fs: ts_standardize(-fs.vix().diff(h)))  # negate: rising VIX = risk-off


REGISTRY: list[RecipeSpec] = [
    # --- TF family seeds ---
    RecipeSpec("tsmom_7d", "tf", "ts", C.FULL18, _tsmom(7)),
    RecipeSpec("tsmom_14d", "tf", "ts", C.FULL18, _tsmom(14)),
    RecipeSpec("tsmom_28d", "tf", "ts", C.FULL18, _tsmom(28)),
    RecipeSpec("xsmom_21d", "tf", "xs", C.FULL18, _xsmom(21)),
    RecipeSpec("oi_momentum_14d", "tf", "ts", C.FULL18, _oi_momentum(14)),
    RecipeSpec("taker_buy_ratio_trend_7d", "tf", "ts", C.FULL18, _taker_buy_ratio_z(7)),
    RecipeSpec("perp_basis_level_14d", "tf", "ts", C.FULL18, _perp_basis_level(14)),
    RecipeSpec("depth_imbalance_trend_7d", "tf", "ts", C.BOOK_DEPTH_2023, _depth_imbalance_z(7)),
    RecipeSpec("rv_level_21d", "tf", "ts", C.FULL18, _rv_level(21)),
    # --- CT family seeds ---
    RecipeSpec("mvrv_z_504", "ct", "ts", C.ONCHAIN_12, _mvrv_z(504)),
    RecipeSpec("liq_net_z_7d", "ct", "ts", C.FULL18, _liq_net_z(7)),
    RecipeSpec("dvol_z_504", "ct", "ts", C.BTC_ETH_ONLY, _dvol_z()),
    RecipeSpec("spread_bps_z_7d", "ct", "ts", C.FULL18, _spread_bps_z(7)),
    RecipeSpec("exchange_netflow_z_21d", "ct", "ts", C.BTC_ETH_ONLY, _exchange_netflow_z(21)),
    # --- FC family seeds ---
    RecipeSpec("funding_carry_14d", "fc", "ts", C.FULL18, _funding_carry(14)),
    RecipeSpec("funding_carry_28d", "fc", "ts", C.FULL18, _funding_carry(28)),
    RecipeSpec("relative_funding_xs_14d", "fc", "xs", C.FULL18, _relative_funding(14)),
    # --- cross-book / universal seeds (shared overlap candidates) ---
    RecipeSpec("eth_btc_momentum_14d", "xbook", "ts", C.MARKET_WIDE, _eth_btc_mom(14)),
    RecipeSpec("btc_dominance_change_21d", "xbook", "ts", C.MARKET_WIDE, _btc_dominance_change(21)),
    RecipeSpec("stablecoin_growth_28d", "xbook", "ts", C.MARKET_WIDE, _stablecoin_growth(28)),
    RecipeSpec("vix_momentum_21d", "xbook", "ts", C.MARKET_WIDE, _vix_mom(21)),
]

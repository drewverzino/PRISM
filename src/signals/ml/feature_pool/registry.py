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
    RecipeSpec, broadcast_ts, panel_xs, per_symbol_ts, ts_standardize, xs_standardize,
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
        df = fs.realized_vol_5m(s)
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


# ===========================================================================
# Task A6 — full feature-pool transcription
# (docs/research/2026-06-27-feature-pool-per-book.md)
#
# Append-only. Every recipe below ends in a bounded, causal transform:
#   - ts_standardize (internal .shift(1) EWMA z, clipped [-3,3]), OR
#   - xs_standardize (per-date cross-sectional z, clipped [-3,3]) on a
#     causal per-symbol input (rolling/diff on data <= t), OR
#   - z_score_normalize (rolling-on-past z + tanh, in (-1,1)), OR
#   - cross_sectional_rank (per-date rank, in [-1,1]).
# Products/interactions are always re-standardized so they stay in [-3,3].
# Helpers prefixed `_a6_` are the generic causal builders shared across families.
# ===========================================================================
from src.data.features import cross_sectional_rank, z_score_normalize  # noqa: E402

_EPS = 1e-8


# ---------------------------------------------------------------------------
# generic per-symbol causal builders
# ---------------------------------------------------------------------------
def _ts(fn):
    """Wrap a per-symbol causal Series fn into a (dates x assets) TS recipe build."""
    def _safe(fs, s):
        out = fn(fs, s)
        return out if isinstance(out, pd.Series) and not out.empty else pd.Series(dtype=float)
    return lambda fs: per_symbol_ts(fs, _safe)


def _xs(fn):
    """Wrap a per-symbol causal raw-Series fn into a cross-sectional XS recipe build."""
    def _safe(fs, s):
        out = fn(fs, s)
        return out if isinstance(out, pd.Series) and not out.empty else pd.Series(dtype=float)
    return lambda fs: panel_xs(fs, _safe)


def _bc(fn):
    """Wrap a market-wide causal Series fn into a broadcast TS recipe build."""
    return lambda fs: broadcast_ts(fs, fn)


def _log_close(fs, s):
    return _log(fs.close(s))


def _roll_mean(x, h):
    return x.rolling(h, min_periods=max(h // 2, 1)).mean()


def _roll_std(x, h):
    return x.rolling(h, min_periods=max(h // 2, 2)).std()


# ===========================================================================
# TF — Trend-Following
# ===========================================================================

# ---- price_tsmom (multi-horizon) ----
def _tsmom_smooth(h, ewm_span=None):
    """log-return over h days; optional causal EWM pre-smooth; ts_standardize."""
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        ret = _log(c) - _log(c.shift(h))
        if ewm_span:
            ret = ret.ewm(span=ewm_span, min_periods=1).mean()
        return ts_standardize(ret)
    return _ts(fn)


def _tsmom_skip(h, skip):
    """Return over t-(h+skip) .. t-skip (skip most recent `skip` days)."""
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        ret = _log(c.shift(skip)) - _log(c.shift(skip + h))
        return ts_standardize(ret)
    return _ts(fn)


# ---- momentum acceleration ----
def _mom_accel(h_short, h_long):
    """Per-day-rate difference: short-rate (h_short) minus long-rate (h_long)."""
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        short_rate = (_log(c) - _log(c.shift(h_short))) / h_short
        long_rate = (_log(c) - _log(c.shift(h_long))) / h_long
        return ts_standardize(short_rate - long_rate)
    return _ts(fn)


def _mom_2nd_diff(h):
    """Second difference of momentum: change in h-day return over h days."""
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        ret = _log(c) - _log(c.shift(h))
        return ts_standardize(ret - ret.shift(h))
    return _ts(fn)


# ---- xs_momentum ----
def _xsmom_h(h):
    return _xs(lambda fs, s: _log(fs.close(s)) - _log(fs.close(s).shift(h)))


def _xsmom_rank(h):
    def build(fs):
        ret = fs.log_returns_panel(horizon=h) if h in (1, 7, 14, 21, 63) else None
        if ret is None:
            ret = pd.DataFrame({sym: _log(fs.close(sym)) - _log(fs.close(sym).shift(h))
                                for sym in fs._symbols})
        return cross_sectional_rank(ret)
    return build


# ---- breadth (market-wide broadcast) ----
def _breadth_ma(ma_window):
    return _bc(lambda fs: z_score_normalize(fs.breadth(ma_window=ma_window), window=104))


def _breadth_change(h, ma_window=50):
    return _bc(lambda fs: z_score_normalize(fs.breadth(ma_window=ma_window).diff(h), window=104))


# ---- leadlag (cross-sectional) ----
def _btc_leadlag(h, ewm_span=3):
    """BTC h-day return (EWM-smoothed) broadcast to non-BTC assets, BTC=0; XS-z."""
    def build(fs):
        c_btc = fs.close("BTC")
        if c_btc.empty:
            return pd.DataFrame(index=fs.price_panel().index, columns=list(fs._symbols), dtype=float)
        btc_ret = (_log(c_btc) - _log(c_btc.shift(h))).ewm(span=ewm_span, min_periods=1).mean()
        cols = {sym: (pd.Series(0.0, index=btc_ret.index) if sym == "BTC" else btc_ret)
                for sym in fs._symbols}
        return xs_standardize(pd.DataFrame(cols))
    return build


def _eth_leadlag(h, ewm_span=3):
    """ETH h-day return broadcast to alt complex (BTC & ETH = 0); XS-z."""
    eth_beta = {"LINK", "UNI", "AAVE", "NEAR", "RUNE", "ICP", "INJ", "FIL",
                "SOL", "AVAX", "DOT", "ADA", "XRP", "DOGE", "LTC", "BCH"}
    def build(fs):
        c_eth = fs.close("ETH")
        if c_eth.empty:
            return pd.DataFrame(index=fs.price_panel().index, columns=list(fs._symbols), dtype=float)
        eth_ret = (_log(c_eth) - _log(c_eth.shift(h))).ewm(span=ewm_span, min_periods=1).mean()
        cols = {sym: (eth_ret if sym in eth_beta else pd.Series(0.0, index=eth_ret.index))
                for sym in fs._symbols}
        return xs_standardize(pd.DataFrame(cols))
    return build


def _btc_beta_residual_mom(h, beta_win=63):
    """Idiosyncratic momentum net of BTC: residual cum-return over h days."""
    def fn(fs, s):
        c, c_btc = fs.close(s), fs.close("BTC")
        if c.empty or c_btc.empty:
            return pd.Series(dtype=float)
        r = (_log(c) - _log(c.shift(1)))
        rb = (_log(c_btc) - _log(c_btc.shift(1))).reindex(r.index)
        cov = r.rolling(beta_win, min_periods=beta_win // 2).cov(rb)
        var = rb.rolling(beta_win, min_periods=beta_win // 2).var()
        beta = (cov / var.clip(lower=_EPS)).shift(1)  # shift beta to avoid same-bar fit
        resid = r - beta * rb
        return ts_standardize(resid.rolling(h, min_periods=h // 2).sum())
    return _ts(fn)


# ---- liquidity ----
def _amihud_change(h):
    """Amihud illiquidity = |ret|/usd_vol; h-day mean; log; ts_standardize."""
    def fn(fs, s):
        oh = fs.ohlcv(s)
        if oh.empty:
            return pd.Series(dtype=float)
        ret = np.log(oh["close"] / oh["close"].shift(1)).abs()
        usd_vol = (oh["volume"] * oh["close"]).clip(lower=_EPS)
        amihud = (ret / usd_vol).rolling(h, min_periods=h // 2).mean()
        return ts_standardize(np.log(amihud.clip(lower=_EPS)))
    return _ts(fn)


# ---- oi_confirm ----
def _oi_momentum_h(h):
    return _ts(lambda fs, s: ts_standardize(fs.open_interest(s).pct_change(h).clip(-5, 5))
               if not fs.open_interest(s).empty else pd.Series(dtype=float))


def _oi_price_confirm(h):
    """7d price direction * 7d OI ROC (clip), re-standardize."""
    def fn(fs, s):
        oi, c = fs.open_interest(s), fs.close(s)
        if oi.empty or c.empty:
            return pd.Series(dtype=float)
        price_dir = np.sign(_log(c) - _log(c.shift(h)))
        oi_roc = oi.pct_change(h).clip(-5, 5)
        return ts_standardize(price_dir * oi_roc)
    return _ts(fn)


def _oi_price_divergence(h):
    """std(OI ROC) - std(price ret), each ts_standardize, then ts_standardize."""
    def fn(fs, s):
        oi, c = fs.open_interest(s), fs.close(s)
        if oi.empty or c.empty:
            return pd.Series(dtype=float)
        oi_z = ts_standardize(oi.pct_change(h).clip(-5, 5))
        ret_z = ts_standardize(_log(c) - _log(c.shift(h)))
        return ts_standardize(oi_z - ret_z)
    return _ts(fn)


# ---- order_flow ----
def _taker_ratio_trend(h):
    return _ts(lambda fs, s: ts_standardize(
        (fs.order_flow(s)["taker_buy_ratio"] - 0.5).ewm(span=3, min_periods=1).mean()
        .rolling(h, min_periods=h // 2).mean())
        if not fs.order_flow(s).empty else pd.Series(dtype=float))


def _cvd(of_df):
    """Cumulative volume delta = cumsum(net_taker_base) (NaN-safe)."""
    return of_df["net_taker_base"].fillna(0.0).cumsum()


def _cvd_trend_confirm(h):
    """sign(price_slope) * ts_standardize(cvd_slope); ts_standardize."""
    def fn(fs, s):
        of, c = fs.order_flow(s), fs.close(s)
        if of.empty or c.empty:
            return pd.Series(dtype=float)
        cvd_slope = _cvd(of).diff(h)
        price_slope = (_log(c) - _log(c.shift(h)))
        raw = np.sign(price_slope) * ts_standardize(cvd_slope)
        return ts_standardize(raw)
    return _ts(fn)


def _cvd_trend_divergence(h):
    """std(cvd slope) - std(price slope); ts_standardize."""
    def fn(fs, s):
        of, c = fs.order_flow(s), fs.close(s)
        if of.empty or c.empty:
            return pd.Series(dtype=float)
        cvd_z = ts_standardize(_cvd(of).diff(h))
        price_z = ts_standardize(_log(c) - _log(c.shift(h)))
        return ts_standardize(cvd_z - price_z)
    return _ts(fn)


def _net_taker_flow_norm(h):
    """h-day sum of net taker base / h-day gross quote volume; ts_standardize."""
    def fn(fs, s):
        of = fs.order_flow(s)
        if of.empty:
            return pd.Series(dtype=float)
        net = of["net_taker_base"].fillna(0.0).rolling(h, min_periods=h // 2).sum()
        gross = of["quote_volume"].fillna(0.0).rolling(h, min_periods=h // 2).sum().clip(lower=_EPS)
        return ts_standardize(net / gross)
    return _ts(fn)


def _taker_flow_x_price(h):
    """(taker_buy_ratio - 0.5) * sign(h-day price dir); ts_standardize."""
    def fn(fs, s):
        of, c = fs.order_flow(s), fs.close(s)
        if of.empty or c.empty:
            return pd.Series(dtype=float)
        tbr = (of["taker_buy_ratio"] - 0.5).rolling(h, min_periods=h // 2).mean()
        price_dir = np.sign(_log(c) - _log(c.shift(h)))
        return ts_standardize(tbr * price_dir)
    return _ts(fn)


# ---- basis (perp) ----
def _perp_basis_level_h(h):
    return _ts(lambda fs, s: ts_standardize(
        fs.perp_basis(s).ewm(span=3, min_periods=1).mean().rolling(h, min_periods=h // 2).mean())
        if not fs.perp_basis(s).empty else pd.Series(dtype=float))


def _perp_basis_momentum(h):
    return _ts(lambda fs, s: ts_standardize(
        _roll_mean(fs.perp_basis(s), 14).diff(h))
        if not fs.perp_basis(s).empty else pd.Series(dtype=float))


def _perp_basis_xs(h):
    return _xs(lambda fs, s: _roll_mean(fs.perp_basis(s), h)
               if not fs.perp_basis(s).empty else pd.Series(dtype=float))


def _perp_basis_xs_rank(h):
    def build(fs):
        cols = {sym: (_roll_mean(fs.perp_basis(sym), h) if not fs.perp_basis(sym).empty
                      else pd.Series(dtype=float)) for sym in fs._symbols}
        return cross_sectional_rank(pd.DataFrame(cols))
    return build


# ---- book_depth ----
def _depth_imbalance_h(h):
    return _ts(lambda fs, s: ts_standardize(
        fs.book_depth(s)["depth_imbalance"].ewm(span=3, min_periods=1).mean()
        .rolling(h, min_periods=h // 2).mean())
        if not fs.book_depth(s).empty else pd.Series(dtype=float))


def _depth_imbalance_x_price(h):
    def fn(fs, s):
        bd, c = fs.book_depth(s), fs.close(s)
        if bd.empty or c.empty:
            return pd.Series(dtype=float)
        di = bd["depth_imbalance"].rolling(h, min_periods=h // 2).mean()
        price_dir = np.sign(_log(c) - _log(c.shift(h)))
        return ts_standardize(di * price_dir)
    return _ts(fn)


def _book_depth_total_change(h):
    def fn(fs, s):
        bd = fs.book_depth(s)
        if bd.empty:
            return pd.Series(dtype=float)
        total = (bd["bid_notional"] + bd["ask_notional"]).clip(lower=_EPS)
        return ts_standardize(_log(_roll_mean(total, h)).diff(h))
    return _ts(fn)


def _book_depth_total_z(h):
    def fn(fs, s):
        bd = fs.book_depth(s)
        if bd.empty:
            return pd.Series(dtype=float)
        total = (bd["bid_notional"] + bd["ask_notional"]).clip(lower=_EPS)
        return ts_standardize(_roll_mean(np.log(total), h))
    return _ts(fn)


# ---- trend_curvature ----
def _convexity(window):
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        from src.signals.signal_processing import compute_quadratic_convexity
        conv = compute_quadratic_convexity(_log(c.clip(lower=_EPS)), window=window)
        return ts_standardize(conv)
    return _ts(fn)


# ---- trend_strength ----
def _adx(period=14):
    def fn(fs, s):
        oh = fs.ohlcv(s)
        if oh.empty:
            return pd.Series(dtype=float)
        return ts_standardize(_compute_adx_di(oh, period)[0])
    return _ts(fn)


def _di_diff(period=14):
    def fn(fs, s):
        oh = fs.ohlcv(s)
        if oh.empty:
            return pd.Series(dtype=float)
        _, plus_di, minus_di = _compute_adx_di(oh, period)
        return ts_standardize(plus_di - minus_di)
    return _ts(fn)


def _compute_adx_di(oh, period):
    """Causal Wilder ADX + directional indices. Uses shift(1) in TR (no same-bar leak)."""
    high, low, close = oh["high"], oh["low"], oh["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
                   axis=1).max(axis=1)
    alpha = 1.0 / period
    atr = tr.ewm(alpha=alpha, min_periods=period, adjust=False).mean().clip(lower=_EPS)
    plus_di = 100.0 * plus_dm.ewm(alpha=alpha, min_periods=period, adjust=False).mean() / atr
    minus_di = 100.0 * minus_dm.ewm(alpha=alpha, min_periods=period, adjust=False).mean() / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).clip(lower=_EPS)
    adx = dx.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
    return adx, plus_di, minus_di


def _hurst_dfa(window=126):
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        ret = (_log(c) - _log(c.shift(1)))
        h = ret.rolling(window, min_periods=window).apply(_dfa1_hurst, raw=True)
        return ts_standardize(h - 0.5)
    return _ts(fn)


def _dfa1_hurst(rets):
    """DFA-1 Hurst exponent over a return window. Causal (rolling on past returns)."""
    rets = np.asarray(rets, dtype=float)
    if np.isnan(rets).any() or len(rets) < 16:
        return np.nan
    profile = np.cumsum(rets - rets.mean())
    scales = [4, 8, 16, 32]
    scales = [sc for sc in scales if sc < len(profile)]
    if len(scales) < 2:
        return np.nan
    flucts = []
    for sc in scales:
        n_seg = len(profile) // sc
        if n_seg < 1:
            flucts.append(np.nan)
            continue
        rms = []
        x = np.arange(sc)
        for i in range(n_seg):
            seg = profile[i * sc:(i + 1) * sc]
            coef = np.polyfit(x, seg, 1)
            trend = np.polyval(coef, x)
            rms.append(np.sqrt(np.mean((seg - trend) ** 2)))
        flucts.append(np.mean(rms))
    flucts = np.asarray(flucts, dtype=float)
    if np.any(flucts <= 0) or np.isnan(flucts).any():
        return np.nan
    slope = np.polyfit(np.log(scales), np.log(flucts), 1)[0]
    return float(slope)


def _return_autocorr(window=20):
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        ret = (_log(c) - _log(c.shift(1)))
        ac = ret.rolling(window, min_periods=window).apply(
            lambda a: pd.Series(a).autocorr(lag=1) if np.std(a) > 0 else np.nan, raw=True)
        return ts_standardize(ac)
    return _ts(fn)


def _ma_crossover(fast, slow):
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        ma_fast = c.rolling(fast, min_periods=fast // 2).mean()
        ma_slow = c.rolling(slow, min_periods=slow // 2).mean().clip(lower=_EPS)
        return ts_standardize((ma_fast - ma_slow) / ma_slow)
    return _ts(fn)


def _price_vs_ma(window):
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        ma = c.rolling(window, min_periods=window // 2).mean().clip(lower=_EPS)
        return ts_standardize((c - ma) / ma)
    return _ts(fn)


def _channel_position(window):
    """Donchian channel position: (close - rolling_min) / (rolling_max - rolling_min)."""
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        lo = c.rolling(window, min_periods=window // 2).min()
        hi = c.rolling(window, min_periods=window // 2).max()
        pos = (c - lo) / (hi - lo).clip(lower=_EPS)
        return ts_standardize(pos)
    return _ts(fn)


# ---- vol_regime ----
def _rv_clean(fs, s):
    """rv_5m gated by n_bars>=200 -> NaN where low quality."""
    df = fs.realized_vol_5m(s)
    if df.empty:
        return pd.Series(dtype=float)
    return df["rv_5m"].where(df["n_bars"] >= 200)


def _rv_term_ratio(h_short, h_long):
    def fn(fs, s):
        rv = _rv_clean(fs, s)
        if rv.empty:
            return pd.Series(dtype=float)
        short = _roll_mean(rv, h_short)
        long = _roll_mean(rv, h_long).clip(lower=_EPS)
        return ts_standardize(short / long)
    return _ts(fn)


def _vol_of_vol(h):
    def fn(fs, s):
        rv = _rv_clean(fs, s)
        if rv.empty:
            return pd.Series(dtype=float)
        return ts_standardize(rv.pct_change().rolling(h, min_periods=h // 2).std())
    return _ts(fn)


def _vol_of_vol_cv(h):
    def fn(fs, s):
        rv = _rv_clean(fs, s)
        if rv.empty:
            return pd.Series(dtype=float)
        mean = _roll_mean(rv, h).clip(lower=_EPS)
        std = _roll_std(rv, h)
        return ts_standardize(std / mean)
    return _ts(fn)


def _parkinson_vol_z(window):
    return _ts(lambda fs, s: ts_standardize(fs.parkinson_vol(s, window=window))
               if not fs.parkinson_vol(s, window=window).empty else pd.Series(dtype=float))


def _vol_xs_rank(window):
    def build(fs):
        return cross_sectional_rank(fs.parkinson_vol_panel(window=window))
    return build


def _vol_dispersion_xs(window):
    """Asset park vol / cross-sectional mean vol, signed by tsmom_7d; XS-z."""
    def build(fs):
        park = fs.parkinson_vol_panel(window=window)
        mean_vol = park.mean(axis=1)
        rel = park.div(mean_vol.clip(lower=_EPS), axis=0)
        ret7 = pd.DataFrame({sym: _log(fs.close(sym)) - _log(fs.close(sym).shift(7))
                             for sym in fs._symbols})
        signed = rel * np.sign(ret7)
        return xs_standardize(signed)
    return build


# ---- vol_scaled_momentum ----
def _vol_scaled_mom(h):
    def fn(fs, s):
        c = fs.close(s)
        pv = fs.parkinson_vol(s, window=h)
        if c.empty or pv.empty:
            return pd.Series(dtype=float)
        ret = _log(c) - _log(c.shift(h))
        return ts_standardize(ret / pv.clip(lower=_EPS))
    return _ts(fn)


def _vol_scaled_mom_rv(h):
    def fn(fs, s):
        c = fs.close(s)
        rv = _rv_clean(fs, s)
        if c.empty or rv.empty:
            return pd.Series(dtype=float)
        ret = _log(c) - _log(c.shift(h))
        return ts_standardize(ret / rv.shift(1).clip(lower=_EPS))
    return _ts(fn)


# ---- volume_turnover ----
def _volume_trend(h):
    def fn(fs, s):
        oh = fs.ohlcv(s)
        if oh.empty:
            return pd.Series(dtype=float)
        usd_vol = (oh["volume"] * oh["close"]).clip(lower=_EPS)
        smooth = np.log(usd_vol).rolling(7, min_periods=4).mean()
        return ts_standardize(smooth.diff(h))
    return _ts(fn)


def _turnover_x_mom(h):
    def fn(fs, s):
        oh = fs.ohlcv(s)
        if oh.empty:
            return pd.Series(dtype=float)
        usd_vol = (oh["volume"] * oh["close"]).clip(lower=_EPS)
        vol_z = ts_standardize(np.log(usd_vol))
        c = oh["close"]
        price_dir = np.sign(_log(c) - _log(c.shift(h)))
        return ts_standardize(vol_z * price_dir)
    return _ts(fn)


def _obv_trend(h):
    def fn(fs, s):
        oh = fs.ohlcv(s)
        if oh.empty:
            return pd.Series(dtype=float)
        sign = np.sign(oh["close"].diff())
        obv = (sign * oh["volume"]).fillna(0.0).cumsum()
        return ts_standardize(obv.diff(h))
    return _ts(fn)


# ---- macro_riskon (broadcast) ----
def _dxy_mom(h):
    return _bc(lambda fs: ts_standardize(-fs.dxy().reindex(fs.price_panel().index).ffill().diff(h)))


def _vix_change(h):
    return _bc(lambda fs: ts_standardize(-fs.vix().reindex(fs.price_panel().index).ffill().diff(h)))


def _tips_change(h):
    return _bc(lambda fs: ts_standardize(
        -fs.tips_10y().reindex(fs.price_panel().index).ffill().diff(h)))


def _vix_level_z():
    return _bc(lambda fs: ts_standardize(fs.vix().reindex(fs.price_panel().index).ffill(), span=252))


def _dxy_level_z():
    return _bc(lambda fs: ts_standardize(fs.dxy().reindex(fs.price_panel().index).ffill(), span=504))


def _dxy_mom_raw(h):
    return _bc(lambda fs: ts_standardize(fs.dxy().reindex(fs.price_panel().index).ffill().diff(h)))


def _vix_mom_raw(h):
    return _bc(lambda fs: ts_standardize(fs.vix().reindex(fs.price_panel().index).ffill().diff(h)))


# ---- macro_liquidity (broadcast) ----
def _stablecoin_growth_h(h):
    return _bc(lambda fs: ts_standardize(_log(fs.stablecoin_supply()["total"]).diff(h))
               if not fs.stablecoin_supply().empty else pd.Series(dtype=float))


# ---- macro_riskon weekly (broadcast, in (-1,1) already; do NOT re-standardize) ----
def _copper_gold_signal():
    return _bc(lambda fs: fs.copper_gold_ratio().reindex(fs.price_panel().index).ffill())


def _credit_spread_signal():
    return _bc(lambda fs: fs.credit_spread().reindex(fs.price_panel().index).ffill())


# ---- rotation (cross-sectional) ----
def _btc_dominance_rotation(h):
    """change-not-level dominance momentum; +z to BTC, -z to alts; XS-z."""
    def build(fs):
        cm = fs.crypto_macro()
        idx = fs.price_panel().index
        if cm.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        dom_mom = ts_standardize(cm["btc_dominance_proxy"].diff(h)).reindex(idx).ffill()
        cols = {sym: (dom_mom if sym == "BTC" else -dom_mom) for sym in fs._symbols}
        return xs_standardize(pd.DataFrame(cols))
    return build


def _eth_btc_rs(h):
    """ETH/BTC log-momentum; ETH=+z, BTC=-z, eth-beta alts=+0.5z; XS-z."""
    eth_beta = {"LINK", "UNI", "AAVE"}
    def build(fs):
        cm = fs.crypto_macro()
        idx = fs.price_panel().index
        if cm.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        rs = ts_standardize(_log(cm["eth_btc"].clip(lower=_EPS)).diff(h)).reindex(idx).ffill()
        cols = {}
        for sym in fs._symbols:
            if sym == "ETH":
                cols[sym] = rs
            elif sym == "BTC":
                cols[sym] = -rs
            elif sym in eth_beta:
                cols[sym] = 0.5 * rs
            else:
                cols[sym] = pd.Series(0.0, index=rs.index)
        return xs_standardize(pd.DataFrame(cols))
    return build


def _eth_btc_ratio_trend(h):
    def build(fs):
        cm = fs.crypto_macro()
        idx = fs.price_panel().index
        if cm.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        rs = ts_standardize(_log(cm["eth_btc"].clip(lower=_EPS)).diff(h)).reindex(idx).ffill()
        cols = {}
        for sym in fs._symbols:
            if sym == "ETH":
                cols[sym] = rs
            elif sym == "BTC":
                cols[sym] = -rs
            else:
                cols[sym] = pd.Series(0.0, index=rs.index)
        return xs_standardize(pd.DataFrame(cols))
    return build


# ---- sentiment (broadcast) ----
def _fear_greed_extremes():
    return _bc(lambda fs: ts_standardize(
        fs.fear_greed().reindex(fs.price_panel().index).ffill()))


REGISTRY += [
    # ---------------- TF: price_tsmom ----------------
    RecipeSpec("tsmom_21d", "tf", "ts", C.FULL18, _tsmom_smooth(21, ewm_span=5)),
    RecipeSpec("tsmom_21d_raw", "tf", "ts", C.FULL18, _tsmom_smooth(21)),
    RecipeSpec("tsmom_63d", "tf", "ts", C.FULL18, _tsmom_smooth(63)),
    RecipeSpec("tsmom_126d", "tf", "ts", C.FULL18, _tsmom_smooth(126)),
    RecipeSpec("tsmom_7d_skip7", "tf", "ts", C.FULL18, _tsmom_skip(7, 7)),
    # ---------------- TF: momentum_accel ----------------
    RecipeSpec("mom_acceleration_7v21", "tf", "ts", C.FULL18, _mom_accel(7, 21)),
    RecipeSpec("mom_acceleration_21v63", "tf", "ts", C.FULL18, _mom_accel(21, 63)),
    RecipeSpec("mom_2nd_diff_14d", "tf", "ts", C.FULL18, _mom_2nd_diff(7)),
    # ---------------- TF: xs_momentum ----------------
    RecipeSpec("xsmom_7d", "tf", "xs", C.FULL18, _xsmom_h(7)),
    RecipeSpec("xsmom_63d", "tf", "xs", C.FULL18, _xsmom_h(63)),
    RecipeSpec("xsmom_rank_21d", "tf", "xs", C.FULL18, _xsmom_rank(21)),
    # ---------------- TF: breadth ----------------
    RecipeSpec("breadth_ma50", "tf", "ts", C.MARKET_WIDE, _breadth_ma(50)),
    RecipeSpec("breadth_ma20", "tf", "ts", C.MARKET_WIDE, _breadth_ma(20)),
    RecipeSpec("breadth_change_7d", "tf", "ts", C.MARKET_WIDE, _breadth_change(7)),
    # ---------------- TF: leadlag ----------------
    RecipeSpec("btc_leadlag_7d", "tf", "xs", C.FULL18, _btc_leadlag(7)),
    RecipeSpec("btc_leadlag_3d", "tf", "xs", C.FULL18, _btc_leadlag(3)),
    RecipeSpec("eth_leadlag_7d", "tf", "xs", C.FULL18, _eth_leadlag(7)),
    RecipeSpec("btc_beta_residual_mom_21d", "tf", "ts", C.FULL18, _btc_beta_residual_mom(21)),
    # ---------------- TF: liquidity ----------------
    RecipeSpec("amihud_change_z_21d", "tf", "ts", C.FULL18, _amihud_change(21)),
    # ---------------- TF: oi_confirm ----------------
    RecipeSpec("oi_momentum_7d", "tf", "ts", C.FULL18, _oi_momentum_h(7)),
    RecipeSpec("oi_price_confirm_interaction", "tf", "ts", C.FULL18, _oi_price_confirm(7)),
    RecipeSpec("oi_price_divergence_14d", "tf", "ts", C.FULL18, _oi_price_divergence(14)),
    # ---------------- TF: order_flow ----------------
    RecipeSpec("cvd_trend_confirm_7d", "tf", "ts", C.FULL18, _cvd_trend_confirm(7)),
    RecipeSpec("cvd_trend_divergence_14d", "tf", "ts", C.FULL18, _cvd_trend_divergence(14)),
    RecipeSpec("net_taker_flow_norm_7d", "tf", "ts", C.FULL18, _net_taker_flow_norm(7)),
    RecipeSpec("taker_flow_x_price_interaction", "tf", "ts", C.FULL18, _taker_flow_x_price(7)),
    # ---------------- TF: basis ----------------
    RecipeSpec("perp_basis_trend_lean_z", "tf", "ts", C.FULL18, _perp_basis_level_h(1)),
    RecipeSpec("perp_basis_momentum_14d", "tf", "ts", C.FULL18, _perp_basis_momentum(14)),
    RecipeSpec("perp_basis_xs_rank_tf", "tf", "xs", C.FULL18, _perp_basis_xs_rank(1)),
    # ---------------- TF: book_depth ----------------
    RecipeSpec("depth_imbalance_x_price", "tf", "ts", C.BOOK_DEPTH_2023, _depth_imbalance_x_price(7)),
    # ---------------- TF: trend_curvature ----------------
    RecipeSpec("convexity_21d", "tf", "ts", C.FULL18, _convexity(21)),
    RecipeSpec("convexity_63d", "tf", "ts", C.FULL18, _convexity(63)),
    # ---------------- TF: trend_strength ----------------
    RecipeSpec("adx_14d", "tf", "ts", C.FULL18, _adx(14)),
    RecipeSpec("plus_minus_di_diff_14d", "tf", "ts", C.FULL18, _di_diff(14)),
    RecipeSpec("hurst_dfa_126d", "tf", "ts", C.FULL18, _hurst_dfa(126)),
    RecipeSpec("return_autocorr_20d", "tf", "ts", C.FULL18, _return_autocorr(20)),
    RecipeSpec("ma_crossover_20_50", "tf", "ts", C.FULL18, _ma_crossover(20, 50)),
    RecipeSpec("price_vs_ma50", "tf", "ts", C.FULL18, _price_vs_ma(50)),
    RecipeSpec("hw_position_63d", "tf", "ts", C.FULL18, _channel_position(63)),
    # ---------------- TF: vol_regime ----------------
    RecipeSpec("vol_dispersion_14d", "tf", "xs", C.FULL18, _vol_dispersion_xs(14)),
    RecipeSpec("rv_trend_regime_5v21", "tf", "ts", C.FULL18, _rv_term_ratio(5, 21)),
    RecipeSpec("vol_of_vol_regime_21d", "tf", "ts", C.FULL18, _vol_of_vol(21)),
    RecipeSpec("vol_of_vol_cv_21d", "tf", "ts", C.FULL18, _vol_of_vol_cv(21)),
    RecipeSpec("parkinson_vol_z_21d", "tf", "ts", C.FULL18, _parkinson_vol_z(21)),
    RecipeSpec("vol_xs_rank_21d", "tf", "xs", C.FULL18, _vol_xs_rank(21)),
    # ---------------- TF: vol_scaled_momentum ----------------
    RecipeSpec("vol_scaled_mom_14d", "tf", "ts", C.FULL18, _vol_scaled_mom(14)),
    RecipeSpec("vol_scaled_mom_28d", "tf", "ts", C.FULL18, _vol_scaled_mom(28)),
    RecipeSpec("vol_scaled_mom_rv5m_14d", "tf", "ts", C.FULL18, _vol_scaled_mom_rv(14)),
    # ---------------- TF: volume_turnover ----------------
    RecipeSpec("volume_trend_z_14d", "tf", "ts", C.FULL18, _volume_trend(14)),
    RecipeSpec("turnover_x_mom_interaction", "tf", "ts", C.FULL18, _turnover_x_mom(7)),
    RecipeSpec("obv_trend_z_14d", "tf", "ts", C.FULL18, _obv_trend(14)),
    # ---------------- TF: macro_riskon ----------------
    RecipeSpec("copper_gold_momentum", "tf", "ts", C.MARKET_WIDE, _copper_gold_signal()),
    RecipeSpec("credit_spread_riskon", "tf", "ts", C.MARKET_WIDE, _credit_spread_signal()),
    RecipeSpec("dxy_momentum_z", "tf", "ts", C.MARKET_WIDE, _dxy_mom(21)),
    RecipeSpec("vix_change_z", "tf", "ts", C.MARKET_WIDE, _vix_change(5)),
    RecipeSpec("tips_10y_change_z", "tf", "ts", C.MARKET_WIDE, _tips_change(21)),
    # ---------------- TF: macro_liquidity ----------------
    RecipeSpec("stablecoin_liquidity_growth_28d", "tf", "ts", C.MARKET_WIDE, _stablecoin_growth_h(28)),
    RecipeSpec("stablecoin_liquidity_growth_84d", "tf", "ts", C.MARKET_WIDE, _stablecoin_growth_h(84)),
    # ---------------- TF: rotation ----------------
    RecipeSpec("btc_dominance_momentum_28d", "tf", "xs", C.MARKET_WIDE, _btc_dominance_rotation(28)),
    RecipeSpec("eth_btc_relative_strength_21d", "tf", "xs", C.MARKET_WIDE, _eth_btc_rs(21)),
    RecipeSpec("eth_btc_ratio_trend_63d", "tf", "xs", C.MARKET_WIDE, _eth_btc_ratio_trend(63)),
    # ---------------- TF: sentiment ----------------
    RecipeSpec("fear_greed_extremes", "tf", "ts", C.MARKET_WIDE, _fear_greed_extremes()),
]


# ===========================================================================
# CT — Contrarian / Mean-Reversion
# CT sign convention in the doc favors "fade extremes"; we keep generic z
# (let the ML model learn sign) except where the doc explicitly negates.
# ===========================================================================

# ---- basis ----
def _perp_basis_z(h):
    return _ts(lambda fs, s: ts_standardize(_roll_mean(fs.perp_basis(s), h))
               if not fs.perp_basis(s).empty else pd.Series(dtype=float))


def _perp_basis_change(h):
    return _ts(lambda fs, s: ts_standardize(fs.perp_basis(s).diff(h))
               if not fs.perp_basis(s).empty else pd.Series(dtype=float))


def _cme_basis_z(h):
    return _bc(lambda fs: ts_standardize(
        fs.cme_basis().reindex(fs.price_panel().index).ffill()))


# ---- breadth_washout (broadcast) ----
def _breadth_washout():
    return _bc(lambda fs: ts_standardize(fs.breadth(ma_window=50)))


# ---- cross-sectional reversal ----
def _xs_reversal_gated(h):
    """-XS-z(h-day return) gated by lagged positive funding (crowded longs)."""
    def build(fs):
        ret = pd.DataFrame({sym: _log(fs.close(sym)) - _log(fs.close(sym).shift(h))
                            for sym in fs._symbols})
        rev = -xs_standardize(ret)
        fund = fs.funding_rate_panel().rolling(14, min_periods=7).mean().shift(1)
        gate = (fund > 0).astype(float).reindex(index=rev.index, columns=rev.columns).fillna(0.0)
        return rev * gate
    return build


def _xs_reversal_ungated(h):
    return _xs(lambda fs, s: -(_log(fs.close(s)) - _log(fs.close(s).shift(h))))


# ---- crowding (long_short_ratio) ----
def _lsr_z(span=252):
    return _ts(lambda fs, s: ts_standardize(np.log(fs.long_short_ratio(s).clip(lower=_EPS)), span=span)
               if not fs.long_short_ratio(s).empty else pd.Series(dtype=float))


def _lsr_pctrank(window):
    def fn(fs, s):
        r = fs.long_short_ratio(s)
        if r.empty:
            return pd.Series(dtype=float)
        rank = r.shift(1).rolling(window, min_periods=window // 2).rank(pct=True)
        return 2 * rank - 1
    return _ts(fn)


def _lsr_change(h):
    return _ts(lambda fs, s: ts_standardize(fs.long_short_ratio(s).diff(h))
               if not fs.long_short_ratio(s).empty else pd.Series(dtype=float))


def _lsr_xs(span=252):
    return _xs(lambda fs, s: ts_standardize(np.log(fs.long_short_ratio(s).clip(lower=_EPS)), span=span)
               if not fs.long_short_ratio(s).empty else pd.Series(dtype=float))


# ---- dry-powder (stablecoin, broadcast) ----
def _stablecoin_ssr_change(h):
    """stablecoin supply / btc mcap ratio change; broadcast."""
    def build(fs):
        ss, cm = fs.stablecoin_supply(), fs.crypto_macro()
        idx = fs.price_panel().index
        if ss.empty or cm.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        ratio = (ss["total"] / cm["btc_mcap_usd"].replace(0, np.nan)).reindex(idx).ffill()
        z = ts_standardize(ratio.diff(h))
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- exchange-flow (BTC/ETH only) ----
def _exchange_inflow_spike(window):
    def fn(fs, s):
        df = fs.exchange_flow(s)
        if df.empty:
            return pd.Series(dtype=float)
        inflow = df["flow_in_usd"].fillna(0.0)
        med = inflow.rolling(window, min_periods=window // 2).median().clip(lower=_EPS)
        return ts_standardize(inflow / med)
    return _ts(fn)


# ---- extension-reversion ----
def _drawdown_from_high(window):
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        roll_max = c.rolling(window, min_periods=window // 2).max().clip(lower=_EPS)
        return ts_standardize(c / roll_max - 1.0)
    return _ts(fn)


def _price_distance_from_ma(window):
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        mu = c.rolling(window, min_periods=window // 2).mean()
        sig = c.rolling(window, min_periods=window // 2).std().clip(lower=_EPS)
        return ts_standardize((c - mu) / sig)
    return _ts(fn)


def _rsi(window=14):
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        delta = c.diff()
        gain = delta.clip(lower=0).rolling(window, min_periods=window // 2).mean()
        loss = (-delta.clip(upper=0)).rolling(window, min_periods=window // 2).mean()
        rs = gain / loss.clip(lower=_EPS)
        rsi = 100.0 - 100.0 / (1.0 + rs)
        # center to 0 and standardize (lets ML learn the fade); shift(1) inside ts_standardize
        return ts_standardize(rsi - 50.0)
    return _ts(fn)


def _return_skewness(window):
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        ret = (_log(c) - _log(c.shift(1)))
        return ts_standardize(-ret.rolling(window, min_periods=window // 2).skew())
    return _ts(fn)


def _variance_ratio(window=252, k=10):
    """Lo-MacKinlay VR = var(k-day sum) / (k * var(1d)); -ts_standardize."""
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        ret = (_log(c) - _log(c.shift(1)))
        var1 = ret.rolling(window, min_periods=window // 2).var()
        retk = ret.rolling(k, min_periods=k).sum()
        vark = retk.rolling(window, min_periods=window // 2).var()
        vr = vark / (k * var1).clip(lower=_EPS)
        return ts_standardize(-vr)
    return _ts(fn)


# ---- funding (CT) ----
def _funding_mean_z(h, span=252):
    return _ts(lambda fs, s: ts_standardize(_roll_mean(fs.funding_rate(s), h), span=span)
               if not fs.funding_rate(s).empty else pd.Series(dtype=float))


def _funding_change(h):
    return _ts(lambda fs, s: ts_standardize(_roll_mean(fs.funding_rate(s), 14).diff(h))
               if not fs.funding_rate(s).empty else pd.Series(dtype=float))


def _funding_acceleration():
    def fn(fs, s):
        f = fs.funding_rate(s)
        if f.empty:
            return pd.Series(dtype=float)
        avg = _roll_mean(f, 14)
        return ts_standardize(avg.diff(14) - avg.diff(14).shift(14))
    return _ts(fn)


def _funding_pctrank(window):
    def fn(fs, s):
        f = fs.funding_rate(s)
        if f.empty:
            return pd.Series(dtype=float)
        avg = _roll_mean(f, 14)
        rank = avg.shift(1).rolling(window, min_periods=window // 2).rank(pct=True)
        return 2 * rank - 1
    return _ts(fn)


def _funding_extreme_ungated(h, span=504):
    return _ts(lambda fs, s: ts_standardize(-_roll_mean(fs.funding_rate(s), h), span=span)
               if not fs.funding_rate(s).empty else pd.Series(dtype=float))


def _funding_divergence_xs(h, smooth=True):
    def build(fs):
        panel = fs.funding_rate_panel().rolling(h, min_periods=h // 2).mean()
        if smooth:
            panel = panel.ewm(span=3, min_periods=1).mean()
        return xs_standardize(-panel)
    return build


def _funding_divergence_xs_rank(h):
    def build(fs):
        panel = fs.funding_rate_panel().rolling(h, min_periods=h // 2).mean()
        return cross_sectional_rank(-panel)
    return build


# ---- funding-basis / funding-positioning interactions ----
def _funding_basis_spread(h):
    def fn(fs, s):
        f, b = fs.funding_rate(s), fs.perp_basis(s)
        if f.empty or b.empty:
            return pd.Series(dtype=float)
        fz = ts_standardize(_roll_mean(f, h))
        bz = ts_standardize(_roll_mean(b, h))
        return ts_standardize(fz - bz)
    return _ts(fn)


def _funding_x_oi(h):
    def fn(fs, s):
        f, oi = fs.funding_rate(s), fs.open_interest(s)
        if f.empty or oi.empty:
            return pd.Series(dtype=float)
        fz = ts_standardize(_roll_mean(f, h))
        oz = ts_standardize(oi.pct_change(h).clip(-5, 5))
        return ts_standardize(fz * oz)
    return _ts(fn)


# ---- illiquidity (spread_estimate) ----
def _cs_spread_spike(h):
    return _ts(lambda fs, s: ts_standardize(_roll_mean(fs.spread_estimate(s)["cs_spread_bps"], h))
               if not fs.spread_estimate(s).empty else pd.Series(dtype=float))


def _ar_spread_change(window):
    def fn(fs, s):
        df = fs.spread_estimate(s)
        if df.empty:
            return pd.Series(dtype=float)
        ar = df["ar_spread_bps"]
        med = ar.rolling(window, min_periods=window // 2).median()
        return ts_standardize(ar - med)
    return _ts(fn)


def _illiquidity_x_drawdown(h):
    def fn(fs, s):
        df, c = fs.spread_estimate(s), fs.close(s)
        if df.empty or c.empty:
            return pd.Series(dtype=float)
        spread_z = ts_standardize(_roll_mean(df["cs_spread_bps"], h))
        roll_max = c.rolling(63, min_periods=21).max().clip(lower=_EPS)
        dd_z = ts_standardize(c / roll_max - 1.0)
        return ts_standardize(spread_z * (-dd_z))
    return _ts(fn)


# ---- implied-vol (BTC/ETH dvol) ----
def _dvol_momentum(h):
    return _ts(lambda fs, s: ts_standardize(_log(fs.dvol(s).clip(lower=_EPS)).diff(h))
               if not fs.dvol(s).empty else pd.Series(dtype=float))


def _variance_risk_premium(h):
    def fn(fs, s):
        dv = fs.dvol(s)
        rv = _rv_clean(fs, s)
        if dv.empty or rv.empty:
            return pd.Series(dtype=float)
        # dvol is in % (annualized IV); rv_5m annualized fraction -> *100 to %
        vrp = dv.shift(1) - (rv.shift(1) * 100.0)
        return ts_standardize(_roll_mean(vrp, h))
    return _ts(fn)


def _dvol_minus_park(h):
    def fn(fs, s):
        dv = fs.dvol(s)
        pv = fs.parkinson_vol(s, window=30)
        if dv.empty or pv.empty:
            return pd.Series(dtype=float)
        spread = dv - pv * 100.0
        return ts_standardize(_roll_mean(spread, h))
    return _ts(fn)


# ---- liquidation ----
def _liq_total_spike(window):
    def fn(fs, s):
        df = fs.liquidations(s)
        if df.empty:
            return pd.Series(dtype=float)
        med = df["liq_total"].rolling(window, min_periods=window // 2).median().clip(lower=_EPS)
        return ts_standardize(df["liq_total"] / med)
    return _ts(fn)


def _liq_long_share(h):
    def fn(fs, s):
        df = fs.liquidations(s)
        if df.empty:
            return pd.Series(dtype=float)
        share = (df["liq_long"] / df["liq_total"].clip(lower=_EPS))
        return ts_standardize(_roll_mean(share, h))
    return _ts(fn)


def _liq_imbalance_change(h):
    def fn(fs, s):
        df = fs.liquidations(s)
        if df.empty:
            return pd.Series(dtype=float)
        net = (df["liq_long"] - df["liq_short"]).ewm(span=3, min_periods=1).mean()
        return ts_standardize(net.diff(h))
    return _ts(fn)


def _liq_cascade_xs(h):
    def build(fs):
        cols = {}
        for sym in fs._symbols:
            df = fs.liquidations(sym)
            cols[sym] = ((df["liq_long"] - df["liq_short"]).rolling(h, min_periods=h // 2).sum()
                         if not df.empty else pd.Series(dtype=float))
        return xs_standardize(pd.DataFrame(cols))
    return build


def _liq_spike_x_drawdown(h):
    def fn(fs, s):
        df, c = fs.liquidations(s), fs.close(s)
        if df.empty or c.empty:
            return pd.Series(dtype=float)
        med = df["liq_total"].rolling(21, min_periods=10).median().clip(lower=_EPS)
        liq_z = ts_standardize(df["liq_total"] / med)
        roll_max = c.rolling(63, min_periods=21).max().clip(lower=_EPS)
        dd_z = ts_standardize(c / roll_max - 1.0)
        return ts_standardize(liq_z * (-dd_z))
    return _ts(fn)


# ---- macro-rates / macro-stress (broadcast) ----
def _tips_change_ct(h):
    return _bc(lambda fs: ts_standardize(
        fs.tips_10y().reindex(fs.price_panel().index).ffill().diff(h)))


def _recession_momentum():
    """mean(vix_z, dxy_mom_z); broadcast. CT stress conditioner."""
    def build(fs):
        idx = fs.price_panel().index
        vix = fs.vix().reindex(idx).ffill()
        dxy = fs.dxy().reindex(idx).ffill()
        vix_z = ts_standardize(vix.ewm(span=10, min_periods=1).mean())
        dxy_mom_z = ts_standardize((np.log(dxy.clip(lower=_EPS))
                                    - np.log(dxy.clip(lower=_EPS).shift(21))).ewm(span=7, min_periods=1).mean())
        combined = pd.concat([vix_z, dxy_mom_z], axis=1).mean(axis=1)
        z = ts_standardize(combined)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _vix_z_alone(h=21):
    return _bc(lambda fs: ts_standardize(
        fs.vix().reindex(fs.price_panel().index).ffill().ewm(span=h, min_periods=1).mean()))


def _vix_spike_ratio(window):
    def build(fs):
        idx = fs.price_panel().index
        vix = fs.vix().reindex(idx).ffill()
        med = vix.rolling(window, min_periods=window // 2).median().clip(lower=_EPS)
        z = ts_standardize(vix / med)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _credit_spread_change(h):
    return _bc(lambda fs: ts_standardize(
        fs.credit_spread().reindex(fs.price_panel().index).ffill().diff(h)))


# ---- microstructure (book_depth) ----
def _book_depth_imbalance_ct(h):
    return _ts(lambda fs, s: ts_standardize(_roll_mean(fs.book_depth(s)["depth_imbalance"], h))
               if not fs.book_depth(s).empty else pd.Series(dtype=float))


# ---- order-flow (CT) ----
def _taker_ratio_z(h):
    return _ts(lambda fs, s: ts_standardize(_roll_mean(fs.order_flow(s)["taker_buy_ratio"] - 0.5, h))
               if not fs.order_flow(s).empty else pd.Series(dtype=float))


def _cvd_momentum(h):
    def fn(fs, s):
        of = fs.order_flow(s)
        if of.empty:
            return pd.Series(dtype=float)
        return ts_standardize(_cvd(of).diff(h))
    return _ts(fn)


def _cvd_price_divergence(h):
    def fn(fs, s):
        of, c = fs.order_flow(s), fs.close(s)
        if of.empty or c.empty:
            return pd.Series(dtype=float)
        cvd_z = ts_standardize(_cvd(of).diff(h))
        price_z = ts_standardize(_log(c) - _log(c.shift(h)))
        return ts_standardize(cvd_z - price_z)
    return _ts(fn)


def _taker_capitulation_x_drawdown(h):
    def fn(fs, s):
        of, c = fs.order_flow(s), fs.close(s)
        if of.empty or c.empty:
            return pd.Series(dtype=float)
        tbr_z = ts_standardize(_roll_mean(of["taker_buy_ratio"] - 0.5, h))
        roll_max = c.rolling(63, min_periods=21).max().clip(lower=_EPS)
        dd_z = ts_standardize(c / roll_max - 1.0)
        return ts_standardize((-tbr_z) * (-dd_z))
    return _ts(fn)


# ---- positioning (OI) ----
def _oi_pctrank(window):
    def fn(fs, s):
        oi = fs.open_interest(s)
        if oi.empty:
            return pd.Series(dtype=float)
        rank = oi.shift(1).rolling(window, min_periods=window // 2).rank(pct=True)
        return 2 * rank - 1
    return _ts(fn)


def _oi_change(h):
    return _ts(lambda fs, s: ts_standardize(_log(fs.open_interest(s).clip(lower=_EPS)).diff(h))
               if not fs.open_interest(s).empty else pd.Series(dtype=float))


def _oi_price_divergence_ct(h):
    def fn(fs, s):
        oi, c = fs.open_interest(s), fs.close(s)
        if oi.empty or c.empty:
            return pd.Series(dtype=float)
        oi_z = ts_standardize(_log(oi.clip(lower=_EPS)).diff(h))
        price_z = ts_standardize(_log(c) - _log(c.shift(h)))
        return ts_standardize(oi_z - price_z)
    return _ts(fn)


def _oi_per_mcap(window):
    """OI / btc_mcap proxy (market-wide), rolling rank."""
    def fn(fs, s):
        oi = fs.open_interest(s)
        cm = fs.crypto_macro()
        if oi.empty or cm.empty:
            return pd.Series(dtype=float)
        mcap = cm["btc_mcap_usd"].reindex(oi.index).ffill().clip(lower=_EPS)
        ratio = oi / mcap
        rank = ratio.shift(1).rolling(window, min_periods=window // 2).rank(pct=True)
        return 2 * rank - 1
    return _ts(fn)


def _oi_exhaustion_xs(window):
    def build(fs):
        cols = {}
        for sym in fs._symbols:
            oi = fs.open_interest(sym)
            if oi.empty:
                cols[sym] = pd.Series(dtype=float)
            else:
                rank = oi.shift(1).rolling(window, min_periods=window // 2).rank(pct=True)
                cols[sym] = (0.5 - rank) * 2  # extreme-high OI -> negative (contrarian short)
        return xs_standardize(pd.DataFrame(cols))
    return build


# ---- regime-rotation (broadcast) ----
def _btc_dominance_change_bc(h):
    return _bc(lambda fs: ts_standardize(fs.crypto_macro()["btc_dominance_proxy"].diff(h))
               if not fs.crypto_macro().empty else pd.Series(dtype=float))


def _eth_btc_extension(window):
    def build(fs):
        cm = fs.crypto_macro()
        idx = fs.price_panel().index
        if cm.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        eb = cm["eth_btc"]
        mu = eb.rolling(window, min_periods=window // 2).mean().clip(lower=_EPS)
        z = ts_standardize(eb / mu - 1.0).reindex(idx).ffill()
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- sentiment (broadcast) ----
def _fear_greed_z(h=21):
    return _bc(lambda fs: ts_standardize(
        fs.fear_greed().reindex(fs.price_panel().index).ffill().ewm(span=h, min_periods=1).mean()))


def _fear_greed_extreme_flag():
    """Piecewise: +1 extreme fear (<25), -1 extreme greed (>75), else 0; lagged."""
    def build(fs):
        idx = fs.price_panel().index
        fg = fs.fear_greed().reindex(idx).ffill().shift(1)
        flag = pd.Series(0.0, index=idx)
        flag = flag.mask(fg < 25, 1.0).mask(fg > 75, -1.0)
        return pd.DataFrame({sym: flag for sym in fs._symbols})
    return build


def _fear_greed_change(h):
    return _bc(lambda fs: ts_standardize(
        fs.fear_greed().reindex(fs.price_panel().index).ffill().diff(h)))


def _google_trends_spike():
    def build(fs):
        idx = fs.price_panel().index
        svi = fs.google_trends()
        if svi.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        spike = z_score_normalize(svi.pct_change(4), window=52)
        z = spike.reindex(idx).ffill(limit=10)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- valuation (mvrv / nupl) ----
def _mvrv_pctrank(window):
    def fn(fs, s):
        m = fs.mvrv(s)
        if m.empty:
            return pd.Series(dtype=float)
        rank = m.shift(1).rolling(window, min_periods=max(window // 3, 10)).rank(pct=True)
        return 2 * rank - 1
    return _ts(fn)


def _mvrv_momentum(h):
    return _ts(lambda fs, s: ts_standardize(fs.mvrv(s).pct_change(h))
               if not fs.mvrv(s).empty else pd.Series(dtype=float))


def _mvrv_acceleration():
    def fn(fs, s):
        m = fs.mvrv(s)
        if m.empty:
            return pd.Series(dtype=float)
        return ts_standardize(m.diff(21) - m.diff(21).shift(21))
    return _ts(fn)


def _mvrv_fracdiff():
    return _ts(lambda fs, s: ts_standardize(fs.mvrv_fd(s))
               if not fs.mvrv_fd(s).empty else pd.Series(dtype=float))


def _mvrv_xs_rank(window):
    def build(fs):
        cols = {}
        for sym in fs._symbols:
            m = fs.mvrv(sym)
            cols[sym] = (m.shift(1).rolling(window, min_periods=max(window // 3, 10)).rank(pct=True)
                         if not m.empty else pd.Series(dtype=float))
        return cross_sectional_rank(pd.DataFrame(cols))
    return build


def _nupl_z(span=504):
    return _ts(lambda fs, s: ts_standardize(fs.nupl(s), span=span)
               if not fs.nupl(s).empty else pd.Series(dtype=float))


def _nupl_pctrank(window):
    def fn(fs, s):
        n = fs.nupl(s)
        if n.empty:
            return pd.Series(dtype=float)
        rank = n.shift(1).rolling(window, min_periods=max(window // 3, 10)).rank(pct=True)
        return 2 * rank - 1
    return _ts(fn)


def _nupl_fracdiff():
    return _ts(lambda fs, s: ts_standardize(fs.nupl_fd(s))
               if not fs.nupl_fd(s).empty else pd.Series(dtype=float))


def _nupl_xs_z(window):
    def build(fs):
        cols = {}
        for sym in fs._symbols:
            n = fs.nupl(sym)
            cols[sym] = (n.shift(1).rolling(window, min_periods=max(window // 3, 10)).rank(pct=True)
                         if not n.empty else pd.Series(dtype=float))
        return xs_standardize(pd.DataFrame(cols))
    return build


# ---- vol-reversion ----
def _rv_spike_ratio(window):
    def fn(fs, s):
        rv = _rv_clean(fs, s)
        if rv.empty:
            return pd.Series(dtype=float)
        med = rv.rolling(window, min_periods=window // 2).median().clip(lower=_EPS)
        return ts_standardize(rv / med)
    return _ts(fn)


def _rv_x_drawdown(h):
    def fn(fs, s):
        rv, c = _rv_clean(fs, s), fs.close(s)
        if rv.empty or c.empty:
            return pd.Series(dtype=float)
        rv_z = ts_standardize(_roll_mean(rv, h))
        roll_max = c.rolling(63, min_periods=21).max().clip(lower=_EPS)
        dd_z = ts_standardize(c / roll_max - 1.0)
        return ts_standardize(rv_z * (-dd_z))
    return _ts(fn)


REGISTRY += [
    # ---------------- CT: basis ----------------
    RecipeSpec("perp_basis_z_ct", "ct", "ts", C.FULL18, _perp_basis_z(14)),
    RecipeSpec("perp_basis_xs_z_ct", "ct", "xs", C.FULL18, _perp_basis_xs(14)),
    RecipeSpec("perp_basis_change_ct", "ct", "ts", C.FULL18, _perp_basis_change(7)),
    RecipeSpec("cme_basis_z_ct", "ct", "ts", C.MARKET_WIDE, _cme_basis_z(21)),
    # ---------------- CT: breadth ----------------
    RecipeSpec("breadth_washout", "ct", "ts", C.MARKET_WIDE, _breadth_washout()),
    # ---------------- CT: cross-sectional-reversal ----------------
    RecipeSpec("xs_reversal_7d_gated", "ct", "xs", C.FULL18, _xs_reversal_gated(7)),
    RecipeSpec("xs_reversal_7d_ungated", "ct", "xs", C.FULL18, _xs_reversal_ungated(7)),
    RecipeSpec("xs_reversal_28d", "ct", "xs", C.FULL18, _xs_reversal_ungated(28)),
    # ---------------- CT: crowding (LSR) ----------------
    RecipeSpec("long_short_ratio_z", "ct", "ts", C.FULL18, _lsr_z(252)),
    RecipeSpec("long_short_ratio_pctrank", "ct", "ts", C.FULL18, _lsr_pctrank(252)),
    RecipeSpec("long_short_ratio_change", "ct", "ts", C.FULL18, _lsr_change(7)),
    RecipeSpec("long_short_xs_z", "ct", "xs", C.FULL18, _lsr_xs(252)),
    # ---------------- CT: dry-powder ----------------
    RecipeSpec("stablecoin_supply_ratio_change", "ct", "ts", C.MARKET_WIDE, _stablecoin_ssr_change(21)),
    RecipeSpec("stablecoin_supply_growth_ct", "ct", "ts", C.MARKET_WIDE, _stablecoin_growth_h(28)),
    # ---------------- CT: exchange-flow (BTC/ETH) ----------------
    RecipeSpec("exchange_inflow_spike", "ct", "ts", C.BTC_ETH_ONLY, _exchange_inflow_spike(21)),
    # ---------------- CT: extension-reversion ----------------
    RecipeSpec("drawdown_from_63d_high", "ct", "ts", C.FULL18, _drawdown_from_high(63)),
    RecipeSpec("price_distance_from_ma_z", "ct", "ts", C.FULL18, _price_distance_from_ma(50)),
    RecipeSpec("rsi_14", "ct", "ts", C.FULL18, _rsi(14)),
    RecipeSpec("return_skewness_63d", "ct", "ts", C.FULL18, _return_skewness(63)),
    RecipeSpec("drawdown_convexity_21d", "ct", "ts", C.FULL18, _convexity(21)),
    RecipeSpec("variance_ratio_10_1", "ct", "ts", C.FULL18, _variance_ratio(252, 10)),
    # ---------------- CT: funding ----------------
    RecipeSpec("funding_extreme_z_504_ungated", "ct", "ts", C.FULL18, _funding_extreme_ungated(21, 504)),
    RecipeSpec("funding_level_z_252", "ct", "ts", C.FULL18, _funding_mean_z(14, 252)),
    RecipeSpec("funding_change_21d", "ct", "ts", C.FULL18, _funding_change(21)),
    RecipeSpec("funding_acceleration_ct", "ct", "ts", C.FULL18, _funding_acceleration()),
    RecipeSpec("funding_pctrank_252d", "ct", "ts", C.FULL18, _funding_pctrank(252)),
    RecipeSpec("funding_divergence_xs_z", "ct", "xs", C.FULL18, _funding_divergence_xs(14)),
    RecipeSpec("funding_divergence_xs_rank", "ct", "xs", C.FULL18, _funding_divergence_xs_rank(14)),
    # ---------------- CT: funding-basis / positioning ----------------
    RecipeSpec("funding_basis_spread", "ct", "ts", C.FULL18, _funding_basis_spread(21)),
    RecipeSpec("funding_x_oi_interaction_ct", "ct", "ts", C.FULL18, _funding_x_oi(21)),
    # ---------------- CT: illiquidity ----------------
    RecipeSpec("cs_spread_spike_z", "ct", "ts", C.FULL18, _cs_spread_spike(7)),
    RecipeSpec("ar_spread_change", "ct", "ts", C.FULL18, _ar_spread_change(63)),
    RecipeSpec("illiquidity_x_drawdown", "ct", "ts", C.FULL18, _illiquidity_x_drawdown(21)),
    # ---------------- CT: implied-vol ----------------
    RecipeSpec("dvol_momentum_21d", "ct", "ts", C.BTC_ETH_ONLY, _dvol_momentum(21)),
    RecipeSpec("variance_risk_premium", "ct", "ts", C.BTC_ETH_ONLY, _variance_risk_premium(21)),
    RecipeSpec("dvol_minus_park_vol", "ct", "ts", C.BTC_ETH_ONLY, _dvol_minus_park(21)),
    # ---------------- CT: liquidation ----------------
    RecipeSpec("liq_total_spike_z", "ct", "ts", C.FULL18, _liq_total_spike(21)),
    RecipeSpec("liq_long_share", "ct", "ts", C.FULL18, _liq_long_share(7)),
    RecipeSpec("liq_imbalance_change", "ct", "ts", C.FULL18, _liq_imbalance_change(7)),
    RecipeSpec("liq_cascade_xs_z", "ct", "xs", C.FULL18, _liq_cascade_xs(7)),
    RecipeSpec("liq_spike_x_drawdown", "ct", "ts", C.FULL18, _liq_spike_x_drawdown(21)),
    # ---------------- CT: macro ----------------
    RecipeSpec("copper_gold_ratio_ct", "ct", "ts", C.MARKET_WIDE, _copper_gold_signal()),
    RecipeSpec("tips_10y_change", "ct", "ts", C.MARKET_WIDE, _tips_change_ct(20)),
    RecipeSpec("recession_momentum", "ct", "ts", C.MARKET_WIDE, _recession_momentum()),
    RecipeSpec("vix_z_alone", "ct", "ts", C.MARKET_WIDE, _vix_z_alone(21)),
    RecipeSpec("vix_spike_ratio", "ct", "ts", C.MARKET_WIDE, _vix_spike_ratio(63)),
    RecipeSpec("credit_spread_signal", "ct", "ts", C.MARKET_WIDE, _credit_spread_signal()),
    RecipeSpec("credit_spread_change_z", "ct", "ts", C.MARKET_WIDE, _credit_spread_change(20)),
    # ---------------- CT: microstructure ----------------
    RecipeSpec("book_depth_imbalance_z_ct", "ct", "ts", C.BOOK_DEPTH_2023, _book_depth_imbalance_ct(7)),
    RecipeSpec("book_depth_total_change_ct", "ct", "ts", C.BOOK_DEPTH_2023, _book_depth_total_change(21)),
    # ---------------- CT: order-flow ----------------
    RecipeSpec("taker_buy_ratio_z_ct", "ct", "ts", C.FULL18, _taker_ratio_z(7)),
    RecipeSpec("cvd_momentum_z", "ct", "ts", C.FULL18, _cvd_momentum(21)),
    RecipeSpec("cvd_price_divergence", "ct", "ts", C.FULL18, _cvd_price_divergence(21)),
    RecipeSpec("taker_capitulation_x_drawdown", "ct", "ts", C.FULL18, _taker_capitulation_x_drawdown(21)),
    # ---------------- CT: positioning (OI) ----------------
    RecipeSpec("oi_pctrank_90d", "ct", "ts", C.FULL18, _oi_pctrank(90)),
    RecipeSpec("oi_change_21d", "ct", "ts", C.FULL18, _oi_change(21)),
    RecipeSpec("oi_price_divergence_ct", "ct", "ts", C.FULL18, _oi_price_divergence_ct(21)),
    RecipeSpec("oi_per_mcap", "ct", "ts", C.FULL18, _oi_per_mcap(90)),
    RecipeSpec("oi_exhaustion_xs", "ct", "xs", C.FULL18, _oi_exhaustion_xs(90)),
    # ---------------- CT: regime-rotation ----------------
    RecipeSpec("btc_dominance_change_ct", "ct", "ts", C.MARKET_WIDE, _btc_dominance_change_bc(21)),
    RecipeSpec("eth_btc_extension", "ct", "ts", C.MARKET_WIDE, _eth_btc_extension(63)),
    # ---------------- CT: sentiment ----------------
    RecipeSpec("fear_greed_z", "ct", "ts", C.MARKET_WIDE, _fear_greed_z(21)),
    RecipeSpec("fear_greed_extreme_flag", "ct", "ts", C.MARKET_WIDE, _fear_greed_extreme_flag()),
    RecipeSpec("fear_greed_change_7d_ct", "ct", "ts", C.MARKET_WIDE, _fear_greed_change(7)),
    RecipeSpec("google_trends_spike", "ct", "ts", C.MARKET_WIDE, _google_trends_spike()),
    # ---------------- CT: valuation ----------------
    RecipeSpec("mvrv_pctrank_84d", "ct", "ts", C.ONCHAIN_12, _mvrv_pctrank(84)),
    RecipeSpec("mvrv_ts_z_504", "ct", "ts", C.ONCHAIN_12, _mvrv_z(504)),
    RecipeSpec("mvrv_fracdiff_04", "ct", "ts", C.ONCHAIN_12, _mvrv_fracdiff()),
    RecipeSpec("mvrv_momentum_21d", "ct", "ts", C.ONCHAIN_12, _mvrv_momentum(21)),
    RecipeSpec("mvrv_acceleration", "ct", "ts", C.ONCHAIN_12, _mvrv_acceleration()),
    RecipeSpec("mvrv_xs_rank", "ct", "xs", C.ONCHAIN_12, _mvrv_xs_rank(84)),
    RecipeSpec("nupl_ts_z", "ct", "ts", C.ONCHAIN_12, _nupl_z(504)),
    RecipeSpec("nupl_pctrank_84d", "ct", "ts", C.ONCHAIN_12, _nupl_pctrank(84)),
    RecipeSpec("nupl_fracdiff_04", "ct", "ts", C.ONCHAIN_12, _nupl_fracdiff()),
    RecipeSpec("nupl_xs_z", "ct", "xs", C.ONCHAIN_12, _nupl_xs_z(84)),
    # ---------------- CT: vol-reversion ----------------
    RecipeSpec("realized_vol_spike_ratio", "ct", "ts", C.FULL18, _rv_spike_ratio(63)),
    RecipeSpec("realized_vol_x_drawdown", "ct", "ts", C.FULL18, _rv_x_drawdown(21)),
]


# ===========================================================================
# FC — Funding-Carry / Vol-Premium
# Carry features negate funding (positive funding = pay to be long = short-carry
# signal). "raw" variants keep the sign generic for the ML model.
# ===========================================================================

# ---- funding-level ----
def _funding_carry_h(h, span=252, negate=True):
    sign = -1.0 if negate else 1.0
    return _ts(lambda fs, s: ts_standardize(sign * _roll_mean(fs.funding_rate(s), h), span=span)
               if not fs.funding_rate(s).empty else pd.Series(dtype=float))


def _funding_raw_level():
    return _ts(lambda fs, s: ts_standardize(fs.funding_rate(s))
               if not fs.funding_rate(s).empty else pd.Series(dtype=float))


def _funding_magnitude(h):
    return _ts(lambda fs, s: ts_standardize(_roll_mean(fs.funding_rate(s), h).abs())
               if not fs.funding_rate(s).empty else pd.Series(dtype=float))


def _funding_extreme_gated(h, span=504):
    """CT funding_extreme: extremity gated by 21d direction agreement."""
    def fn(fs, s):
        f = fs.funding_rate(s)
        if f.empty:
            return pd.Series(dtype=float)
        avg = _roll_mean(f, 14)
        raw = ts_standardize(-avg, span=span)
        direction = np.sign(avg - avg.shift(h))
        gate = (np.sign(raw) == direction).astype(float)
        return raw * gate
    return _ts(fn)


# ---- funding-momentum ----
def _funding_momentum_ts(avg_h, mom_h):
    return _ts(lambda fs, s: ts_standardize(_roll_mean(fs.funding_rate(s), avg_h).diff(mom_h))
               if not fs.funding_rate(s).empty else pd.Series(dtype=float))


def _funding_accel_fc():
    def fn(fs, s):
        f = fs.funding_rate(s)
        if f.empty:
            return pd.Series(dtype=float)
        avg = _roll_mean(f, 14)
        d = avg.diff(14)
        return ts_standardize(d - d.shift(14))
    return _ts(fn)


# ---- funding-persistence ----
def _funding_persistence(window):
    def fn(fs, s):
        f = fs.funding_rate(s)
        if f.empty:
            return pd.Series(dtype=float)
        avg14 = _roll_mean(f, 14)
        same_sign = (np.sign(f) == np.sign(avg14)).astype(float)
        persist = same_sign.rolling(window, min_periods=window // 2).mean().ewm(span=3, min_periods=1).mean()
        return ts_standardize(persist)
    return _ts(fn)


def _funding_sign_run_length():
    """Consecutive prior days where sign(funding_14d) unchanged (causal counter)."""
    def fn(fs, s):
        f = fs.funding_rate(s)
        if f.empty:
            return pd.Series(dtype=float)
        sign = np.sign(_roll_mean(f, 14)).shift(1)
        # run length: reset to 0 on flip, else +1
        grp = (sign != sign.shift(1)).cumsum()
        run = sign.groupby(grp).cumcount().astype(float)
        return ts_standardize(run)
    return _ts(fn)


# ---- funding-seasonal ----
def _funding_seasonality_residual():
    return _ts(lambda fs, s: ts_standardize(fs.funding_rate(s) - _roll_mean(fs.funding_rate(s), 28))
               if not fs.funding_rate(s).empty else pd.Series(dtype=float))


# ---- funding-stability ----
def _funding_stability(window, invert=True):
    def fn(fs, s):
        f = fs.funding_rate(s)
        if f.empty:
            return pd.Series(dtype=float)
        std = _roll_std(f, window).clip(lower=_EPS)
        val = (1.0 / std) if invert else std
        return ts_standardize(val)
    return _ts(fn)


# ---- funding-term ----
def _funding_term_spread(h_short, h_long):
    return _ts(lambda fs, s: ts_standardize(
        _roll_mean(fs.funding_rate(s), h_short) - _roll_mean(fs.funding_rate(s), h_long))
        if not fs.funding_rate(s).empty else pd.Series(dtype=float))


# ---- funding-XS ----
def _relative_funding_h(h):
    return _xs(lambda fs, s: -_roll_mean(fs.funding_rate(s), h)
               if not fs.funding_rate(s).empty else pd.Series(dtype=float))


def _funding_xs_rank(h):
    def build(fs):
        panel = fs.funding_rate_panel().rolling(h, min_periods=h // 2).mean()
        return cross_sectional_rank(-panel)
    return build


def _funding_momentum_xs(avg_h=14, mom_h=28):
    def build(fs):
        panel = fs.funding_rate_panel().rolling(avg_h, min_periods=avg_h // 2).mean()
        mom = panel.ewm(span=3, min_periods=1).mean().diff(mom_h).ewm(span=3, min_periods=1).mean()
        return xs_standardize(mom)
    return build


def _funding_momentum_xs_rank(avg_h=14, mom_h=28):
    def build(fs):
        panel = fs.funding_rate_panel().rolling(avg_h, min_periods=avg_h // 2).mean()
        mom = panel.diff(mom_h)
        return cross_sectional_rank(mom)
    return build


def _funding_stability_xs_rank(window=28):
    def build(fs):
        cols = {}
        for sym in fs._symbols:
            f = fs.funding_rate(sym)
            cols[sym] = (1.0 / _roll_std(f, window).clip(lower=_EPS)) if not f.empty else pd.Series(dtype=float)
        return cross_sectional_rank(pd.DataFrame(cols))
    return build


# ---- VRP (BTC/ETH) ----
def _vrp_btc_eth(h):
    """DVOL(%) - 30d Parkinson(%); frac_diff d=0.4; clip; ts_standardize."""
    def fn(fs, s):
        dv = fs.dvol(s)
        pv = fs.parkinson_vol(s, window=30)
        if dv.empty or pv.empty:
            return pd.Series(dtype=float)
        vrp_raw = dv - pv * 100.0
        from src.data.features import frac_diff
        vrp_fd = frac_diff(vrp_raw.dropna(), d=0.4).reindex(vrp_raw.index).clip(-5, 5)
        return ts_standardize(_roll_mean(vrp_fd, h))
    return _ts(fn)


def _vrp_rv5m(h, ratio=False):
    def fn(fs, s):
        dv = fs.dvol(s)
        rv = _rv_clean(fs, s)
        if dv.empty or rv.empty:
            return pd.Series(dtype=float)
        rv_pct = rv.shift(1) * 100.0
        if ratio:
            vrp = dv.shift(1) / rv_pct.clip(lower=_EPS)
        else:
            vrp = dv.shift(1) - rv_pct
        return ts_standardize(_roll_mean(vrp, h))
    return _ts(fn)


def _vrp_momentum(h):
    def fn(fs, s):
        dv = fs.dvol(s)
        rv = _rv_clean(fs, s)
        if dv.empty or rv.empty:
            return pd.Series(dtype=float)
        vrp = dv.shift(1) - rv.shift(1) * 100.0
        avg = _roll_mean(vrp, 14)
        return ts_standardize(avg.diff(14))
    return _ts(fn)


# ---- book-depth (FC) ----
def _depth_imbalance_fc(h):
    return _ts(lambda fs, s: ts_standardize(_roll_mean(fs.book_depth(s)["depth_imbalance"], h))
               if not fs.book_depth(s).empty else pd.Series(dtype=float))


def _book_depth_total_fc(h):
    return _book_depth_total_z(h)


# ---- carry interactions ----
def _funding_x_oi_sign(h):
    """funding sign * 7d OI growth; ts_standardize."""
    def fn(fs, s):
        f, oi = fs.funding_rate(s), fs.open_interest(s)
        if f.empty or oi.empty:
            return pd.Series(dtype=float)
        fsign = np.sign(_roll_mean(f, 14))
        oi_growth = oi.pct_change(h).clip(-5, 5)
        return ts_standardize(fsign * oi_growth)
    return _ts(fn)


def _oi_carry_pressure(h):
    """oi_z * sign(funding_14d), negated, re-z (ablated oi_carry_pressure)."""
    def fn(fs, s):
        f, oi = fs.funding_rate(s), fs.open_interest(s)
        if f.empty or oi.empty:
            return pd.Series(dtype=float)
        oi_z = ts_standardize(oi)
        fsign = np.sign(_roll_mean(f, 14))
        return ts_standardize(-(oi_z * fsign))
    return _ts(fn)


def _funding_x_cvd(h):
    def fn(fs, s):
        f, of = fs.funding_rate(s), fs.order_flow(s)
        if f.empty or of.empty:
            return pd.Series(dtype=float)
        fsign = np.sign(_roll_mean(f, 14))
        cvd_z = ts_standardize(_cvd(of).diff(h))
        return ts_standardize(fsign * cvd_z)
    return _ts(fn)


def _funding_x_liq(h):
    def fn(fs, s):
        f, liq = fs.funding_rate(s), fs.liquidations(s)
        if f.empty or liq.empty:
            return pd.Series(dtype=float)
        flevel = ts_standardize(_roll_mean(f, h))
        net = ts_standardize((liq["liq_long"] - liq["liq_short"]).rolling(h, min_periods=h // 2).sum())
        return ts_standardize(flevel * net)
    return _ts(fn)


def _funding_x_lsr(h):
    def fn(fs, s):
        f, lsr = fs.funding_rate(s), fs.long_short_ratio(s)
        if f.empty or lsr.empty:
            return pd.Series(dtype=float)
        fsign = np.sign(_roll_mean(f, 14))
        lsr_z = ts_standardize(np.log(lsr.clip(lower=_EPS)))
        return ts_standardize(fsign * lsr_z)
    return _ts(fn)


def _carry_to_vol(h):
    def fn(fs, s):
        f, rv = fs.funding_rate(s), _rv_clean(fs, s)
        if f.empty or rv.empty:
            return pd.Series(dtype=float)
        carry = _roll_mean(f, h)
        return ts_standardize(carry / rv.shift(1).clip(lower=_EPS))
    return _ts(fn)


def _carry_x_vrp(h):
    def fn(fs, s):
        f, dv, rv = fs.funding_rate(s), fs.dvol(s), _rv_clean(fs, s)
        if f.empty or dv.empty or rv.empty:
            return pd.Series(dtype=float)
        carry_z = ts_standardize(-_roll_mean(f, h))
        vrp = dv.shift(1) - rv.shift(1) * 100.0
        vrp_z = ts_standardize(_roll_mean(vrp, h))
        return ts_standardize(carry_z * vrp_z)
    return _ts(fn)


# ---- carry-net (funding vs basis) ----
def _funding_carry_net_of_basis(h):
    def fn(fs, s):
        f, b = fs.funding_rate(s), fs.perp_basis(s)
        if f.empty or b.empty:
            return pd.Series(dtype=float)
        fz = ts_standardize(_roll_mean(f, h))
        bz = ts_standardize(_roll_mean(b, h))
        return ts_standardize(fz - bz)
    return _ts(fn)


# ---- implied-vol (FC) ----
def _dvol_level(span=504):
    return _ts(lambda fs, s: ts_standardize(fs.dvol(s), span=span)
               if not fs.dvol(s).empty else pd.Series(dtype=float))


def _vol_of_vol_dvol(window):
    return _ts(lambda fs, s: ts_standardize(_roll_std(fs.dvol(s), window))
               if not fs.dvol(s).empty else pd.Series(dtype=float))


def _vol_of_vol_realized(window):
    def fn(fs, s):
        rv = _rv_clean(fs, s)
        if rv.empty:
            return pd.Series(dtype=float)
        return ts_standardize(_roll_std(rv.shift(1), window))
    return _ts(fn)


# ---- liquidations (FC) ----
def _liq_imbalance_fc(h):
    def fn(fs, s):
        df = fs.liquidations(s)
        if df.empty:
            return pd.Series(dtype=float)
        net = (df["liq_long"] - df["liq_short"]).rolling(h, min_periods=h // 2).sum()
        return ts_standardize(net)
    return _ts(fn)


def _liq_total_z(h):
    return _ts(lambda fs, s: ts_standardize(fs.liquidations(s)["liq_total"].rolling(h, min_periods=h // 2).sum())
               if not fs.liquidations(s).empty else pd.Series(dtype=float))


# ---- macro-liquidity (FC, broadcast) ----
def _stablecoin_roc(h):
    return _bc(lambda fs: z_score_normalize(
        fs.stablecoin_supply()["total"].pct_change(h), window=90).reindex(fs.price_panel().index).ffill()
        if not fs.stablecoin_supply().empty else pd.Series(dtype=float))


def _stablecoin_ssr_roc(h):
    def build(fs):
        ss, cm = fs.stablecoin_supply(), fs.crypto_macro()
        idx = fs.price_panel().index
        if ss.empty or cm.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        ssr = (ss["total"] / cm["btc_mcap_usd"].replace(0, np.nan))
        z = z_score_normalize(ssr.pct_change(h), window=90).reindex(idx).ffill()
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- macro-rotation / macro-vol (FC, broadcast) ----
def _btc_dominance_mom_fc(h):
    return _bc(lambda fs: ts_standardize(fs.crypto_macro()["btc_dominance_proxy"].diff(h))
               if not fs.crypto_macro().empty else pd.Series(dtype=float))


def _eth_btc_mom_fc(h):
    return _bc(lambda fs: ts_standardize(_log(fs.crypto_macro()["eth_btc"].clip(lower=_EPS)).diff(h))
               if not fs.crypto_macro().empty else pd.Series(dtype=float))


# ---- microstructure-cost / positioning / realized-vol (FC) ----
def _spread_bps_fc(h):
    return _ts(lambda fs, s: ts_standardize(_roll_mean(fs.spread_estimate(s)["cs_spread_bps"], h))
               if not fs.spread_estimate(s).empty else pd.Series(dtype=float))


def _oi_momentum_fc(h):
    return _ts(lambda fs, s: ts_standardize(fs.open_interest(s).pct_change(h).clip(-5, 5))
               if not fs.open_interest(s).empty else pd.Series(dtype=float))


def _oi_level_z():
    return _ts(lambda fs, s: ts_standardize(np.log(fs.open_interest(s).clip(lower=_EPS)))
               if not fs.open_interest(s).empty else pd.Series(dtype=float))


def _lsr_level_fc():
    return _ts(lambda fs, s: ts_standardize(np.log(fs.long_short_ratio(s).clip(lower=_EPS)))
               if not fs.long_short_ratio(s).empty else pd.Series(dtype=float))


def _lsr_momentum(h):
    return _ts(lambda fs, s: ts_standardize(fs.long_short_ratio(s).diff(h))
               if not fs.long_short_ratio(s).empty else pd.Series(dtype=float))


def _realized_vol_level(h):
    def fn(fs, s):
        rv = _rv_clean(fs, s)
        if rv.empty:
            return pd.Series(dtype=float)
        return ts_standardize(_roll_mean(rv.shift(1), h))
    return _ts(fn)


# ---- order-flow (FC) ----
def _cvd_momentum_fc(h):
    def fn(fs, s):
        of = fs.order_flow(s)
        if of.empty:
            return pd.Series(dtype=float)
        return ts_standardize(_cvd(of).diff(h))
    return _ts(fn)


def _taker_buy_ratio_fc(h):
    return _ts(lambda fs, s: ts_standardize(_roll_mean(fs.order_flow(s)["taker_buy_ratio"], h))
               if not fs.order_flow(s).empty else pd.Series(dtype=float))


def _cvd_x_price_divergence_fc(h):
    def fn(fs, s):
        of, c = fs.order_flow(s), fs.close(s)
        if of.empty or c.empty:
            return pd.Series(dtype=float)
        cvd_z = ts_standardize(_cvd(of).diff(h))
        price_z = ts_standardize(_log(c) - _log(c.shift(h)))
        return ts_standardize(cvd_z - price_z)
    return _ts(fn)


# ---- perp-basis (FC) ----
def _perp_basis_vol(window):
    return _ts(lambda fs, s: ts_standardize(_roll_std(fs.perp_basis(s), window))
               if not fs.perp_basis(s).empty else pd.Series(dtype=float))


def _funding_minus_basis_divergence(h):
    def fn(fs, s):
        f, b = fs.funding_rate(s), fs.perp_basis(s)
        if f.empty or b.empty:
            return pd.Series(dtype=float)
        fz = ts_standardize(_roll_mean(f, h))
        bz = ts_standardize(_roll_mean(b, h))
        return ts_standardize(fz - bz)
    return _ts(fn)


# ---- rv-term ----
def _rv_term(h_short, h_long):
    return _rv_term_ratio(h_short, h_long)


# ---- tradfi-basis ----
def _cme_basis_btc():
    return _bc(lambda fs: ts_standardize(
        -fs.cme_basis().reindex(fs.price_panel().index).ffill()))


# ---- vol-estimator-spread ----
def _parkinson_minus_rv(h):
    def fn(fs, s):
        pv = fs.parkinson_vol(s, window=28)
        rv = _rv_clean(fs, s)
        if pv.empty or rv.empty:
            return pd.Series(dtype=float)
        spread = pv.shift(1) - rv.shift(1)
        return ts_standardize(_roll_mean(spread, h))
    return _ts(fn)


REGISTRY += [
    # ---------------- FC: funding-level ----------------
    RecipeSpec("funding_carry_7d", "fc", "ts", C.FULL18, _funding_carry_h(7)),
    RecipeSpec("funding_carry_63d", "fc", "ts", C.FULL18, _funding_carry_h(63)),
    RecipeSpec("funding_raw_level", "fc", "ts", C.FULL18, _funding_raw_level()),
    RecipeSpec("funding_zscore_self_504d", "fc", "ts", C.FULL18, _funding_carry_h(14, span=504)),
    RecipeSpec("funding_extreme_gated", "fc", "ts", C.FULL18, _funding_extreme_gated(21)),
    # ---------------- FC: funding-magnitude ----------------
    RecipeSpec("funding_magnitude_14d", "fc", "ts", C.FULL18, _funding_magnitude(14)),
    # ---------------- FC: funding-momentum ----------------
    RecipeSpec("funding_momentum_ts_28d", "fc", "ts", C.FULL18, _funding_momentum_ts(14, 28)),
    RecipeSpec("funding_momentum_ts_14d", "fc", "ts", C.FULL18, _funding_momentum_ts(7, 14)),
    RecipeSpec("funding_acceleration_fc", "fc", "ts", C.FULL18, _funding_accel_fc()),
    # ---------------- FC: funding-persistence ----------------
    RecipeSpec("funding_persistence_21d", "fc", "ts", C.FULL18, _funding_persistence(21)),
    RecipeSpec("funding_persistence_63d", "fc", "ts", C.FULL18, _funding_persistence(63)),
    RecipeSpec("funding_sign_run_length", "fc", "ts", C.FULL18, _funding_sign_run_length()),
    # ---------------- FC: funding-seasonal ----------------
    RecipeSpec("funding_seasonality_residual", "fc", "ts", C.FULL18, _funding_seasonality_residual()),
    # ---------------- FC: funding-stability ----------------
    RecipeSpec("funding_stability_28d", "fc", "ts", C.FULL18, _funding_stability(28)),
    RecipeSpec("funding_stability_14d", "fc", "ts", C.FULL18, _funding_stability(14)),
    RecipeSpec("funding_stability_63d", "fc", "ts", C.FULL18, _funding_stability(63)),
    RecipeSpec("funding_vol_raw_28d", "fc", "ts", C.FULL18, _funding_stability(28, invert=False)),
    # ---------------- FC: funding-term ----------------
    RecipeSpec("funding_term_spread_7v28", "fc", "ts", C.FULL18, _funding_term_spread(7, 28)),
    RecipeSpec("funding_term_spread_14v63", "fc", "ts", C.FULL18, _funding_term_spread(14, 63)),
    # ---------------- FC: funding-XS ----------------
    RecipeSpec("relative_funding_xs_7d", "fc", "xs", C.FULL18, _relative_funding_h(7)),
    RecipeSpec("funding_xs_rank_pct", "fc", "xs", C.FULL18, _funding_xs_rank(14)),
    RecipeSpec("funding_momentum_xs_28d", "fc", "xs", C.FULL18, _funding_momentum_xs(14, 28)),
    RecipeSpec("funding_momentum_xs_rank", "fc", "xs", C.FULL18, _funding_momentum_xs_rank(14, 28)),
    RecipeSpec("funding_stability_xs_rank", "fc", "xs", C.FULL18, _funding_stability_xs_rank(28)),
    # ---------------- FC: VRP (BTC/ETH) ----------------
    RecipeSpec("vrp_btc_eth", "fc", "ts", C.BTC_ETH_ONLY, _vrp_btc_eth(7)),
    RecipeSpec("vrp_rv5m_btc_eth", "fc", "ts", C.BTC_ETH_ONLY, _vrp_rv5m(7)),
    RecipeSpec("vrp_ratio_btc_eth", "fc", "ts", C.BTC_ETH_ONLY, _vrp_rv5m(7, ratio=True)),
    RecipeSpec("vrp_momentum_btc_eth", "fc", "ts", C.BTC_ETH_ONLY, _vrp_momentum(7)),
    # ---------------- FC: book-depth ----------------
    RecipeSpec("depth_imbalance_z_fc", "fc", "ts", C.BOOK_DEPTH_2023, _depth_imbalance_fc(7)),
    RecipeSpec("book_depth_total_z_fc", "fc", "ts", C.BOOK_DEPTH_2023, _book_depth_total_fc(7)),
    # ---------------- FC: carry interactions ----------------
    RecipeSpec("funding_x_oi_interaction_fc", "fc", "ts", C.FULL18, _oi_carry_pressure(14)),
    RecipeSpec("funding_x_oi_change", "fc", "ts", C.FULL18, _funding_x_oi_sign(7)),
    RecipeSpec("funding_x_cvd", "fc", "ts", C.FULL18, _funding_x_cvd(7)),
    RecipeSpec("funding_x_liq", "fc", "ts", C.FULL18, _funding_x_liq(7)),
    RecipeSpec("funding_x_lsr", "fc", "ts", C.FULL18, _funding_x_lsr(7)),
    RecipeSpec("carry_to_vol_ratio", "fc", "ts", C.FULL18, _carry_to_vol(7)),
    RecipeSpec("carry_x_vrp_btc_eth", "fc", "ts", C.BTC_ETH_ONLY, _carry_x_vrp(7)),
    # ---------------- FC: carry-net ----------------
    RecipeSpec("funding_carry_net_of_basis", "fc", "ts", C.FULL18, _funding_carry_net_of_basis(7)),
    RecipeSpec("funding_minus_basis_divergence", "fc", "ts", C.FULL18, _funding_minus_basis_divergence(7)),
    # ---------------- FC: implied-vol ----------------
    RecipeSpec("dvol_level_btc_eth", "fc", "ts", C.BTC_ETH_ONLY, _dvol_level(504)),
    RecipeSpec("dvol_momentum_btc_eth", "fc", "ts", C.BTC_ETH_ONLY, _dvol_momentum(14)),
    # ---------------- FC: liquidations ----------------
    RecipeSpec("liq_imbalance_7d", "fc", "ts", C.FULL18, _liq_imbalance_fc(7)),
    RecipeSpec("liq_total_z_7d", "fc", "ts", C.FULL18, _liq_total_z(7)),
    # ---------------- FC: macro-liquidity ----------------
    RecipeSpec("stablecoin_supply_roc_14d", "fc", "ts", C.MARKET_WIDE, _stablecoin_roc(14)),
    RecipeSpec("stablecoin_ssr_roc", "fc", "ts", C.MARKET_WIDE, _stablecoin_ssr_roc(14)),
    # ---------------- FC: macro-rotation / macro-vol ----------------
    RecipeSpec("btc_dominance_momentum_fc", "fc", "ts", C.MARKET_WIDE, _btc_dominance_mom_fc(14)),
    RecipeSpec("eth_btc_momentum_fc", "fc", "ts", C.MARKET_WIDE, _eth_btc_mom_fc(14)),
    RecipeSpec("vix_level_z_fc", "fc", "ts", C.MARKET_WIDE, _vix_level_z()),
    # ---------------- FC: microstructure-cost / positioning / RV ----------------
    RecipeSpec("spread_bps_z_fc", "fc", "ts", C.FULL18, _spread_bps_fc(7)),
    RecipeSpec("oi_momentum_7d_fc", "fc", "ts", C.FULL18, _oi_momentum_fc(7)),
    RecipeSpec("oi_level_z", "fc", "ts", C.FULL18, _oi_level_z()),
    RecipeSpec("lsr_level_z", "fc", "ts", C.FULL18, _lsr_level_fc()),
    RecipeSpec("lsr_momentum_14d", "fc", "ts", C.FULL18, _lsr_momentum(14)),
    RecipeSpec("realized_vol_level_28d", "fc", "ts", C.FULL18, _realized_vol_level(28)),
    # ---------------- FC: order-flow ----------------
    RecipeSpec("cvd_momentum_14d", "fc", "ts", C.FULL18, _cvd_momentum_fc(14)),
    RecipeSpec("taker_buy_ratio_z_fc", "fc", "ts", C.FULL18, _taker_buy_ratio_fc(7)),
    RecipeSpec("cvd_x_price_divergence", "fc", "ts", C.FULL18, _cvd_x_price_divergence_fc(14)),
    # ---------------- FC: perp-basis ----------------
    RecipeSpec("perp_basis_level_14d_fc", "fc", "ts", C.FULL18, _perp_basis_level_h(14)),
    RecipeSpec("perp_basis_momentum_28d", "fc", "ts", C.FULL18, _perp_basis_momentum(28)),
    RecipeSpec("perp_basis_vol_28d", "fc", "ts", C.FULL18, _perp_basis_vol(28)),
    RecipeSpec("perp_basis_xs_rank_fc", "fc", "xs", C.FULL18, _perp_basis_xs(14)),
    # ---------------- FC: rv-term ----------------
    RecipeSpec("rv_term_structure_5v28", "fc", "ts", C.FULL18, _rv_term(5, 28)),
    RecipeSpec("rv_term_structure_14v63", "fc", "ts", C.FULL18, _rv_term(14, 63)),
    # ---------------- FC: tradfi-basis ----------------
    RecipeSpec("cme_basis_btc", "fc", "ts", C.MARKET_WIDE, _cme_basis_btc()),
    # ---------------- FC: vol-estimator-spread ----------------
    RecipeSpec("parkinson_minus_rv5m", "fc", "ts", C.FULL18, _parkinson_minus_rv(7)),
    # ---------------- FC: vol-of-vol ----------------
    RecipeSpec("vol_of_vol_btc_eth", "fc", "ts", C.BTC_ETH_ONLY, _vol_of_vol_dvol(28)),
    RecipeSpec("vol_of_vol_realized", "fc", "ts", C.FULL18, _vol_of_vol_realized(28)),
]


# ===========================================================================
# CROSS-BOOK — Regime & Market-Wide
# Mostly market-wide broadcasts (TS info only) + a few cross-sectional
# (beta, illiquidity, rotation, positioning crowding).
# ===========================================================================

# ---- aggregate-positioning (market-wide) ----
def _aggregate_funding_level(h):
    return _bc(lambda fs: ts_standardize(
        fs.funding_rate_panel().rolling(h, min_periods=h // 2).mean().mean(axis=1)))


def _aggregate_funding_momentum(h):
    return _bc(lambda fs: ts_standardize(
        fs.funding_rate_panel().rolling(14, min_periods=7).mean().mean(axis=1).diff(h)))


def _aggregate_funding_dispersion(h):
    return _bc(lambda fs: ts_standardize(
        fs.funding_rate_panel().rolling(h, min_periods=h // 2).mean().std(axis=1)))


def _aggregate_oi_growth(h):
    def build(fs):
        panel = fs.open_interest_panel()
        growth = panel.pct_change(h).clip(-5, 5).mean(axis=1)
        return pd.DataFrame({sym: ts_standardize(growth) for sym in fs._symbols})
    return build


def _aggregate_oi_drawup(window):
    def build(fs):
        panel = fs.open_interest_panel()
        agg = panel.mean(axis=1)
        rank = agg.shift(1).rolling(window, min_periods=window // 2).rank(pct=True)
        z = 2 * rank - 1
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- basis-stress ----
def _perp_basis_stress_xs(window):
    def build(fs):
        cols = {}
        for sym in fs._symbols:
            b = fs.perp_basis(sym)
            cols[sym] = (_roll_std(b, window) if not b.empty else pd.Series(dtype=float))
        return xs_standardize(pd.DataFrame(cols))
    return build


def _market_perp_basis_mean():
    def build(fs):
        cols = {sym: fs.perp_basis(sym) for sym in fs._symbols}
        agg = pd.DataFrame(cols).mean(axis=1)
        z = ts_standardize(agg, span=252)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- co-movement / beta (market-wide + XS) ----
def _avg_pairwise_correlation(window=63):
    def build(fs):
        ret = fs.log_returns_panel(horizon=1)
        # rolling mean pairwise corr ~ (mean of corr matrix off-diagonal)
        def _mean_corr(block):
            corr = np.corrcoef(block.T)
            n = corr.shape[0]
            if n < 2:
                return np.nan
            off = (corr.sum() - n) / (n * (n - 1))
            return off
        vals = []
        arr = ret.to_numpy()
        idx = ret.index
        for i in range(len(arr)):
            if i < window:
                vals.append(np.nan)
                continue
            block = arr[i - window:i]  # past window, excludes current row (causal)
            block = block[~np.isnan(block).any(axis=1)]
            vals.append(_mean_corr(block) if len(block) >= window // 2 else np.nan)
        s = pd.Series(vals, index=idx)
        z = ts_standardize(s)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _btc_beta_xs(window=63):
    def fn(fs, s):
        c, c_btc = fs.close(s), fs.close("BTC")
        if c.empty or c_btc.empty:
            return pd.Series(dtype=float)
        r = (_log(c) - _log(c.shift(1)))
        rb = (_log(c_btc) - _log(c_btc.shift(1))).reindex(r.index)
        cov = r.rolling(window, min_periods=window // 2).cov(rb)
        var = rb.rolling(window, min_periods=window // 2).var().clip(lower=_EPS)
        return cov / var
    return _xs(fn)


def _btc_beta_dispersion(window=63):
    def build(fs):
        c_btc = fs.close("BTC")
        idx = fs.price_panel().index
        if c_btc.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        rb = (_log(c_btc) - _log(c_btc.shift(1)))
        betas = {}
        for sym in fs._symbols:
            c = fs.close(sym)
            if c.empty:
                continue
            r = (_log(c) - _log(c.shift(1)))
            rbr = rb.reindex(r.index)
            cov = r.rolling(window, min_periods=window // 2).cov(rbr)
            var = rbr.rolling(window, min_periods=window // 2).var().clip(lower=_EPS)
            betas[sym] = cov / var
        disp = pd.DataFrame(betas).std(axis=1)
        z = ts_standardize(disp)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- cross-market vol ----
def _vix_crypto_vol_spread():
    def build(fs):
        idx = fs.price_panel().index
        vix = fs.vix().reindex(idx).ffill()
        rv = _rv_clean(fs, "BTC").reindex(idx)
        spread = (vix / 100.0) - rv.shift(1)
        z = ts_standardize(spread)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- dispersion-regime ----
def _xs_return_dispersion(h=1):
    def build(fs):
        ret = fs.log_returns_panel(horizon=h)
        disp = ret.std(axis=1)
        z = ts_standardize(disp)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _xs_vol_dispersion():
    def build(fs):
        cols = {sym: _rv_clean(fs, sym) for sym in fs._symbols}
        disp = pd.DataFrame(cols).std(axis=1)
        z = ts_standardize(disp.shift(1))
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- illiquidity (XS) ----
def _illiquidity_premium_xs():
    def fn(fs, s):
        df = fs.spread_estimate(s)
        if df.empty:
            return pd.Series(dtype=float)
        spread = df["cs_spread_bps"].ewm(span=3, min_periods=1).mean()
        return ts_standardize(spread)
    return _xs(fn)


# ---- interaction ----
def _dominance_x_breadth(h=28):
    def build(fs):
        cm = fs.crypto_macro()
        idx = fs.price_panel().index
        if cm.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        dom_z = ts_standardize(cm["btc_dominance_proxy"].diff(h)).reindex(idx).ffill()
        breadth_z = ts_standardize(fs.breadth(ma_window=50))
        prod = (dom_z * breadth_z)
        cols = {sym: (prod if sym == "BTC" else -prod) for sym in fs._symbols}
        return xs_standardize(pd.DataFrame(cols))
    return build


def _stablecoin_growth_x_funding(h=28):
    def build(fs):
        ss = fs.stablecoin_supply()
        idx = fs.price_panel().index
        if ss.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        growth_z = ts_standardize(_log(ss["total"]).diff(h)).reindex(idx).ffill()
        fund_z = ts_standardize(fs.funding_rate_panel().mean(axis=1).rolling(14, min_periods=7).mean())
        prod = ts_standardize(growth_z * fund_z)
        return pd.DataFrame({sym: prod for sym in fs._symbols})
    return build


def _dxy_btc_interaction(h=21):
    def build(fs):
        idx = fs.price_panel().index
        dxy = fs.dxy().reindex(idx).ffill()
        c = fs.close("BTC").reindex(idx)
        dxy_mom = ts_standardize(dxy.diff(h))
        btc_mom = ts_standardize(_log(c) - _log(c.shift(h)))
        prod = ts_standardize(dxy_mom * btc_mom)
        return pd.DataFrame({sym: prod for sym in fs._symbols})
    return build


# ---- liquidity-regime (market-wide) ----
def _stablecoin_accel(h=28):
    def build(fs):
        ss = fs.stablecoin_supply()
        idx = fs.price_panel().index
        if ss.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        growth = _log(ss["total"]).diff(h)
        z = ts_standardize(growth - growth.shift(h)).reindex(idx).ffill()
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _usdt_usdc_share_shift(h=28):
    def build(fs):
        ss = fs.stablecoin_supply()
        idx = fs.price_panel().index
        if ss.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        share = ss["usdt"] / (ss["usdt"] + ss["usdc"]).clip(lower=_EPS)
        z = ts_standardize(share.diff(h)).reindex(idx).ffill()
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _stablecoin_dominance_vs_mcap(h=28):
    def build(fs):
        ss, cm = fs.stablecoin_supply(), fs.crypto_macro()
        idx = fs.price_panel().index
        if ss.empty or cm.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        ratio = ss["total"] / cm["btc_mcap_usd"].replace(0, np.nan)
        z = ts_standardize(ratio.diff(h)).reindex(idx).ffill()
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- macro risk-on/off (market-wide) ----
def _tips_level_z():
    return _bc(lambda fs: ts_standardize(
        fs.tips_10y().reindex(fs.price_panel().index).ffill(), span=504))


def _tips_change_long(h=63):
    return _bc(lambda fs: ts_standardize(
        fs.tips_10y().reindex(fs.price_panel().index).ffill().diff(h)))


def _recession_prob_level():
    return _bc(lambda fs: ts_standardize(
        fs.recession_prob().reindex(fs.price_panel().index).ffill(), span=504))


def _recession_prob_change(h=63):
    return _bc(lambda fs: ts_standardize(
        fs.recession_prob().reindex(fs.price_panel().index).ffill().diff(h)))


def _copper_gold_level_z():
    def build(fs):
        idx = fs.price_panel().index
        df = fs.store.query("commodity_prices", start=fs._start, end=fs._end)
        if df.empty or "copper" not in df.columns:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        df.index = pd.to_datetime(df.index)
        ratio = (df["copper"] / df["gold"]).resample("W-FRI").last().dropna()
        z = z_score_normalize(ratio, window=104)
        z = z.reindex(idx, method="ffill")
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _copper_gold_accel():
    def build(fs):
        idx = fs.price_panel().index
        df = fs.store.query("commodity_prices", start=fs._start, end=fs._end)
        if df.empty or "copper" not in df.columns:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        df.index = pd.to_datetime(df.index)
        ratio = (df["copper"] / df["gold"]).resample("W-FRI").last().dropna()
        mom = ratio.pct_change(12)
        z = z_score_normalize(mom.diff(12), window=104)
        z = z.reindex(idx, method="ffill")
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _credit_spread_level_z():
    def build(fs):
        idx = fs.price_panel().index
        df = fs.store.query("credit_spread", start=fs._start, end=fs._end)
        if df.empty or "oas" not in df.columns:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        df.index = pd.to_datetime(df.index)
        oas = df["oas"].astype(float).resample("W-FRI").last().dropna()
        z = z_score_normalize(oas, window=104)
        z = z.reindex(idx, method="ffill")
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _credit_spread_change_4w():
    def build(fs):
        idx = fs.price_panel().index
        df = fs.store.query("credit_spread", start=fs._start, end=fs._end)
        if df.empty or "oas" not in df.columns:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        df.index = pd.to_datetime(df.index)
        oas = df["oas"].astype(float).resample("W-FRI").last().dropna()
        z = z_score_normalize(oas.diff(4), window=104)
        z = z.reindex(idx, method="ffill")
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- market-trend / stress (market-wide) ----
def _total_mcap_trend(h=28):
    return _bc(lambda fs: ts_standardize(_log(fs.crypto_macro()["btc_mcap_usd"].clip(lower=_EPS)).diff(h))
               if not fs.crypto_macro().empty else pd.Series(dtype=float))


def _total_mcap_drawdown():
    def build(fs):
        cm = fs.crypto_macro()
        idx = fs.price_panel().index
        if cm.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        mcap = cm["btc_mcap_usd"].clip(lower=_EPS)
        dd = mcap / mcap.cummax() - 1.0
        z = ts_standardize(dd).reindex(idx).ffill()
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _market_drawdown_state():
    def build(fs):
        c = fs.close("BTC")
        idx = fs.price_panel().index
        if c.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        dd = c / c.cummax() - 1.0
        z = ts_standardize(dd)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- mean-reversion regime (market-wide) ----
def _autocorr_lag1_market(window=20):
    def build(fs):
        ret = fs.log_returns_panel(horizon=1).mean(axis=1)
        ac = ret.rolling(window, min_periods=window).apply(
            lambda a: pd.Series(a).autocorr(lag=1) if np.std(a) > 0 else np.nan, raw=True)
        z = ts_standardize(ac)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _variance_ratio_market(window=252, k=10):
    def build(fs):
        c = fs.close("BTC")
        idx = fs.price_panel().index
        if c.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        ret = (_log(c) - _log(c.shift(1)))
        var1 = ret.rolling(window, min_periods=window // 2).var()
        retk = ret.rolling(k, min_periods=k).sum()
        vark = retk.rolling(window, min_periods=window // 2).var()
        vr = vark / (k * var1).clip(lower=_EPS)
        z = ts_standardize(vr)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- microstructure (market-wide) ----
def _market_depth_imbalance_mean():
    def build(fs):
        cols = {sym: fs.book_depth(sym)["depth_imbalance"] if not fs.book_depth(sym).empty
                else pd.Series(dtype=float) for sym in fs._symbols}
        agg = pd.DataFrame(cols).mean(axis=1).ewm(span=5, min_periods=1).mean()
        z = ts_standardize(agg)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _market_spread_stress_mean():
    def build(fs):
        cols = {sym: fs.spread_estimate(sym)["cs_spread_bps"] if not fs.spread_estimate(sym).empty
                else pd.Series(dtype=float) for sym in fs._symbols}
        agg = pd.DataFrame(cols).mean(axis=1).ewm(span=3, min_periods=1).mean()
        z = ts_standardize(agg)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- order-flow (XS + market-wide) ----
def _cvd_trend_divergence_xs(h=7):
    def fn(fs, s):
        of, c = fs.order_flow(s), fs.close(s)
        if of.empty or c.empty:
            return pd.Series(dtype=float)
        cvd_z = ts_standardize(_cvd(of).diff(h))
        price_z = ts_standardize(_log(c) - _log(c.shift(h)))
        return cvd_z - price_z
    return _xs(fn)


def _taker_flow_capitulation_xs():
    def fn(fs, s):
        of = fs.order_flow(s)
        if of.empty:
            return pd.Series(dtype=float)
        return ts_standardize((of["taker_buy_ratio"] - 0.5).ewm(span=3, min_periods=1).mean())
    return _xs(fn)


def _market_cvd_breadth(h=7):
    def build(fs):
        cols = {}
        for sym in fs._symbols:
            of = fs.order_flow(sym)
            cols[sym] = (_cvd(of).diff(h) if not of.empty else pd.Series(dtype=float))
        agg = np.sign(pd.DataFrame(cols)).mean(axis=1)
        z = ts_standardize(agg)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _taker_buy_ratio_market_mean():
    def build(fs):
        cols = {sym: fs.order_flow(sym)["taker_buy_ratio"] if not fs.order_flow(sym).empty
                else pd.Series(dtype=float) for sym in fs._symbols}
        agg = (pd.DataFrame(cols) - 0.5).mean(axis=1).ewm(span=3, min_periods=1).mean()
        z = ts_standardize(agg)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- positioning-crowding (LSR) ----
def _ls_ratio_divergence_vs_price_xs(h=14):
    def fn(fs, s):
        lsr, c = fs.long_short_ratio(s), fs.close(s)
        if lsr.empty or c.empty:
            return pd.Series(dtype=float)
        lsr_z = ts_standardize(lsr.diff(h))
        price_z = ts_standardize(_log(c) - _log(c.shift(h)))
        return lsr_z - price_z
    return _xs(fn)


def _ls_ratio_crowding_xs(span=252):
    return _xs(lambda fs, s: ts_standardize(np.log(fs.long_short_ratio(s).clip(lower=_EPS)), span=span)
               if not fs.long_short_ratio(s).empty else pd.Series(dtype=float))


def _ls_ratio_market_mean_z(span=252):
    def build(fs):
        cols = {sym: np.log(fs.long_short_ratio(sym).clip(lower=_EPS)) if not fs.long_short_ratio(sym).empty
                else pd.Series(dtype=float) for sym in fs._symbols}
        agg = pd.DataFrame(cols).mean(axis=1)
        z = ts_standardize(agg, span=span)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- rotation (XS) ----
def _eth_btc_rs_xs(h):
    def build(fs):
        cm = fs.crypto_macro()
        idx = fs.price_panel().index
        if cm.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        rs = ts_standardize(_log(cm["eth_btc"].clip(lower=_EPS)).diff(h)).reindex(idx).ffill()
        cols = {}
        for sym in fs._symbols:
            if sym == "ETH":
                cols[sym] = rs
            elif sym == "BTC":
                cols[sym] = -rs
            else:
                cols[sym] = pd.Series(0.0, index=rs.index)
        return xs_standardize(pd.DataFrame(cols))
    return build


def _btc_dominance_mom_xs(h):
    def build(fs):
        cm = fs.crypto_macro()
        idx = fs.price_panel().index
        if cm.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        dom = ts_standardize(cm["btc_dominance_proxy"].diff(h)).reindex(idx).ffill()
        cols = {sym: (dom if sym == "BTC" else -dom) for sym in fs._symbols}
        return xs_standardize(pd.DataFrame(cols))
    return build


# ---- sentiment (market-wide) ----
def _google_trends_change():
    def build(fs):
        idx = fs.price_panel().index
        svi = fs.google_trends()
        if svi.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        z = z_score_normalize(svi.pct_change(4), window=52).reindex(idx).ffill(limit=10)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _google_trends_level_z():
    def build(fs):
        idx = fs.price_panel().index
        svi = fs.google_trends()
        if svi.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        z = z_score_normalize(svi, window=52).reindex(idx).ffill(limit=10)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _fear_greed_level_raw():
    return _bc(lambda fs: ts_standardize(
        fs.fear_greed().reindex(fs.price_panel().index).ffill()))


# ---- stress (market-wide) ----
def _aggregate_liq_total_z(h=7):
    def build(fs):
        cols = {sym: fs.liquidations(sym)["liq_total"] if not fs.liquidations(sym).empty
                else pd.Series(dtype=float) for sym in fs._symbols}
        agg = pd.DataFrame(cols).sum(axis=1).rolling(h, min_periods=h // 2).sum()
        z = ts_standardize(agg)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _aggregate_liq_long_share(h=7):
    def build(fs):
        long_cols = {sym: fs.liquidations(sym)["liq_long"] if not fs.liquidations(sym).empty
                     else pd.Series(dtype=float) for sym in fs._symbols}
        short_cols = {sym: fs.liquidations(sym)["liq_short"] if not fs.liquidations(sym).empty
                      else pd.Series(dtype=float) for sym in fs._symbols}
        longs = pd.DataFrame(long_cols).sum(axis=1).rolling(h, min_periods=h // 2).sum()
        shorts = pd.DataFrame(short_cols).sum(axis=1).rolling(h, min_periods=h // 2).sum()
        share = longs / (longs + shorts).clip(lower=_EPS)
        z = ts_standardize(share)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- trend-regime (market-wide) ----
def _market_trend_strength_adx(period=14):
    def build(fs):
        oh = fs.ohlcv("BTC")
        idx = fs.price_panel().index
        if oh.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        adx = _compute_adx_di(oh, period)[0]
        z = ts_standardize(adx)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


# ---- vol-regime (market-wide) ----
def _dvol_term_change(h=14):
    def build(fs):
        idx = fs.price_panel().index
        dv_btc = fs.dvol("BTC")
        dv_eth = fs.dvol("ETH")
        if dv_btc.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        agg = pd.concat([dv_btc, dv_eth], axis=1).mean(axis=1)
        z = ts_standardize(agg.diff(h)).reindex(idx).ffill()
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _vol_of_vol_regime_btc(window=21):
    def build(fs):
        rv = _rv_clean(fs, "BTC")
        idx = fs.price_panel().index
        if rv.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        vov = rv.shift(1).pct_change().rolling(window, min_periods=window // 2).std()
        z = ts_standardize(vov)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _vol_of_vol_xs_mean(window=21):
    def build(fs):
        cols = {sym: _rv_clean(fs, sym) for sym in fs._symbols}
        panel = pd.DataFrame(cols).shift(1)
        vov = panel.pct_change().rolling(window, min_periods=window // 2).std().mean(axis=1)
        z = ts_standardize(vov)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _market_rv_level_xs_mean():
    def build(fs):
        cols = {sym: _rv_clean(fs, sym) for sym in fs._symbols}
        agg = pd.DataFrame(cols).shift(1).mean(axis=1)
        z = ts_standardize(agg)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _market_rv_ratio_30_90():
    def build(fs):
        cols = {sym: _rv_clean(fs, sym) for sym in fs._symbols}
        agg = pd.DataFrame(cols).shift(1).mean(axis=1)
        ratio = _roll_mean(agg, 30) / _roll_mean(agg, 90).clip(lower=_EPS)
        z = ts_standardize(ratio)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


def _market_vol_ratio_30_90():
    def build(fs):
        c = fs.close("BTC")
        idx = fs.price_panel().index
        if c.empty:
            return pd.DataFrame(index=idx, columns=list(fs._symbols), dtype=float)
        ret = (_log(c) - _log(c.shift(1)))
        vol30 = _roll_std(ret, 30)
        vol90 = _roll_std(ret, 90).clip(lower=_EPS)
        z = ts_standardize(vol30 / vol90)
        return pd.DataFrame({sym: z for sym in fs._symbols})
    return build


REGISTRY += [
    # ---------------- XBOOK: aggregate-positioning ----------------
    RecipeSpec("aggregate_funding_level", "xbook", "ts", C.MARKET_WIDE, _aggregate_funding_level(14)),
    RecipeSpec("aggregate_funding_momentum", "xbook", "ts", C.MARKET_WIDE, _aggregate_funding_momentum(28)),
    RecipeSpec("aggregate_funding_dispersion", "xbook", "ts", C.MARKET_WIDE, _aggregate_funding_dispersion(14)),
    RecipeSpec("aggregate_oi_growth", "xbook", "ts", C.MARKET_WIDE, _aggregate_oi_growth(14)),
    RecipeSpec("aggregate_oi_drawup_extreme", "xbook", "ts", C.MARKET_WIDE, _aggregate_oi_drawup(90)),
    # ---------------- XBOOK: basis-stress ----------------
    RecipeSpec("perp_basis_stress_xs", "xbook", "xs", C.FULL18, _perp_basis_stress_xs(63)),
    RecipeSpec("market_perp_basis_mean", "xbook", "ts", C.MARKET_WIDE, _market_perp_basis_mean()),
    # ---------------- XBOOK: co-movement / beta ----------------
    RecipeSpec("avg_pairwise_correlation", "xbook", "ts", C.MARKET_WIDE, _avg_pairwise_correlation(63)),
    RecipeSpec("btc_beta_xs", "xbook", "xs", C.FULL18, _btc_beta_xs(63)),
    RecipeSpec("btc_beta_dispersion", "xbook", "ts", C.MARKET_WIDE, _btc_beta_dispersion(63)),
    # ---------------- XBOOK: cross-market vol ----------------
    RecipeSpec("vix_crypto_vol_spread", "xbook", "ts", C.MARKET_WIDE, _vix_crypto_vol_spread()),
    # ---------------- XBOOK: dispersion-regime ----------------
    RecipeSpec("xs_return_dispersion", "xbook", "ts", C.MARKET_WIDE, _xs_return_dispersion(1)),
    RecipeSpec("xs_vol_dispersion", "xbook", "ts", C.MARKET_WIDE, _xs_vol_dispersion()),
    # ---------------- XBOOK: illiquidity ----------------
    RecipeSpec("illiquidity_premium_xs", "xbook", "xs", C.FULL18, _illiquidity_premium_xs()),
    # ---------------- XBOOK: interaction ----------------
    RecipeSpec("dominance_x_breadth", "xbook", "xs", C.MARKET_WIDE, _dominance_x_breadth(28)),
    RecipeSpec("stablecoin_growth_x_funding", "xbook", "ts", C.MARKET_WIDE, _stablecoin_growth_x_funding(28)),
    RecipeSpec("dxy_btc_interaction", "xbook", "ts", C.MARKET_WIDE, _dxy_btc_interaction(21)),
    # ---------------- XBOOK: liquidity-regime ----------------
    RecipeSpec("stablecoin_supply_growth_28d", "xbook", "ts", C.MARKET_WIDE, _stablecoin_growth_h(28)),
    RecipeSpec("stablecoin_supply_growth_84d", "xbook", "ts", C.MARKET_WIDE, _stablecoin_growth_h(84)),
    RecipeSpec("stablecoin_supply_accel", "xbook", "ts", C.MARKET_WIDE, _stablecoin_accel(28)),
    RecipeSpec("usdt_usdc_share_shift", "xbook", "ts", C.MARKET_WIDE, _usdt_usdc_share_shift(28)),
    RecipeSpec("stablecoin_dominance_vs_mcap", "xbook", "ts", C.MARKET_WIDE, _stablecoin_dominance_vs_mcap(28)),
    # ---------------- XBOOK: macro risk-on/off ----------------
    RecipeSpec("vix_level_z", "xbook", "ts", C.MARKET_WIDE, _vix_level_z()),
    RecipeSpec("vix_momentum_21d_xbook", "xbook", "ts", C.MARKET_WIDE, _vix_mom_raw(21)),
    RecipeSpec("dxy_momentum_21d", "xbook", "ts", C.MARKET_WIDE, _dxy_mom_raw(21)),
    RecipeSpec("dxy_level_z", "xbook", "ts", C.MARKET_WIDE, _dxy_level_z()),
    RecipeSpec("tips_10y_level_z", "xbook", "ts", C.MARKET_WIDE, _tips_level_z()),
    RecipeSpec("tips_10y_change_63d", "xbook", "ts", C.MARKET_WIDE, _tips_change_long(63)),
    RecipeSpec("recession_prob_level", "xbook", "ts", C.MARKET_WIDE, _recession_prob_level()),
    RecipeSpec("recession_prob_change", "xbook", "ts", C.MARKET_WIDE, _recession_prob_change(63)),
    RecipeSpec("copper_gold_level_z", "xbook", "ts", C.MARKET_WIDE, _copper_gold_level_z()),
    RecipeSpec("copper_gold_accel", "xbook", "ts", C.MARKET_WIDE, _copper_gold_accel()),
    RecipeSpec("credit_spread_level_z", "xbook", "ts", C.MARKET_WIDE, _credit_spread_level_z()),
    RecipeSpec("credit_spread_change_4w", "xbook", "ts", C.MARKET_WIDE, _credit_spread_change_4w()),
    # ---------------- XBOOK: market-trend / stress ----------------
    RecipeSpec("total_mcap_trend_28d", "xbook", "ts", C.MARKET_WIDE, _total_mcap_trend(28)),
    RecipeSpec("total_mcap_drawdown", "xbook", "ts", C.MARKET_WIDE, _total_mcap_drawdown()),
    RecipeSpec("market_drawdown_state", "xbook", "ts", C.MARKET_WIDE, _market_drawdown_state()),
    # ---------------- XBOOK: mean-reversion regime ----------------
    RecipeSpec("autocorr_lag1_market", "xbook", "ts", C.MARKET_WIDE, _autocorr_lag1_market(20)),
    RecipeSpec("variance_ratio_market", "xbook", "ts", C.MARKET_WIDE, _variance_ratio_market(252, 10)),
    # ---------------- XBOOK: microstructure ----------------
    RecipeSpec("market_depth_imbalance_mean", "xbook", "ts", C.BOOK_DEPTH_2023, _market_depth_imbalance_mean()),
    RecipeSpec("market_spread_stress_mean", "xbook", "ts", C.MARKET_WIDE, _market_spread_stress_mean()),
    # ---------------- XBOOK: order-flow ----------------
    RecipeSpec("cvd_trend_divergence_xs", "xbook", "xs", C.FULL18, _cvd_trend_divergence_xs(7)),
    RecipeSpec("taker_flow_capitulation_xs", "xbook", "xs", C.FULL18, _taker_flow_capitulation_xs()),
    RecipeSpec("market_cvd_breadth", "xbook", "ts", C.MARKET_WIDE, _market_cvd_breadth(7)),
    RecipeSpec("taker_buy_ratio_market_mean", "xbook", "ts", C.MARKET_WIDE, _taker_buy_ratio_market_mean()),
    # ---------------- XBOOK: positioning-crowding ----------------
    RecipeSpec("ls_ratio_divergence_vs_price_xs", "xbook", "xs", C.FULL18, _ls_ratio_divergence_vs_price_xs(14)),
    RecipeSpec("ls_ratio_crowding_xs", "xbook", "xs", C.FULL18, _ls_ratio_crowding_xs(252)),
    RecipeSpec("ls_ratio_market_mean_z", "xbook", "ts", C.MARKET_WIDE, _ls_ratio_market_mean_z(252)),
    # ---------------- XBOOK: rotation ----------------
    RecipeSpec("eth_btc_relative_strength_63d", "xbook", "xs", C.MARKET_WIDE, _eth_btc_rs_xs(63)),
    RecipeSpec("eth_btc_relative_strength_21d_xbook", "xbook", "xs", C.MARKET_WIDE, _eth_btc_rs_xs(21)),
    RecipeSpec("btc_dominance_momentum_63d", "xbook", "xs", C.MARKET_WIDE, _btc_dominance_mom_xs(63)),
    RecipeSpec("btc_dominance_momentum_28d_xbook", "xbook", "xs", C.MARKET_WIDE, _btc_dominance_mom_xs(28)),
    # ---------------- XBOOK: sentiment ----------------
    RecipeSpec("google_trends_btc_change", "xbook", "ts", C.MARKET_WIDE, _google_trends_change()),
    RecipeSpec("google_trends_level_z", "xbook", "ts", C.MARKET_WIDE, _google_trends_level_z()),
    RecipeSpec("fear_greed_change_7d", "xbook", "ts", C.MARKET_WIDE, _fear_greed_change(7)),
    RecipeSpec("fear_greed_level_raw", "xbook", "ts", C.MARKET_WIDE, _fear_greed_level_raw()),
    # ---------------- XBOOK: stress ----------------
    RecipeSpec("aggregate_liq_total_z", "xbook", "ts", C.MARKET_WIDE, _aggregate_liq_total_z(7)),
    RecipeSpec("aggregate_liq_long_share", "xbook", "ts", C.MARKET_WIDE, _aggregate_liq_long_share(7)),
    # ---------------- XBOOK: trend-regime ----------------
    RecipeSpec("market_trend_strength_adx", "xbook", "ts", C.MARKET_WIDE, _market_trend_strength_adx(14)),
    # ---------------- XBOOK: vol-regime ----------------
    RecipeSpec("dvol_term_change", "xbook", "ts", C.BTC_ETH_ONLY, _dvol_term_change(14)),
    RecipeSpec("vol_of_vol_regime_btc", "xbook", "ts", C.MARKET_WIDE, _vol_of_vol_regime_btc(21)),
    RecipeSpec("vol_of_vol_xs_mean", "xbook", "ts", C.MARKET_WIDE, _vol_of_vol_xs_mean(21)),
    RecipeSpec("market_rv_level_xs_mean", "xbook", "ts", C.MARKET_WIDE, _market_rv_level_xs_mean()),
    RecipeSpec("market_rv_ratio_30_90", "xbook", "ts", C.MARKET_WIDE, _market_rv_ratio_30_90()),
    RecipeSpec("market_vol_ratio_30_90", "xbook", "ts", C.MARKET_WIDE, _market_vol_ratio_30_90()),
]


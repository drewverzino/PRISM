"""Book: CT (Contrarian) — PRISM v4.

Answers: is the market at a cyclical extreme that favors a contrarian position?

Replaces: src/signals/books/ctl.py + src/signals/books/cts.py

10 features (4 TS long-side + 4 market-wide/XS + 2 options TS).
IC horizon: 21 trading days. Estimation window: W=84d.

Prior weight asymmetry:
    Long-side TS features receive 2× prior weight (on-chain cycle signals have
    the strongest contrarian IC historically). Short-side and options features
    receive 1× prior weight.

Sign conventions (all features: positive z-score = long contrarian signal):
    mvrv_zscore:        z = -ts_standardize(mvrv_raw, span=504)   — high MVRV = overvalued (BTC/ETH)
    funding_extreme:    z = -ts_standardize(funding_14d_avg)       — deeply neg funding = long
    dvol_fear:          z = ts_standardize(dvol_raw)               — high DVOL = fear = long (BTC/ETH)
    liquidation_cascade: z = ts_standardize(liq_long - liq_short) — forced selling = exhaustion = long
    oi_exhaustion:      xs_standardize((0.5 - pct_rank_90d) × 2)  — extreme high OI = short signal
    funding_divergence: xs_standardize(-funding_14d_panel)          — most-negative funding = long
    fear_greed:         z = -ts_standardize(fg_raw)               — extreme fear = long (market-wide)
    recession_momentum: z = -ts_standardize((vix_z + dxy_mom_z)/2) — macro stress = short (market-wide)
    iv_skew_25d:        z = -ts_standardize(put_iv - call_iv)     — high put skew = long (BTC/ETH)
    pc_oi_ratio:        z = -ts_standardize(put_oi / call_oi)     — high P/C = long (BTC/ETH)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.data.features import FeatureStore
from src.data.fetchers.deribit_options import compute_iv_skew_25d, compute_pc_oi_ratio
from src.signals.base import BaseBook, validate_forecast
from src.signals.signal_processing import ts_standardize, xs_standardize, weighted_composite

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prior weights — long-side 2× (on-chain cycle signals), everything else 1×.
# ---------------------------------------------------------------------------

CT_PRIOR_WEIGHTS: dict[str, float] = {
    "mvrv_zscore":         2.0,  # long-side (primary contrarian long signal)
    "funding_extreme":     2.0,  # long-side (extreme negative funding = long)
    "dvol_fear":           2.0,  # long-side (fear = contrarian long)
    "liquidation_cascade": 2.0,  # long-side (exhaustion = long)
    "oi_exhaustion":       1.0,  # XS (OI crowding = short)
    "funding_divergence":  1.0,  # XS (short-side weight)
    "fear_greed":          1.0,  # market-wide (greed = short)
    "recession_momentum":  1.0,  # market-wide (macro stress = short)
    "iv_skew_25d":         1.0,  # options (conservative prior)
    "pc_oi_ratio":         1.0,  # options (conservative prior)
}

_OPTIONS_SYMBOLS: frozenset[str] = frozenset({"BTC", "ETH"})


# ---------------------------------------------------------------------------
# Book class
# ---------------------------------------------------------------------------

class CTBook(BaseBook):
    """Contrarian signal book — PRISM v4."""

    name: str = "ct"

    def compute(self, fs: FeatureStore) -> pd.DataFrame:
        """Compute CT book scores for all symbols in *fs*.

        Returns
        -------
        pd.DataFrame
            Shape ``(dates × symbols)``, values in ``(-1, +1)``.
            NaN for dates before burn-in (~252 days) or where all features are NaN.
        """
        symbols = fs._symbols

        # ── Reference index (from BTC or first symbol with data) ──────────
        ref_index = fs.log_returns(symbols[0]).index

        # ── Pre-compute funding panel for XS features ──────────────────────
        funding_panel = pd.DataFrame(
            {sym: fs.funding_rate(sym) for sym in symbols}
        )
        funding_14d_panel = funding_panel.rolling(14, min_periods=7).mean()

        # ── XS feature 6: funding_divergence ──────────────────────────────
        # Most-negative-funding asset = strongest long signal.
        # xs_standardize(-funding_14d_panel) naturally ranks the most-negative first.
        funding_divergence_panel = xs_standardize(-funding_14d_panel)

        # ── Pre-compute OI panel for oi_exhaustion ─────────────────────────
        oi_panel = pd.DataFrame(
            {sym: fs.open_interest(sym) for sym in symbols}
        )

        # ── XS feature 5: oi_exhaustion ───────────────────────────────────
        # Percentile rank within own 90d rolling range → (0.5 - pct) × 2 → XS standardize.
        oi_exhaustion_raw = pd.DataFrame(index=oi_panel.index, columns=symbols, dtype=float)
        for sym in symbols:
            oi = oi_panel[sym]
            oi_min = oi.rolling(90, min_periods=30).min()
            oi_max = oi.rolling(90, min_periods=30).max()
            pct_rank = (oi - oi_min) / (oi_max - oi_min + 1e-8)  # [0, 1]: 0=min, 1=max
            oi_exhaustion_raw[sym] = (0.5 - pct_rank) * 2.0       # +1=low OI long, -1=high OI short
        oi_exhaustion_panel = xs_standardize(oi_exhaustion_raw)

        # ── Market-wide features: fear_greed and recession_momentum ────────
        # fear_greed: z = -ts_standardize(raw), broadcast to all assets
        fg_raw = fs.fear_greed()
        if not fg_raw.empty:
            fg_z = -ts_standardize(fg_raw)
        else:
            fg_z = pd.Series(np.nan, index=ref_index)

        # recession_momentum: vix_z + dxy_21d_mom_z averaged, then negated TS-standardized
        recession_mom_z = _compute_recession_momentum(fs, ref_index)

        # ── Per-symbol TS features ─────────────────────────────────────────
        feature_frames: dict[str, dict] = {fname: {} for fname in CT_PRIOR_WEIGHTS}

        for sym in symbols:
            ref_sym = fs.log_returns(sym).index

            # ── Feature 1: mvrv_zscore (BTC/ETH only) ──────────────────────
            if sym in _OPTIONS_SYMBOLS:
                mvrv = fs.mvrv(sym)
                if not mvrv.empty:
                    feature_frames["mvrv_zscore"][sym] = -ts_standardize(mvrv, span=504)
                else:
                    feature_frames["mvrv_zscore"][sym] = pd.Series(np.nan, index=ref_sym)
            else:
                feature_frames["mvrv_zscore"][sym] = pd.Series(np.nan, index=ref_sym)

            # ── Feature 2: funding_extreme ─────────────────────────────────
            funding = fs.funding_rate(sym)
            funding_14d = funding.rolling(14, min_periods=7).mean()
            feature_frames["funding_extreme"][sym] = -ts_standardize(funding_14d)

            # ── Feature 3: dvol_fear (BTC/ETH only) ───────────────────────
            if sym in _OPTIONS_SYMBOLS:
                dvol = fs.dvol(sym)
                if not dvol.empty:
                    feature_frames["dvol_fear"][sym] = ts_standardize(dvol)
                else:
                    feature_frames["dvol_fear"][sym] = pd.Series(np.nan, index=ref_sym)
            else:
                feature_frames["dvol_fear"][sym] = pd.Series(np.nan, index=ref_sym)

            # ── Feature 4: liquidation_cascade ─────────────────────────────
            # liq_long - liq_short: positive = forced-sell exhaustion = contrarian long
            liq = fs.liquidations(sym)
            if not liq.empty and "liq_long" in liq.columns and "liq_short" in liq.columns:
                liq_net = liq["liq_long"] - liq["liq_short"]
                # 7-day rolling sum to smooth intraday noise
                liq_net_7d = liq_net.rolling(7, min_periods=3).sum()
                feature_frames["liquidation_cascade"][sym] = ts_standardize(liq_net_7d)
            else:
                feature_frames["liquidation_cascade"][sym] = pd.Series(np.nan, index=ref_sym)

            # ── Feature 7: fear_greed (market-wide, broadcast) ─────────────
            feature_frames["fear_greed"][sym] = fg_z.reindex(ref_sym)

            # ── Feature 8: recession_momentum (market-wide, broadcast) ─────
            feature_frames["recession_momentum"][sym] = recession_mom_z.reindex(ref_sym)

            # ── Feature 9: iv_skew_25d (BTC/ETH only) ─────────────────────
            if sym in _OPTIONS_SYMBOLS:
                skew_series = _compute_iv_skew_series(fs, sym, ref_sym)
                feature_frames["iv_skew_25d"][sym] = -ts_standardize(skew_series)
            else:
                feature_frames["iv_skew_25d"][sym] = pd.Series(np.nan, index=ref_sym)

            # ── Feature 10: pc_oi_ratio (BTC/ETH only) ────────────────────
            if sym in _OPTIONS_SYMBOLS:
                pc_series = _compute_pc_oi_series(fs, sym, ref_sym)
                feature_frames["pc_oi_ratio"][sym] = -ts_standardize(pc_series)
            else:
                feature_frames["pc_oi_ratio"][sym] = pd.Series(np.nan, index=ref_sym)

        # ── Assign XS features ─────────────────────────────────────────────
        for sym in symbols:
            feature_frames["oi_exhaustion"][sym]      = oi_exhaustion_panel[sym]
            feature_frames["funding_divergence"][sym] = funding_divergence_panel[sym]

        # ── Convert to DataFrames ──────────────────────────────────────────
        panels: dict[str, pd.DataFrame] = {
            fname: pd.DataFrame(sym_dict)
            for fname, sym_dict in feature_frames.items()
        }

        # ── Weighted composite with NaN-aware renormalization ──────────────
        composite = weighted_composite(panels, CT_PRIOR_WEIGHTS)

        result = np.tanh(composite / 2)
        result = result.clip(-1.0, 1.0)

        validate_forecast(result, book_name="ct")
        return result


# ---------------------------------------------------------------------------
# Market-wide: recession_momentum
# ---------------------------------------------------------------------------

def _compute_recession_momentum(fs: FeatureStore, ref_index: pd.Index) -> pd.Series:
    """VIX z-score + DXY 21d momentum z-score, averaged, then negated TS-standardized.

    High composite = macro stress = short signal → negation makes it a long signal
    when macro stress is LOW (risk-on environment).
    Returns NaN series when VIX or DXY data is unavailable.
    """
    vix = fs.vix()
    dxy = fs.dxy()

    if vix.empty and dxy.empty:
        return pd.Series(np.nan, index=ref_index)

    components = []
    if not vix.empty:
        vix_z = ts_standardize(vix)
        components.append(vix_z.reindex(ref_index))

    if not dxy.empty:
        dxy_mom = np.log(dxy / dxy.shift(21))  # 21d log momentum
        dxy_mom_z = ts_standardize(dxy_mom)
        components.append(dxy_mom_z.reindex(ref_index))

    if not components:
        return pd.Series(np.nan, index=ref_index)

    composite_raw = pd.concat(components, axis=1).mean(axis=1)  # NaN-aware row mean
    return -ts_standardize(composite_raw)


# ---------------------------------------------------------------------------
# Options helpers: iv_skew_25d and pc_oi_ratio from options_chain table
# ---------------------------------------------------------------------------

def _compute_iv_skew_series(
    fs: FeatureStore,
    symbol: str,
    date_index: pd.Index,
) -> pd.Series:
    """25-delta IV skew time series from options_chain table.

    raw = put_IV_25d - call_IV_25d at nearest liquid expiry (≥7 DTE, ≥$1M OI).
    Sign-inverted by caller: high put skew → positive contrarian long signal.
    Returns NaN Series when options_chain is empty.
    """
    try:
        df = fs._store.query("options_chain", start=fs._start, end=fs._end)
    except Exception:
        return pd.Series(np.nan, index=date_index)

    if df.empty:
        return pd.Series(np.nan, index=date_index)

    currency = symbol.lower()
    required = {"currency", "delta", "mid_iv", "open_interest", "option_type", "dte"}
    if not required.issubset(df.columns):
        return pd.Series(np.nan, index=date_index)

    df_sym = df[df["currency"] == currency].copy()
    if df_sym.empty:
        return pd.Series(np.nan, index=date_index)

    df_sym["date"] = pd.to_datetime(df_sym["date"])
    for col in ("delta", "mid_iv", "open_interest", "dte"):
        df_sym[col] = pd.to_numeric(df_sym[col], errors="coerce")

    results = {}
    for date, group in df_sym.groupby("date"):
        skew = compute_iv_skew_25d(group)
        if not np.isnan(skew):
            results[date] = skew

    if not results:
        return pd.Series(np.nan, index=date_index)

    return pd.Series(results).reindex(date_index)


def _compute_pc_oi_series(
    fs: FeatureStore,
    symbol: str,
    date_index: pd.Index,
    min_dte: int = 7,
) -> pd.Series:
    """Put/call OI ratio time series from options_chain table.

    raw = put_OI / call_OI across all expiries with ≥min_dte DTE.
    Sign-inverted by caller: high P/C → positive contrarian long signal.
    Returns NaN Series when options_chain is empty.
    """
    try:
        df = fs._store.query("options_chain", start=fs._start, end=fs._end)
    except Exception:
        return pd.Series(np.nan, index=date_index)

    if df.empty:
        return pd.Series(np.nan, index=date_index)

    currency = symbol.lower()
    required = {"currency", "open_interest", "option_type", "dte"}
    if not required.issubset(df.columns):
        return pd.Series(np.nan, index=date_index)

    df_sym = df[df["currency"] == currency].copy()
    if df_sym.empty:
        return pd.Series(np.nan, index=date_index)

    df_sym["date"] = pd.to_datetime(df_sym["date"])
    for col in ("open_interest", "dte"):
        df_sym[col] = pd.to_numeric(df_sym[col], errors="coerce")

    results = {}
    for date, group in df_sym.groupby("date"):
        ratio = compute_pc_oi_ratio(group, min_dte=min_dte)
        if not np.isnan(ratio):
            results[date] = ratio

    if not results:
        return pd.Series(np.nan, index=date_index)

    return pd.Series(results).reindex(date_index)

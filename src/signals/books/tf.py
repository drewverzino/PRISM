"""Book: TF (Trend Following) — PRISM v4.

Answers: which direction does trend favor for this asset right now?

Replaces: src/signals/books/tfl.py + src/signals/books/tfs.py

10 features (4 TS long-side + 4 XS + 2 options TS).
IC horizon: 5 trading days. Estimation window: W=63d.

Prior weight asymmetry:
    Long-side TS features receive 2× prior weight (TSMOM has strong historical
    IC on the long side in crypto; Dobrynskaya 2021 shows mean reversion on short
    side). Cross-sectional and options features receive 1× prior weight.

Sign conventions (all features: positive z-score = long trend signal):
    tsmom_7d:              z = ts_standardize(7d_log_return)
    tsmom_21d:             z = ts_standardize(21d_log_return)
    tsmom_63d:             z = ts_standardize(63d_log_return)
    oi_momentum:           z = ts_standardize(14d_pct_change_in_OI)  — growing OI = trend
    xsmom_21d:             xs_standardize(21d_log_return_panel)      — outperforming peers = long
    btc_leadlag:           xs_standardize(BTC_7d_return → all non-BTC; 0 for BTC)
    breadth:               xs_standardize(mkt_breadth × sign(own_14d_return))
    vol_dispersion:        xs_standardize((park_vol / mean_vol) × sign(tsmom_7d))
    gex:                   z = -ts_standardize(gex_normalized)       — negative GEX → long (BTC/ETH)
    options_call_put_volume: z = ts_standardize(5d_rolling_cpv_ratio) — call flow = long (BTC/ETH)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.data.features import FeatureStore
from src.data.fetchers.deribit_options import compute_gex, compute_call_put_volume
from src.signals.base import BaseBook, validate_forecast
from src.signals.signal_processing import ts_standardize, xs_standardize, weighted_composite

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prior weights — long-side 2× (TSMOM asymmetry), everything else 1×.
# ---------------------------------------------------------------------------

TF_PRIOR_WEIGHTS: dict[str, float] = {
    "tsmom_7d":                2.0,  # long-side
    "tsmom_21d":               2.0,  # long-side
    "tsmom_63d":               0.0,  # ABLATED: S15-4 (5d horizon) + S17-11 retest (14d horizon); TF IC -0.011 at 14d; 63d overlaps CT cycle signals and dilutes 7d/21d TS momentum
                                     # S18-7: 28d also DISCARDED — avg_corr jumped 0.100→0.108 (28d too close to 21d, adds cross-book corr)
    "oi_momentum":             2.0,  # RE-ENABLED S17-1: 14d OI window matches 14d IC horizon (was ablated
                                     # in S16-1 when horizon was 5d; window=horizon match now correct).
    "xsmom_21d":               0.0,  # ABLATED S16-1 + S17-10 retest: 21d XS window still adds cross-book corr at 14d; TF IC -0.0024, corr +0.002
    "btc_leadlag":             1.0,  # XS — short-side weight
    "breadth":                 1.0,  # XS — short-side weight
    "vol_dispersion":          1.0,  # XS — short-side weight
    "gex":                     1.0,  # options (conservative prior)
    "options_call_put_volume": 1.0,  # options (conservative prior)
}

_OPTIONS_SYMBOLS: frozenset[str] = frozenset({"BTC", "ETH"})


# ---------------------------------------------------------------------------
# Book class
# ---------------------------------------------------------------------------

class TFBook(BaseBook):
    """Trend Following signal book — PRISM v4."""

    name: str = "tf"

    def compute(self, fs: FeatureStore) -> pd.DataFrame:
        """Compute TF book scores for all symbols in *fs*.

        Returns
        -------
        pd.DataFrame
            Shape ``(dates × symbols)``, values in ``(-1, +1)``.
            NaN for dates before burn-in (~252 days) or where all features are NaN.
        """
        symbols = fs._symbols

        # ── Pre-compute panels needed for XS features ─────────────────────
        ret_7d_panel  = fs.log_returns_panel(horizon=7)
        ret_21d_panel = fs.log_returns_panel(horizon=21)
        ret_14d_panel = fs.log_returns_panel(horizon=14)

        # S18-27: 14d Parkinson vol window (matches TF IC horizon)
        park_panel = pd.DataFrame(
            {sym: fs.parkinson_vol(sym, window=14) for sym in symbols}
        )

        # Align all panels to a common index (union, NaN-filled)
        common_idx = ret_7d_panel.index

        # ── XS feature 5: xsmom_21d ───────────────────────────────────────
        xsmom_21d_panel = xs_standardize(ret_21d_panel)

        # ── XS feature 6: btc_leadlag ─────────────────────────────────────
        # BTC's 7d return is the "lead" signal; assign it to every non-BTC asset.
        # BTC itself receives 0 (no self-referential signal).
        # S17-4: 3d EWM smoothing on BTC return before assignment — reduces noise
        # from single-day BTC swings that don't persist into alt moves.
        # S17-12 revert: 14d window increased cross-book corr (+0.005); 7d correctly sized.
        if "BTC" in symbols and "BTC" in ret_7d_panel.columns:
            btc_7d_ret = ret_7d_panel["BTC"].ewm(span=3, min_periods=2).mean()
        else:
            btc_7d_ret = pd.Series(0.0, index=common_idx)

        btc_leadlag_raw = pd.DataFrame(index=common_idx, columns=symbols, dtype=float)
        for sym in symbols:
            btc_leadlag_raw[sym] = 0.0 if sym == "BTC" else btc_7d_ret
        btc_leadlag_panel = xs_standardize(btc_leadlag_raw)

        # ── XS feature 7: breadth ─────────────────────────────────────────
        # Market breadth = fraction of assets with positive 14d return (scalar per date).
        # Sign-matched to each asset's own 14d direction.
        positive_14d = (ret_14d_panel > 0).astype(float)
        positive_14d[ret_14d_panel.isna()] = np.nan
        mkt_breadth = positive_14d.mean(axis=1)  # NaN-aware row mean

        breadth_raw = pd.DataFrame(index=common_idx, columns=symbols, dtype=float)
        for sym in symbols:
            own_ret = ret_14d_panel[sym] if sym in ret_14d_panel.columns else pd.Series(np.nan, index=common_idx)
            own_sign = np.sign(own_ret)
            own_sign[own_sign == 0] = 1.0  # treat flat as neutral positive
            breadth_raw[sym] = mkt_breadth * own_sign
        breadth_panel = xs_standardize(breadth_raw)

        # ── Per-symbol TS features ─────────────────────────────────────────
        feature_frames: dict[str, dict] = {fname: {} for fname in TF_PRIOR_WEIGHTS}

        for sym in symbols:
            # ── Features 1–3: tsmom (multi-horizon) ──────────────────────
            # S18-31: EWM smooth tsmom_21d before standardization (span=3)
            # tsmom_7d is already noisy, 21d is smoother but 3d EWM may help reduce
            # the impact of single-day reversals in an otherwise trending market
            for horizon, fname in [(7, "tsmom_7d"), (21, "tsmom_21d"), (63, "tsmom_63d")]:
                ret = fs.log_returns(sym, horizon=horizon)
                if fname == "tsmom_21d":
                    # S18-31: EWM smooth tsmom_21d before standardization
                    # S18-61: span=5 (half-life ~3.6d); further improves IC at 14d horizon
                    ret = ret.ewm(span=5, min_periods=3).mean()
                feature_frames[fname][sym] = ts_standardize(ret)

            # ── Feature 4: oi_momentum ─────────────────────────────────────
            oi = fs.open_interest(sym)
            # 14-day percent rate of change. Clip at ±5 to suppress roll/data artifacts.
            # S17-4: ±10→±5 tighter clip (OI spikes >5× in 14d are data artifacts, not signals).
            # S18-85: EWM smooth raw OI (span=3) BEFORE pct_change (different from post-smoothing)
            oi_smooth = oi.ewm(span=3, min_periods=2).mean()
            oi_roc = oi_smooth.pct_change(14).clip(-5.0, 5.0)
            # S18-35: span=10 EWM on the pct_change result
            oi_roc = oi_roc.ewm(span=10, min_periods=5).mean()
            feature_frames["oi_momentum"][sym] = ts_standardize(oi_roc)

            # ── Feature 9: gex (BTC/ETH only) ─────────────────────────────
            # Negated: negative GEX (dealers short gamma) → positive long signal.
            ref_index = fs.log_returns(sym).index
            if sym in _OPTIONS_SYMBOLS:
                gex_series = _compute_gex_series(fs, sym, ref_index)
                feature_frames["gex"][sym] = -ts_standardize(gex_series)
            else:
                feature_frames["gex"][sym] = pd.Series(np.nan, index=ref_index)

            # ── Feature 10: options_call_put_volume (BTC/ETH only) ────────
            if sym in _OPTIONS_SYMBOLS:
                cpv_series = _compute_call_put_volume_series(fs, sym, ref_index)
                feature_frames["options_call_put_volume"][sym] = ts_standardize(cpv_series)
            else:
                feature_frames["options_call_put_volume"][sym] = pd.Series(np.nan, index=ref_index)

        # ── XS feature 8: vol_dispersion ──────────────────────────────────
        # Signed by tsmom_7d direction: high vol + uptrend = conviction amplifier.
        # S17-3 tested tsmom_21d sign — DISCARDED (avg_corr increased 0.106→0.114).
        # tsmom_7d is the correct sign basis (short-term directional signal).
        tsmom_7d_panel = pd.DataFrame(
            {sym: feature_frames["tsmom_7d"][sym] for sym in symbols}
        )
        mean_vol = park_panel.mean(axis=1).clip(lower=1e-8)

        vol_disp_raw = pd.DataFrame(index=common_idx, columns=symbols, dtype=float)
        for sym in symbols:
            park_sym = park_panel[sym] if sym in park_panel.columns else pd.Series(np.nan, index=common_idx)
            tsmom_sign = np.sign(
                tsmom_7d_panel[sym] if sym in tsmom_7d_panel.columns
                else pd.Series(0.0, index=common_idx)
            )
            tsmom_sign[tsmom_sign == 0] = 1.0  # treat neutral as positive
            rel_vol = park_sym.reindex(common_idx) / mean_vol
            vol_disp_raw[sym] = rel_vol * tsmom_sign
        vol_dispersion_panel = xs_standardize(vol_disp_raw)

        # ── Assign XS features ─────────────────────────────────────────────
        for sym in symbols:
            feature_frames["xsmom_21d"][sym]    = xsmom_21d_panel[sym]
            feature_frames["btc_leadlag"][sym]   = btc_leadlag_panel[sym]
            feature_frames["breadth"][sym]       = breadth_panel[sym]
            feature_frames["vol_dispersion"][sym] = vol_dispersion_panel[sym]

        # ── Convert to DataFrames ──────────────────────────────────────────
        panels: dict[str, pd.DataFrame] = {
            fname: pd.DataFrame(sym_dict)
            for fname, sym_dict in feature_frames.items()
        }

        # ── Weighted composite with NaN-aware renormalization ──────────────
        composite = weighted_composite(panels, TF_PRIOR_WEIGHTS)

        result = np.tanh(composite / 2)
        result = result.clip(-1.0, 1.0)

        validate_forecast(result, book_name="tf")
        return result


# ---------------------------------------------------------------------------
# Options helpers (GEX and call/put volume from options_chain table)
# ---------------------------------------------------------------------------

def _compute_gex_series(
    fs: FeatureStore,
    symbol: str,
    date_index: pd.Index,
    min_oi_usd: float = 1_000_000.0,
) -> pd.Series:
    """GEX time series from the options_chain table.

    GEX is not normalised by BTC market cap here — ts_standardize achieves the
    same cross-time comparability. Returns NaN Series when options_chain is empty.
    """
    try:
        df = fs._store.query("options_chain", start=fs._start, end=fs._end)
    except Exception:
        return pd.Series(np.nan, index=date_index)

    if df.empty:
        return pd.Series(np.nan, index=date_index)

    currency = symbol.lower()
    required = {"currency", "gamma", "open_interest", "option_type", "underlying_price"}
    if not required.issubset(df.columns):
        return pd.Series(np.nan, index=date_index)

    df_sym = df[df["currency"] == currency].copy()
    if df_sym.empty:
        return pd.Series(np.nan, index=date_index)

    df_sym["date"] = pd.to_datetime(df_sym["date"])
    for col in ("gamma", "open_interest", "underlying_price"):
        df_sym[col] = pd.to_numeric(df_sym[col], errors="coerce")

    results = {}
    for date, group in df_sym.groupby("date"):
        if group["open_interest"].sum() < min_oi_usd:
            continue
        spot = group["underlying_price"].median()
        gex = compute_gex(group, spot_price=float(spot))
        if not np.isnan(gex):
            results[date] = gex

    if not results:
        return pd.Series(np.nan, index=date_index)

    return pd.Series(results).reindex(date_index)


def _compute_call_put_volume_series(
    fs: FeatureStore,
    symbol: str,
    date_index: pd.Index,
    lookback_days: int = 5,
) -> pd.Series:
    """5-day rolling (call vol - put vol) / total vol from options_chain table.

    Per the spec, rolling window = h_TF = 5 days. Returns NaN Series when
    options_chain is empty or has insufficient data.
    """
    try:
        df = fs._store.query("options_chain", start=fs._start, end=fs._end)
    except Exception:
        return pd.Series(np.nan, index=date_index)

    if df.empty:
        return pd.Series(np.nan, index=date_index)

    currency = symbol.lower()
    required = {"currency", "volume", "option_type"}
    if not required.issubset(df.columns):
        return pd.Series(np.nan, index=date_index)

    df_sym = df[df["currency"] == currency].copy()
    if df_sym.empty:
        return pd.Series(np.nan, index=date_index)

    df_sym["date"] = pd.to_datetime(df_sym["date"])
    df_sym["volume"] = pd.to_numeric(df_sym["volume"], errors="coerce")

    daily_ratios: dict = {}
    for date, group in df_sym.groupby("date"):
        ratio = compute_call_put_volume(group)
        if not np.isnan(ratio):
            daily_ratios[date] = ratio

    if not daily_ratios:
        return pd.Series(np.nan, index=date_index)

    raw = pd.Series(daily_ratios).reindex(date_index)
    return raw.rolling(lookback_days, min_periods=2).mean()

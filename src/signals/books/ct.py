"""Book: CT (Contrarian) — PRISM v4.

Answers: is the market at a cyclical extreme that favors a contrarian position?

Replaces: src/signals/books/ctl.py + src/signals/books/cts.py

8 active (nonzero-weight) features: 4 TS long-side + 1 XS + 1 market-wide + 2 options TS.
Ablated and stub entries remain in CT_PRIOR_WEIGHTS at weight 0.0 — see inline notes.
Feature-screen IC horizon: 21 trading days (confirmed S21-pre: 28d retest IC
0.089 < 0.099 at 21d; see BOOK_IC_HORIZONS in autoresearch/evaluate.py).
Distinct layer: the pipeline's cross-book ROUTING IC uses a uniform 7d horizon
(src/portfolio/pipeline_v4.py, ic_horizon=7). The W=84d estimation window
belongs to ic_weighting.BOOK_IC_PARAMS, the unwired Step-7 within-book
IC-weighting spec; this book combines features with static CT_PRIOR_WEIGHTS.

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
from src.signals.signal_processing import (
    ts_standardize,
    xs_standardize,
    weighted_composite,
    compute_quadratic_convexity,
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prior weights — long-side 2× (on-chain cycle signals), everything else 1×.
# ---------------------------------------------------------------------------

CT_PRIOR_WEIGHTS: dict[str, float] = {
    "mvrv_zscore":               2.0,  # long-side (primary contrarian long signal)
    "funding_extreme":           2.0,  # long-side (extreme negative funding = long)
    "dvol_fear":                 2.0,  # long-side (fear = contrarian long)
    "liquidation_cascade":       2.0,  # long-side (exhaustion = long)
    "oi_exhaustion":             0.0,  # ABLATED S16-2: 90d OI pct-rank fires persistently SHORT during
                                       # bull markets (high OI keeps rising → pct_rank > 0.5 → short signal).
                                       # Anti-predictive when trending up. At 21d IC, absolute extremes matter,
                                       # not relative OI rank. Point IC +0.057→+0.070; rolling stable.
    "funding_divergence":        1.0,  # XS (short-side weight)
    "fear_greed":                0.0,  # ABLATED: IC=-0.109 at 21d; dvol_fear captures same signal better
    "recession_momentum":        1.0,  # market-wide (macro stress = contrarian long; sign fixed)
    "iv_skew_25d":               1.0,  # options (conservative prior) — NaN in current backtest; ready for options data
    "pc_oi_ratio":               1.0,  # options (conservative prior) — NaN in current backtest; ready for options data
    # ── v2 addendum signals (S20 ablation findings) ──────────────────────
    # S20 ABLATION FINDINGS:
    # xs_reversal_7d: raises avg_corr +0.051 (negated tsmom_7d ≈ overlaps TF btc_leadlag/breadth)
    # return_skewness_extreme: SUSPICIOUS_IC=0.122 > 0.10 threshold → overfit flag auto-reject
    # drawdown_convexity_extreme: avg_corr +0.014, composite -0.005 → net negative
    # All three ablated pending redesign with orthogonality fix.
    "xs_reversal_7d":            0.0,  # ABLATED S20+S21: funding gate insufficient; avg_corr +0.042 at w=0.5; reject
    "return_skewness_extreme":   0.0,  # ABLATED S20+S21: SUSPICIOUS_IC fires at all tested weights (0.2, 0.5); auto-reject
    "drawdown_convexity_extreme": 0.0, # ABLATED S20: composite -0.005 vs S18; net negative; reject
    # ── Autoresearch candidates (INACTIVE — weight=0.0) ───────────────────
    "variance_ratio":            0.0,  # ABLATED S20 Step 1: CT IC=0.1094 > 0.10 SUSPICIOUS_IC threshold;
                                       # auto-reject per overfitting gate. VR may overfit IS period.
                                       # Lo-MacKinlay (1988) variance ratio test.
}

_OPTIONS_SYMBOLS: frozenset[str] = frozenset({"BTC", "ETH"})

# S21 autoresearch flag: restrict return_skewness_extreme to BTC/ETH only.
# Rationale: at N=10 assets and 200 weekly obs, per-asset IC is noisy. Restricting to
# BTC/ETH (2 assets, longest history, most stable IV regime) may give cleaner signal
# while reducing the IS-overfit risk that triggered SUSPICIOUS_IC=0.122 at weight=0.5.
# Flip to False to apply to all assets (original S19 design).
_CT_SKEWNESS_BTC_ETH_ONLY: bool = True

# MODEL-BASED STUB: Kalman local level scaler coefficient.
# 0.0 = no-op (scaler=1.0 everywhere). Activate by setting to 0.3.
# Scaler = clip(1.0 + _KALMAN_COEFF × |price_vs_kalman_trend_z|, 1.0, 1.5)
# Applied to CT composite pre-tanh to amplify conviction at structural extremes.
_KALMAN_COEFF: float = 0.0


# ---------------------------------------------------------------------------
# Book class
# ---------------------------------------------------------------------------

class CTBook(BaseBook):
    """Contrarian signal book — PRISM v4."""

    name: str = "ct"

    def compute_panels(self, fs: FeatureStore) -> dict[str, pd.DataFrame]:
        """Build the per-feature signal panels without combining them.

        Returns
        -------
        dict[str, pd.DataFrame]
            Keys are the same feature names as ``CT_PRIOR_WEIGHTS``.
            Each value is a DataFrame of shape ``(dates × symbols)`` with
            standardized (pre-tanh) signal values.  This is the input consumed
            by ``weighted_composite`` inside :meth:`compute`.

        Notes
        -----
        Extracted from :meth:`compute` so that the per-book ML pipeline can
        access individual feature panels and learn aggregation weights without
        re-running the full pipeline.  :meth:`compute` calls this method and
        is byte-for-byte identical in output.
        """
        symbols = fs._symbols

        # ── Reference index (from BTC or first symbol with data) ──────────
        ref_index = fs.log_returns(symbols[0]).index

        # ── Pre-compute funding panel for XS features ──────────────────────
        funding_panel = pd.DataFrame(
            {sym: fs.funding_rate(sym) for sym in symbols}
        )
        funding_14d_panel = funding_panel.rolling(14, min_periods=7).mean()

        # ── v2 addendum: xs_reversal_7d panel (XS — computed before loop) ───
        # Dobrynskaya (2021): 7d crypto losers outperform winners over next 21d.
        # S21 REDESIGN: gate on positive funding rate (longs being charged).
        # Rationale: ungated xs_reversal ≈ negated (btc_leadlag + breadth), adding
        # CT-TF cross-book correlation (avg_corr +0.051 in S20). Funding gate restricts
        # to crowded-long environments where reversal has separate orthogonal cause
        # (forced long unwind) rather than correlated with TF XS momentum.
        # funding_gate = 1 when per-asset funding_14d > 0; 0 otherwise; NaN when missing.
        ret_7d_panel = fs.log_returns_panel(horizon=7)
        funding_gate_panel = (funding_14d_panel > 0).astype(float)
        funding_gate_panel[funding_14d_panel.isna()] = np.nan
        xs_reversal_panel = -xs_standardize(ret_7d_panel) * funding_gate_panel

        # ── XS feature 6: funding_divergence ──────────────────────────────
        # Most-negative-funding asset = strongest long signal.
        # S18-38: EWM smooth the 14d panel before XS ranking to reduce rank reversal noise.
        funding_14d_smooth_ct = funding_14d_panel.ewm(span=3, min_periods=2).mean()
        funding_divergence_panel = xs_standardize(-funding_14d_smooth_ct)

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
            # Transition gate: fire only at direction changes (level × momentum > 0).
            # High MVRV + declining → short signal. Low MVRV + recovering → long signal.
            # This converts a persistent level signal to an event-driven transition signal.
            # V3 finding: same gating on CTS-1 improved IC from -0.011 to +0.022.
            # S16-4: Gate momentum window 14d→21d (aligned with CT IC horizon).
            if sym in _OPTIONS_SYMBOLS:
                mvrv = fs.mvrv(sym) if hasattr(fs, "mvrv") else pd.Series(dtype=float)
                if not mvrv.empty:
                    # S18-17: MVRV rolling 252d percentile rank → invert so high MVRV = negative signal.
                    # Percentile rank is bounded [0,1], stationary by construction, AND preserves the
                    # sustained-high-MVRV signal (unlike frac_diff which emphasizes transitions only).
                    # rank=1 (at 252d max) → (1 - rank) = 0 → signals 0 → ts_standardize gives 0.
                    # But we want: rank near 1 → strongly negative. So: signal = -(rank - 0.5) × 2
                    # S18-17: MVRV rolling 84d percentile rank → optimal window (S18-54)
                    # 84d (3 months) captures the most relevant recent cycle range for 21d-forward prediction
                    mvrv_min = mvrv.rolling(84, min_periods=28).min()
                    mvrv_max = mvrv.rolling(84, min_periods=28).max()
                    mvrv_rank = (mvrv - mvrv_min) / (mvrv_max - mvrv_min + 1e-8)  # [0,1]
                    mvrv_pct_z = -(mvrv_rank - 0.5) * 2  # [-1, +1]: high rank = negative
                    mvrv_z = ts_standardize(mvrv_pct_z)  # further standardize
                    mvrv_mom = mvrv.pct_change(21)  # S16-4: 21d to match CT IC horizon
                    gate = (mvrv_z * mvrv_mom > 0).astype(float)
                    gate[mvrv_z.isna() | mvrv_mom.isna()] = np.nan
                    feature_frames["mvrv_zscore"][sym] = mvrv_z * gate
                else:
                    feature_frames["mvrv_zscore"][sym] = pd.Series(np.nan, index=ref_sym)
            else:
                # S20 ABLATION: 252d log-price z-score as MVRV proxy for alts causes
                # massive TF-CT cross-book correlation (avg_corr 0.096→0.138+).
                # Root cause: log-price z-score ≈ tsmom_63d — same lookback, same direction.
                # Correct fix: alts should remain NaN for MVRV (no on-chain data) rather than
                # using a price momentum proxy that overlaps TF signals. Keep NaN.
                feature_frames["mvrv_zscore"][sym] = pd.Series(np.nan, index=ref_sym)

            # ── Feature 2: funding_extreme ─────────────────────────────────
            # Transition gate: fire only when funding level and 21d direction agree.
            # S16-3: Gate momentum window 14d→21d, aligned with CT IC horizon.
            # Principle: gate momentum horizon should match IC evaluation horizon.
            # 14d gate fired on short-term noise that reverts within 21d (false positives).
            # 21d gate requires genuine funding direction change before firing.
            # Negative funding + recovering → long. Positive funding + worsening → short.
            funding = fs.funding_rate(sym)
            # S18-57 REVERTED (S18-75): 7d avg caused PBO regression 0.250→0.750
            # 14d avg is the correct specification for funding_extreme
            funding_14d = funding.rolling(14, min_periods=7).mean()
            # S17-6: span 252→504 (2-year baseline). Funding regimes span full bull/bear cycles;
            # 2yr EWM baseline makes extreme-negative z-scores more discriminative.
            funding_extreme_raw = -ts_standardize(funding_14d, span=504)
            funding_14d_mom = funding_14d - funding_14d.shift(21)  # 21d for CT horizon (S16-3)
            fund_gate = (funding_extreme_raw * funding_14d_mom > 0).astype(float)
            fund_gate[funding_extreme_raw.isna() | funding_14d_mom.isna()] = np.nan
            feature_frames["funding_extreme"][sym] = funding_extreme_raw * fund_gate

            # ── Feature 3: dvol_fear (BTC/ETH only) ───────────────────────
            # S17-5: span 252→504 (2-year baseline, matching mvrv_zscore).
            # DVOL moves in multi-year vol cycles; 504d EWM gives more stable baseline
            # so extreme fear spikes (DVOL > 2yr norm) stand out more clearly.
            if sym in _OPTIONS_SYMBOLS:
                dvol = fs.dvol(sym)
                if not dvol.empty:
                    feature_frames["dvol_fear"][sym] = ts_standardize(dvol, span=504)
                else:
                    feature_frames["dvol_fear"][sym] = pd.Series(np.nan, index=ref_sym)
            else:
                feature_frames["dvol_fear"][sym] = pd.Series(np.nan, index=ref_sym)

            # ── Feature 4: liquidation_cascade ─────────────────────────────
            # liq_long - liq_short: positive = forced-sell exhaustion = contrarian long
            liq = fs.liquidations(sym)
            if not liq.empty and "liq_long" in liq.columns and "liq_short" in liq.columns:
                liq_net = liq["liq_long"] - liq["liq_short"]
                # 7-day rolling sum to smooth intraday noise (14d tested in S16, worse: CT IC drops)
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

            # ── v2 addendum: return_skewness_extreme ───────────────────────
            # 63d rolling skew of daily returns. Positive skew = parabolic top → short.
            # Negative skew = capitulation / fat-tail loss → long.
            # Sign: -ts_standardize so high positive skew → negative (short) output.
            # S21: _CT_SKEWNESS_BTC_ETH_ONLY restricts to BTC/ETH (reduces SUSPICIOUS_IC risk).
            # daily returns — defined UNCONDITIONALLY: variance_ratio (below) uses it for
            # every symbol. Previously only assigned in the skewness if-branch, so it worked
            # solely by leaking a stale value from a prior iteration when BTC/ETH led the
            # universe; a universe whose first-processed symbol is non-options crashed here.
            daily_ret = fs.close(sym).pct_change()
            if (not _CT_SKEWNESS_BTC_ETH_ONLY) or (sym in _OPTIONS_SYMBOLS):
                rolling_skew = daily_ret.rolling(63, min_periods=30).skew()
                feature_frames["return_skewness_extreme"][sym] = -ts_standardize(rolling_skew)
            else:
                feature_frames["return_skewness_extreme"][sym] = pd.Series(np.nan, index=ref_sym)

            # ── v2 addendum: drawdown_convexity_extreme ────────────────────
            # 21d quadratic fit to log-price path. Strong decel (negative 2nd deriv)
            # = exhaustion = contrarian long. Parabolic accel = top = short.
            # Sign: -ts_standardize so negative convexity → positive (long) output.
            log_px = np.log(fs.close(sym).clip(lower=1e-8))
            convexity = compute_quadratic_convexity(log_px, window=21)
            feature_frames["drawdown_convexity_extreme"][sym] = -ts_standardize(convexity)

            # ── AUTORESEARCH: variance_ratio (weight=0.0, inactive) ────────
            # Lo-MacKinlay (1988). VR < 1 = mean-reverting. VR > 1 = momentum.
            # Negated so VR < 1 → positive (long contrarian) signal.
            # Concern: microstructure noise at weekly frequency in crypto.
            # Activate by setting weight to 0.5 and running IC diagnostic.
            vr_series = _compute_variance_ratio(daily_ret.reindex(ref_sym), short=1, long=10)
            feature_frames["variance_ratio"][sym] = -ts_standardize(vr_series)

        # ── Assign XS features ─────────────────────────────────────────────
        for sym in symbols:
            feature_frames["oi_exhaustion"][sym]      = oi_exhaustion_panel[sym]
            feature_frames["funding_divergence"][sym] = funding_divergence_panel[sym]
            feature_frames["xs_reversal_7d"][sym]     = xs_reversal_panel[sym] if sym in xs_reversal_panel.columns else pd.Series(np.nan, index=ref_index)

        # ── Convert to DataFrames ──────────────────────────────────────────
        return {
            fname: pd.DataFrame(sym_dict)
            for fname, sym_dict in feature_frames.items()
        }

    def compute(self, fs: FeatureStore) -> pd.DataFrame:
        """Compute CT book scores for all symbols in *fs*.

        Returns
        -------
        pd.DataFrame
            Shape ``(dates × symbols)``, values in ``(-1, +1)``.
            NaN for dates before burn-in (~252 days) or where all features are NaN.
        """
        symbols = fs._symbols

        panels = self.compute_panels(fs)

        # ── Weighted composite with NaN-aware renormalization ──────────────
        composite = weighted_composite(panels, CT_PRIOR_WEIGHTS)

        # ── MODEL-BASED STUB: Kalman trend deviation scaler ───────────────
        # Amplifies CT conviction when price is far from Kalman latent trend.
        # No-op when _KALMAN_COEFF = 0.0. Activate via autoresearch.
        if _KALMAN_COEFF > 0.0:
            for sym in symbols:
                if sym not in composite.columns:
                    continue
                log_px = np.log(fs.close(sym).clip(lower=1e-8))
                scaler = _compute_kalman_scaler(log_px, coeff=_KALMAN_COEFF)
                scaler_aligned = scaler.reindex(composite.index).fillna(1.0)
                composite[sym] = composite[sym] * scaler_aligned

        result = np.tanh(composite / 2)
        result = result.clip(-1.0, 1.0)

        validate_forecast(result, book_name="ct")
        return result


# ---------------------------------------------------------------------------
# Market-wide: recession_momentum
# ---------------------------------------------------------------------------

def _compute_variance_ratio(
    returns: pd.Series,
    short: int = 1,
    long: int = 10,
    estimation_window: int = 252,
) -> pd.Series:
    """Rolling Lo-MacKinlay (1988) variance ratio: var(long-period) / (long × var(short-period)).

    VR < 1 = negative autocorrelation = mean-reverting.
    VR > 1 = positive autocorrelation = trending.

    Caller negates so VR < 1 → positive contrarian signal.
    Returns NaN for insufficient history (< estimation_window observations).
    """
    var_short = returns.rolling(short).sum().rolling(estimation_window, min_periods=estimation_window // 2).var()
    var_long = returns.rolling(long).sum().rolling(estimation_window, min_periods=estimation_window // 2).var()
    denom = (long * var_short).clip(lower=1e-12)
    return var_long / denom


def _compute_recession_momentum(fs: FeatureStore, ref_index: pd.Index) -> pd.Series:
    """VIX z-score + DXY 21d momentum z-score averaged → contrarian long during macro stress.

    High VIX + rising DXY = macro stress = contrarian LONG signal for crypto.
    IC = -0.186 (ungated) proved the previous negation was inverted: the market rises
    over 21d after macro stress spikes. Positive output → long when stress is HIGH.
    Returns NaN series when VIX or DXY data is unavailable.
    """
    vix = fs.vix()
    dxy = fs.dxy()

    if vix.empty and dxy.empty:
        return pd.Series(np.nan, index=ref_index)

    components = []
    if not vix.empty:
        # S18-71/72/73/74: EWM smooth VIX (span=10) before ts_standardize; reduces single-day
        # VIX spikes; span=10 (half-life ~7d) best for sustained 21d macro stress signal
        vix_smooth = vix.ewm(span=10, min_periods=5).mean()
        vix_z = ts_standardize(vix_smooth)
        components.append(vix_z.reindex(ref_index))

    if not dxy.empty:
        # S18-77/79: EWM smooth DXY (span=7) before 21d momentum; half-life ~5d;
        # removes single-day DXY macro events; more robust than span=5
        dxy_smooth = dxy.ewm(span=7, min_periods=4).mean()
        dxy_mom = np.log(dxy_smooth / dxy_smooth.shift(21))  # 21d log momentum on smoothed DXY
        dxy_mom_z = ts_standardize(dxy_mom)
        components.append(dxy_mom_z.reindex(ref_index))

    if not components:
        return pd.Series(np.nan, index=ref_index)

    composite_raw = pd.concat(components, axis=1).mean(axis=1)  # NaN-aware row mean
    return ts_standardize(composite_raw)  # positive = macro stress = contrarian long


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


# ---------------------------------------------------------------------------
# Kalman local level scaler (MODEL-BASED STUB — _KALMAN_COEFF = 0.0)
# ---------------------------------------------------------------------------

def _kalman_filter_local_level(
    y: np.ndarray,
    q: float,
    r: float,
    mu0: float | None = None,
    p0: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Local level Kalman filter (pure numpy — no external dependency).

    State: level_t  (latent price trend)
    Transition: level_t = level_{t-1} + eta_t    eta ~ N(0, q)
    Observation: y_t   = level_t   + eps_t       eps ~ N(0, r)

    Parameters
    ----------
    y : (n,) array of observations (log prices or normalized prices).
    q : process noise variance.
    r : observation noise variance.
    mu0 : initial state estimate. Defaults to y[0].
    p0  : initial state variance. Default 1.0.

    Returns
    -------
    mus : (n,) filtered state means.
    ps  : (n,) filtered state variances (posterior uncertainty).
    """
    n = len(y)
    mus = np.empty(n, dtype=float)
    ps = np.empty(n, dtype=float)

    mu = float(y[0]) if mu0 is None else mu0
    p = p0

    for t in range(n):
        if np.isnan(y[t]):
            mus[t] = mu
            ps[t] = p + q  # uncertainty grows during gaps
            p = p + q
            continue
        # Predict
        p_pred = p + q
        # Update
        k = p_pred / (p_pred + r)          # Kalman gain
        innov = y[t] - mu                   # innovation
        mu = mu + k * innov
        p = (1.0 - k) * p_pred

        mus[t] = mu
        ps[t] = p

    return mus, ps


def _compute_kalman_scaler(
    log_prices: pd.Series,
    coeff: float,
    train_window: int = 504,
    refit_freq: int = 21,
    n_grid: int = 20,
) -> pd.Series:
    """Monthly-refit Kalman trend deviation — multiplicative scaler for CT composite.

    At each monthly refit:
      1. Estimate Q/R ratio via grid search (n_grid log-spaced values) on training MSE.
      2. Run Kalman filter forward on prediction window using fixed Q, R and carry state
         (mu_T, P_T) from the last training step.
      3. Deviation_t = (log_price_t - level_t) / sqrt(P_t)  (normalised by posterior std).

    Scaler = clip(1.0 + coeff × |deviation_std_z|, 1.0, 1.5)
    where deviation_std_z is a further ts_standardize of the deviation series.

    This amplifies CT conviction when price is far from its model-implied trend and
    leaves it unchanged when price is close to trend.  coeff=0.0 → scaler=1.0 everywhere.

    Returns
    -------
    pd.Series
        Scaler values in [1.0, 1.5].  NaN positions default to 1.0 in the caller.
    """
    n = len(log_prices)
    deviation = pd.Series(np.nan, index=log_prices.index, dtype=float)

    if n < train_window or coeff == 0.0:
        return pd.Series(1.0, index=log_prices.index)

    refit_indices = list(range(train_window, n, refit_freq))
    prev_q: float | None = None
    prev_r: float | None = None

    for k, refit_idx in enumerate(refit_indices):
        train_start = refit_idx - train_window
        y_train = log_prices.iloc[train_start:refit_idx].values.astype(float)
        y_train = y_train[~np.isnan(y_train)]

        if len(y_train) < 60:
            continue

        # Normalise for numerical stability
        y_mu = float(y_train.mean())
        y_std = float(y_train.std()) + 1e-8
        y_norm = (y_train - y_mu) / y_std

        # Grid search over log(Q/R) from -4 to +4 (fix R=1, vary Q=lambda)
        # Warm-start: center grid around prev Q/R if available
        if prev_q is not None and prev_r is not None:
            log_center = np.log(max(prev_q / max(prev_r, 1e-8), 1e-4))
            log_lambdas = np.linspace(
                max(log_center - 3, -6), min(log_center + 3, 6), n_grid
            )
        else:
            log_lambdas = np.linspace(-4, 4, n_grid)

        best_mse = np.inf
        best_lam = np.exp(log_lambdas[0])

        for lam in np.exp(log_lambdas):
            mus_g, _ = _kalman_filter_local_level(y_norm, q=lam, r=1.0, mu0=y_norm[0])
            # One-step prediction error: innov_t = y_t - mu_{t-1}
            innov = y_norm[1:] - mus_g[:-1]
            mse = float(np.mean(innov**2))
            if mse < best_mse:
                best_mse = mse
                best_lam = lam

        # Scale Q, R back to original units
        q_fit = best_lam * y_std**2
        r_fit = y_std**2
        prev_q, prev_r = q_fit, r_fit

        # Carry state: filter through full training window to get (mu_T, P_T)
        y_train_orig = log_prices.iloc[train_start:refit_idx].values.astype(float)
        valid_y = y_train_orig[~np.isnan(y_train_orig)]
        mus_train, ps_train = _kalman_filter_local_level(
            y_train_orig, q=q_fit, r=r_fit, mu0=float(valid_y[0])
        )
        mu_T = float(mus_train[-1])
        p_T = float(ps_train[-1])

        # Forward filter on prediction window
        next_refit_idx = refit_indices[k + 1] if k + 1 < len(refit_indices) else n
        y_pred = log_prices.iloc[refit_idx:next_refit_idx].values.astype(float)

        mus_pred, ps_pred = _kalman_filter_local_level(
            y_pred, q=q_fit, r=r_fit, mu0=mu_T, p0=p_T
        )

        # Deviation normalised by posterior std
        dev = (y_pred - mus_pred) / (np.sqrt(ps_pred) + 1e-8)
        deviation.iloc[refit_idx:next_refit_idx] = dev

    # Normalise by trailing 63d std so coeff acts on a unit-scale signal.
    # Rolling std with min_periods=10 activates fast (10 bars after first refit) —
    # unlike ts_standardize (min_periods=126) which needs 630+ total bars.
    # clip(upper=3.0): prevents outlier deviations from hitting the 1.5 ceiling
    # except for genuinely extreme price dislocations.
    dev_abs = deviation.abs()
    dev_rolling_std = dev_abs.rolling(63, min_periods=10).std().clip(lower=1e-8)
    dev_z = (dev_abs / dev_rolling_std).fillna(0.0).clip(upper=3.0)

    scaler = (1.0 + coeff * dev_z).clip(1.0, 1.5)
    return scaler

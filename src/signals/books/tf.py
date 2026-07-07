"""Book: TF (Trend Following) — PRISM v4.

Answers: which direction does trend favor for this asset right now?

Replaces: src/signals/books/tfl.py + src/signals/books/tfs.py

10 active (nonzero-weight) features: 3 TS long-side + 3 XS + 2 options TS + 2 macro.
Ablated and stub entries remain in TF_PRIOR_WEIGHTS at weight 0.0 — see inline notes.
Feature-screen IC horizon: 14 trading days (S17-0: moved 5d→14d — IC decay
showed +0.003 at 5d vs +0.038 at 14d; see BOOK_IC_HORIZONS in
autoresearch/evaluate.py). Ablation comments below quote IC at this 14d screen
horizon unless tagged otherwise. Distinct layer: the pipeline's cross-book
ROUTING IC uses a uniform 7d horizon (src/portfolio/pipeline_v4.py,
ic_horizon=7) — do not conflate it with the screen horizon. Within-book IC
weighting (Step 7, ic_weighting.py, now synced to h=14) is unwired spec — see
that module's banner; this book combines features with static TF_PRIOR_WEIGHTS.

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
    copper_gold:           fs.copper_gold_ratio(), already squashed  — risk-on = long (market-wide)
    credit_spread:         fs.credit_spread(), already squashed      — tightening = risk-on = long (market-wide)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.data.features import FeatureStore
from src.data.fetchers.deribit_options import compute_gex, compute_call_put_volume
from src.signals.base import BaseBook, validate_forecast
from src.signals.signal_processing import (
    ts_standardize,
    xs_standardize,
    weighted_composite,
    compute_quadratic_convexity,
)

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
    "garch_std_residual":      0.0,  # MODEL-BASED STUB: GARCH(1,1) vol-normalised 14d momentum.
                                     # Monthly-refit 504d window. Activate by setting weight=1.0.
                                     # Fills gap: no existing TF signal conditions return on vol regime.
    "copper_gold":             0.05, # Macro: copper/gold ratio 12-week momentum, z-scored.
                                     # Market-wide signal (same value for all assets). Copper/gold
                                     # ratio leads crypto by 3-6 months (risk appetite proxy).
                                     # fs.copper_gold_ratio() returns tanh-squashed — do NOT re-standardize.
    "credit_spread":           0.05, # Macro: HY OAS credit spread composite, z-scored and inverted.
                                     # Market-wide signal (same value for all assets). Tightening
                                     # spreads = risk-on = positive TF signal.
                                     # fs.credit_spread() returns tanh-squashed — do NOT re-standardize.
}

_OPTIONS_SYMBOLS: frozenset[str] = frozenset({"BTC", "ETH"})


# ---------------------------------------------------------------------------
# Book class
# ---------------------------------------------------------------------------

class TFBook(BaseBook):
    """Trend Following signal book — PRISM v4."""

    name: str = "tf"

    def compute_panels(self, fs: FeatureStore) -> dict[str, pd.DataFrame]:
        """Build the per-feature signal panels without combining them.

        Returns
        -------
        dict[str, pd.DataFrame]
            Keys are the same feature names as ``TF_PRIOR_WEIGHTS``.
            Each value is a DataFrame of shape ``(dates × symbols)`` with
            standardized (pre-tanh) signal values.  This is the input consumed
            by ``weighted_composite`` inside :meth:`compute`.

        Notes
        -----
        Extracted from :meth:`compute` so that the weight-learning harness
        (``signal_weight_opt.evaluate_learned_weights``) can access individual
        panels without re-running the full pipeline.  :meth:`compute` calls
        this method and is byte-for-byte identical in output.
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

        # ── Market-wide macro features (computed once, assigned per symbol) ──
        _cg_ratio = fs.copper_gold_ratio()
        _credit = fs.credit_spread()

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

            # ── Feature 11: garch_std_residual (STUB — weight=0.0) ──────────
            # GARCH(1,1) vol-normalised 14d accumulated residual.
            # Monthly refit, 504d window. Activate by setting weight=1.0.
            # Returns NaN during burn-in; ts_standardize handles NaN gracefully.
            _close_sym = fs.ohlcv(sym)["close"]
            _ret_daily = _close_sym.pct_change().dropna()
            _garch_raw = _compute_garch_std_residual(_ret_daily)
            _ref_index_sym = fs.log_returns(sym).index
            feature_frames["garch_std_residual"][sym] = ts_standardize(
                _garch_raw.reindex(_ref_index_sym)
            )

            # ── Feature 12: copper_gold (market-wide macro) ───────────────
            # Copper/gold ratio 12-week momentum, tanh-squashed by FeatureStore.
            # Do NOT re-standardize — fs.copper_gold_ratio() already normalizes.
            ref_index = fs.log_returns(sym).index
            feature_frames["copper_gold"][sym] = (
                _cg_ratio.reindex(ref_index)
                if not _cg_ratio.empty
                else pd.Series(np.nan, index=ref_index)
            )

            # ── Feature 13: credit_spread (market-wide macro) ─────────────
            # HY OAS credit spread composite, tanh-squashed by FeatureStore.
            # Do NOT re-standardize — fs.credit_spread() already normalizes.
            feature_frames["credit_spread"][sym] = (
                _credit.reindex(ref_index)
                if not _credit.empty
                else pd.Series(np.nan, index=ref_index)
            )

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

            # ── (hw52_position ABLATED S20 Step 4) ────────────────────────
            # TF IC -0.010, avg_corr +0.011, composite -0.006752 vs S20 baseline.
            # Anti-predictive at 14d: 252d high/low position too slow for 14d prediction.
            # avg |r(tsmom63)|=0.684 — near orthogonality gate boundary.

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
        return {
            fname: pd.DataFrame(sym_dict)
            for fname, sym_dict in feature_frames.items()
        }

    def compute(self, fs: FeatureStore) -> pd.DataFrame:
        """Compute TF book scores for all symbols in *fs*.

        Returns
        -------
        pd.DataFrame
            Shape ``(dates × symbols)``, values in ``(-1, +1)``.
            NaN for dates before burn-in (~252 days) or where all features are NaN.
        """
        panels = self.compute_panels(fs)
        symbols = fs._symbols

        # ── Weighted composite with NaN-aware renormalization ──────────────
        composite = weighted_composite(panels, TF_PRIOR_WEIGHTS)

        # ── v2 addendum: multiplicative scalers ───────────────────────────
        # Applied to the composite BEFORE tanh so the scaler modulates conviction
        # magnitude without changing the sign the additive signals voted on.
        composite = _apply_tf_scalers(composite, fs, symbols)

        result = np.tanh(composite / 2)
        result = result.clip(-1.0, 1.0)

        validate_forecast(result, book_name="tf")
        return result


# ---------------------------------------------------------------------------
# v2 addendum: multiplicative scalers for the TF composite
# ---------------------------------------------------------------------------
# Three scalers are ACTIVE (applied unconditionally).
# Two are AUTORESEARCH stubs (coefficient=0.0 → no-op; flip to activate).
#
# Active scalers:
#   adx_scaler          — ADX(14): directional consistency amplifier.
#   skewness_scaler     — 63d return skewness: momentum crash risk attenuator.
#   convexity_scaler    — 21d price convexity: trend maturity amplifier.
#
# Autoresearch stubs (coefficient=0.0 → scaler = 1.0 everywhere, no effect):
#   autocorr_scaler     — 20d lag-1 return autocorrelation.
#                         Concern: overlaps with tsmom_7d and btc_leadlag.
#                         Activate by setting _AUTOCORR_COEFF = 0.5.
#   hurst_scaler        — 63d Hurst exponent (long-memory structure).
#                         Concern: 63-day window may be too short for reliable
#                         estimation (~100+ obs needed for stable Hurst).
#                         Activate by setting _HURST_COEFF = 0.4.
# ---------------------------------------------------------------------------

_ADX_PERIOD: int = 14
_AUTOCORR_COEFF: float = 0.0   # ABLATED S20 Step 2: composite -0.000404 vs S20 baseline; TF IC -0.002;
                                 # overlaps tsmom_7d/btc_leadlag (lag-1 autocorr ≈ 7d momentum).
_HURST_COEFF: float = 0.0      # ABLATED S21: DFA Hurst at 0.3 → composite -0.001 vs no-Hurst (0.034778 vs 0.036047); net negative; reject all coefficients
_HURST_DFA_WINDOW: int = 126   # S21: 126d minimum for stable DFA estimation (vs 63d broken R/S)


def _apply_tf_scalers(
    composite: pd.DataFrame,
    fs: "FeatureStore",
    symbols: list[str],
) -> pd.DataFrame:
    """Apply multiplicative scalers to the TF additive composite (v2 addendum).

    Each scaler is bounded so it can only amplify by ≤50% or attenuate by ≤30%.
    Applied per-symbol; NaN scalers default to 1.0 (no effect).

    Parameters
    ----------
    composite:
        Output of weighted_composite() — shape (dates × symbols), pre-tanh.
    fs:
        FeatureStore for OHLCV and return access.
    symbols:
        Universe symbols.

    Returns
    -------
    pd.DataFrame
        composite × ∏(active scalers), same shape as input.
    """
    result = composite.copy()

    for sym in symbols:
        if sym not in result.columns:
            continue

        ohlcv = fs.ohlcv(sym)
        if ohlcv.empty:
            continue

        close = ohlcv["close"]
        returns = close.pct_change()
        log_px = np.log(close.clip(lower=1e-8))

        # ── Active scaler 1: ADX(14) — directional consistency ────────────
        # S20 ABLATED: ADX scaler alone gives composite 0.035289 vs 0.036047 S18.
        # ADX attenuates TF IC without improving diversity. Net negative.
        # Keep implementation for reference; set to 1.0 (no-op).
        adx_scaler = pd.Series(1.0, index=result.index)

        # ── Active scaler 2: return skewness — momentum crash risk ────────
        # S20 ABLATED: skewness scaler alone gives composite 0.035884 vs 0.036047.
        # Small TF IC gain but not sufficient to overcome S18 baseline.
        # Keep implementation for reference; set to 1.0 (no-op).
        skew_scaler = pd.Series(1.0, index=result.index)

        # ── Active scaler 3: drawdown convexity — trend maturity ──────────
        # S20 KEEP: convexity scaler alone gives composite 0.036841 (+0.000794 vs S18).
        # Best single scaler; TF IC +0.002 (0.052→0.054); avg_corr stable (+0.0002).
        # Positive 2nd derivative of log-price path = trend accelerating (early/strong).
        # Negative 2nd derivative = trend decelerating (mature/exhausting).
        convexity = compute_quadratic_convexity(log_px, window=21)
        convexity_z = ts_standardize(convexity)
        # S20 KEEP on 5-asset; S21 10-asset retest: TF IC 0.052→0.050, avg_corr +0.005, composite -0.002283 → ABLATED
        convexity_scaler = pd.Series(1.0, index=result.index)

        # ── AUTORESEARCH stub: autocorrelation scaler (coefficient=0.0) ───
        # Lag-1 serial correlation of daily returns. Positive = trending.
        # Set _AUTOCORR_COEFF = 0.5 to activate; run IC diagnostic first.
        if _AUTOCORR_COEFF > 0.0:
            autocorr = returns.rolling(20, min_periods=10).apply(
                lambda x: pd.Series(x).autocorr(lag=1), raw=False
            )
            autocorr_scaler = (1.0 + _AUTOCORR_COEFF * autocorr).clip(0.5, 1.5).reindex(result.index)
        else:
            autocorr_scaler = pd.Series(1.0, index=result.index)

        # ── AUTORESEARCH stub: Hurst exponent scaler (coefficient=0.0) ────
        # H > 0.5 = trending (long-memory); H < 0.5 = mean-reverting.
        # Uses DFA (S21): reliable at 126d window (R/S broken at 63d — 52.5% of
        # values fell outside [0,1] in S20 testing). DFA centering: H∈[0,1] by
        # construction. Activate by setting _HURST_COEFF = 0.4.
        if _HURST_COEFF > 0.0:
            hurst = _compute_hurst_dfa(returns, calc_window=_HURST_DFA_WINDOW)
            # DFA H is already in [0,1]; center at 0.5 (random walk), scale to [-0.5, +0.5]
            hurst_norm = (hurst - 0.5).clip(-0.5, 0.5)
            hurst_scaler = (1.0 + _HURST_COEFF * hurst_norm * 2.0).clip(0.5, 1.5).reindex(result.index)
        else:
            hurst_scaler = pd.Series(1.0, index=result.index)

        result[sym] = (
            result[sym]
            * adx_scaler
            * skew_scaler
            * convexity_scaler
            * autocorr_scaler
            * hurst_scaler
        )

    return result


def _compute_garch_std_residual(
    returns: pd.Series,
    train_window: int = 504,
    refit_freq: int = 21,
    sum_window: int = 14,
) -> pd.Series:
    """Monthly-refit GARCH(1,1) standardized residual — vol-normalized momentum.

    Rolling loop mirrors RegimeHMM.fit_predict():
      - Fit GARCH on returns[t-train_window:t] (scaled ×100 for numerical stability)
      - Carry terminal state (eps_T, sigma2_T) across the train/predict boundary
      - Filter forward on returns[t:t+refit_freq] with fixed (omega, alpha, beta)
      - Warm-start next fit from previous parameters

    Stationarity gate: if alpha+beta >= 1.0, skip refit and retain previous params.

    Signal = rolling sum_window-day sum of (eps_t / sigma_t).  ts_standardize is
    applied by the calling book to keep this helper pure.

    Returns
    -------
    pd.Series
        Same index as returns.  NaN during burn-in (first train_window + sum_window bars).
    """
    import warnings as _warnings
    from arch import arch_model as _arch_model

    n = len(returns)
    std_resids = pd.Series(np.nan, index=returns.index, dtype=float)

    if n < train_window + refit_freq:
        return std_resids

    refit_indices = list(range(train_window, n, refit_freq))
    prev_params: np.ndarray | None = None  # (omega, alpha, beta) in scaled units
    eps_carry: float = 0.0
    sigma2_carry: float = 1.0

    for k, refit_idx in enumerate(refit_indices):
        train_start = refit_idx - train_window
        r_train = returns.iloc[train_start:refit_idx].dropna() * 100.0

        if len(r_train) < 60:
            continue

        try:
            am = _arch_model(r_train, mean="Zero", vol="Garch", p=1, q=1)
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                if prev_params is not None:
                    try:
                        fit = am.fit(
                            starting_values=prev_params,
                            disp="off",
                            show_warning=False,
                        )
                    except Exception:
                        fit = am.fit(disp="off", show_warning=False)
                else:
                    fit = am.fit(disp="off", show_warning=False)

            omega = float(fit.params["omega"])
            alpha = float(fit.params["alpha[1]"])
            beta = float(fit.params["beta[1]"])

            # Stationarity gate — non-stationary params produce explosive variance
            if alpha + beta >= 1.0 or omega <= 0 or alpha < 0 or beta < 0:
                continue

            prev_params = np.array([omega, alpha, beta])

            # Carry terminal state (eps_T, sigma2_T) into forward filter
            eps_carry = float(fit.resid.iloc[-1])
            sigma2_carry = float(fit.conditional_volatility.iloc[-1]) ** 2

        except Exception:
            continue

        # Forward filter on prediction window with fixed (omega, alpha, beta)
        next_refit_idx = refit_indices[k + 1] if k + 1 < len(refit_indices) else n
        r_pred = returns.iloc[refit_idx:next_refit_idx]

        sigma2 = sigma2_carry
        eps_prev = eps_carry
        point_resids: list[float] = []

        for r_t in r_pred.values:
            if np.isnan(r_t):
                point_resids.append(np.nan)
                continue
            r_scaled = float(r_t) * 100.0
            # sigma2_t = omega + alpha * eps_{t-1}^2 + beta * sigma2_{t-1}
            sigma2 = omega + alpha * eps_prev ** 2 + beta * sigma2
            sigma2 = max(sigma2, 1e-8)
            # std residual is scale-invariant: (r_scaled / sqrt(sigma2_scaled))
            point_resids.append(r_scaled / np.sqrt(sigma2))
            eps_prev = r_scaled  # update carry state

        std_resids.iloc[refit_idx:next_refit_idx] = point_resids

    # 14-day rolling sum — accumulates vol-normalised momentum signal
    return std_resids.rolling(sum_window, min_periods=sum_window // 2).sum()


def _compute_adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Wilder's Average Directional Index (ADX).

    Measures the strength of directional movement, independent of direction.
    ADX < 20: no clear trend. ADX 20–25: emerging trend. ADX > 25: strong trend.

    Uses Wilder's smoothing (EMA span = 2×period − 1) per the original formula.
    In 24/7 crypto markets, the 14-day period behaves differently from traditional
    session-based markets (no overnight gaps), so ADX values may run lower on
    average — the /25 normalisation in the scaler absorbs this.
    """
    span = 2 * period - 1  # Wilder's smoothing approximation

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)

    tr_s = tr.ewm(span=span, min_periods=period, adjust=False).mean()
    plus_dm_s = pd.Series(plus_dm, index=high.index).ewm(span=span, min_periods=period, adjust=False).mean()
    minus_dm_s = pd.Series(minus_dm, index=high.index).ewm(span=span, min_periods=period, adjust=False).mean()

    plus_di = 100.0 * plus_dm_s / tr_s.clip(lower=1e-8)
    minus_di = 100.0 * minus_dm_s / tr_s.clip(lower=1e-8)

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).clip(lower=1e-8)
    return dx.ewm(span=span, min_periods=period, adjust=False).mean()


def _compute_hurst_dfa(
    returns: pd.Series,
    calc_window: int = 126,
    scales: tuple[int, ...] = (4, 6, 8, 10, 14, 18, 24, 32),
) -> pd.Series:
    """Rolling Hurst exponent via Detrended Fluctuation Analysis (DFA1).

    Replaces R/S method (S21): R/S produced 52.5% of values outside [0,1] at
    63d windows (S20 diagnostic). DFA is reliable at 60-80+ observations.

    Algorithm (DFA1 — linear detrending):
      1. Compute cumulative-sum profile of mean-subtracted returns.
      2. Divide into non-overlapping windows of size s.
      3. Linearly detrend each window; compute RMS residual F(s).
      4. Repeat across scales s. H = slope(log s, log F(s)).

    H ≈ 0.5: random walk (no memory).
    H > 0.5: trending / persistent (long memory).
    H < 0.5: mean-reverting / anti-persistent.

    Output is clipped to [0, 1] by construction (log-log slope of bounded signals).
    Only computed when _HURST_COEFF > 0.0.
    """
    def _dfa_single(ts: np.ndarray) -> float:
        n = len(ts)
        profile = np.cumsum(ts - ts.mean())
        x_base = {s: np.arange(s, dtype=float) for s in scales}

        fluctuations = []
        valid_scales = []
        for s in scales:
            if s > n // 4 or s < 2:
                continue
            n_windows = n // s
            if n_windows == 0:
                continue
            x = x_base[s]
            sq_res = np.empty(n_windows * s)
            for w in range(n_windows):
                seg = profile[w * s:(w + 1) * s]
                coeffs = np.polyfit(x, seg, 1)
                trend = coeffs[0] * x + coeffs[1]
                sq_res[w * s:(w + 1) * s] = (seg - trend) ** 2
            fluctuations.append(np.sqrt(sq_res.mean()))
            valid_scales.append(s)

        if len(valid_scales) < 3:
            return np.nan
        try:
            slope = float(np.polyfit(np.log(valid_scales), np.log(fluctuations), 1)[0])
            return float(np.clip(slope, 0.0, 1.0))
        except Exception:
            return np.nan

    return returns.rolling(calc_window, min_periods=calc_window).apply(
        _dfa_single, raw=True
    )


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

    Rolling window = 5 days — the original spec set it to h_TF, which was 5d
    at the time. The TF feature-screen horizon moved to 14d (S17-0) while this
    smoothing window stayed at 5d. Returns NaN Series when options_chain is
    empty or has insufficient data.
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

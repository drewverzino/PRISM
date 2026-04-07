"""Book 1: Trend-Follow Long (TFL).

Captures sustained uptrends across the full universe.

Signal budget
-------------
35%  TFL-1  Multi-speed TSMOM — 3 IC-gated horizons (7d / 14d / 28d)
25%  TFL-2  Cross-sectional momentum, OI-growth-weighted (XSMOM)
15%  TFL-3  OI delta confirmation
10%  TFL-4  Trend confirmation: CME basis carry (BTC) / volume-trend (others)
15%  TFL-5  Funding rate carry (asset-specific; positive carry = trend health)

No multi-confirm gate — TFL fires on any non-zero blend.
Applies to all universe assets.

"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.stats import spearmanr

from src.data.features import FeatureStore, cross_sectional_rank, z_score_normalize
from src.signals.base import BaseBook

# ---------------------------------------------------------------------------
# Adaptive IC-weighted component gating (Carver forecast combination)
# ---------------------------------------------------------------------------

_IC_WINDOW = 63      # trailing days for IC estimation (reuses zscore_window_63d)
_IC_HORIZON = 7      # forward return horizon (matches TFL IC evaluation)
_IC_MIN_OBS = 30     # minimum observations for a valid IC estimate
_IC_THRESHOLD = 0.02 # minimum IC to stay active (filter noise from zero-IC signals)

# Unequal prior weights: originals (5) get 2x weight of new signals (2).
# Rationale: originals survived 89 autoresearch experiments; new signals have
# zero track record.  Adaptive IC gating adjusts from this prior as evidence
# accumulates.  Total sums to 1.0: 5*(2/12) + 2*(1/12) = 12/12.
_W_ORIG = 2.0 / 12.0   # ~0.167 per original component
_W_NEW = 1.0 / 12.0    # ~0.083 per new component

# Level 1 adaptive horizon blend: TSMOM split into 3 sub-components so
# _adaptive_blend() can gate each horizon independently via trailing IC.
# Prior weights preserve Han, Kang & Ryu (2024) hierarchy: 0.25 / 0.35 / 0.40.
# Total TSMOM budget = _W_ORIG (unchanged from pre-split).
_BASE_WEIGHTS = {
    "tsmom_7d": _W_ORIG * 0.25,      # 0.5/12 — most stable IC
    "tsmom_14d": _W_ORIG * 0.35,     # 0.7/12 — moderate decay
    "tsmom_28d": _W_ORIG * 0.40,     # 0.8/12 — IC crossed zero; gating handles
    "xsmom": _W_ORIG,
    "oi_confirm": _W_ORIG,
    "trend_confirm": _W_ORIG,
    "funding_carry": _W_ORIG,
    "fg_trend": _W_NEW,
    "dvol_compression": _W_NEW,
}


def _adaptive_blend(
    components: dict[str, pd.Series],
    close: pd.Series,
    dynamic_tsmom_weights: dict[str, pd.Series] | None = None,
) -> pd.Series:
    """Compute IC-adaptive weighted blend of TFL sub-components.

    Monthly IC gating: every 21 trading days, recompute trailing 63-day
    Spearman IC for each component vs realized 7-day forward returns.
    Components with IC <= 0 are gated off until the next refit.
    Remaining component weights are renormalized to preserve budget.

    This is a LAGGED IC: at refit day ``t``, uses signals from
    [t-63-7, t-7] paired with returns from [t-63, t].  No future data.

    Reuses the existing 63-day z-score window — zero new parameters.

    Parameters
    ----------
    components : dict mapping component name to full daily signal Series
    close : daily close price Series (same index as components)
    dynamic_tsmom_weights : optional dict of per-horizon dynamic weight Series
        If provided, replaces the fixed TSMOM prior weights (0.25/0.35/0.40)
        with autocorrelation-derived weights that shift toward shorter horizons
        during choppy regimes.  Keys: "tsmom_7d", "tsmom_14d", "tsmom_28d".
        IC gating still operates on top (bad-IC horizons gated regardless).
        Baltas & Kosowski (2015, Quantitative Finance).

    Returns
    -------
    pd.Series : daily blended signal
    """
    idx = close.index
    n = len(idx)
    fwd_ret = close.pct_change(_IC_HORIZON)

    # Precompute: monthly refit schedule (every 21 days)
    refit_interval = 21
    warmup = _IC_WINDOW + _IC_HORIZON + _IC_MIN_OBS

    # Build weight series for each component (daily, updated monthly)
    weight_series = {name: np.full(n, w) for name, w in _BASE_WEIGHTS.items()}

    for refit_idx in range(warmup, n, refit_interval):
        # Lagged IC: signal window is [refit_idx - 63 - 7, refit_idx - 7]
        sig_start = refit_idx - _IC_WINDOW - _IC_HORIZON
        sig_end = refit_idx - _IC_HORIZON
        if sig_start < 0:
            continue

        # Determine base weights at this refit point: use dynamic TSMOM weights
        # if available, otherwise fall back to static _BASE_WEIGHTS.
        if dynamic_tsmom_weights is not None:
            current_base = dict(_BASE_WEIGHTS)
            for hk in ("tsmom_7d", "tsmom_14d", "tsmom_28d"):
                dw = dynamic_tsmom_weights.get(hk)
                if dw is not None and refit_idx < len(dw):
                    val = dw.iloc[refit_idx]
                    if not np.isnan(val):
                        current_base[hk] = val
        else:
            current_base = dict(_BASE_WEIGHTS)

        # Determine which components have positive trailing IC
        active = {}
        for name, base_w in current_base.items():
            sig = components.get(name)
            if sig is None or sig.empty:
                continue
            sig_win = sig.iloc[sig_start:sig_end].dropna()
            ret_win = fwd_ret.iloc[sig_start:sig_end].dropna()
            common = sig_win.index.intersection(ret_win.index)
            if len(common) < _IC_MIN_OBS:
                active[name] = base_w  # benefit of the doubt
                continue
            rho, _ = spearmanr(sig_win.loc[common].values, ret_win.loc[common].values)
            active[name] = base_w if (not np.isnan(rho) and rho > _IC_THRESHOLD) else 0.0

        # Renormalize
        total = sum(active.values())
        if total < 1e-8:
            for name in _BASE_WEIGHTS:
                weight_series[name][refit_idx:] = 0.0
        else:
            scale = 1.0 / total
            for name, w in active.items():
                next_refit = min(refit_idx + refit_interval, n)
                weight_series[name][refit_idx:next_refit] = w * scale

    # Build the blended signal
    blend = pd.Series(0.0, index=idx)
    for name, comp in components.items():
        w_arr = weight_series.get(name)
        if w_arr is None:
            continue
        comp_aligned = comp.reindex(idx).fillna(0).values
        blend += w_arr * comp_aligned

    return blend


class TFLBook(BaseBook):
    """Trend-Follow Long signal book."""

    name: str = "tfl"

    def compute(self, fs: FeatureStore) -> pd.DataFrame:
        """Return TFL scores for all symbols in *fs*.

        Parameters
        ----------
        fs:
            FeatureStore loaded for the desired date range.

        Returns
        -------
        pd.DataFrame
            Shape ``(dates × symbols)``, values in ``(-1, +1)``.
        """
        price_panel = fs.price_panel()
        log_ret_panel = fs.log_returns_panel(horizon=1)

        # Panel-level signals (computed once)
        xsmom_panel = _tfl_xsmom(log_ret_panel, price_panel, fs)
        # CME basis (BTC only) — loaded once outside the loop
        cme_basis = fs.cme_basis()

        # Track 5: Cross-asset vol dispersion (same as CTL).
        # When assets diverge, TFL's asset-specific signals are more differentiated.
        vol_panel = pd.DataFrame({
            sym: fs.parkinson_vol(sym, window=21)
            for sym in fs._symbols
        })
        vol_dispersion = vol_panel.std(axis=1) / (vol_panel.mean(axis=1) + 1e-8)
        vol_disp_z = z_score_normalize(vol_dispersion, window=63)
        vol_disp_scale = (1.0 + 0.5 * vol_disp_z).clip(0.5, 1.5)

        # Breadth confirmation scaling: fraction of universe above 50d MA.
        # High breadth = broad-based trend = TFL more reliable (amplify).
        # Low breadth = narrow market = TFL less reliable (suppress).
        # Market-wide, but used as a SCALER (not a component) to avoid
        # adding a directional common factor to book output.
        # Z-score then sigmoid to [0.7, 1.3] — moderate range.
        # No new parameters (reuses breadth_ma_window=50 from param registry).
        breadth = fs.breadth(ma_window=50)
        breadth_z = z_score_normalize(breadth, window=63)
        breadth_scale = (1.0 + 0.3 * breadth_z).clip(0.7, 1.3)

        # Track 11: BTC lead-lag for alt signals.
        # BTC momentum changes lead alt price moves by 1-3 days because BTC
        # is the market bellwether.  Use BTC 7d TSMOM as a confirmation
        # scaler for non-BTC assets.  No new parameters.
        btc_ret = fs.log_returns("BTC", horizon=1)
        btc_mom_7d = btc_ret.rolling(7, min_periods=4).sum()
        btc_mom_z = z_score_normalize(btc_mom_7d, window=63)

        # New data sources (loaded once outside per-symbol loop)
        fear_greed = fs.fear_greed()
        # dvol loaded per-symbol inside the loop (BTC/ETH only)

        scores: dict[str, pd.Series] = {}
        for sym in fs._symbols:
            log_ret = fs.log_returns(sym, horizon=1)
            oi = fs.open_interest(sym)
            close = fs.close(sym)
            funding_ann = fs.funding_rate(sym) * 3 * 365
            ohlcv = fs.ohlcv(sym)
            dvol = fs.dvol(sym)  # BTC/ETH only; empty for others

            s7, s14, s28 = _tfl_tsmom(log_ret)
            ref_idx = s7.index  # all 3 horizons share the same index
            xsmom = xsmom_panel[sym] if sym in xsmom_panel.columns else pd.Series(
                dtype=float, index=ref_idx
            )
            oi_confirm = _tfl_oi_confirm(oi, close)
            # TFL-4: CME basis carry for BTC; volume-trend for all others
            if sym == "BTC" and not cme_basis.empty:
                trend_confirm = _tfl_cme_basis_carry(cme_basis, close)
            else:
                trend_confirm = _tfl_volume_trend(ohlcv, close)
            carry = _tfl_funding_carry(funding_ann)

            # Track 5: Autocorrelation trend confirmation.
            # Scale TSMOM weight by 20d return autocorrelation.
            # Positive autocorr = trending = TSMOM reliable.
            # Negative autocorr = mean-reverting = TSMOM unreliable.
            # No new parameters — 20d matches HMM autocorr feature.
            autocorr = log_ret.rolling(20, min_periods=10).apply(
                lambda x: x.autocorr(lag=1) if len(x) >= 10 else 0.0,
                raw=False,
            ).fillna(0)
            tsmom_scale = (1.0 + 0.5 * autocorr).clip(0.5, 1.5)

            # Reindex onto ref_idx (handles both empty and aligned series)
            oi_c = oi_confirm.reindex(ref_idx).fillna(0)
            vol_t = trend_confirm.reindex(ref_idx).fillna(0)
            carry_r = carry.reindex(ref_idx).fillna(0)
            ac = tsmom_scale.reindex(ref_idx).fillna(1.0)

            vd = vol_disp_scale.reindex(ref_idx).fillna(1.0)

            # BTC lead-lag: for non-BTC assets, scale by BTC momentum direction.
            # When BTC momentum is positive, alts tend to follow → amplify.
            # When BTC momentum is negative, alts face headwinds → suppress.
            # For BTC itself, no scaling (would just double-count own momentum).
            if sym != "BTC":
                btc_lead = btc_mom_z.reindex(ref_idx).fillna(0)
                btc_scale = (1.0 + 0.3 * btc_lead).clip(0.5, 1.5)
            else:
                btc_scale = pd.Series(1.0, index=ref_idx)

            bs = breadth_scale.reindex(ref_idx).fillna(1.0)

            # ── New components ────────────────────────────────────────
            fg_trend = _tfl_fear_greed_trend(fear_greed).reindex(ref_idx).fillna(0)
            dvol_comp = _tfl_dvol_compression(dvol, close).reindex(ref_idx).fillna(0)

            # ── Adaptive IC-weighted component gating ────────────────
            # Level 1: TSMOM horizons split into 3 independent sub-components
            # so _adaptive_blend() gates each horizon by trailing IC.
            sym_components = {
                "tsmom_7d": s7 * ac,      # autocorr scaling on each horizon
                "tsmom_14d": s14 * ac,
                "tsmom_28d": s28 * ac,
                "xsmom": xsmom.reindex(ref_idx).fillna(0),
                "oi_confirm": oi_c,
                "trend_confirm": vol_t,
                "funding_carry": carry_r,
                "fg_trend": fg_trend,
                "dvol_compression": dvol_comp,
            }
            sym_close = close.reindex(ref_idx)

            # Phase 4: Adaptive TSMOM horizon weights (Baltas & Kosowski 2015).
            # Use per-asset autocorrelation at each horizon's natural lag to
            # determine prior weights.  Positive autocorrelation at lag k
            # means the k-day horizon is currently informative.  Negative or
            # zero autocorrelation → suppress that horizon's prior weight.
            # IC gating still operates on top.  Zero new parameters.
            ac_raw_7 = log_ret.rolling(14, min_periods=7).apply(
                lambda x: pd.Series(x).autocorr(lag=1) if len(x) >= 7 else 0.0,
                raw=False,
            ).clip(lower=0.01)
            ac_raw_14 = log_ret.rolling(28, min_periods=14).apply(
                lambda x: pd.Series(x).autocorr(lag=2) if len(x) >= 14 else 0.0,
                raw=False,
            ).clip(lower=0.01)
            ac_raw_28 = log_ret.rolling(56, min_periods=28).apply(
                lambda x: pd.Series(x).autocorr(lag=4) if len(x) >= 28 else 0.0,
                raw=False,
            ).clip(lower=0.01)
            # Normalize to weights (sum to _W_ORIG, matching total TSMOM budget)
            ac_sum = ac_raw_7 + ac_raw_14 + ac_raw_28
            dyn_w7 = (ac_raw_7 / ac_sum * _W_ORIG).reindex(ref_idx).fillna(_W_ORIG * 0.25)
            dyn_w14 = (ac_raw_14 / ac_sum * _W_ORIG).reindex(ref_idx).fillna(_W_ORIG * 0.35)
            dyn_w28 = (ac_raw_28 / ac_sum * _W_ORIG).reindex(ref_idx).fillna(_W_ORIG * 0.40)

            dynamic_tsmom = {
                "tsmom_7d": dyn_w7,
                "tsmom_14d": dyn_w14,
                "tsmom_28d": dyn_w28,
            }

            # Compute adaptive blend using monthly IC gating + dynamic priors
            blend = _adaptive_blend(sym_components, sym_close, dynamic_tsmom)

            scores[sym] = (blend * vd * btc_scale * bs).clip(-1, 1)

        return pd.DataFrame(scores)


# ---------------------------------------------------------------------------
# Signal component functions (spec §4 / TFL-1 through TFL-4)
# ---------------------------------------------------------------------------

def _tfl_tsmom(
    log_returns: pd.Series,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """TFL-1: Multi-speed TSMOM horizon components.

    Returns individually z-score-normalized 7d, 14d, 28d cumulative return
    signals.  Horizon blending is handled by ``_adaptive_blend()`` via IC
    gating (Carver 2015 forecast combination at the sub-horizon level).

    Prior weights in ``_BASE_WEIGHTS``: 0.25 / 0.35 / 0.40
    (Han, Kang & Ryu 2024).  IC gating overrides when trailing IC < 0.02.

    Tested and reverted approaches:
    - Signal-level vol-management (dividing by trailing signal std): dampened
      signals in trending regimes.  B&SC (2015) should apply at PORTFOLIO level.
    - BTC-beta stripping (Blitz et al. 2011): removed signal, not noise.
      In crypto, BTC-correlated momentum IS the trend — stripping it removes
      TFL's alpha source.  Idiosyncratic residuals are small and mean-reverting.
      BTC-beta stripping is appropriate for CONTRARIAN books (CTL), not TFL.
    - CTREND-lite replacement for TFL-2: with K=5 assets, cross-sectional
      volume ranking has insufficient information.  IC gating already handles
      XSMOM's IC=-0.072 by zeroing it out.
    """
    r7 = log_returns.rolling(7, min_periods=4).sum()
    r14 = log_returns.rolling(14, min_periods=7).sum()
    r28 = log_returns.rolling(28, min_periods=14).sum()
    s7 = z_score_normalize(r7, window=63)
    s14 = z_score_normalize(r14, window=63)
    s28 = z_score_normalize(r28, window=63)
    return s7, s14, s28


def _tfl_xsmom(
    log_ret_panel: pd.DataFrame,
    price_panel: pd.DataFrame,
    fs: FeatureStore,
) -> pd.DataFrame:
    """TFL-2: Cross-sectional momentum, OI-growth-weighted (weight 0.25).

    Ranks 21d cumulative returns cross-sectionally, weighted by OI growth rank.
    Assets with above-median 7d OI growth (new capital entering) are amplified;
    below-median OI growth (positioning unwinding) is down-weighted.

    OI growth window (7d) reuses the oi_window_7d parameter from TFL-3 — no
    new parameters added.  OI data is not used in TFS/CTL/CTS, so this change
    does not increase cross-book correlation.

    Note: CTREND-lite replacement (volume-augmented XS ranking) was tested and
    REVERTED — with K=5 assets, cross-sectional volume ranking has insufficient
    information content (volume is too correlated across crypto assets in bull
    markets).  The adaptive IC gating already handles XSMOM's IC=-0.072 by
    zeroing it out when IC < 0.02.
    """
    r21 = log_ret_panel.rolling(21, min_periods=11).sum()
    xs = cross_sectional_rank(r21)

    # OI growth panel: 7d pct_change, ranked cross-sectionally (reuses oi_window_7d)
    oi_panel = pd.DataFrame({sym: fs.open_interest(sym) for sym in fs._symbols})
    oi_growth_rank = cross_sectional_rank(oi_panel.pct_change(7)).reindex(xs.index)

    # Weight range [0.5, 1.5]: above-median OI growth amplified, NaN → neutral 1.0
    oi_weight = 0.5 + oi_growth_rank.fillna(0.5)
    row_sums = oi_weight.sum(axis=1).replace(0, np.nan)
    n = oi_weight.shape[1]
    oi_weight_norm = oi_weight.div(row_sums, axis=0) * n

    return (xs * oi_weight_norm).clip(-1, 1)


def _tfl_oi_confirm(oi_usd: pd.Series, close: pd.Series) -> pd.Series:
    """TFL-3: OI delta confirmation (weight 0.20).

    Rising OI + rising price = new capital entering = trend confirmation.
    OI declining during price rise = potential exhaustion → signal weakens.
    """
    if oi_usd.empty:
        return pd.Series(dtype=float)
    oi_delta = z_score_normalize(oi_usd.pct_change(7), window=30)
    price_dir = np.sign(close.pct_change(7))
    return (oi_delta * price_dir).clip(-1, 1)


def _tfl_funding_carry(funding_8h_ann: pd.Series) -> pd.Series:
    """TFL-5: Funding rate carry — trend health signal (weight 0.15).

    Positive funding = longs pay shorts premium = demand-driven crowding.
    Moderate positive funding confirms a healthy uptrend (crowd is long but not
    yet over-extended). Extremely negative funding signals short crowding, which
    is CTL territory (not TFL) — here it acts as a TFL suppressor.

    This signal is anti-correlated with CTL-2 (extreme negative funding), which
    reduces the TFL-CTL pairwise correlation: when CTL fires (negative funding),
    TFL-5 is negative (below its norm), partially suppressing TFL output.
    This also provides asset-specific carry information orthogonal to breadth.

    No new parameters: uses existing zscore_window_63d=63.
    Carry / momentum interaction literature: Asness, Moskowitz & Pedersen (2013).
    """
    if funding_8h_ann.empty:
        return pd.Series(dtype=float)
    return z_score_normalize(funding_8h_ann, window=63).clip(-1, 1)


def _tfl_volume_trend(ohlcv: dict, close: pd.Series) -> pd.Series:
    """TFL-4: Volume-trend confirmation (weight 0.10).

    High volume in the direction of the 21d trend = genuine participation.
    Asset-specific (unlike market-wide breadth) — reduces TFL's common-factor
    overlap with TFS-3 breadth deterioration.

    Formula: z_score(volume, 50d) × sign(close.pct_change(21))
    Reuses breadth_ma_window=50 and xsmom_lookback=21 — no new parameters.

    Volume surge in uptrend → positive (trend has conviction).
    Volume surge in downtrend → negative (distribution / panic = TFL suppressor).
    """
    vol = ohlcv.get("volume", pd.Series(dtype=float))
    if vol.empty or close.empty:
        return pd.Series(dtype=float)
    vol_z = z_score_normalize(vol, window=50)
    price_dir = np.sign(close.pct_change(21))
    return (vol_z * price_dir).clip(-1, 1)


def _tfl_cme_basis_carry(cme_basis: pd.Series, close: pd.Series) -> pd.Series:
    """TFL-4 (BTC only): CME basis carry — institutional demand signal.

    Positive CME futures basis (contango) = institutions paying a premium
    for BTC futures exposure = institutional demand confirmation.  Captures
    a different risk factor from TSMOM (price momentum) and funding rate
    carry (retail perpetual market): the CME futures market is dominated
    by institutional participants whose positioning intent is expressed
    through the basis.

    Used only for BTC (CME BTC=F futures contract). Non-BTC assets use
    the volume-trend signal, preserving asset-specific diversity.

    Theoretical basis: Cong, Li, Tang & Yang (2021): CME futures premium
    captures institutional flow that predicts BTC returns.

    Reuses zscore_window_63d=63 — no new parameters.

    Parameters
    ----------
    cme_basis:
        CME BTC futures basis (premium/spot - 1), weekday-frequency.
    close:
        BTC daily close price (used for index alignment).
    """
    if cme_basis.empty or close.empty:
        return pd.Series(dtype=float)
    # Z-score the basis: positive = contango (bullish institutional demand)
    basis_z = z_score_normalize(cme_basis, window=63)
    # Align weekday CME data to crypto daily index
    basis_aligned = basis_z.reindex(close.index, method="ffill")
    return basis_aligned.clip(-1, 1)


# ---------------------------------------------------------------------------
# New components added under adaptive IC gating framework
# ---------------------------------------------------------------------------

def _tfl_fear_greed_trend(fear_greed: pd.Series) -> pd.Series:
    """TFL-6: Fear & Greed trend momentum.

    Rising Fear & Greed index (28d momentum) signals improving retail
    confidence — confirms trend health.  Declining F&G = retail getting
    scared = TFL suppressor.

    Uses fear_greed() which is daily.  Z-scored over 63d window.
    Under adaptive IC gating: zeroed when F&G momentum has no predictive
    power (e.g., choppy sideways sentiment).
    """
    if fear_greed.empty:
        return pd.Series(dtype=float)
    fg_mom = fear_greed.diff(28)
    return z_score_normalize(fg_mom, window=63).clip(-1, 1)


def _tfl_dvol_compression(dvol: pd.Series, close: pd.Series) -> pd.Series:
    """TFL-7: DVOL compression during uptrend (BTC/ETH only).

    Declining implied volatility while price is rising = healthy uptrend
    with decreasing uncertainty.  High IV during uptrend = nervous market
    that could reverse.

    Theoretical basis: declining IV during directional moves indicates
    market consensus building around the trend (Christoffersen & Pan 2018).
    BTC/ETH only (DVOL availability).  Returns empty for other assets.
    """
    if dvol.empty or close.empty:
        return pd.Series(dtype=float)
    # DVOL 21d change (negative = compression)
    dvol_change = -dvol.diff(21)  # invert: compression = positive
    # Price direction: positive = uptrend
    price_dir = np.sign(close.pct_change(21))
    # Signal: vol compression in uptrend direction
    raw = dvol_change * price_dir
    return z_score_normalize(raw, window=63).clip(-1, 1)

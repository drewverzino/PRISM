"""Book 2: Trend-Follow Short (TFS).

Captures sustained downtrends. Short-side momentum earns significantly
less than long-side in crypto (Dobrynskaya 2021), so TFS receives 50%
of the capital budget allocated to TFL.

Signal components (adaptive IC-weighted — equal base weights, gated monthly)
---------------------------------------------------------------------------
TFS-1  Short-term negative momentum (7d only, faster response)
TFS-2  Funding decline from elevated levels
TFS-3  Asset-specific price-vs-63d-MA deviation (clipped to short)
TFS-4  DXY momentum (dollar strength as macro risk-off)
TFS-5  Google Trends search interest decline (retail abandonment)
TFS-6  Fear & Greed sentiment deterioration (confidence collapse)

Component weights are equal (1/6 each) at baseline. Monthly IC gating
(trailing 63-day Spearman IC vs 3-day forward returns) zeros out
components with non-positive IC and renormalizes the remainder.

Multi-confirm gate (hard constraint on CORE 4 only, not a parameter)
--------------------------------------------------------------------
4/4 core agree → full strength
3/4 core agree → 50% size
≤2/4 core agree → 0 (no position)

TFS-5 and TFS-6 contribute to the blended signal value but do NOT
participate in the multi-confirm count.

Applies to BTC, ETH, SOL, LINK (CFM nano perps).
AVAX excluded pending funding rate data backfill.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.data.features import FeatureStore, z_score_normalize
from src.signals.base import BaseBook
from src.signals.books.tfl import _tfl_tsmom

# Signals are "active" (pointing short) when value < this threshold.
# Allows a tiny tolerance around zero.
_ACTIVE_THRESHOLD: float = -1e-6

# Assets this book applies to (CFM nano perps available)
_TFS_SYMBOLS: frozenset[str] = frozenset({"BTC", "ETH", "SOL", "LINK"})


# ---------------------------------------------------------------------------
# Adaptive IC-weighted component gating (Carver forecast combination)
# ---------------------------------------------------------------------------

_IC_WINDOW = 63      # trailing days for IC estimation (reuses zscore_window_63d)
_IC_HORIZON = 3      # forward return horizon (matches TFS IC evaluation)
_IC_MIN_OBS = 30     # minimum observations for a valid IC estimate
_IC_THRESHOLD = 0.02 # minimum IC to stay active (filter noise from zero-IC signals)

# Unequal prior weights: originals (4) get 2x weight of new signals (2).
_W_ORIG = 2.0 / 10.0   # ~0.20 per original
_W_NEW = 1.0 / 10.0    # ~0.10 per new

_BASE_WEIGHTS = {
    "neg_tsmom": _W_ORIG,
    "funding_decline": _W_ORIG,
    "price_vs_ma": _W_ORIG,
    "dxy_momentum": _W_ORIG,
    "gt_decline": _W_NEW,
    "fg_decline": _W_NEW,
}


def _adaptive_blend(
    components: dict[str, pd.Series],
    close: pd.Series,
) -> pd.Series:
    """Compute IC-adaptive weighted blend of TFS sub-components.

    Monthly IC gating: every 21 trading days, recompute trailing 63-day
    Spearman IC for each component vs realized 3-day forward returns.
    Components with IC <= 0 are gated off until the next refit.
    Remaining component weights are renormalized to preserve budget.

    This is a LAGGED IC: at refit day ``t``, uses signals from
    [t-63-3, t-3] paired with returns from [t-63, t].  No future data.

    For TFS the IC horizon is 3 days (not 7 like TFL) because the short
    book targets faster momentum reversals.

    Reuses the existing 63-day z-score window -- zero new parameters.

    Parameters
    ----------
    components : dict mapping component name to full daily signal Series
    close : daily close price Series (same index as components)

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
        # Lagged IC: signal window is [refit_idx - 63 - 3, refit_idx - 3]
        sig_start = refit_idx - _IC_WINDOW - _IC_HORIZON
        sig_end = refit_idx - _IC_HORIZON
        if sig_start < 0:
            continue

        # Determine which components have positive trailing IC
        active = {}
        for name, base_w in _BASE_WEIGHTS.items():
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


class TFSBook(BaseBook):
    """Trend-Follow Short signal book."""

    name: str = "tfs"

    def compute(self, fs: FeatureStore) -> pd.DataFrame:
        """Return TFS scores for eligible assets (BTC, ETH, SOL, LINK).

        Assets not in ``_TFS_SYMBOLS`` are returned as all-NaN columns.

        Parameters
        ----------
        fs:
            FeatureStore loaded for the desired date range.

        Returns
        -------
        pd.DataFrame
            Shape ``(dates × symbols)``, values in ``(-1, 0]`` for
            eligible assets.  All NaN for ineligible assets.
        """
        # DXY is market-wide — load once outside the loop
        dxy = fs.dxy()

        # Market-wide sentiment sources — load once outside the loop
        google_trends = fs.google_trends()
        fear_greed = fs.fear_greed()

        # Track 5: Cross-asset vol dispersion (same metric as TFL/CTL).
        vol_panel = pd.DataFrame({
            sym: fs.parkinson_vol(sym, window=21)
            for sym in fs._symbols
        })
        vol_dispersion = vol_panel.std(axis=1) / (vol_panel.mean(axis=1) + 1e-8)
        vol_disp_z = z_score_normalize(vol_dispersion, window=63)
        vol_disp_scale = (1.0 + 0.5 * vol_disp_z).clip(0.5, 1.5)

        scores: dict[str, pd.Series] = {}
        for sym in fs._symbols:
            if sym not in _TFS_SYMBOLS:
                close = fs.close(sym)
                scores[sym] = pd.Series(np.nan, index=close.index)
                continue

            log_ret = fs.log_returns(sym, horizon=1)
            funding_ann = fs.funding_rate(sym) * 3 * 365
            close = fs.close(sym)

            # Core 4 components (participate in multi-confirm gate)
            s1 = _tfs_tsmom(log_ret)
            s2 = _tfs_funding_decline(funding_ann)
            s3 = _tfs_price_vs_ma(close)
            s4 = _tfs_dxy_momentum(dxy, close)

            # New components (do NOT participate in multi-confirm gate)
            # Google Trends: forward-fill weekly to daily index
            gt_daily = google_trends.reindex(close.index).ffill()
            s5 = _tfs_google_trends_decline(gt_daily)
            s6 = _tfs_fear_greed_decline(fear_greed.reindex(close.index).ffill())

            # Multi-confirm scaling on CORE 4 only: count signals pointing
            # short (< threshold). New components (s5, s6) do NOT count.
            core = pd.DataFrame({"s1": s1, "s2": s2, "s3": s3, "s4": s4})
            n_active = (core < _ACTIVE_THRESHOLD).sum(axis=1)
            gate_scale = n_active.map({4: 1.0, 3: 0.5, 2: 0.0, 1: 0.0, 0: 0.0})

            # Build component dict for adaptive IC-weighted blending
            sym_components = {
                "neg_tsmom": s1,
                "funding_decline": s2,
                "price_vs_ma": s3,
                "dxy_momentum": s4.reindex(s1.index).fillna(0),
                "gt_decline": s5.reindex(s1.index).fillna(0),
                "fg_decline": s6.reindex(s1.index).fillna(0),
            }
            sym_close = close.reindex(s1.index)

            # Adaptive IC-weighted blend (replaces fixed-weight sum)
            blend = _adaptive_blend(sym_components, sym_close)
            blend = pd.Series(blend, index=s1.index).clip(-1, 0)

            vd = vol_disp_scale.reindex(blend.index).fillna(1.0)

            # Mean-reversion autocorrelation scaling (same pattern as CTS).
            # TFS fires at trend breaks — negative autocorr = mean-reverting
            # = trend breaks are genuine, not noise. Positive autocorr =
            # trending = trend breaks are temporary pullbacks (suppress).
            # No new parameters — reuses 20d from TFL/CTS/HMM.
            autocorr = log_ret.rolling(20, min_periods=10).apply(
                lambda x: x.autocorr(lag=1) if len(x) >= 10 else 0.0,
                raw=False,
            ).fillna(0)
            tfs_regime_scale = (1.0 - 0.5 * autocorr).clip(0.5, 1.5)
            rs = tfs_regime_scale.reindex(blend.index).fillna(1.0)

            scores[sym] = (blend * gate_scale * vd * rs).clip(-1, 0)

        return pd.DataFrame(scores)


# ---------------------------------------------------------------------------
# Signal component functions (spec §4 / TFS-1 through TFS-3)
# ---------------------------------------------------------------------------

def _tfs_tsmom(log_returns: pd.Series) -> pd.Series:
    """TFS-1: Momentum reversal — positive→negative transition (weight 0.35).

    CHANGED: Apply reversal gating. Instead of "momentum is negative"
    (persistent during bear markets), fires when 7d momentum has just
    turned negative from positive — the actual trend break.

    Uses 7d cumulative return z-scored, gated by 14d return being positive
    (market was recently trending up). The combination captures the
    TRANSITION from uptrend to downtrend, which is more event-driven and
    better timed than persistent negative momentum.

    This also temporally separates TFS-1 from TFL-1 more effectively:
    TFL fires throughout uptrends, TFS fires at the exact moment the
    trend breaks — reducing TFL-TFS pairwise correlation.

    Reuses tsmom_7d_weight (7d), tfs_funding_window (14d), and
    zscore_window_63d — no new params.
    """
    r7 = log_returns.rolling(7, min_periods=4).sum()
    mom_z = z_score_normalize(r7, window=63)
    # Gate: 7d momentum negative AND 14d momentum was positive
    # This captures the transition, not the steady-state
    r14 = log_returns.rolling(14, min_periods=7).sum()
    short_neg = (mom_z < 0).astype(float)
    medium_was_pos = (r14 > 0).astype(float)
    # Transition: short-term turned negative but medium-term still positive
    transition = short_neg * medium_was_pos
    # Scale by momentum magnitude (more negative = stronger short)
    raw = transition * (-mom_z).clip(lower=0)
    return (-z_score_normalize(raw, window=63)).clip(-1, 0)


def _tfs_funding_decline(funding_8h_ann: pd.Series) -> pd.Series:
    """TFS-2: Funding decline from elevated levels (weight 0.30).

    Funding declining from above 20% APR = crowded longs unwinding.
    Elevated AND falling funding confirms distribution (short setup).

    Parameters
    ----------
    funding_8h_ann:
        Daily funding rate annualized (rate × 3 × 365).
    """
    if funding_8h_ann.empty:
        return pd.Series(dtype=float)
    level = z_score_normalize(funding_8h_ann, window=30)
    momentum = z_score_normalize(funding_8h_ann.diff(7), window=30)
    # Positive when level is elevated AND momentum is negative (declining)
    signal = level * (-momentum)
    return (-signal).clip(-1, 0)  # invert: high-and-falling = negative


def _tfs_price_vs_ma(close: pd.Series) -> pd.Series:
    """TFS-3: Asset-specific price-vs-63d-MA deviation (weight 0.30).

    Normalized price deviation below the 63d MA = specific asset in a sustained
    downtrend. Asset-specific (unlike market-wide breadth) — BTC and ETH can
    diverge, allowing position-level differentiation within the short book.

    Fires only when negative (price below MA = short direction), maintaining
    the 3/3 multi-confirm gate semantics.

    Reuses zscore_window_63d=63 — no new parameters.
    """
    if close.empty:
        return pd.Series(dtype=float)
    ma_63 = close.rolling(63, min_periods=32).mean()
    dev = z_score_normalize(close - ma_63, window=63)
    return dev.clip(upper=0)


def _tfs_dxy_momentum(dxy: pd.Series, close: pd.Series) -> pd.Series:
    """TFS-4: DXY momentum as macro risk-off confirmation (weight 0.15).

    Rising USD (strengthening dollar) compresses global risk budgets and
    reduces capital flows to crypto. DXY momentum captures a genuinely
    different risk factor than crypto-native signals (funding, TSMOM,
    price-MA).

    Signal: z-score of 14-day DXY return, clipped to short direction.
    Fires when: dollar is strengthening (positive DXY momentum) →
    negative (short) signal for crypto.

    DXY is a market-wide factor, but the per-asset crypto-decline gate
    provides differentiation (each asset must independently be declining).

    Gated by crypto also declining (3d return < 0) to avoid firing during
    dollar-only moves that don't affect crypto.

    Theoretical basis: Borri (2019): crypto returns have significant
    negative beta to USD strength.

    Reuses tfs_funding_window=14 for DXY momentum lookback and
    zscore_window_63d=63 for normalization — no new parameters.

    Parameters
    ----------
    dxy:
        DXY close (US Dollar Index proxy via UUP ETF). Weekday-frequency.
    close:
        Daily close of the crypto asset.
    """
    if dxy.empty or close.empty:
        return pd.Series(dtype=float)
    # DXY 14-day return, z-scored: positive when dollar is strengthening
    dxy_ret = dxy.pct_change(14)
    dxy_z = z_score_normalize(dxy_ret, window=63)
    # Gate: crypto must also be declining (not just dollar rising)
    crypto_decline = (close.pct_change(3) < 0).astype(float)
    # Align DXY (weekday) to crypto (daily) — ffill for weekends
    dxy_aligned = dxy_z.reindex(close.index, method="ffill")
    # Positive DXY momentum + crypto declining → negative (short) signal
    raw = dxy_aligned * crypto_decline
    return (-raw).clip(-1, 0)


def _tfs_google_trends_decline(google_trends_svi: pd.Series) -> pd.Series:
    """TFS-5: Google Trends search interest decline.

    Declining Bitcoin search interest signals retail abandonment — confirms
    trend exhaustion.  4-week momentum of weekly SVI, inverted and z-scored.
    Uses ``google_trends()`` which is weekly; caller must forward-fill to
    daily before passing to this function.

    No new parameters: reuses 4-week momentum (same cadence as pytrends
    weekly resolution) and z-score window of 26 weeks for weekly data.
    """
    if google_trends_svi.empty:
        return pd.Series(dtype=float)
    # 4-week momentum (SVI is weekly ffilled to daily, so pct_change(28)
    # captures ~4 weeks of daily data)
    svi_mom = google_trends_svi.pct_change(28)
    # Invert: declining SVI = positive TFS signal (confirms short)
    inverted = -svi_mom
    return z_score_normalize(inverted, window=63).clip(-1, 0)


def _tfs_fear_greed_decline(fear_greed: pd.Series) -> pd.Series:
    """TFS-6: Fear & Greed sentiment deterioration.

    Declining F&G from elevated levels signals confidence collapsing.
    28-day change, inverted and z-scored.  Gated: only fires when F&G
    was recently above 50 (declining FROM optimism, not already in fear).

    No new parameters: reuses 28d diff (same as CTS decay window) and
    63d z-score window.
    """
    if fear_greed.empty:
        return pd.Series(dtype=float)
    fg_change = fear_greed.diff(28)
    # Gate: only count declines from elevated levels
    was_elevated = fear_greed.rolling(28).max() > 50
    gated = fg_change.where(was_elevated, 0)
    # Invert: declining F&G = positive TFS signal (confirms short)
    inverted = -gated
    return z_score_normalize(inverted, window=63).clip(-1, 0)

"""Book 3: Contrarian Long (CTL).

Identifies capitulation / extreme undervaluation events to go long
against the prevailing trend. Fires infrequently (10-20% of weeks)
but with high conviction when conditions align.

Signal components (adaptive IC-weighted blend, equal base weights)
------------------------------------------------------------------
CTL-1  MVRV recovery from undervaluation   (BTC/ETH only)
CTL-2  Extreme negative funding (crowded shorts)
CTL-3  Post-liquidation-cascade mean reversion
CTL-4  VIX-spike risk-off fear              (BTC/ETH only)
CTL-5  Fear & Greed extreme low + recovery  (all assets)
CTL-6  DVOL spike recovery                  (BTC/ETH only)

Weights are 1/N equal across active components, with monthly IC gating:
components with non-positive trailing 63-day Spearman IC vs 7-day
forward returns are zeroed until the next refit.  This replaces the
prior fixed budget (35/30/20/15) with adaptive quality control.

Activation gate
---------------
Fires at full strength only when >=2 of 4 CORE components (CTL-1
through CTL-4) are in their extreme range (|normalized value| >
ACTIVATION_THRESHOLD ~ 0.46, equivalent to |z-score| > 1.0 pre-tanh).
With only 1 core component active: reduce signal by 70% (0.30x).

New components (CTL-5, CTL-6) contribute to blend VALUE but NOT to
activation COUNT.  This preserves the contrarian multi-confirm
discipline while allowing IC-gated signal enrichment.

For alts (SOL/AVAX/LINK): CTL-1, CTL-4, CTL-6 are unavailable (NaN).
The gate is applied to available core components only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.data.features import FeatureStore, z_score_normalize
from src.signals.base import ACTIVATION_THRESHOLD, BaseBook

# ---------------------------------------------------------------------------
# Adaptive IC-weighted component gating (same pattern as TFL)
# ---------------------------------------------------------------------------

_IC_WINDOW = 63      # trailing days for IC estimation (reuses zscore_window_63d)
_IC_HORIZON = 7      # CTL uses 7-day forward returns
_IC_MIN_OBS = 30     # minimum observations for a valid IC estimate
_IC_THRESHOLD = 0.02 # minimum IC to stay active

# Unequal prior weights: originals (4) get 2x weight of new signals (2).
_W_ORIG = 2.0 / 10.0
_W_NEW = 1.0 / 10.0
_CTL_BASE_WEIGHTS = {
    "mvrv_recovery": _W_ORIG,
    "extreme_funding": _W_ORIG,
    "liquidation_cascade": _W_ORIG,
    "vix_fear": _W_ORIG,
    "fg_extreme": _W_NEW,
    "dvol_spike": _W_NEW,
}


def _adaptive_blend(
    components: dict[str, pd.Series],
    close: pd.Series,
) -> pd.Series:
    """Compute IC-adaptive weighted blend of CTL sub-components.

    Monthly IC gating: every 21 trading days, recompute trailing 63-day
    Spearman IC for each component vs realized 7-day forward returns.
    Components with IC <= 0 are gated off until the next refit.
    Remaining component weights are renormalized to preserve budget.

    This is a LAGGED IC: at refit day ``t``, uses signals from
    [t-63-7, t-7] paired with returns from [t-63, t].  No future data.

    Equal base weights: 1/N for each component present.  The adaptive
    gating handles quality differentiation — no need for fixed budget
    when IC reweighting is active.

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

    # Use unequal prior weights (originals 2x, new 1x)
    base_weights = {name: _CTL_BASE_WEIGHTS.get(name, 1.0 / len(components))
                    for name in components}
    if not base_weights:
        return pd.Series(0.0, index=idx)

    # Precompute: monthly refit schedule (every 21 days)
    refit_interval = 21
    warmup = _IC_WINDOW + _IC_HORIZON + _IC_MIN_OBS

    # Build weight series for each component (daily, updated monthly)
    weight_series = {name: np.full(n, w) for name, w in base_weights.items()}

    for refit_idx in range(warmup, n, refit_interval):
        # Lagged IC: signal window is [refit_idx - 63 - 7, refit_idx - 7]
        sig_start = refit_idx - _IC_WINDOW - _IC_HORIZON
        sig_end = refit_idx - _IC_HORIZON
        if sig_start < 0:
            continue

        # Determine which components have positive trailing IC
        active = {}
        for name, bw in base_weights.items():
            sig = components.get(name)
            if sig is None or sig.empty:
                continue
            sig_win = sig.iloc[sig_start:sig_end].dropna()
            ret_win = fwd_ret.iloc[sig_start:sig_end].dropna()
            common = sig_win.index.intersection(ret_win.index)
            if len(common) < _IC_MIN_OBS:
                active[name] = bw  # benefit of the doubt
                continue
            rho, _ = spearmanr(sig_win.loc[common].values, ret_win.loc[common].values)
            active[name] = bw if (not np.isnan(rho) and rho > _IC_THRESHOLD) else 0.0

        # Renormalize
        total = sum(active.values())
        if total < 1e-8:
            for name in base_weights:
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


class CTLBook(BaseBook):
    """Contrarian Long signal book."""

    name: str = "ctl"

    def compute(self, fs: FeatureStore) -> pd.DataFrame:
        """Return CTL scores for all symbols in *fs*.

        Parameters
        ----------
        fs:
            FeatureStore loaded for the desired date range.

        Returns
        -------
        pd.DataFrame
            Shape ``(dates × symbols)``, values in ``[0, +1]``.
            (CTL is a long-only book; negative blend values are floored at 0.)
        """
        # VIX is a market-wide signal — load once outside the loop
        vix = fs.vix()

        # Fear & Greed is market-wide — load once outside the loop (CTL-5)
        fear_greed = fs.fear_greed()

        # Track 5: Cross-asset vol dispersion as regime metric.
        # High vol dispersion = assets diverging (some crashing, some stable)
        # = contrarian opportunities more differentiated.
        # Low vol dispersion = assets correlated = less signal differentiation.
        # Uses existing Parkinson vol (21d window) — no new parameters.
        vol_panel = pd.DataFrame({
            sym: fs.parkinson_vol(sym, window=21)
            for sym in fs._symbols
        })
        vol_dispersion = vol_panel.std(axis=1) / (vol_panel.mean(axis=1) + 1e-8)
        # Normalize: z-score then sigmoid to [0.5, 1.5] range
        vol_disp_z = z_score_normalize(vol_dispersion, window=63)
        # Increased sensitivity from 0.5 to 0.8 — CTL's contrarian edge is
        # most valuable when assets are diverging (high dispersion).
        vol_disp_scale = (1.0 + 0.8 * vol_disp_z).clip(0.3, 1.8)

        # Vol term structure inversion scaling: when short-term vol (7d) > long-term
        # vol (30d), the vol curve is inverted = stress/dislocation.  This is exactly
        # when contrarian long signals are most valuable (capitulation).
        # Computed per-asset (not market-wide) to avoid common factor inflation.
        # No new parameters — uses existing Parkinson vol windows.

        scores: dict[str, pd.Series] = {}
        for sym in fs._symbols:
            close = fs.close(sym)
            funding_ann = fs.funding_rate(sym) * 3 * 365
            liq = fs.liquidations(sym)
            mvrv_fd = fs.mvrv_fd(sym)

            # Core component signals (NaN when data unavailable)
            c1 = _ctl_cycle_position(mvrv_fd)  # BTC/ETH only, frac-diff input
            c2 = _ctl_funding_extreme(funding_ann)
            c3 = _ctl_liquidation_cascade(
                liq.get("liq_long", pd.Series(dtype=float)),
                liq.get("liq_short", pd.Series(dtype=float)),
                close,
            )
            # CTL-4: VIX fear for BTC/ETH only (same scope as prior DVOL)
            if sym in ("BTC", "ETH"):
                c4 = _ctl_vix_fear(vix, close)
            else:
                c4 = pd.Series(np.nan, index=close.index)

            # ── New autoresearch components (CTL-5, CTL-6) ──────────
            # CTL-5: Fear & Greed extreme (market-wide, all assets)
            fg_extreme_signal = _ctl_fear_greed_extreme(
                fear_greed.reindex(close.index, method="ffill"),
                close,
            )
            # CTL-6: DVOL spike recovery (BTC/ETH only)
            if sym in ("BTC", "ETH"):
                dvol = fs.dvol(sym)
                dvol_spike_signal = _ctl_dvol_spike_recovery(dvol, close)
            else:
                dvol_spike_signal = pd.Series(dtype=float)

            # ── Activation gate: core 4 components ONLY ─────────────
            # New components (CTL-5, CTL-6) contribute to blend value
            # but NOT to the activation count.  This preserves the
            # contrarian multi-confirm discipline from the spec.
            core_components = pd.DataFrame({"c1": c1, "c2": c2, "c3": c3, "c4": c4})
            n_active = (core_components.abs() > ACTIVATION_THRESHOLD).sum(axis=1)
            gate_scale = n_active.apply(
                lambda n: 1.0 if n >= 2 else (0.30 if n == 1 else 0.0)
            )

            # ── Adaptive IC-weighted blend (all 6 components) ───────
            sym_components = {
                "mvrv_recovery": c1.reindex(close.index).fillna(0),
                "extreme_funding": c2.reindex(close.index).fillna(0),
                "liquidation_cascade": c3.reindex(close.index).fillna(0),
                "vix_fear": c4.reindex(close.index).fillna(0),
                "fg_extreme": fg_extreme_signal.reindex(close.index).fillna(0),
                "dvol_spike": dvol_spike_signal.reindex(close.index).fillna(0),
            }
            sym_close = close.reindex(close.index)

            blend = _adaptive_blend(sym_components, sym_close)
            blend = blend.clip(0, 1)  # CTL is long-only — floor at 0

            # ── Post-blend scalers (unchanged) ──────────────────────
            # Apply vol dispersion scaling
            vd = vol_disp_scale.reindex(close.index).fillna(1.0)

            # Vol term structure inversion: 7d Parkinson vol / 30d Parkinson vol.
            # Ratio > 1 = inverted = stress/dislocation = amplify CTL.
            # Ratio < 1 = normal = no additional amplification.
            # Per-asset, so doesn't inflate cross-book correlation.
            vol_7d = fs.parkinson_vol(sym, window=7)
            vol_30d = fs.parkinson_vol(sym, window=30)
            vol_ratio = (vol_7d / (vol_30d + 1e-8)).reindex(close.index).fillna(1.0)
            # Z-score the ratio, then sigmoid to [0.8, 1.5] — amplify during inversion
            vol_ratio_z = z_score_normalize(vol_ratio, window=63).reindex(close.index).fillna(0.0)
            vol_ts_scale = (1.0 + 0.3 * vol_ratio_z).clip(0.8, 1.5)

            scores[sym] = (blend * gate_scale * vd * vol_ts_scale).clip(0, 1)

        return pd.DataFrame(scores)


# ---------------------------------------------------------------------------
# Signal component functions (spec §4 / CTL-1 through CTL-6)
# ---------------------------------------------------------------------------


def _ctl_fear_greed_extreme(fear_greed: pd.Series, close: pd.Series) -> pd.Series:
    """CTL-5: Fear & Greed extreme low with recovery bounce.

    Autoresearch exp 28 (Session 5): IC +0.038, rejected for avg_corr.
    Under adaptive IC gating, correlation damage is limited to periods
    where the signal has positive IC.

    Fires when F&G drops below 20 (extreme fear) AND shows 7-day recovery.
    Classic contrarian bottoming signal -- retail panic creates buying opportunity.
    """
    if fear_greed.empty or close.empty:
        return pd.Series(dtype=float)
    # Extreme fear gate: F&G below 20
    extreme_fear = fear_greed < 20
    # Recovery: F&G rising over 7 days from the extreme
    fg_recovery = fear_greed.diff(7) > 0
    # Gate: both conditions must be true
    signal = fear_greed.where(extreme_fear & fg_recovery, 0)
    # Invert: lower F&G (more fear) = stronger buy signal
    inverted = -signal
    return z_score_normalize(inverted, window=63).clip(-1, 1)


def _ctl_dvol_spike_recovery(dvol: pd.Series, close: pd.Series) -> pd.Series:
    """CTL-6: Deribit DVOL spike with recovery.

    Autoresearch exp 18 (Session 1): IC +0.011, rejected for correlation.

    Elevated implied volatility (DVOL spike above 2-sigma) signals options
    market pricing in panic. When DVOL begins declining from spike levels,
    panic is clearing -- contrarian long opportunity.
    BTC/ETH only (DVOL only available for these assets).
    """
    if dvol.empty or close.empty:
        return pd.Series(dtype=float)
    # DVOL z-score: how elevated is current IV vs recent history
    dvol_z = z_score_normalize(dvol, window=63)
    # Spike gate: DVOL must be elevated (z > 1.0)
    elevated = dvol_z > 1.0
    # Recovery: DVOL declining over 7 days (panic clearing)
    dvol_declining = dvol.diff(7) < 0
    # Signal: elevated DVOL that's declining = panic clearing
    signal = dvol_z.where(elevated & dvol_declining, 0)
    return signal.clip(-1, 1)


def _ctl_cycle_position(mvrv_fd: pd.Series) -> pd.Series:
    """CTL-1: MVRV recovery from undervaluation (weight 0.35).

    CHANGED: Apply recovery gating — same principle as CTS decline-gating
    but inverted. Instead of firing whenever MVRV is below mean (persistent
    in bear markets), fires when MVRV is low AND recovering (14d change
    positive). Captures the actual start of the cycle bottom recovery.

    Input is fractionally-differenced MVRV (d=0.4). NUPL removed (r=0.997).

    Reuses zscore_window_63d=63 for normalization and tfs_funding_window=14
    for recovery detection — no new parameters.
    """
    if mvrv_fd.empty:
        return pd.Series(dtype=float)
    # MVRV below its 63d mean (undervalued)
    mvrv_z = z_score_normalize(-mvrv_fd, window=63)
    mvrv_undervalued = (mvrv_z > 0).astype(float)  # inverted: positive = undervalued
    # MVRV recovering over 14 days (was low, now rising)
    mvrv_recovering = (mvrv_fd.diff(14) > 0).astype(float)
    # Combined: undervalued AND recovering = cycle bottom confirmed
    recovery = mvrv_undervalued * mvrv_recovering
    # Scale by how undervalued (higher z = more conviction)
    raw = recovery * mvrv_z.clip(lower=0)
    return z_score_normalize(raw, window=63).clip(-1, 1)


def _ctl_funding_extreme(
    funding_8h_ann: pd.Series,
    threshold_ann: float = -0.40,
) -> pd.Series:
    """CTL-2: Extreme negative funding (crowded shorts) (weight 0.30).

    Funding below -40% APR = extreme short crowding = contrarian long setup.
    Captures both the binary extreme condition and its magnitude below the threshold.

    Parameters
    ----------
    funding_8h_ann:
        Daily funding rate annualized (rate × 3 × 365).
    threshold_ann:
        Annualized funding threshold for "extreme short crowding" (default -40% APR).
    """
    if funding_8h_ann.empty:
        return pd.Series(dtype=float)
    # How far below the threshold (positive = more extreme short crowding).
    excess = (threshold_ann - funding_8h_ann).clip(lower=0)
    magnitude = (excess / abs(threshold_ann)).clip(0, 1)
    # Recovery filter: funding must be recovering (7d diff > 0) from extreme.
    # This separates CTL-2 from TFS-2 temporally: TFS fires as funding declines,
    # CTL-2 fires as funding starts recovering from extreme lows (short squeeze
    # beginning). Without recovery: signal fires during entire distressed period
    # and overlaps with TFS.
    funding_recovering = (funding_8h_ann.diff(7) > 0).astype(float)
    # When funding is extreme AND recovering = contrarian long (squeeze starting)
    # When funding is extreme but still falling = TFS territory, not CTL
    return (magnitude * funding_recovering).clip(0, 1)


def _ctl_liquidation_cascade(
    liq_long: pd.Series,
    liq_short: pd.Series,
    close: pd.Series,
) -> pd.Series:
    """CTL-3: Post-liquidation-cascade mean reversion (weight 0.20).

    Large long-liquidation events during price declines mark exhaustion.
    Signal fires 2 days after the event (mean reversion lag).

    CHANGED: uses net long liquidations (liq_long - liq_short) clipped at 0.
    When liq_long >> liq_short = one-sided long capitulation = genuine exhaustion.
    When both liq_long and liq_short are large (mutual liquidation / volatility spike),
    the net is near zero — signal correctly suppressed.  liq_short was passed but
    previously unused.
    """
    if liq_long.empty:
        return pd.Series(dtype=float, index=close.index)
    liq_s = liq_short.reindex(liq_long.index).fillna(0)
    net_long_liq = (liq_long - liq_s).clip(lower=0)  # only one-sided long liquidation
    large_event = z_score_normalize(net_long_liq, window=14)
    price_fall = (close.pct_change(3) < -0.05).astype(float)
    raw = (large_event * price_fall).shift(2)
    return z_score_normalize(raw.clip(lower=0), window=14).clip(-1, 1)


def _ctl_vix_fear(vix: pd.Series, close: pd.Series) -> pd.Series:
    """CTL-4: VIX-spike risk-off fear signal (weight 0.15).

    CHANGED: replaces DVOL VRP with VIX spike. Applied to BTC/ETH only
    (same scope as prior DVOL) to avoid creating a market-wide common
    factor across all 5 assets.

    VIX above its 63d 2-sigma level indicates equity market panic.
    Equity panic historically precedes crypto capitulation bottoms —
    risk-off sells crypto indiscriminately, creating contrarian long
    entry opportunities.

    Gated by: crypto asset must also be declining (3d return < 0),
    ensuring the signal fires during cross-asset risk-off events,
    not during equity-only selloffs where crypto is unaffected.

    Theoretical basis: Borri (2019): crypto returns are significantly
    predicted by equity market tail risk measures.

    Reuses zscore_window_63d=63 — no new parameters.

    Parameters
    ----------
    vix:
        VIX close (equity implied vol index). Weekday-frequency.
    close:
        Daily close price of the crypto asset.
    """
    if vix.empty or close.empty:
        return pd.Series(dtype=float)
    # Z-score VIX: positive when VIX is elevated relative to recent history
    vix_z = z_score_normalize(vix, window=63)
    # Gate: crypto bouncing from a recent decline (3d > 0, 14d < -5%).
    # This separates CTL from TFS temporally: TFS fires during the decline,
    # CTL-4 fires at the start of recovery when VIX is still elevated.
    ret_3d = close.pct_change(3)
    ret_14d = close.pct_change(14)
    crypto_bounce = ((ret_3d > 0) & (ret_14d < -0.05)).astype(float)
    # Align VIX (weekday) to crypto (daily) — ffill for weekends
    vix_aligned = vix_z.reindex(close.index, method="ffill")
    # Combined: high VIX during bounce from decline = fear + recovery = contrarian long
    raw = vix_aligned * crypto_bounce
    return z_score_normalize(raw, window=63).clip(-1, 1)

"""Signal combination: net forecast per asset.

Two architectures supported:

v3 (legacy): 4-book (TFL, TFS, CTL, CTS) × regime-conditional weights from blender.
v4 (current): 3-book (TF, CT, FC) × phi (SCALAR_MATRIX @ posterior) × IC-proportional
  weights with James-Stein shrinkage. BOCPD override blends phi toward Stress
  column when changepoint posterior pi_t > PI_STAR.

Both variants normalize book signals to a common scale before combining, so
that regime weights (or phi) control the mix rather than raw signal magnitude.

This module does NOT apply the exposure scalar — that belongs in the
constructor step where it scales final position sizes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.regime.templates import BOOKS, V4_BOOKS, SCALAR_MATRIX, compute_regime_scalar
from src.regime.bocpd import apply_bocpd_override, PI_STAR


# ---------------------------------------------------------------------------
# Per-asset IC weight computation (v4)
# ---------------------------------------------------------------------------

def compute_book_ic_weights(
    book_scores: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    ic_horizon: int = 7,
    min_obs: int = 30,
) -> dict[str, pd.Series]:
    """Compute per-asset IC weights for v4 book routing.

    For each book × asset pair, computes the full-window Spearman IC between
    the book's signal and the ic_horizon-day forward return. Returns
    ``max(0, IC)`` as the routing weight — negative IC assets receive zero
    weight (that book is excluded from that asset's forecast).

    This is an IS diagnostic: weights are computed over the full available
    window. In a production setting these would be refitted on rolling windows
    (e.g. past 252 days, monthly).  For IS research context, full-window IC
    routing is consistent with the IC coverage validation gate.

    Parameters
    ----------
    book_scores : dict[str, pd.DataFrame]
        Book signal panels (dates × assets), values in [-1, +1].
    returns_panel : pd.DataFrame
        Daily log return panel (dates × assets).
    ic_horizon : int
        Forward return horizon in days. Default 7 (weekly rebalance cadence).
    min_obs : int
        Minimum observations required to compute IC. Default 30.

    Returns
    -------
    dict[str, pd.Series]
        Mapping book_name → Series(asset → IC weight ≥ 0).
        Negative full-window IC → 0. Insufficient data → 0.
    """
    from src.validation.book_diagnostics import per_book_ic_coverage

    ic_result = per_book_ic_coverage(
        book_scores, returns_panel, ic_horizon=ic_horizon, min_obs=min_obs
    )

    all_symbols = list(returns_panel.columns)
    weights: dict[str, pd.Series] = {}

    for book_name in book_scores:
        if book_name not in ic_result["book_results"]:
            # Fallback: uniform weight (book not in result — shouldn't happen)
            weights[book_name] = pd.Series(1.0, index=all_symbols)
            continue

        per_asset = ic_result["book_results"][book_name]["per_asset_ic"]

        ic_vals: dict[str, float] = {}
        for asset in all_symbols:
            ic = per_asset.get(asset)
            if ic is None or (isinstance(ic, float) and np.isnan(ic)):
                ic_vals[asset] = 0.0
            else:
                ic_vals[asset] = max(0.0, float(ic))

        weights[book_name] = pd.Series(ic_vals)

    return weights


def compute_rolling_book_ic_weights(
    book_scores: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    lookback: int | None = None,
    refit_freq: int = 21,
    ic_horizon: int = 7,
    min_obs: int = 90,
    shrinkage_lambda: float = 0.0,  # S32 ablation: any shrinkage destroys edge; default off
) -> dict[str, pd.DataFrame]:
    """Rolling per-asset IC weights for v4 book routing.

    At each refit date (every ``refit_freq`` calendar days), computes Spearman
    IC for each book × asset pair using only past data.  Values are
    forward-filled between refit dates.

    **Expanding vs rolling window:**

    ``lookback=None`` (default) uses an *expanding* window — all available
    history up to each refit date.  IC estimates improve monotonically as
    more data accumulates and there is no abrupt warmup/live transition.
    At the end of the sample the estimate converges to the full-window IS IC.

    ``lookback=int`` uses a *fixed rolling* window of that many daily
    observations.  Caution: at the IC magnitudes typical of systematic
    crypto strategies (0.03–0.12) the standard error of a Spearman
    correlation on n=252 obs is ≈1/√252≈0.063, larger than many IC values.
    Rolling windows shorter than ~756 days tend to produce noisy estimates
    that actively misdirect routing.  Expanding window is recommended unless
    there is strong evidence of IC regime shifts.

    During the early period before ``min_obs + ic_horizon`` observations are
    available, uniform weights (1/n_books) are used.

    **James-Stein shrinkage** (``shrinkage_lambda``):

    After computing raw IC values at each refit date, per-asset book weights
    are shrunk toward the uniform target (1/n_books) using:

        shrunk[b] = (1 - lambda) * normed[b] + lambda * (1/n_books)

    where ``normed[b]`` is the raw IC weight normalized to sum to 1 across
    books.  At ``lambda=0.0`` behaviour is identical to no shrinkage.  At
    ``lambda=1.0`` all IC routing is discarded and uniform weights are returned
    everywhere.  **The production default is ``lambda=0.0`` (off):** the S32
    ablation found that ANY shrinkage > 0 destroys edge because the per-asset
    IC routing IS the alpha — shrinking it toward uniform averages the books
    together and collapses the regime-conditional signal (Sharpe 1.24 -> 0.24
    at lambda=0.05). Do not enable shrinkage on this routing layer.

    Parameters
    ----------
    book_scores : dict[str, pd.DataFrame]
        Book signal panels (dates × assets). Expected daily frequency.
    returns_panel : pd.DataFrame
        Daily log returns (dates × assets).
    lookback : int or None
        Window length in days, or None for expanding window. Default None.
    refit_freq : int
        Refit interval in days. Default 21 (~monthly).
    ic_horizon : int
        Forward return horizon for IC computation. Default 7.
    min_obs : int
        Minimum observations required before IC replaces uniform weights.
        Default 90 (gives SE ≈ 0.106; appropriate for IC values ≥ 0.05).
    shrinkage_lambda : float
        James-Stein shrinkage intensity toward uniform (1/n_books).
        0.0 = no shrinkage (bit-exact with pre-S32 behaviour).
        1.0 = full shrinkage → uniform weights everywhere.
        Default 0.0 (off) — S32 ablation showed any value > 0 destroys edge.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping book_name → DataFrame(dates × assets) with IC weights ≥ 0.
        Suitable for passing directly to :func:`compute_net_forecast_v4`.
    """
    from src.validation.book_diagnostics import per_book_ic_coverage

    all_dates = next(iter(book_scores.values())).index
    all_symbols = list(returns_panel.columns)
    n_books = len(book_scores)
    uniform_w = 1.0 / n_books
    returns_dates = returns_panel.index

    # Initialise with NaN; day 0 seeded with uniform so ffill starts cleanly.
    ic_frames: dict[str, pd.DataFrame] = {
        book: pd.DataFrame(np.nan, index=all_dates, columns=all_symbols)
        for book in book_scores
    }
    for book in book_scores:
        ic_frames[book].iloc[0] = uniform_w

    refit_candidates = all_dates[::refit_freq]

    # Precompute forward returns ONCE on full panel — avoids redundant
    # rolling().sum().shift() on every refit call (~81 times).
    _full_fwd_returns = returns_panel.rolling(ic_horizon).sum().shift(-ic_horizon)

    for dt in refit_candidates:
        dt_pos = int(returns_dates.searchsorted(dt, side="right"))

        if lookback is None:
            # Expanding window: use all history up to dt
            window_start_pos = 0
            n_in_window = dt_pos
        else:
            window_start_pos = max(0, dt_pos - lookback)
            n_in_window = dt_pos - window_start_pos

        if n_in_window < min_obs + ic_horizon:
            # Insufficient data — uniform fallback
            for book in book_scores:
                ic_frames[book].loc[dt] = uniform_w
            continue

        window_start = returns_dates[window_start_pos]
        score_slices = {
            book: book_scores[book].loc[window_start:dt]
            for book in book_scores
        }
        returns_slice = returns_panel.loc[window_start:dt]
        fwd_slice = _full_fwd_returns.loc[window_start:dt]

        try:
            ic_result = per_book_ic_coverage(
                score_slices, returns_slice,
                ic_horizon=ic_horizon, min_obs=min_obs,
                fwd_returns=fwd_slice,
            )
        except Exception:
            for book in book_scores:
                ic_frames[book].loc[dt] = uniform_w
            continue

        # Collect raw IC values for all books and assets at this refit date,
        # then apply James-Stein shrinkage before writing to ic_frames.
        # raw_vals[book][asset] = max(0, IC) or 0.0 on missing/NaN
        raw_vals: dict[str, dict[str, float]] = {}
        for book in book_scores:
            bres = ic_result["book_results"].get(book)
            asset_vals: dict[str, float] = {}
            if bres is None:
                for asset in all_symbols:
                    asset_vals[asset] = 0.0
            else:
                per_asset = bres["per_asset_ic"]
                for asset in all_symbols:
                    ic = per_asset.get(asset)
                    if ic is None or (isinstance(ic, float) and np.isnan(ic)):
                        asset_vals[asset] = 0.0
                    else:
                        asset_vals[asset] = max(0.0, float(ic))
            raw_vals[book] = asset_vals

        # Apply James-Stein shrinkage per asset across books.
        # When shrinkage_lambda=0.0, write raw IC values directly (bit-exact
        # with pre-shrinkage behavior — no normalization applied).
        book_list = list(book_scores.keys())
        n_b = len(book_list)

        if shrinkage_lambda < 1e-12:
            # No shrinkage — write raw max(0, IC) values directly.
            # This preserves the original behavior where IC values retain
            # their absolute magnitudes (important for IC curation threshold).
            # Perf: batch-assign entire row per book instead of per-element .loc[]
            for book in book_list:
                ic_frames[book].loc[dt] = pd.Series(raw_vals[book])
        else:
            # Build shrunk values for all assets, then batch-assign per book.
            shrunk_vals: dict[str, dict[str, float]] = {b: {} for b in book_list}
            for asset in all_symbols:
                raws = [raw_vals[b][asset] for b in book_list]
                total_raw = sum(raws)
                if total_raw > 1e-12:
                    normed = [r / total_raw for r in raws]
                else:
                    normed = [uniform_w] * n_b
                shrunk = [
                    (1.0 - shrinkage_lambda) * nw + shrinkage_lambda * uniform_w
                    for nw in normed
                ]
                for book, val in zip(book_list, shrunk):
                    shrunk_vals[book][asset] = val
            for book in book_list:
                ic_frames[book].loc[dt] = pd.Series(shrunk_vals[book])

    # Forward-fill between refit dates; remaining NaN → uniform
    for book in book_scores:
        ic_frames[book] = ic_frames[book].ffill().fillna(uniform_w)

    return ic_frames


def compute_rolling_book_icir_weights(
    book_scores: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    lookback: int | None = None,
    refit_freq: int = 21,
    ic_horizon: int = 7,
    min_obs: int = 90,
    n_subwindows: int = 4,
    std_floor: float = 0.05,
) -> dict[str, pd.DataFrame]:
    r"""Rolling per-asset **ICIR** routing weights — route by IC *quality*, not magnitude.

    The default routing (:func:`compute_rolling_book_ic_weights`) weights each
    book-asset by its mean IC. This instead weights by the **Grinold-Kahn
    information ratio of the IC** — :math:`\mathrm{ICIR} = \overline{IC}/\sigma(IC)`
    — which rewards *consistent* skill and down-weights book-assets whose IC is
    large but erratic (i.e. lucky on the sample).

    At each monthly refit, the causal expanding window is split into
    ``n_subwindows`` contiguous blocks; per-asset IC is computed in each (via
    :func:`per_book_ic_coverage`), and ``ICIR = mean / (std + std_floor)``. The
    ``std_floor`` prevents an ICIR blow-up when the sub-window ICs are nearly
    constant (a small sample artifact). Routes by ``max(0, ICIR)``.

    Output format is identical to :func:`compute_rolling_book_ic_weights`
    (``dict[book] -> DataFrame(dates × assets)``), so it drops into
    :func:`compute_net_forecast_v4` as ``ic_book_weights``. **Note:** ICIR is on
    a different scale than IC, so it should drive *routing* only — keep the raw
    IC weights for universe curation (the IC-sum threshold).

    It adds no free parameter beyond the (fixed) sub-window count — it is a
    formula change, IC -> IC/σ(IC), not a tunable knob. Validate OOS before
    deploying (σ(IC) on thin windows is itself noisy).
    """
    from src.validation.book_diagnostics import per_book_ic_coverage

    all_dates = next(iter(book_scores.values())).index
    all_symbols = list(returns_panel.columns)
    n_books = len(book_scores)
    uniform_w = 1.0 / n_books
    returns_dates = returns_panel.index

    icir_frames: dict[str, pd.DataFrame] = {
        book: pd.DataFrame(np.nan, index=all_dates, columns=all_symbols)
        for book in book_scores
    }
    for book in book_scores:
        icir_frames[book].iloc[0] = uniform_w

    _full_fwd = returns_panel.rolling(ic_horizon).sum().shift(-ic_horizon)
    _sub_min_obs = max(20, min_obs // n_subwindows)

    for dt in all_dates[::refit_freq]:
        dt_pos = int(returns_dates.searchsorted(dt, side="right"))
        window_start_pos = 0 if lookback is None else max(0, dt_pos - lookback)
        if dt_pos - window_start_pos < min_obs + ic_horizon:
            for book in book_scores:
                icir_frames[book].loc[dt] = uniform_w
            continue

        # Per-asset IC in each contiguous sub-window of the expanding window.
        bounds = np.linspace(window_start_pos, dt_pos, n_subwindows + 1).astype(int)
        sub_ic: dict[str, dict[str, list]] = {
            b: {a: [] for a in all_symbols} for b in book_scores
        }
        ok = True
        for k in range(n_subwindows):
            s0, s1 = int(bounds[k]), int(bounds[k + 1])
            if s1 - s0 < _sub_min_obs + ic_horizon:
                ok = False
                break
            ws = returns_dates[s0]
            we = returns_dates[min(s1, len(returns_dates) - 1)]
            try:
                res = per_book_ic_coverage(
                    {b: book_scores[b].loc[ws:we] for b in book_scores},
                    returns_panel.loc[ws:we],
                    ic_horizon=ic_horizon, min_obs=_sub_min_obs,
                    fwd_returns=_full_fwd.loc[ws:we],
                )
            except Exception:
                ok = False
                break
            for book in book_scores:
                bres = res["book_results"].get(book)
                per_asset = bres["per_asset_ic"] if bres else {}
                for a in all_symbols:
                    ic = per_asset.get(a)
                    if ic is not None and not (isinstance(ic, float) and np.isnan(ic)):
                        sub_ic[book][a].append(float(ic))

        if not ok:
            for book in book_scores:
                icir_frames[book].loc[dt] = uniform_w
            continue

        for book in book_scores:
            vals: dict[str, float] = {}
            for a in all_symbols:
                arr = np.asarray(sub_ic[book][a], dtype=float)
                if arr.size < 2:
                    vals[a] = 0.0
                else:
                    icir = arr.mean() / (arr.std(ddof=1) + std_floor)
                    vals[a] = max(0.0, float(icir))
            icir_frames[book].loc[dt] = pd.Series(vals)

    for book in book_scores:
        icir_frames[book] = icir_frames[book].ffill().fillna(uniform_w)
    return icir_frames


# ---------------------------------------------------------------------------
# Signal normalization
# ---------------------------------------------------------------------------

def normalize_book_signals(
    book_scores: dict[str, pd.DataFrame],
    target_scale: float = 0.50,
    vol_window: int = 63,
    min_periods: int = 21,
) -> dict[str, pd.DataFrame]:
    """Normalize each book's signals to a common target scale.

    Uses rolling mean absolute value (vol-of-signal) as the scaling factor.
    This is Carver's forecast scaling applied at the book level: each book
    should "speak at the same volume" so regime weights control the mix.

    Parameters
    ----------
    book_scores:
        Raw book outputs, each DataFrame (dates × symbols) in [-1, +1].
    target_scale:
        Target mean |signal| after normalization. Default 0.50.
    vol_window:
        Rolling window for computing signal volatility. Default 63 days.
    min_periods:
        Minimum observations before normalization begins. Default 21.

    Returns
    -------
    dict[str, pd.DataFrame]
        Normalized book scores, same structure. Values still clipped to [-1, +1].
    """
    normalized = {}
    for book_name, scores in book_scores.items():
        # Rolling mean absolute signal per asset
        rolling_abs_mean = scores.abs().rolling(
            vol_window, min_periods=min_periods
        ).mean()

        # Scale factor: target / rolling_abs_mean (clamped to avoid explosion)
        scale = target_scale / (rolling_abs_mean + 1e-8)
        # Cap the scale factor to prevent tiny signals from being blown up
        scale = scale.clip(upper=5.0)

        normalized[book_name] = (scores * scale).clip(-1, 1)

    return normalized


# ---------------------------------------------------------------------------
# Net forecast
# ---------------------------------------------------------------------------

def compute_net_forecast(
    book_scores: dict[str, pd.DataFrame],
    regime_weights: pd.DataFrame,
    normalize: bool = True,
    target_scale: float = 0.50,
    cusum_events: pd.Index | None = None,
) -> pd.DataFrame:
    """Compute the net signed forecast per asset per date.

    Parameters
    ----------
    book_scores:
        Mapping of book name → DataFrame (dates × symbols) with values
        in [-1, +1].  Keys must include all entries in ``BOOKS``.
    regime_weights:
        Output of :class:`~src.regime.blender.RegimeBlender`, with columns
        ``["tfl", "tfs", "ctl", "cts", "exposure_scalar"]``.
    normalize:
        If True (default), normalize book signals to common scale before
        combining. This makes regime weights effective regardless of raw
        signal magnitude differences between books.
    target_scale:
        Target mean |signal| for normalization. Default 0.20.
    cusum_events:
        If provided, gate CTL/CTS signals: zero out on non-event days.
        Pass the output of :func:`~src.portfolio.cusum.symmetric_cusum_filter`.
        Default None (no gating — all CTL/CTS evaluations pass through).

    Returns
    -------
    pd.DataFrame
        Shape ``(dates × symbols)``.  Values are the regime-weighted sum
        of the (optionally normalized) four book scores.
    """
    if normalize:
        scores = normalize_book_signals(book_scores, target_scale=target_scale)
    else:
        scores = dict(book_scores)  # copy to avoid mutating input

    # Note: Portfolio-level TFL vol management (Barroso & Santa-Clara 2015)
    # was tested and REVERTED.  Scaling TFL by inverse of its trailing signal
    # dispersion reduces CPCV std (0.590→0.542, tightest seen) but at the cost
    # of CPCV mean (-0.032).  The normalize_book_signals() already handles
    # signal magnitude equalization via Carver forecast scaling; adding B&SC
    # on top double-dampens TFL during trending regimes (when TFL has high
    # magnitude AND high dispersion — both are features, not bugs).

    # CUSUM gating: zero out CTL/CTS on non-event days
    if cusum_events is not None:
        from src.portfolio.cusum import gate_ctlcts_on_cusum
        scores["ctl"], scores["cts"] = gate_ctlcts_on_cusum(
            scores["ctl"], scores["cts"], cusum_events,
        )

    # Get the common date index from regime weights
    dates = regime_weights.index
    symbols = next(iter(scores.values())).columns.tolist()

    # Track 14: Signal-agreement modulation for CTS.
    # CTS has IC 0.097 (strong) but marginal Sharpe -0.15 because it opposes
    # TFL's long signals.  PBO proves CTS is needed for OOS robustness (removing
    # it raises PBO from 0.250 to 0.500).  Solution: keep CTS but reduce its
    # weight when it disagrees with the SIGN of the weighted sum of the other
    # three books.  When CTS agrees with the net direction, use full weight.
    # This preserves CTS's diversification benefit (PBO) while reducing the
    # long-short cancellation that hurts Sharpe.
    # No new parameters — uses existing normalized book scores.
    if normalize:
        tfl_s = scores["tfl"].reindex(index=dates, columns=symbols).fillna(0.0)
        tfs_s = scores["tfs"].reindex(index=dates, columns=symbols).fillna(0.0)
        ctl_s = scores["ctl"].reindex(index=dates, columns=symbols).fillna(0.0)
        cts_s = scores["cts"].reindex(index=dates, columns=symbols).fillna(0.0)

        # Net direction of other 3 books (using regime weights)
        other_net = pd.DataFrame(0.0, index=dates, columns=symbols)
        for book in ["tfl", "tfs", "ctl"]:
            book_df = scores[book].reindex(index=dates, columns=symbols).fillna(0.0)
            other_net += book_df.mul(regime_weights[book], axis=0)

        # CTS disagrees when it's negative and others are positive
        cts_sign = (cts_s < -1e-6).astype(float)  # 1.0 when CTS is short
        other_positive = (other_net > 1e-6).astype(float)  # 1.0 when others are long
        disagree = cts_sign * other_positive  # 1.0 on disagree days

        # Scale CTS down to 0.4 when disagreeing, keep 1.0 when agreeing
        cts_mod = 1.0 - 0.6 * disagree
        scores["cts"] = cts_s * cts_mod

        # Same modulation for TFS: suppress short signals when others are long.
        # TFS marginal Sharpe is -0.025 (near zero), same mechanism as CTS.
        other_net_tfs = pd.DataFrame(0.0, index=dates, columns=symbols)
        for book in ["tfl", "ctl", "cts"]:
            book_df = scores[book].reindex(index=dates, columns=symbols).fillna(0.0)
            other_net_tfs += book_df.mul(regime_weights[book], axis=0)

        tfs_sign = (tfs_s < -1e-6).astype(float)
        other_pos_tfs = (other_net_tfs > 1e-6).astype(float)
        tfs_disagree = tfs_sign * other_pos_tfs
        tfs_mod = 1.0 - 0.6 * tfs_disagree
        scores["tfs"] = tfs_s * tfs_mod

    result = pd.DataFrame(0.0, index=dates, columns=symbols)

    # Compute per-date active weight: when CUSUM zeros CTL/CTS, redistribute
    # their regime weight to the trend books (TFL/TFS) so the net forecast
    # reflects the signal strength of ACTIVE books, not the theoretical allocation.
    # Without this, Choppy regime (TFL=0.15, CTL=0.45) with CTL zeroed produces
    # net forecast = 0.25 × 0.15 = 0.04 — using 15% of signal capacity.
    for book in BOOKS:
        book_df = scores[book].reindex(index=dates, columns=symbols).fillna(0.0)
        weights = regime_weights[book]  # Series indexed by date
        result += book_df.mul(weights, axis=0)

    # Renormalize: scale up by 1/sum(active_weights) to preserve signal magnitude.
    # Active weight = regime weight of books that have non-zero signal.
    if cusum_events is not None:
        is_event = pd.Series(0.0, index=dates)
        is_event[is_event.index.isin(cusum_events)] = 1.0

        # On non-event days, CTL/CTS weights are wasted (signal = 0)
        ctl_w = regime_weights["ctl"]
        cts_w = regime_weights["cts"]
        wasted = (ctl_w + cts_w) * (1.0 - is_event)
        active_frac = 1.0 - wasted  # fraction of regime weight that's active
        # Scale up to compensate: divide by active fraction (min 0.20 to avoid explosion)
        scale = 1.0 / active_frac.clip(lower=0.20)
        result = result.mul(scale, axis=0)

    return result


# ---------------------------------------------------------------------------
# v4 Causal regime-authority estimator (Workstream B, 2026-06)
# ---------------------------------------------------------------------------

def _daily_xs_ic(signal_df: pd.DataFrame, fwd_df: pd.DataFrame,
                 min_assets: int = 5) -> pd.Series:
    """Daily cross-sectional Spearman IC of a book signal vs forward returns.

    Rank correlation is invariant to monotone transforms, so log vs simple
    forward returns give an identical IC — ``fwd_df`` may be either.
    """
    common = signal_df.index.intersection(fwd_df.index)
    out: dict = {}
    for dt in common:
        s = signal_df.loc[dt]
        r = fwd_df.loc[dt]
        m = s.notna() & r.notna()
        if int(m.sum()) >= min_assets:
            out[dt] = float(s[m].rank().corr(r[m].rank()))
    return pd.Series(out, dtype=float)


def compute_rolling_regime_authority(
    book_scores: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    regime_states: pd.Series,
    dates: pd.Index,
    refit_freq: int = 21,
    ic_horizon: int = 7,
    min_obs_per_regime: int = 60,
    shrinkage_lambda: float = 0.5,
    prior_matrix: np.ndarray | None = None,
) -> np.ndarray:
    r"""Causal expanding-window per-regime authority matrix :math:`M(t)`.

    The deployed default routes book authority through the fixed heuristic
    ``SCALAR_MATRIX`` (``phi = M @ posterior``). This estimator instead *learns*
    the within-regime book emphasis from data, causally — mirroring
    :func:`compute_rolling_book_ic_weights` (expanding window, monthly refit,
    past-data-only). It is Workstream B's "fit per-regime, validate OOS" path.

    At each refit date :math:`t`, for each regime :math:`r`:

    1. Take each book's mean cross-sectional IC over PAST days classified
       :math:`r` (only days whose forward return is already realized by
       :math:`t`, i.e. day :math:`\le t-h`).
    2. Map the (floored-at-zero) per-book IC to within-regime authority,
       rescaled so the regime's column total matches the heuristic prior —
       this learns *which* book leads in regime :math:`r` while preserving the
       prior's cross-regime de-risking (the column sums that, with the exposure
       scalar, cut gross risk into stress).
    3. Shrink toward the heuristic prior by ``shrinkage_lambda`` — essential
       variance control given thin per-regime samples (stress ≈ 150-200 days).

    Regimes with insufficient past data, or all-negative IC, fall back to the
    prior column. The result is forward-filled between refits.

    Parameters
    ----------
    regime_states : pd.Series
        Per-day dominant regime code (0=Trending, 1=Choppy, 2=Stress), causal.
    dates : pd.Index
        Output alignment index (the index ``compute_net_forecast_v4`` iterates —
        i.e. ``blended_posterior.index``).

    Returns
    -------
    np.ndarray
        Shape ``(len(dates), 3, 3)`` — ``M[t]`` is books (rows, V4_BOOKS order)
        × regimes (cols, Trending/Choppy/Stress). Pass to
        :func:`compute_net_forecast_v4` as ``authority_override``.
    """
    if prior_matrix is None:
        prior_matrix = SCALAR_MATRIX
    prior = np.asarray(prior_matrix, dtype=float)
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    T = len(dates)
    n_books = len(V4_BOOKS)

    # Forward IC_HORIZON return per asset (log; rank-IC is transform-invariant).
    fwd = returns_panel.rolling(ic_horizon).sum().shift(-ic_horizon)
    fwd.index = pd.DatetimeIndex(pd.to_datetime(fwd.index))

    # Daily cross-sectional IC per book, computed once.
    daily_ic: dict[str, pd.Series] = {}
    for b in V4_BOOKS:
        sig = book_scores[b].copy()
        sig.index = pd.DatetimeIndex(pd.to_datetime(sig.index))
        daily_ic[b] = _daily_xs_ic(sig, fwd)

    reg = regime_states.copy()
    reg.index = pd.DatetimeIndex(pd.to_datetime(reg.index))
    reg = reg.reindex(dates).ffill()

    # Default everything to the prior; overwrite from the first usable refit on.
    M_out = np.tile(prior, (T, 1, 1)).astype(float)
    last_M = prior.copy()

    for t in range(0, T, refit_freq):
        cutoff_pos = max(0, t - ic_horizon)              # forward return known by t
        dt_cut = dates[cutoff_pos]
        reg_past = reg.iloc[:cutoff_pos]
        M_est = prior.copy()
        for j in range(3):                               # regime column
            days_j = reg_past.index[reg_past == j]
            if len(days_j) < min_obs_per_regime:
                continue                                 # keep prior column
            ics = np.array([
                daily_ic[b].reindex(daily_ic[b].index.intersection(days_j)).mean()
                for b in V4_BOOKS
            ])
            if np.any(~np.isfinite(ics)):
                continue
            pos = np.maximum(0.0, ics)
            if pos.sum() <= 1e-12:
                continue                                 # no positive-IC book → prior
            prop = pos / pos.sum()
            M_est[:, j] = prop * prior[:, j].sum()        # preserve column total
        last_M = (1.0 - shrinkage_lambda) * M_est + shrinkage_lambda * prior
        M_out[t:min(t + refit_freq, T)] = last_M

    return M_out


# ---------------------------------------------------------------------------
# v4 Net forecast — 3-book architecture
# ---------------------------------------------------------------------------

def compute_net_forecast_v4(
    book_scores: dict[str, pd.DataFrame],
    blended_posterior: pd.DataFrame,
    bocpd_pi_t: pd.Series | None = None,
    ic_book_weights: dict[str, float] | dict[str, pd.Series] | dict[str, pd.DataFrame] | None = None,
    normalize: bool = True,
    target_scale: float = 0.50,
    authority_override: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute the net signed forecast per asset for the v4 3-book architecture.

    Parameters
    ----------
    book_scores : dict[str, pd.DataFrame]
        Mapping book name -> DataFrame (dates x symbols) in [-1, +1].
        Keys must include "tf", "ct", "fc".
    blended_posterior : pd.DataFrame
        Output of ``RegimeBlender.blend_v4()``.
        Columns: ``["p_trending", "p_choppy", "p_stress", "exposure_scalar"]``.
    bocpd_pi_t : pd.Series, optional
        Changepoint posterior pi_t in [0, 1], same index as blended_posterior.
        When pi_t > PI_STAR, phi is blended toward the Stress column of M.
        If None, no BOCPD override is applied.
    ic_book_weights : dict[str, float] or dict[str, pd.Series] or dict[str, pd.DataFrame], optional
        Three modes:

        *Book-level* (``dict[str, float]``): one IC weight per book, same for
        all assets.  The original uniform-weight path.

        *Per-asset static* (``dict[str, pd.Series]``): each Series is indexed
        by asset symbol with values ``max(0, IC)``.  Produced by
        :func:`compute_book_ic_weights`.  A book's contribution to asset *a*
        is zeroed out when its IC for *a* is <= 0.

        *Per-asset rolling* (``dict[str, pd.DataFrame]``): each DataFrame is
        (dates × assets), produced by :func:`compute_rolling_book_ic_weights`.
        IC weights are time-varying — at each date the routing reflects only
        past data.  This is the production path for v4.

        If None, uniform book-level weights (1/3 each) are used.
    normalize : bool
        If True (default), normalize book signals to ``target_scale`` before
        combining. Recommended — ensures regime phi controls the mix.
    target_scale : float
        Target mean |signal| for normalization. Default 0.50.

    Returns
    -------
    pd.DataFrame
        Shape (dates x symbols). Net forecast per asset, in [-1, +1].
        Does NOT apply the exposure scalar — do that in constructor.py.

    Combination formula (per date d, per asset a)
    ---------------------------------------------
    Book-level (ic_book_weights is float-valued or None):
        phi[d]         = SCALAR_MATRIX @ posterior[d]          # (3,) regime scalars
        phi[d]         = apply_bocpd_override(phi, pi_t[d], M) # BOCPD adjustment
        raw_w[d]       = phi[d] * ic_arr                       # (3,) element-wise
        final_w[d]     = raw_w[d] / sum(raw_w[d])             # normalize to sum=1
        forecast[d, s] = sum_i final_w[d, i] * score_i[d, s]  # same weights for all assets

    Per-asset (ic_book_weights is Series-valued):
        phi[d]          = SCALAR_MATRIX @ posterior[d]         # (3,) regime scalars
        phi[d]          = apply_bocpd_override(phi, pi_t[d])   # BOCPD adjustment
        ic_mat[a]       = [ic_tf[a], ic_ct[a], ic_fc[a]]      # (3,) per asset a
        raw_w[d, a]     = phi[d] * ic_mat[a]                   # element-wise (3,)
        final_w[d, a]   = raw_w[d, a] / sum(raw_w[d, a])      # normalize per asset
        forecast[d, a]  = sum_i final_w[d, a, i] * score_i[d, a]
    """
    # Validate book keys
    missing = set(V4_BOOKS) - set(book_scores)
    if missing:
        raise ValueError(f"Missing v4 books: {missing}. Expected {V4_BOOKS}.")

    if normalize:
        scores = normalize_book_signals(
            {k: book_scores[k] for k in V4_BOOKS},
            target_scale=target_scale,
        )
    else:
        scores = {k: book_scores[k] for k in V4_BOOKS}

    # Align all book score dataframes to the posterior index
    dates = blended_posterior.index
    ref_cols = next(iter(scores.values())).columns.tolist()
    n_symbols = len(ref_cols)
    n_books = len(V4_BOOKS)

    # Pre-align scores to (dates x symbols) once
    aligned: dict[str, pd.DataFrame] = {
        b: scores[b].reindex(index=dates, columns=ref_cols).fillna(0.0)
        for b in V4_BOOKS
    }

    # Pre-extract posterior columns
    post_matrix = blended_posterior[["p_trending", "p_choppy", "p_stress"]].values  # (T, 3)

    # BOCPD pi_t aligned to dates
    if bocpd_pi_t is not None:
        pi_arr = bocpd_pi_t.reindex(dates).fillna(0.0).values
    else:
        pi_arr = np.zeros(len(dates))

    # ── Build IC cube (T, S, B) — unifies all three IC weight modes ───────
    # All modes ultimately produce a (T, S, B) array; static modes broadcast
    # via np.newaxis rather than allocating the full T × S × B tensor.
    _first_val = next(iter(ic_book_weights.values())) if ic_book_weights else None

    if ic_book_weights is None:
        # Uniform across all times and assets: (1, S, B) broadcasts to (T, S, B)
        ic_cube = np.full((1, n_symbols, n_books), 1.0 / n_books)

    elif isinstance(_first_val, pd.DataFrame):
        # Rolling (time-varying): build (T, S, B) from per-book DataFrames
        ic_cube = np.stack(
            [
                np.maximum(
                    0.0,
                    ic_book_weights[b]
                    .reindex(index=dates, columns=ref_cols)
                    .ffill()
                    .fillna(1.0 / n_books)
                    .values,
                )
                for b in V4_BOOKS
            ],
            axis=2,
        )  # (T, S, B)

    elif isinstance(_first_val, pd.Series):
        # Static per-asset: (1, S, B) broadcasts to (T, S, B)
        ic_matrix = np.array(
            [
                [max(0.0, float(ic_book_weights[b].get(a, 0.0))) for b in V4_BOOKS]
                for a in ref_cols
            ],
            dtype=float,
        )  # (S, B)
        ic_cube = ic_matrix[np.newaxis, :, :]  # (1, S, B)

    else:
        # Book-level float: same weight for every asset → (1, S, B)
        ic_arr = np.array([float(ic_book_weights[b]) for b in V4_BOOKS])
        ic_arr = ic_arr / (ic_arr.sum() + 1e-12)
        ic_cube = np.tile(ic_arr, (1, n_symbols, 1))  # (1, S, B)

    # ── Build phi_matrix (T, B) — requires loop for per-date BOCPD override ─
    # authority_override (WS-B): per-date learned authority M(t) (T, 3, 3).
    # Default None → fixed heuristic SCALAR_MATRIX via compute_regime_scalar
    # (bit-exact with the pre-WS-B path); the BOCPD override then blends toward
    # whichever M is in force for that date.
    _use_auth = authority_override is not None
    _auth = np.asarray(authority_override, dtype=float) if _use_auth else None
    phi_matrix = np.zeros((len(dates), n_books))
    for t_idx in range(len(dates)):
        posterior = post_matrix[t_idx]
        if _use_auth:
            M_t = _auth[t_idx]
            phi = M_t @ posterior
        else:
            M_t = SCALAR_MATRIX
            phi = compute_regime_scalar(posterior)
        phi = apply_bocpd_override(phi, float(pi_arr[t_idx]), M_t)
        phi_matrix[t_idx] = phi

    # ── Vectorised per-asset combination ──────────────────────────────────
    # raw_w[t, s, b] = phi[t, b] * ic_cube[t_or_1, s, b]
    raw_w = phi_matrix[:, np.newaxis, :] * ic_cube  # (T, S, B)
    total = raw_w.sum(axis=2, keepdims=True)         # (T, S, 1)

    uniform_fallback = np.full((1, n_symbols, n_books), 1.0 / n_books)
    # Safe divide: where total <= 1e-12 (every book has <=0 IC for that asset/date)
    # fall back to uniform book weights. Compute raw_w / total only where total is
    # nonzero so the masked path never triggers a divide-by-zero RuntimeWarning.
    # Bit-exact with the prior np.where(total > 1e-12, raw_w / total, uniform): the
    # selected branch is identical; only the suppressed-NaN branch differs.
    safe_total = np.where(total > 1e-12, total, 1.0)
    final_weights = np.where(total > 1e-12, raw_w / safe_total, uniform_fallback)

    score_matrix = np.stack(
        [aligned[b].values for b in V4_BOOKS], axis=2
    )  # (T, S, B)

    net = (score_matrix * final_weights).sum(axis=2)  # (T, S)

    return pd.DataFrame(net, index=dates, columns=ref_cols)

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
# v4 Net forecast — 3-book architecture
# ---------------------------------------------------------------------------

def compute_net_forecast_v4(
    book_scores: dict[str, pd.DataFrame],
    blended_posterior: pd.DataFrame,
    bocpd_pi_t: pd.Series | None = None,
    ic_book_weights: dict[str, float] | None = None,
    normalize: bool = True,
    target_scale: float = 0.50,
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
    ic_book_weights : dict[str, float], optional
        JS-shrunk cross-book weights from ``compute_book_weights()``.
        Must have keys "tf", "ct", "fc" and sum to 1.0.
        If None, uniform weights (1/3 each) are used.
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

    Combination formula (per date d)
    ---------------------------------
        phi[d]         = SCALAR_MATRIX @ posterior[d]          # (3,) regime scalars
        phi[d]         = apply_bocpd_override(phi, pi_t[d], M) # BOCPD adjustment
        ic             = [ic_tf, ic_ct, ic_fc]                 # (3,) JS-shrunk weights
        raw_w[d]       = phi[d] * ic                           # element-wise product
        final_w[d]     = raw_w[d] / sum(raw_w[d])             # normalize to sum=1
        forecast[d, s] = sum_i final_w[d, i] * book_score_i[d, s]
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

    # Default IC weights: uniform
    if ic_book_weights is None:
        ic_arr = np.ones(3) / 3.0
    else:
        ic_arr = np.array([ic_book_weights[b] for b in V4_BOOKS], dtype=float)
        ic_arr = ic_arr / (ic_arr.sum() + 1e-12)  # renormalize for safety

    # Align all book score dataframes to the posterior index
    dates = blended_posterior.index
    ref_cols = next(iter(scores.values())).columns.tolist()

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

    # Build per-date final weights matrix (T, 3)
    final_weights = np.zeros((len(dates), 3))
    for t_idx in range(len(dates)):
        posterior = post_matrix[t_idx]
        phi = compute_regime_scalar(posterior)
        phi = apply_bocpd_override(phi, float(pi_arr[t_idx]), SCALAR_MATRIX)
        raw_w = phi * ic_arr
        total = raw_w.sum()
        if total < 1e-12:
            final_weights[t_idx] = ic_arr  # fallback to IC weights
        else:
            final_weights[t_idx] = raw_w / total

    # Vectorised net forecast: sum_i w_i * score_i
    score_matrix = np.stack(
        [aligned[b].values for b in V4_BOOKS], axis=2
    )  # (T, S, 3)

    # final_weights[:, None, :] broadcasts to (T, 1, 3), multiply then sum over books
    net = (score_matrix * final_weights[:, np.newaxis, :]).sum(axis=2)  # (T, S)

    return pd.DataFrame(net, index=dates, columns=ref_cols)

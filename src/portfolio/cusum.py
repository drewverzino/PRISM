"""CUSUM filter for event-triggered CTL/CTS evaluation.

CTL and CTS are event-driven books — capitulation events and FOMO blow-offs
don't arrive on a weekly schedule. Evaluating them every week produces
spurious signals during quiet markets and unnecessary transaction costs.

The symmetric CUSUM filter detects when a cumulative sum of returns crosses
a threshold, signaling a "significant event" worth acting on. Only on days
when the CUSUM fires should CTL/CTS signals be evaluated; all other days
output zero.

threshold=0.05 (5% cumulative move) is the default prior. Empirically it fires
far more often than the original 15–25/yr design estimate: on BTC daily log
returns 2021–2026 (n=2002 days, measured 2026-07-03), ~71 events/yr at 0.05,
~57/yr at 0.06 (n=315; the production trending/choppy threshold in
S30_REGIME_CUSUM), ~42/yr at 0.08 (stress). In the v5 pipeline the practical
rebalance cadence is much lower than the event rate because events only mark
rebalance *eligibility* — the rebal_threshold band and max_rebal_interval_days
still gate execution.

Source: López de Prado, *Advances in Financial Machine Learning*, Ch. 2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd



def symmetric_cusum_filter(
    returns: pd.Series,
    threshold: float = 0.05,
) -> pd.Index:
    """Detect significant cumulative price moves.

    Parameters
    ----------
    returns:
        Daily log returns (date-indexed Series).
    threshold:
        Cumulative return threshold for triggering an event.
        Default 0.05 (5% move in either direction).

    Returns
    -------
    pd.Index
        Dates on which the CUSUM filter fires.
    """
    t_events = []
    s_pos = 0.0
    s_neg = 0.0

    for t, r in returns.items():
        if np.isnan(r):
            continue
        s_pos = max(0.0, s_pos + r)
        s_neg = min(0.0, s_neg + r)
        if s_pos > threshold:
            s_pos = 0.0
            t_events.append(t)
        elif s_neg < -threshold:
            s_neg = 0.0
            t_events.append(t)

    return pd.Index(t_events)


def adaptive_cusum_filter(
    returns: pd.Series,
    k: float = 2.5,
    ewm_span: int = 63,
) -> pd.Index:
    """CUSUM with volatility-adaptive threshold.

    Replaces the fixed 5% threshold with k * sigma_ewm, where sigma_ewm
    is the exponentially-weighted moving standard deviation of daily returns.

    At k=2.5:
    - Normal BTC vol (sigma ~2.5%): threshold ~6.25%
    - Crypto winter (sigma ~1.5%): threshold ~3.75%
    - Crisis (sigma ~5%): threshold ~12.5%

    Targets 2-4 events per month for BTC. Harvey, Leybourne & Sollis
    (2023, J Financial Econometrics): standard CUSUM false positive rates
    exceeded 0.33 when volatility shifted; adaptive threshold reduces to ~0.13.

    Parameters
    ----------
    returns:
        Daily log returns (date-indexed Series).
    k:
        Multiplier for the EWM standard deviation. Default 2.5.
    ewm_span:
        Span for the exponentially-weighted standard deviation. Default 63
        (~3 months, smooths out short-term vol spikes).

    Returns
    -------
    pd.Index
        Dates on which the adaptive CUSUM filter fires.
    """
    sigma_ewm = returns.ewm(span=ewm_span, min_periods=1).std()

    t_events: list = []
    s_pos = 0.0
    s_neg = 0.0

    for t, r in returns.items():
        if np.isnan(r):
            continue

        # Adaptive threshold: k * local vol estimate
        sigma_t = sigma_ewm.get(t, np.nan)
        if np.isnan(sigma_t) or sigma_t <= 0:
            thresh = 0.05  # Fallback during burn-in
        else:
            thresh = k * sigma_t

        s_pos = max(0.0, s_pos + r)
        s_neg = min(0.0, s_neg + r)

        if s_pos > thresh:
            s_pos = 0.0
            t_events.append(t)
        elif s_neg < -thresh:
            s_neg = 0.0
            t_events.append(t)

    return pd.Index(t_events)


def gate_ctlcts_on_cusum(
    ctl_scores: pd.DataFrame,
    cts_scores: pd.DataFrame,
    cusum_events: pd.Index,
    decay_days: int = 14,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scale CTL/CTS signals by a decaying weight after CUSUM events.

    Instead of a binary gate (0 or 1), the signal decays linearly from 1.0
    on the event day to 0.0 after ``decay_days``. This preserves the
    event-driven philosophy while giving contrarian signals some persistence
    after significant price moves, reducing wasted regime weight.

    Parameters
    ----------
    ctl_scores:
        CTL book output (dates x symbols).
    cts_scores:
        CTS book output (dates x symbols).
    cusum_events:
        Dates from :func:`symmetric_cusum_filter`.
    decay_days:
        Number of days over which the signal decays from 1.0 to 0.0.
        Default 14 (two weeks of persistence).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (ctl_gated, cts_gated) -- same shape as inputs. Signal scaled by
        decay weight: 1.0 on event day, 0.0 after decay_days.
    """
    dates = ctl_scores.index
    decay_weight = pd.Series(0.0, index=dates)

    for event_date in cusum_events:
        if event_date not in dates:
            continue
        idx = dates.get_loc(event_date)
        for d in range(decay_days + 1):
            pos = idx + d
            if pos >= len(dates):
                break
            w = 1.0 - d / decay_days
            # Take the max in case overlapping events create higher weight
            decay_weight.iloc[pos] = max(decay_weight.iloc[pos], w)

    ctl_gated = ctl_scores.mul(decay_weight, axis=0)
    cts_gated = cts_scores.mul(decay_weight, axis=0)
    return ctl_gated, cts_gated

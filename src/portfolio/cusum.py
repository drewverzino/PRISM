"""CUSUM filter for event-triggered CTL/CTS evaluation.

CTL and CTS are event-driven books — capitulation events and FOMO blow-offs
don't arrive on a weekly schedule. Evaluating them every week produces
spurious signals during quiet markets and unnecessary transaction costs.

The symmetric CUSUM filter detects when a cumulative sum of returns crosses
a threshold, signaling a "significant event" worth acting on. Only on days
when the CUSUM fires should CTL/CTS signals be evaluated; all other days
output zero.

threshold=0.05 (5% cumulative move) is the default prior. At this level,
expect 15–25 events per year for BTC — matching the actual frequency of
meaningful contrarian opportunities. Calibrate after 3 months of paper trading.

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


def gate_ctlcts_on_cusum(
    ctl_scores: pd.DataFrame,
    cts_scores: pd.DataFrame,
    cusum_events: pd.Index,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Zero out CTL/CTS signals on non-event days.

    Parameters
    ----------
    ctl_scores:
        CTL book output (dates × symbols).
    cts_scores:
        CTS book output (dates × symbols).
    cusum_events:
        Dates from :func:`symmetric_cusum_filter`.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (ctl_gated, cts_gated) — same shape as inputs. Non-event days = 0.
    """
    is_event = ctl_scores.index.isin(cusum_events).astype(float)
    ctl_gated = ctl_scores.mul(is_event, axis=0)
    cts_gated = cts_scores.mul(is_event, axis=0)
    return ctl_gated, cts_gated

"""Triple-barrier labeling for trade outcome classification.

For each entry bar, find which barrier is hit first:
  +1: profit target hit (upper barrier) — trade succeeded
  -1: stop loss hit (lower barrier) — trade failed
   0: vertical barrier (max hold time expired) — inconclusive

Book-specific barrier parameters (first-principles priors, NOT optimized):

    Book  Upper(profit)  Lower(stop)  Max hold  Side
    TFL   +12%          -6%          28 days   long
    TFS   +12%          -6%          14 days   short
    CTL   +20%          -8%          42 days   long
    CTS   +15%          -7%          21 days   short

These serve two purposes:
1. Target variable (y) for the meta-labeling model (future enhancement)
2. Position exit logic for live trading

Labeling cadence is daily (not weekly) to maximize training observations
for the meta-labeling model. A position entered on Monday is labeled with
a triple-barrier outcome starting from Monday's close, not Friday's.

Vertical barrier (label=0) handling: included in meta-labeling training.
The meta-model learns that inconclusive trades should receive reduced sizing.

Source: López de Prado, *Advances in Financial Machine Learning*, Ch. 3.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Barrier parameters per book (locked from first principles)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BarrierParams:
    """Barrier parameters for a single book."""
    upper_pct: float   # profit target (positive)
    lower_pct: float   # stop loss (negative)
    max_hold: int      # maximum holding period in bars (days)
    side: int          # +1 = long, -1 = short


BOOK_BARRIERS: dict[str, BarrierParams] = {
    "tfl": BarrierParams(upper_pct=0.12, lower_pct=-0.06, max_hold=28, side=1),
    "tfs": BarrierParams(upper_pct=0.12, lower_pct=-0.06, max_hold=14, side=-1),
    "ctl": BarrierParams(upper_pct=0.20, lower_pct=-0.08, max_hold=42, side=1),
    "cts": BarrierParams(upper_pct=0.15, lower_pct=-0.07, max_hold=21, side=-1),
}


# ---------------------------------------------------------------------------
# Labeling function
# ---------------------------------------------------------------------------

def triple_barrier_labels(
    close: pd.Series,
    upper_pct: float,
    lower_pct: float,
    max_hold: int,
    side: int = 1,
) -> pd.DataFrame:
    """Compute triple-barrier labels for each bar.

    Parameters
    ----------
    close:
        Daily close price Series (date-indexed).
    upper_pct:
        Profit target as fraction of entry price (positive, e.g., 0.12 = 12%).
    lower_pct:
        Stop loss as fraction of entry price (negative, e.g., -0.06 = -6%).
    max_hold:
        Maximum holding period in bars (days).
    side:
        +1 for long trades (TFL, CTL), -1 for short trades (TFS, CTS).

    Returns
    -------
    pd.DataFrame
        Columns: ``["label", "hit_barrier", "return"]``.
        Index: entry dates.
        ``label``: +1 (profit), -1 (stop), 0 (time expiry).
        ``hit_barrier``: "upper", "lower", or "vertical".
        ``return``: realized return at the barrier hit.
    """
    prices = close.values
    dates = close.index
    n = len(prices)
    results = []

    for t in range(n - max_hold):
        entry = prices[t]
        window = prices[t + 1: t + max_hold + 1]

        if side == 1:  # long
            upper_price = entry * (1 + upper_pct)
            lower_price = entry * (1 + lower_pct)
            hit_upper = window >= upper_price
            hit_lower = window <= lower_price
        else:  # short: price drop = profit, price rise = stop
            upper_price = entry * (1 - upper_pct)   # profit for short
            lower_price = entry * (1 + abs(lower_pct))  # stop for short
            hit_upper = window <= upper_price
            hit_lower = window >= lower_price

        idx_upper = np.argmax(hit_upper) if hit_upper.any() else None
        idx_lower = np.argmax(hit_lower) if hit_lower.any() else None

        if idx_upper is not None and idx_lower is not None:
            if idx_upper <= idx_lower:
                label = 1
                barrier = "upper"
                exit_price = window[idx_upper]
            else:
                label = -1
                barrier = "lower"
                exit_price = window[idx_lower]
        elif idx_upper is not None:
            label = 1
            barrier = "upper"
            exit_price = window[idx_upper]
        elif idx_lower is not None:
            label = -1
            barrier = "lower"
            exit_price = window[idx_lower]
        else:
            label = 0
            barrier = "vertical"
            exit_price = window[-1] if len(window) > 0 else entry

        ret = (exit_price / entry - 1) * side

        results.append({
            "label": label,
            "hit_barrier": barrier,
            "return": ret,
        })

    return pd.DataFrame(results, index=dates[:n - max_hold])


def label_book(
    close: pd.Series,
    book_name: str,
) -> pd.DataFrame:
    """Convenience: label using the locked barrier params for a book.

    Parameters
    ----------
    close:
        Daily close price (date-indexed).
    book_name:
        One of "tfl", "tfs", "ctl", "cts".

    Returns
    -------
    pd.DataFrame
        Triple-barrier labels. See :func:`triple_barrier_labels`.
    """
    bp = BOOK_BARRIERS[book_name]
    return triple_barrier_labels(
        close,
        upper_pct=bp.upper_pct,
        lower_pct=bp.lower_pct,
        max_hold=bp.max_hold,
        side=bp.side,
    )

"""Adaptive IC estimation window -- PRISM v4 Step 6A.

Uses the MAP run-length from the BOCPD posterior to set the IC window
width W_t for each book, clipped to [W_min, W_max] per-book bounds.

Design rationale
----------------
After a changepoint, the BOCPD MAP run-length r* is small (near 0).
A small r* suggests the recent regime is new -- we should use a shorter
window to avoid contaminating IC estimates with pre-changepoint data.
As the run-length grows, the window widens toward the book maximum.

Window formula:  W_t = clip(W_min + r*, W_min, W_max)

The clip replaces the run-length directly:
    r* = 0  ->  W_t = W_min  (fresh regime, short window)
    r* >= (W_max - W_min)  ->  W_t = W_max  (stable regime, full window)

Per-book bounds (from spec):
    TF: W_min=21d,  W_max=94d   (short-cycle signals, fast refit)
    CT: W_min=63d,  W_max=126d  (cycle signals, slower refit)
    FC: W_min=21d,  W_max=105d  (funding/carry, medium refit)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.regime.bocpd import BOCPDState

# ---------------------------------------------------------------------------
# Per-book window bounds (days)
# ---------------------------------------------------------------------------

WINDOW_BOUNDS: dict[str, tuple[int, int]] = {
    "tf": (21, 94),
    "ct": (63, 126),
    "fc": (21, 105),
}


def compute_adaptive_window(
    returns: pd.Series,
    book: str,
    hazard_lambda: float = 1.0 / 252,
) -> pd.Series:
    """Compute the adaptive IC window width W_t for each date in *returns*.

    Parameters
    ----------
    returns : pd.Series
        Daily log-returns (or any scalar series used as the BOCPD input).
        NaN values are skipped; state is not updated on missing obs.
    book : str
        One of "tf", "ct", "fc". Determines W_min and W_max.
    hazard_lambda : float
        Hazard rate passed to BOCPD. Default 1/252.

    Returns
    -------
    pd.Series
        Integer window widths (in days), same index as *returns*.
        NaN where *returns* is NaN.
    """
    if book not in WINDOW_BOUNDS:
        raise ValueError(f"Unknown book {book!r}. Must be one of {list(WINDOW_BOUNDS)}")

    w_min, w_max = WINDOW_BOUNDS[book]
    state = BOCPDState(hazard_lambda=hazard_lambda)

    w_series = pd.Series(np.nan, index=returns.index, dtype=float)

    for date, val in returns.items():
        if np.isnan(val):
            continue
        state.update(float(val))
        r_map = state.map_run_length()
        w_t = int(np.clip(w_min + r_map, w_min, w_max))
        w_series.loc[date] = w_t

    return w_series

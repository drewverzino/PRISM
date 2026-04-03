"""Signal combination: net forecast per asset from 4 book scores × regime weights.

The net forecast is a single signed value per asset per date, representing
the portfolio's directional conviction after regime conditioning.
Positive = net long, negative = net short.

This module does NOT apply the exposure scalar — that belongs in the
constructor step where it scales the final position sizes.
"""

from __future__ import annotations

import pandas as pd

from src.regime.templates import BOOKS


def compute_net_forecast(
    book_scores: dict[str, pd.DataFrame],
    regime_weights: pd.DataFrame,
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

    Returns
    -------
    pd.DataFrame
        Shape ``(dates × symbols)``.  Values are the regime-weighted sum
        of the four book scores.  Can exceed [-1, +1] in principle (the
        blend is a weighted average, but NaN fill introduces asymmetry).
    """
    # Get the common date index from regime weights
    dates = regime_weights.index
    # Determine symbols from first available book
    symbols = next(iter(book_scores.values())).columns.tolist()

    result = pd.DataFrame(0.0, index=dates, columns=symbols)

    for book in BOOKS:
        scores = book_scores[book].reindex(index=dates, columns=symbols).fillna(0.0)
        weights = regime_weights[book]  # Series indexed by date
        # Multiply each row of scores by the corresponding book weight
        result += scores.mul(weights, axis=0)

    return result

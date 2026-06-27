"""Equal-weight de-contaminated book score — the per-book ML floor (spec §8).

Equal-weight (unit-weight) NaN-aware average of the SAME feature panels the ML
model sees, squashed by tanh into [-1,+1]. No hindsight selection, no fitted
weights: isolates whether learned aggregation beats naive pooling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.signal_processing import weighted_composite


def equal_weight_book_score(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """tanh(equal_weight_mean(panels) / 2), clipped to [-1, +1].

    Parameters
    ----------
    panels:
        {feature_name: DataFrame(dates × assets)}, z-score values.
        Must be the same panels passed to the ML model — no post-hoc selection.

    Returns
    -------
    pd.DataFrame
        Same shape as each panel in *panels*, values in [-1, +1].
        NaN cells propagate where all features are NaN for a (date, asset) pair.
    """
    weights = {name: 1.0 for name in panels}
    composite = weighted_composite(panels, weights)
    return np.tanh(composite / 2).clip(-1.0, 1.0)

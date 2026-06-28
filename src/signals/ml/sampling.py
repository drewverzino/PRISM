"""Disjoint phase-offset subsampling for overlapping fixed-horizon labels.

A fwd-``h`` label sampled at every date overlaps its ``h-1`` neighbours, so the naive
effective sample size is ≈ ``n/h``. Partitioning the ordered dates into ``h`` phase classes
by position (``pos % h``) makes the labels *within* each class exactly ``h`` apart — hence
non-overlapping and genuinely independent. Fitting one model per phase and averaging their
predictions uses the whole sample while denying any single model the chance to overfit a run
of autocorrelated overlapping observations.

Note: scalar López de Prado uniqueness weights are ≈ uniform (= ``1/h``) on a complete daily
grid and therefore a near-no-op for the point estimate; the redundancy must be attacked via
the fitting procedure (this subsampling), not a scalar weight.
"""

from __future__ import annotations

import pandas as pd


def phase_subsample_masks(dates: pd.Index, h: int) -> list[pd.Series]:
    """Split *dates* into ``h`` disjoint phase-offset boolean masks.

    Phase ``k`` (for ``k`` in ``0..h-1``) selects the dates at positions
    ``k, k+h, k+2h, …``. The masks are mutually exclusive and jointly exhaustive, and the
    selected positions within a phase are exactly ``h`` apart. ``h == 1`` returns a single
    all-True mask (the full overlapping sample).
    """
    if h < 1:
        raise ValueError(f"h must be >= 1, got {h}")
    positions = pd.Series(range(len(dates)), index=dates)
    return [(positions % h == k) for k in range(h)]

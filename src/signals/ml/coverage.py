"""Per-fold coverage handling for the per-book ML design matrix (spec §6).

Drop feature columns that are insufficiently covered on the *training* rows, then
zero-impute the survivors. Centered z-score signals impute to 0, which is causal
(no future information used).

**Available-since coverage (2026-06-27):** coverage is measured from each feature's
first non-NaN training row to the train end, NOT over the whole (anchored-start,
expanding) window. A late-arriving data source — e.g. liquidations beginning
2021-09 — must not be penalized for predating its own existence: with an anchored
2020 start, a fraction-over-the-whole-window gate structurally drops it in every
fold even once it is densely present. This gate judges a feature on its
post-inception coverage instead, with a minimum-availability guard so a column that
only just appeared (no usable history) does not qualify."""
from __future__ import annotations

import pandas as pd


def select_covered_columns(
    panels: dict[str, pd.DataFrame],
    train_mask: pd.Series,
    min_coverage: float = 0.60,
    min_avail_frac: float = 0.25,
) -> list[str]:
    """Names of panels well-covered over their *available* period in the train window.

    For each panel, find its first non-NaN training row (its inception within the
    window), then measure coverage = fraction of non-NaN cells across all assets over
    ``[inception, train_end]``.  The panel is kept iff that coverage is
    ``>= min_coverage`` AND its available span is ``>= min_avail_frac`` of the train
    window (so a feature that only just appeared, with no real history, is excluded).

    This replaces the prior whole-window fraction, which penalized late-arriving
    features for the dates that predate their data source.

    ``train_mask`` must share each panel's index.
    """
    train_idx = train_mask[train_mask].index
    n = len(train_idx)
    kept = []
    for name, panel in panels.items():
        block = panel.reindex(index=train_idx)
        present = block.notna().any(axis=1)
        if not present.any():
            continue  # feature never present in the train window
        first_pos = int(present.to_numpy().argmax())  # first non-NaN row
        avail = block.iloc[first_pos:]
        if len(avail) < min_avail_frac * n:
            continue  # available too briefly to be a usable feature
        if float(avail.notna().mean().mean()) >= min_coverage:
            kept.append(name)
    return kept


def zero_impute(df: pd.DataFrame) -> pd.DataFrame:
    """Fill NaN with 0.0 (valid for centered z-score features)."""
    return df.fillna(0.0)

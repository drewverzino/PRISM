"""Per-fold coverage handling for the per-book ML design matrix (spec §6).

Drop feature columns whose non-NaN coverage on the *training* rows is below a
threshold, then zero-impute the survivors. Centered z-score signals impute to 0,
which is causal (no future information used)."""
from __future__ import annotations

import pandas as pd


def select_covered_columns(
    panels: dict[str, pd.DataFrame], train_mask: pd.Series, min_coverage: float = 0.60
) -> list[str]:
    """Names of panels whose train-row coverage >= ``min_coverage``.

    Coverage = fraction of non-NaN cells across all assets on training dates.

    ``train_mask`` must share each panel's index; ``panel.loc[train_mask[train_mask].index]``
    raises ``KeyError`` on a mismatched index — a loud failure by design.
    """
    kept = []
    for name, panel in panels.items():
        train_block = panel.loc[train_mask[train_mask].index]
        coverage = float(train_block.notna().mean().mean())
        if coverage >= min_coverage:
            kept.append(name)
    return kept


def zero_impute(df: pd.DataFrame) -> pd.DataFrame:
    """Fill NaN with 0.0 (valid for centered z-score features)."""
    return df.fillna(0.0)

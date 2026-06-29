"""Assemble the registered recipes into causal (dates x assets) feature panels."""
from __future__ import annotations

import pandas as pd

from src.signals.ml.feature_pool.registry import REGISTRY


def build_feature_library(fs) -> dict[str, pd.DataFrame]:
    """Execute every RecipeSpec.build(fs) -> {name: (dates x assets) panel}.

    Panels are reindexed to fs._symbols (consistent grid for partition + provider).
    No imputation across gaps.
    """
    cols = list(fs._symbols)
    return {spec.name: spec.build(fs).reindex(columns=cols) for spec in REGISTRY}


def build_daily_feature_library(fs) -> dict[str, pd.DataFrame]:
    """Execute every DAILY_REGISTRY recipe -> {name: (dates x assets) panel}."""
    from src.signals.ml.feature_pool.registry_daily import DAILY_REGISTRY
    cols = list(fs._symbols)
    return {spec.name: spec.build(fs).reindex(columns=cols) for spec in DAILY_REGISTRY}


def build_combined_feature_library(fs) -> dict[str, pd.DataFrame]:
    """Union of the slow (weekly REGISTRY, multi-horizon) and fast (daily DAILY_REGISTRY,
    intraday + short-horizon) feature libraries: 292 + 82 = 374 causal (dates x assets)
    panels, zero name overlap. Slow features make pooled predictions persist (lower
    turnover); fast features carry the short-horizon signal. Used by the turnover-frontier
    experiment as the default pool.
    """
    return {**build_feature_library(fs), **build_daily_feature_library(fs)}


def library_coverage(library: dict[str, pd.DataFrame]) -> dict[str, float]:
    """Empirical coverage fraction (non-NaN cells) per feature — reporting only.

    An empty panel (a feature with no data on this store/window) has coverage 0.0,
    not NaN — there are zero cells present.
    """
    out: dict[str, float] = {}
    for name, panel in library.items():
        out[name] = 0.0 if panel.size == 0 else float(panel.notna().to_numpy().mean())
    return out

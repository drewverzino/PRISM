"""DEPRECATED thin wrapper around src.portfolio.pipeline_v4.run_v4_pipeline.

This module used to contain a parallel v4 pipeline implementation that drifted
from cli.py's version. As of Phase 2 of the v5 pipeline refactor
(docs/superpowers/plans/2026-04-11-v5-pipeline-refactor.md Task 9), it is a
thin wrapper that calls the canonical unified pipeline and adapts the result
shape for backward compatibility with autoresearch/diagnose.py.

Phase 5 may delete this file entirely and migrate diagnose.py to import
`run_v4_pipeline` directly. Until then, the legacy `run_backtest_pipeline` +
`PipelineResult` interface is preserved here.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Project root on path (allows running this module standalone and from tests)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.features import FeatureStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline  # noqa: E402


# ---------------------------------------------------------------------------
# Legacy result container (preserved for diagnose.py backward compat)
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """Legacy result dataclass used by autoresearch/diagnose.py.

    Adapted from src.portfolio.pipeline_v4.PipelineResult by
    `run_backtest_pipeline` below. The new canonical shape exposes
    more fields, but diagnose.py consumes this legacy interface.
    """
    # Core backtest outputs
    weekly_returns: pd.Series
    weekly_weights: list[pd.Series]
    weekly_dates: pd.Index
    regime_labels: pd.Series
    book_scores: dict[str, pd.DataFrame]
    net_forecast: pd.DataFrame
    conviction: pd.DataFrame
    n_weeks: int
    blended_posterior: pd.DataFrame
    bocpd_pi_t: pd.Series
    ic_book_weights: dict[str, float]

    # Sizing chain diagnostics
    mean_abs_forecast: float = 0.0
    mean_conviction: float = 0.0
    mean_exposure_scalar: float = 0.0
    mean_abs_weight: float = 0.0
    pct_granularity_killed: float = 0.0


# ---------------------------------------------------------------------------
# Pipeline runner — thin adapter around the v4 canonical pipeline
# ---------------------------------------------------------------------------

def run_backtest_pipeline(
    fs: FeatureStore,
    symbols: Optional[list[str]] = None,
    end_idx: Optional[int] = None,  # accepted for backward compat, not used
    book_scores: Optional[dict[str, pd.DataFrame]] = None,
    nav: float = 20_000,
    cost_bps: float = 0.0012,  # accepted for backward compat, not used
) -> PipelineResult:
    """Run the v4 backtest pipeline via the canonical unified runner.

    Thin wrapper around `src.portfolio.pipeline_v4.run_v4_pipeline`. The
    signature accepts the legacy kwargs (`end_idx`, `cost_bps`) for backward
    compatibility but ignores them — they were never honored in the old
    implementation as meaningful tuning knobs.

    Parameters
    ----------
    fs:
        FeatureStore pre-configured for the desired date range.
    symbols:
        Universe of symbols. If None, uses ``src.config.DEFAULT_SYMBOLS``.
    book_scores:
        Optional pre-computed book scores (used by diagnose.py for leave-one-out
        ablation). When provided, signals are not recomputed.

    Returns
    -------
    PipelineResult
        Legacy-shape result for diagnose.py backward compatibility.
    """
    if symbols is None:
        from src.config import DEFAULT_SYMBOLS
        symbols = list(DEFAULT_SYMBOLS)

    # Delegate to the unified pipeline
    result = run_v4_pipeline(
        fs,
        symbols,
        nav_start=nav,
        book_scores_override=book_scores,
    )

    # Adapt to the legacy PipelineResult shape
    # regime_labels: derive dominant state from the v4 blended_posterior
    if result.blended_posterior is not None:
        regime_cols = [c for c in ["p_trending", "p_choppy", "p_stress"]
                       if c in result.blended_posterior.columns]
        if regime_cols:
            regime_labels_raw = result.blended_posterior[regime_cols].idxmax(axis=1)
            # Strip "p_" prefix to match the legacy 'trending'/'choppy'/'stress' format
            regime_labels = regime_labels_raw.str.replace("p_", "", regex=False)
            regime_labels.name = "regime_label"
        else:
            regime_labels = pd.Series(dtype=object, name="regime_label")
    else:
        regime_labels = pd.Series(dtype=object, name="regime_label")

    sizing = result.sizing_diagnostics or {}

    return PipelineResult(
        weekly_returns=result.weekly_returns,
        weekly_weights=result.weekly_weights,
        weekly_dates=result.weekly_returns.index,
        regime_labels=regime_labels,
        book_scores=result.book_scores or {},
        net_forecast=result.net_forecast if result.net_forecast is not None else pd.DataFrame(),
        conviction=result.conviction if result.conviction is not None else pd.DataFrame(),
        n_weeks=int(len(result.weekly_returns)),
        blended_posterior=result.blended_posterior if result.blended_posterior is not None else pd.DataFrame(),
        bocpd_pi_t=pd.Series(dtype=float, name="bocpd_pi_t"),  # not exposed by v5 pipeline (not used by diagnose.py)
        ic_book_weights={},  # not exposed by v5 pipeline (not used by diagnose.py)
        mean_abs_forecast=float(sizing.get("mean_abs_forecast", 0.0)),
        mean_conviction=float(sizing.get("mean_conviction", 0.0)),
        mean_exposure_scalar=float(sizing.get("mean_exposure_scalar", 0.0)),
        mean_abs_weight=float(sizing.get("mean_abs_weight", 0.0)),
        pct_granularity_killed=float(sizing.get("pct_granularity_killed", 0.0)),
    )

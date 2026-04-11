"""Canonical v4 portfolio pipeline — single source of truth.

This module replaces three previously-divergent pipelines:
- `cli.py._run_pipeline_v4` (production)
- `autoresearch/evaluate_portfolio.py._run_pipeline` (autoresearch Tier 2)
- `autoresearch/_pipeline.py` (diagnostics)

All three are thin wrappers around `run_v4_pipeline` after the Phase 2 refactor.

The pipeline supports two execution modes:
- Legacy weekly mode (`enable_daily_mode=False`, default during Phase 2/3): exact
  reproduction of the current `cli.py._run_pipeline_v4` behavior for backward compat.
- Daily mode (`enable_daily_mode=True`, default after Phase 4): iterates day-by-day
  with full RiskManager and global CUSUM-cadence rebalancing.

Design spec: docs/superpowers/specs/2026-04-11-v5-pipeline-refactor-design.md
Implementation plan: docs/superpowers/plans/2026-04-11-v5-pipeline-refactor.md
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.data.features import FeatureStore

log = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Full output of a v4 pipeline run.

    The first two fields (`weekly_returns`, `rule_states`) match the legacy tuple
    return so existing callers can unpack them unchanged. Additional fields are
    new diagnostics introduced by the v5 refactor.
    """
    weekly_returns: pd.Series
    rule_states: pd.DataFrame
    # New in v5 — all optional for backward compat with the legacy tuple return
    daily_returns: Optional[pd.Series] = None
    daily_weights: Optional[pd.DataFrame] = None
    daily_nav: Optional[pd.Series] = None
    rebal_dates: list[pd.Timestamp] = field(default_factory=list)
    blended_posterior: Optional[pd.DataFrame] = None
    book_scores: Optional[dict[str, pd.DataFrame]] = None
    cusum_events: Optional[pd.DatetimeIndex] = None
    trading_symbols: list[str] = field(default_factory=list)
    config: dict = field(default_factory=dict)


def run_v4_pipeline(
    fs: FeatureStore,
    symbols: list[str],
    *,
    nav_start: float = 20_000,
    rebal_threshold: float = 0.02,
    cusum_threshold: float = 0.05,
    max_rebal_interval_days: int = 14,
    dd_full_exit: float = -0.35,
    dd_exponent: float = 1.5,
    dd_floor: float = 0.10,
    base_vol_target: float = 0.30,
    ic_curation_threshold: float = 0.08,
    # All three enable_* flags START as False during Phase 2 and Phase 3 to
    # preserve backward compatibility with the legacy weekly-mode behavior.
    # Phase 4 flips all three to True as the new v5 defaults.
    enable_risk_manager: bool = False,   # → True in Phase 4
    enable_cusum_gating: bool = False,   # → True in Phase 4
    enable_daily_mode: bool = False,     # → True in Phase 4
    cost_bps_overrides: Optional[dict[str, float]] = None,
    log_prefix: str = "v4",
) -> PipelineResult:
    """Run the v4 portfolio pipeline and return a PipelineResult.

    See the design spec for full parameter documentation.
    """
    if enable_daily_mode:
        raise NotImplementedError("Daily mode is added in Phase 3, not Phase 2")

    return _run_weekly_mode(
        fs, symbols,
        nav_start=nav_start,
        rebal_threshold=rebal_threshold,
    )


def _run_weekly_mode(
    fs: FeatureStore,
    symbols: list[str],
    *,
    nav_start: float,
    rebal_threshold: float,
) -> PipelineResult:
    """Legacy weekly-mode pipeline — exact reproduction of cli._run_pipeline_v4.

    Filled in by Task 6.
    """
    raise NotImplementedError("Filled in by Task 6")

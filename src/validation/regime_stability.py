"""Regime stability test: 2×2 grid of {low/high vol} × {positive/negative trend}.

Verifies the strategy produces positive Sharpe in at least 3 of 4 market
regimes, preventing the headline Sharpe from being driven by a single
favorable period.

Grid cells:
- (low vol, positive trend):  TFL should dominate
- (high vol, positive trend): CTL/CTS activate
- (low vol, negative trend):  Contrarian books fire
- (high vol, negative trend): Stress — exposure contracts to 40%

Pass: positive Sharpe in ≥3 of 4 cells (with ≥20 observations per cell).
NOT 4/4 — insufficient sample size at 208 weekly obs for 100% coverage.

Reference: CLAUDE.md §Validation layer, PRISM_spec_v2 §9.3.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def regime_stability_test(
    weekly_returns: pd.Series,
    vol_series: pd.Series,
    adx_series: pd.Series,
    adx_trend_threshold: float = 28.0,
    adx_chop_threshold: float = 20.0,
    min_obs_per_cell: int = 20,
) -> dict:
    """Run the 2×2 regime stability grid test.

    Parameters
    ----------
    weekly_returns:
        Portfolio-level weekly returns (date-indexed Series).
    vol_series:
        BTC 30-day Parkinson vol (date-indexed, same dates as returns).
    adx_series:
        BTC ADX(14) (date-indexed, same dates as returns).
    adx_trend_threshold:
        ADX above this = positive/trending. Default 28.
    adx_chop_threshold:
        ADX below this = negative/choppy. Default 20.
    min_obs_per_cell:
        Minimum observations required for a cell to count. Default 20.

    Returns
    -------
    dict
        ``cells``: per-cell results (sharpe, n_obs, passed).
        ``positive_cells``: count of cells with Sharpe > 0.
        ``eligible_cells``: count of cells with >= min_obs.
        ``passed``: True if positive_cells >= 3 (or >= eligible-1 if < 4 eligible).
    """
    # Align all series on common index
    df = pd.DataFrame({
        "ret": weekly_returns,
        "vol": vol_series,
        "adx": adx_series,
    }).dropna()

    vol_median = df["vol"].median()

    # Define the 4 cells
    cell_defs = {
        "low_vol_pos_trend": (df["vol"] < vol_median) & (df["adx"] > adx_trend_threshold),
        "high_vol_pos_trend": (df["vol"] >= vol_median) & (df["adx"] > adx_trend_threshold),
        "low_vol_neg_trend": (df["vol"] < vol_median) & (df["adx"] < adx_chop_threshold),
        "high_vol_neg_trend": (df["vol"] >= vol_median) & (df["adx"] < adx_chop_threshold),
    }

    cells = {}
    positive_count = 0
    eligible_count = 0

    for name, mask in cell_defs.items():
        rets = df.loc[mask, "ret"]
        n = len(rets)
        if n < min_obs_per_cell:
            cells[name] = {"sharpe": None, "n_obs": n, "passed": None, "skipped": True}
            continue

        eligible_count += 1
        sharpe = float(rets.mean() / (rets.std() + 1e-10) * np.sqrt(52))
        is_positive = sharpe > 0
        if is_positive:
            positive_count += 1
        cells[name] = {"sharpe": sharpe, "n_obs": n, "passed": is_positive, "skipped": False}

    # Pass criterion: ≥3 of 4 cells positive.
    # If fewer than 4 cells have enough data, relax to ≥(eligible - 1).
    required = min(3, max(eligible_count - 1, 1))
    passed = positive_count >= required

    return {
        "cells": cells,
        "positive_cells": positive_count,
        "eligible_cells": eligible_count,
        "required": required,
        "passed": passed,
    }

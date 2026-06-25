# src/macro/carry_sleeve.py
"""Cross-sectional carry-sleeve weekly-return construction. Pure functions, no I/O.

Turns a book forecast panel (dates × assets, values in [-1, +1]) into a single
weekly net return series, traded as a standalone vol-matched risk bucket. The
positions are gross-normalised (Σ|w| ≤ 1), lagged one week (causal), marked to
the next week's simple return, and charged turnover cost Σ|Δw|·c on execution.

Returns are SIMPLE (not log) so they compose with src.macro.combiner, which
operates in simple-return space.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_carry_sleeve_returns(
    forecast: pd.DataFrame,
    price_panel: pd.DataFrame,
    cost_decimal: dict[str, float] | float,
    rule: str = "W-FRI",
) -> pd.Series:
    """Weekly net sleeve return from a daily cross-sectional forecast panel.

    Parameters
    ----------
    forecast:
        Daily (dates × assets) signal in [-1, +1]. Positive = long that asset.
    price_panel:
        Daily close panel (dates × assets). Weekly returns are last-close pct_change.
    cost_decimal:
        Per-asset round-trip cost as a DECIMAL (e.g. 0.0040 = 40 bps), or a scalar
        applied to all assets. Charged on the per-asset position delta when traded.
    rule:
        Weekly resample anchor. Default Friday (PRISM rebalance day).

    Returns
    -------
    pd.Series
        Weekly net SIMPLE return. NaN before the first lagged position is available.
    """
    forecast = forecast.sort_index()
    price_panel = price_panel.sort_index()
    assets = [c for c in forecast.columns if c in price_panel.columns]

    # Weekly last-observation signal and weekly simple returns.
    w_sig = forecast[assets].resample(rule).last()
    w_ret = price_panel[assets].resample(rule).last().pct_change()
    w_sig = w_sig.reindex(w_ret.index)

    # Gross-normalise each row so Σ|w| ≤ 1 (rows with all-zero/NaN signal → 0 positions).
    gross = w_sig.abs().sum(axis=1)
    norm = w_sig.div(gross.where(gross > 1e-12, np.nan), axis=0).fillna(0.0)

    # Causal: position held through week t was set at the end of week t-1.
    pos = norm.shift(1)

    # Gross weekly return.
    gross_ret = (pos * w_ret).sum(axis=1, min_count=1)

    # Turnover cost on execution (per-asset |Δposition| × cost).
    if isinstance(cost_decimal, dict):
        cost_vec = pd.Series({a: float(cost_decimal.get(a, 0.0)) for a in assets})
    else:
        cost_vec = pd.Series({a: float(cost_decimal) for a in assets})
    # Initial entry is free: pos[0] is NaN (lag of undefined) → (NaN - NaN) → 0 after fillna.
    dpos = (pos - pos.shift(1)).abs().fillna(0.0)
    cost = (dpos * cost_vec).sum(axis=1)

    out = (gross_ret - cost).rename("carry_sleeve_return")
    # Rows before the first valid lagged position are NaN by construction.
    return out


def build_xs_funding_carry_returns(
    funding_panel: pd.DataFrame,
    price_panel: pd.DataFrame,
    cost_decimal: dict[str, float] | float,
    avg_days: int = 14,
    rule: str = "W-FRI",
) -> pd.Series:
    """Canonical crypto carry: long lowest-funding, short highest-funding (dollar-neutral).

    The forecast is the cross-sectional rank of NEGATED trailing-``avg_days`` funding
    (most-negative funding → strongest long), demeaned across assets each day so the
    book is dollar-neutral, then fed through the same gross-normalised lagged-position
    machinery as :func:`build_carry_sleeve_returns`. Dollar-neutrality removes the
    market-beta / carry-crash exposure that sinks the dollar-tilt FC-book sleeve.

    Parameters
    ----------
    funding_panel:
        Daily (dates × assets) funding rate panel. Negative = asset is cheap to hold
        long (longs collect funding).
    price_panel:
        Daily close panel (dates × assets). Must include all assets in ``funding_panel``.
    cost_decimal:
        Per-asset round-trip cost as a DECIMAL (e.g. 0.0040 = 40 bps), or a scalar
        applied to all assets. Identical semantics to :func:`build_carry_sleeve_returns`.
    avg_days:
        Lookback for trailing-mean funding rate (causal; no lookahead).
    rule:
        Weekly resample anchor. Default Friday (PRISM rebalance day).

    Returns
    -------
    pd.Series
        Weekly net SIMPLE return. NaN before the first lagged position is available.
    """
    funding_panel = funding_panel.sort_index()
    trailing = funding_panel.rolling(avg_days, min_periods=avg_days // 2).mean()
    # Cross-sectional demeaned, negated: positive = long carry (most-negative funding).
    signal = -trailing.sub(trailing.mean(axis=1), axis=0)
    return build_carry_sleeve_returns(signal, price_panel, cost_decimal, rule=rule)

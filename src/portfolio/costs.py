"""Transaction cost modeling and funding rate carry for PRISM backtests.

Tiered costs
------------
Per-asset round-trip transaction costs reflecting realistic market
microstructure as of 2026.  BTC/ETH trade on Coinbase CFM nano perps
(tight spreads, regulated).  SOL/AVAX/LINK perps trade on offshore
venues with wider spreads and more slippage at <$25K order sizes.

Sources:
    - BTC/ETH CFM: CryptoNinjas (July 2025 launch), Coinbase fee schedule.
    - SOL/LINK offshore: Deep Research Assessment Report (April 2026),
      estimated spread + taker + slippage for sub-$25K orders.

Funding carry
-------------
Perpetual futures funding rate P&L for held SHORT positions.
PRISM is long spot (Coinbase Advanced) / short perps (CFM nano).
Only the short leg participates in funding:
    - Positive funding (longs pay shorts, ~90% of days) → shorts RECEIVE.
    - Negative funding → shorts PAY.
Long positions are spot — no funding rate applies.

Reference: Schmeling, Schrimpf & Todorov (2023, BIS Working Paper 1087).
"""

from __future__ import annotations

import pandas as pd


# Round-trip transaction costs in decimal (not basis points).
# These are NOT optimized parameters — they are market microstructure facts.
#
# Derived from src.config.COST_BPS (basis points) so the live cost path and the
# documented per-asset table are a SINGLE source of truth. Previously this dict
# enumerated only 5 assets and every other traded asset silently fell back to
# _FALLBACK_COST (20 bps), under-costing the Phase-2 alts whose real round-trip
# cost is 40–60 bps. Sourcing from config.COST_BPS fixes that. (bps -> decimal.)
from src.config import COST_BPS as _CONFIG_COST_BPS  # noqa: E402

DEFAULT_COST_BPS: dict[str, float] = {
    sym: bps / 10_000.0 for sym, bps in _CONFIG_COST_BPS.items()
}

# Fallback cost for any asset not in the dictionary (rare now that all 18
# traded assets are enumerated in config.COST_BPS).
_FALLBACK_COST = 0.0020  # 20 bps


def drift_weights(
    prev_weights: pd.Series,
    asset_returns: pd.Series,
) -> pd.Series:
    r"""Drift held portfolio weights forward by realized returns.

    A position held without trading drifts as its asset moves: its notional
    grows by :math:`(1 + r_i)` while NAV grows by the portfolio's gross return
    :math:`(1 + \sum_j w_j r_j)`. The post-drift weight is therefore

    .. math::
        w^{\text{drift}}_i = \frac{w_i\,(1 + r_i)}{1 + \sum_j w_j r_j}

    Differencing a NEW target against these *drifted* weights — rather than the
    stale rebalance snapshot — is the correct turnover/cost basis: it removes
    the portion of the apparent weight change that the market produced for free.
    Using the raw snapshot (``new - prev``) over-states turnover whenever held
    positions have drifted toward the new target.

    Signed weights are handled directly (longs > 0, shorts < 0), so the formula
    is valid for the long/short, leveraged book.

    Parameters
    ----------
    prev_weights:
        Weights as set at the last rebalance (signed).
    asset_returns:
        SIMPLE (not log) returns per asset over the holding period
        (last rebalance → now). NaNs and missing assets are treated as 0% drift.

    Returns
    -------
    pd.Series
        Drifted weights aligned to ``prev_weights.index``.

    Notes
    -----
    The denominator is the realized portfolio gross return of the *held* book;
    when it is ~0 (a fully hedged book whose NAV did not move) the grown
    notionals are returned without renormalization to avoid a divide-by-zero.
    """
    pw = prev_weights.astype(float)
    ar = asset_returns.reindex(pw.index).fillna(0.0).astype(float)
    grown = pw * (1.0 + ar)
    port_gross = 1.0 + float((pw * ar).sum())
    if abs(port_gross) < 1e-12:
        return grown
    return grown / port_gross


def compute_tiered_cost(
    new_weights: pd.Series,
    prev_weights: pd.Series | None = None,
    cost_bps: dict[str, float] | None = None,
) -> float:
    """Per-asset transaction cost on weight changes.

    Parameters
    ----------
    new_weights:
        Target portfolio weights after this rebalance (can be negative for
        shorts).
    prev_weights:
        Portfolio weights BEFORE this rebalance.  ``None`` for the first
        rebalance (entry from cash — all zeros).
    cost_bps:
        Per-asset round-trip cost in decimal.  Defaults to
        :data:`DEFAULT_COST_BPS`.

    Returns
    -------
    float
        Positive cost to be subtracted from period returns.
        Represents total transaction cost across all assets for this
        rebalance, expressed as a fraction of NAV.
    """
    if cost_bps is None:
        cost_bps = DEFAULT_COST_BPS

    if prev_weights is None:
        prev_weights = pd.Series(0.0, index=new_weights.index)

    # Align indices — assets may appear/disappear across rebalances.
    all_assets = new_weights.index.union(prev_weights.index)
    nw = new_weights.reindex(all_assets, fill_value=0.0)
    pw = prev_weights.reindex(all_assets, fill_value=0.0)

    total_cost = 0.0
    for asset in all_assets:
        delta = abs(nw[asset] - pw[asset])
        bps = cost_bps.get(asset, _FALLBACK_COST)
        total_cost += delta * bps

    return total_cost


def abs_delta_weights(
    new_weights: pd.Series,
    prev_weights: pd.Series | None = None,
) -> pd.Series:
    """Per-asset absolute weight change ``|Δw_i|`` — the single Δw basis.

    This is the EXACT quantity the transaction-cost charge integrates
    (:func:`compute_tiered_cost` and
    :meth:`src.data.lake.transaction_cost.EmpiricalCostModel.turnover_cost`).
    Union-aligns the two weight vectors (assets may enter/leave across
    rebalances) and treats a missing leg as 0. ``prev_weights=None`` is entry
    from cash, so the basis is ``|new|``.
    """
    if prev_weights is None:
        prev_weights = pd.Series(0.0, index=new_weights.index)
    all_assets = new_weights.index.union(prev_weights.index)
    nw = new_weights.reindex(all_assets, fill_value=0.0)
    pw = prev_weights.reindex(all_assets, fill_value=0.0)
    return (nw - pw).abs()


def tiered_cost_breakdown(
    new_weights: pd.Series,
    prev_weights: pd.Series | None = None,
    cost_bps: dict[str, float] | None = None,
) -> pd.Series:
    """Per-asset flat transaction cost ``|Δw_i|·bps_i`` (fraction of NAV).

    Sums to :func:`compute_tiered_cost` (used for emission/attribution; the
    scalar charge stays computed by ``compute_tiered_cost`` to remain
    bit-exact).
    """
    if cost_bps is None:
        cost_bps = DEFAULT_COST_BPS
    adw = abs_delta_weights(new_weights, prev_weights)
    bps = pd.Series({a: cost_bps.get(a, _FALLBACK_COST) for a in adw.index})
    return (adw * bps).rename("cost")


def compute_funding_carry(
    weights: pd.Series,
    funding_rates_ann: pd.Series,
    periods_per_year: float = 52.0,
) -> float:
    """Net funding P&L for held SHORT positions over one rebalance period.

    Parameters
    ----------
    weights:
        Current portfolio weights.  Negative values = short positions
        (perps); positive values = long positions (spot).
    funding_rates_ann:
        Annualised funding rates per asset for the current date.
        Computed as ``daily_8h_rate * 3 * 365``.
    periods_per_year:
        Number of rebalance periods per year.  Default 52 (weekly).

    Returns
    -------
    float
        Signed funding P&L to be ADDED to period returns.
        Positive when shorts earn funding (positive funding rate).
        Negative when shorts pay funding (negative funding rate).

    Notes
    -----
    Funding mechanics for SHORT perpetual positions:
        - Positive funding rate → longs pay shorts → income for shorts
        - Negative funding rate → shorts pay longs → cost for shorts

    Long positions are spot and do not participate in funding.
    """
    funding_pnl = 0.0
    for asset in weights.index:
        w = weights.get(asset, 0.0)
        if w >= 0:
            # Long position = spot → no funding exposure
            continue
        # Short position = perp → participates in funding
        rate = funding_rates_ann.get(asset, 0.0)
        if pd.isna(rate):
            continue
        # |w| * rate / periods: shorts receive when rate > 0
        funding_pnl += abs(w) * rate / periods_per_year

    return funding_pnl

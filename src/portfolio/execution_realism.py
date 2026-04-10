"""Execution realism module (v4 — Amendment C).

Three functions that must be applied in every backtest path, every CPCV fold,
and every paper trading rebalance. They are not optional.

Application order (required):
  1. compute_target_weights()        → fractional weights
  2. apply_contract_rounding()       ← Amendment C: round to whole contracts
  3. apply_granularity_filter()      → zero sub-$50 positions
  4. compute_transaction_costs()     → cost on rounded change
  5. compute_funding_pnl()           → funding carry on rounded position
  6. compute_idle_cash_yield()       ← Amendment C: yield on non-margin cash

Minimum viable NAV thresholds (Amendment C):
  10 assets (Phase 1): $25,000
  25 assets (Phase 2): $40,000
"""

from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Function 1: Idle cash yield
# ---------------------------------------------------------------------------

def compute_idle_cash_yield(
    weights: pd.Series,
    nav: float,
    dff_annual: float,
    venue_routing: dict[str, str] | None = None,
    cfm_margin_rate: float = 0.10,
    kraken_margin_rate: float = 0.05,
    holding_period_days: float = 7.0,
    yield_haircut: float = 0.001,
) -> float:
    """Yield earned on cash not committed to margin, per venue.

    At mean 0.29× gross leverage and 10% CFM margin rate, approximately 97%
    of NAV sits as idle cash. At 5% DFF minus 10bps haircut this contributes
    ~4.75% CAGR — material and must be modeled in every backtest path.

    With dual venues (Amendment F), idle cash is computed separately for each
    margin account (CFM and Kraken Futures). NAV is allocated to each venue
    proportional to its planned gross notional.

    Parameters
    ----------
    weights:
        Signed fractional weights (fraction of NAV). Applied AFTER contract
        rounding — use the rounded weights, not the raw model weights.
    nav:
        Current portfolio NAV in USD.
    dff_annual:
        FRED Federal Funds Rate (annualised). Sourced from FRED DFF series
        at the rebalance date. Use the most recent observation.
    venue_routing:
        Mapping of asset → venue ('CFM' or 'KRAKEN'). When None, all assets
        are assumed to be on CFM.
    cfm_margin_rate:
        CFM initial margin requirement as fraction of notional. Approximately
        10% — verify from current CFM documentation before live trading.
    kraken_margin_rate:
        Kraken Futures initial margin requirement. Typically 5–8% for
        mid-cap assets. Verify from /instruments endpoint.
    holding_period_days:
        Duration of the holding period in calendar days. Default 7 (weekly).
    yield_haircut:
        Basis point haircut from DFF for cash yield (USDC vs T-bill).
        Default 10bps (0.001).

    Returns
    -------
    float
        Total idle cash yield in USD over the holding period.
        Zero when DFF ≤ haircut.
    """
    yield_rate = max(dff_annual - yield_haircut, 0.0)
    if yield_rate < 1e-10:
        return 0.0

    holding_fraction = holding_period_days / 365.0

    if venue_routing is None:
        # Single venue (CFM): all assets
        gross_notional = weights.abs().sum() * nav
        required_margin = gross_notional * cfm_margin_rate
        idle_cash = max(nav - required_margin, 0.0)
        return idle_cash * yield_rate * holding_fraction

    # Dual venue: split NAV proportional to gross notional per venue
    cfm_assets = [a for a in weights.index if venue_routing.get(a) == "CFM"]
    kraken_assets = [a for a in weights.index if venue_routing.get(a) == "KRAKEN"]

    cfm_gross = weights.reindex(cfm_assets).abs().sum()
    kraken_gross = weights.reindex(kraken_assets).abs().sum()
    total_gross = cfm_gross + kraken_gross

    if total_gross < 1e-10:
        # No positions — all cash earns yield
        return nav * yield_rate * holding_fraction

    cfm_nav = nav * (cfm_gross / total_gross)
    kraken_nav = nav * (kraken_gross / total_gross)

    cfm_required = cfm_gross * nav * cfm_margin_rate
    kraken_required = kraken_gross * nav * kraken_margin_rate

    cfm_idle = max(cfm_nav - cfm_required, 0.0)
    kraken_idle = max(kraken_nav - kraken_required, 0.0)

    return (cfm_idle + kraken_idle) * yield_rate * holding_fraction


# ---------------------------------------------------------------------------
# Function 2: Contract rounding
# ---------------------------------------------------------------------------

def apply_contract_rounding(
    target_dollars: pd.Series,
    contract_notionals: pd.Series,
) -> pd.Series:
    """Round target dollar positions to whole contracts.

    Must be applied BEFORE the granularity filter ($50 minimum). A position
    that rounds to 0 contracts is zeroed regardless of whether |target| > $50.

    The contract notional at a given rebalance date is:
        contract_notional[asset] = spot_price[asset] × multiplier[asset]

    For BTC nano perp (multiplier = 0.01): at $83,000 BTC, notional = $830.
    For smaller assets with multiplier = 1: notional = spot_price.

    Signs are preserved: a target of -$580 rounds to -1 contract (-$830),
    not +1 contract.

    Parameters
    ----------
    target_dollars:
        Target dollar positions per asset, signed. Pre-rounding.
        Shape: (n_assets,).
    contract_notionals:
        Dollar value of one contract per asset at current prices.
        Must be positive. Shape: (n_assets,).

    Returns
    -------
    pd.Series
        Rounded dollar positions per asset. Zeros for assets that round to
        0 contracts. Same index as target_dollars.
    """
    common = target_dollars.index.intersection(contract_notionals.index)
    result = pd.Series(0.0, index=target_dollars.index)

    for asset in common:
        notional = contract_notionals[asset]
        if notional < 1e-8:
            log.warning("contract_notionals[%s] = %g — skipping rounding", asset, notional)
            result[asset] = target_dollars[asset]
            continue
        n_contracts_raw = target_dollars[asset] / notional
        n_contracts_rounded = round(n_contracts_raw)  # nearest integer
        result[asset] = n_contracts_rounded * notional

    return result


# ---------------------------------------------------------------------------
# Function 3: NAV viability check
# ---------------------------------------------------------------------------

def check_nav_viability(
    nav: float,
    contract_notionals: pd.Series,
    target_gross_leverage: float = 0.29,
    n_assets: int | None = None,
    max_acceptable_rounding_error: float = 0.05,
) -> dict[str, str]:
    """Check whether current NAV supports the strategy without excessive rounding error.

    At small NAV, a single BTC nano perp contract (~$830) can represent a large
    fraction of the target per-asset allocation. When the contract notional
    exceeds the target allocation, the position cannot be sized meaningfully.

    Parameters
    ----------
    nav:
        Current portfolio NAV in USD.
    contract_notionals:
        Dollar value of one contract per asset at current prices.
    target_gross_leverage:
        Expected mean gross leverage (default 0.29× from IS backtest).
    n_assets:
        Number of assets in the universe. Defaults to len(contract_notionals).
    max_acceptable_rounding_error:
        Maximum acceptable rounding error as fraction of per-asset target.
        Not used directly — WARN/FAIL thresholds are 20% and 50% of target.

    Returns
    -------
    dict[str, str]
        Per-asset viability flags: 'OK', 'WARN', or 'FAIL'.
        WARN: rounding error > 20% of per-asset target allocation.
        FAIL: rounding error > 50% of per-asset target (position cannot be
              sized within half a contract of the target).

    Logging
    -------
    WARN flags are logged as warnings. FAIL flags are logged as errors.
    Halt execution on FAIL for live trading. In the backtest, log and continue.
    """
    n = n_assets or len(contract_notionals)
    if n == 0:
        return {}

    per_asset_target = nav * target_gross_leverage / n
    result: dict[str, str] = {}

    for asset, notional in contract_notionals.items():
        # Worst-case rounding is half a contract, as fraction of target
        error_fraction = notional / (2.0 * per_asset_target) if per_asset_target > 1e-8 else float("inf")

        if error_fraction > 0.50:
            result[asset] = "FAIL"
            log.error(
                "NAV viability FAIL: %s contract notional $%.0f exceeds 50%% of "
                "per-asset target $%.0f at NAV $%.0f. Position cannot be sized reliably.",
                asset, notional, per_asset_target, nav,
            )
        elif error_fraction > 0.20:
            result[asset] = "WARN"
            log.warning(
                "NAV viability WARN: %s contract notional $%.0f is %.0f%% of "
                "per-asset target $%.0f at NAV $%.0f.",
                asset, notional, error_fraction * 100, per_asset_target, nav,
            )
        else:
            result[asset] = "OK"

    return result

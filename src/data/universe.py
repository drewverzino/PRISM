"""Point-in-time universe construction.

The universe at any date t includes only assets that:
1. Have OHLCV data available from their listing date.
2. Have Gate.io funding rate history available (required for signal computation).
3. Are active as of the most recent quarterly review date ≤ t.

Signal computation at time t uses ONLY assets active at the most recent
quarterly review date ≤ t. This prevents look-ahead from knowing which
assets will be liquid/listed in the future.

Quarterly review dates: March 1, June 1, September 1, December 1 each year.
"""

from __future__ import annotations

import pandas as pd

# ---------------------------------------------------------------------------
# Eligibility dates per asset
# ---------------------------------------------------------------------------
# These are the earliest dates at which an asset has both OHLCV and
# Gate.io funding rate data available. An asset cannot enter the IS backtest
# before its FUNDING_ELIGIBLE_DATE — signals that require funding rate data
# (FC book, CTL funding_extreme, TFS breadth) would be NaN before this date.
#
# ADA: Gate.io funding history requires backfill verification. If coverage
# cannot be confirmed ≥ 2022-01-01, remove ADA from PHASE1_ELIGIBILITY.

PHASE1_ELIGIBILITY: dict[str, str] = {
    # Asset: earliest date eligible for IS backtest (funding data available)
    "BTC":  "2019-11-18",   # Gate.io funding launch
    "ETH":  "2019-11-20",   # Gate.io funding launch
    "SOL":  "2020-11-09",   # Gate.io funding launch
    "AVAX": "2020-09-22",   # Gate.io funding launch
    "LINK": "2020-02-24",   # Gate.io funding launch
    "XRP":  "2022-01-01",   # Gate.io funding available from this date
    "DOT":  "2022-01-01",   # Gate.io funding available from this date
    "DOGE": "2022-01-01",   # Gate.io funding available from this date
    "LTC":  "2022-01-01",   # Gate.io funding available from this date
    "ADA":  "2022-01-01",   # CONDITIONAL: confirm Gate.io coverage; else remove
}

# Phase 2 eligibility dates — Gate 3 selection confirmed 2026-04-07.
# Eligibility = max(Kraken Futures listing date, Gate.io funding start, 2022-01-01).
# Gate.io funding confirmed: ATOM/FIL/NEAR/TRX/UNI from 2022-01-01; OP from 2022-06-01;
# APT from 2022-10-19; ARB from 2023-03-23; SUI from 2023-05-03.
# BCH/AAVE/ETC/INJ/RUNE/ICP: Gate.io funding TBD (Kraken fallback if absent).
PHASE2_ELIGIBILITY: dict[str, str] = {
    # Gate.io confirmed (funding data from 2022-01-01)
    "ATOM": "2022-01-01",
    "FIL":  "2022-01-01",
    "NEAR": "2022-01-01",
    "TRX":  "2022-01-01",
    "UNI":  "2022-01-01",
    # Gate.io confirmed (funding data from later dates)
    "OP":   "2022-06-01",
    "APT":  "2022-10-19",
    "ARB":  "2023-03-23",
    "SUI":  "2023-05-03",
    # Gate.io TBD — eligibility = Kraken listing date until confirmed
    "BCH":  "2022-03-22",
    "AAVE": "2022-06-27",
    "ETC":  "2022-08-03",
    "INJ":  "2023-04-05",
    "RUNE": "2022-09-07",
    "ICP":  "2022-09-14",
}

# Assets for which MVRV is available (Coin Metrics Community)
MVRV_SYMBOLS: frozenset[str] = frozenset({"BTC", "ETH"})

# Assets for which DVOL is available (Deribit)
DVOL_SYMBOLS: frozenset[str] = frozenset({"BTC", "ETH"})

# Assets for which options chain features are available (Deribit)
OPTIONS_SYMBOLS: frozenset[str] = frozenset({"BTC", "ETH"})


# ---------------------------------------------------------------------------
# Quarterly review dates
# ---------------------------------------------------------------------------

def _quarterly_dates(start: str, end: str) -> list[pd.Timestamp]:
    """Generate all quarterly review dates (Mar 1, Jun 1, Sep 1, Dec 1)."""
    idx = pd.date_range(start=start, end=end, freq="QS-MAR")  # quarter start from March
    return list(idx)


def get_active_universe(
    date: str | pd.Timestamp,
    phase: int = 1,
) -> list[str]:
    """Return the list of assets active as of the most recent quarterly review ≤ date.

    An asset is active at a quarterly review date if its eligibility date
    is on or before that review date.

    Parameters
    ----------
    date:
        The signal computation or backtest date.
    phase:
        1 = Phase 1 only (10 assets via CFM).
        2 = Phase 1 + Phase 2 (25 assets total).

    Returns
    -------
    list[str]
        Sorted list of active asset symbols.
    """
    t = pd.Timestamp(date)

    # Find most recent quarterly review date ≤ t
    quarterly = _quarterly_dates("2019-01-01", str(t.date()))
    review_dates = [d for d in quarterly if d <= t]
    if not review_dates:
        return []
    latest_review = review_dates[-1]

    eligibility = dict(PHASE1_ELIGIBILITY)
    if phase >= 2:
        eligibility.update(PHASE2_ELIGIBILITY)

    active = [
        sym for sym, elig_date in eligibility.items()
        if pd.Timestamp(elig_date) <= latest_review
    ]
    return sorted(active)


def get_universe_panel(
    start: str,
    end: str,
    freq: str = "W-FRI",
    phase: int = 1,
) -> pd.DataFrame:
    """Build a boolean membership panel: True when asset is in the universe.

    Parameters
    ----------
    start:
        Start date (ISO format).
    end:
        End date (ISO format).
    freq:
        Rebalance frequency. Default "W-FRI" (weekly, Friday).
    phase:
        1 = Phase 1. 2 = Phase 1 + Phase 2.

    Returns
    -------
    pd.DataFrame
        Shape (rebalance_dates × assets). True = asset is active.
    """
    dates = pd.date_range(start=start, end=end, freq=freq)

    eligibility = dict(PHASE1_ELIGIBILITY)
    if phase >= 2:
        eligibility.update(PHASE2_ELIGIBILITY)

    all_assets = sorted(eligibility.keys())
    quarterly = _quarterly_dates("2019-01-01", end)

    records = []
    for t in dates:
        review_dates = [d for d in quarterly if d <= t]
        latest_review = review_dates[-1] if review_dates else None

        row: dict[str, bool] = {}
        for sym, elig_date in eligibility.items():
            if latest_review is None:
                row[sym] = False
            else:
                row[sym] = pd.Timestamp(elig_date) <= latest_review
        records.append(row)

    return pd.DataFrame(records, index=dates, columns=all_assets)

"""Deribit options chain fetcher — options features for TF, CT, and FC books.

Fetches options chain summary data from the Deribit public API (no auth required):
  GET /api/v2/public/get_book_summary_by_currency

Computes:
  - GEX (Gamma Exposure): net dealer gamma, normalised by BTC market cap
  - IV skew 25d: 25-delta put IV minus 25-delta call IV at nearest liquid expiry
  - P/C OI ratio: total put OI / total call OI across all active expiries
  - Options term structure: near-term ATM IV minus far-term ATM IV
  - Call/put volume ratio: (call vol - put vol) / total vol

Coverage: BTC and ETH ONLY. SOL options market is too thin for reliable
signals. All other assets: return NaN. NaN triggers graceful degradation in
IC weighting — never substitute 0.0 for NaN.

Rate limit: 10 requests/second on public endpoints.

Reference: PRISM_spec.md §9, Amendment D.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Literal

import httpx
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

_BASE_URL = "https://www.deribit.com/api/v2/public"
_RATE_LIMIT_DELAY = 0.11  # ~9 req/s, safely below 10/s limit
_MIN_OI_USD = 1_000_000.0  # $1M minimum OI for liquidity filter


# ---------------------------------------------------------------------------
# Chain fetch
# ---------------------------------------------------------------------------

def fetch_currency_summary(
    currency: Literal["BTC", "ETH"],
    date: str | None = None,
) -> pd.DataFrame:
    """Fetch all active options for BTC or ETH from Deribit.

    Parameters
    ----------
    currency:
        "BTC" or "ETH". Other currencies raise ValueError.
    date:
        ISO date string. When provided, used only for logging/context — the
        Deribit public endpoint always returns the current live state. For
        historical backfill, use ``fetch_historical_options``.

    Returns
    -------
    pd.DataFrame
        Columns: instrument_name, underlying_price, bid_iv, ask_iv, mid_iv,
        delta, gamma, open_interest, volume, expiry_timestamp, option_type,
        expiry_date, dte.
        Empty DataFrame when the API returns no data.
    """
    if currency not in ("BTC", "ETH"):
        raise ValueError(f"currency must be 'BTC' or 'ETH', got {currency!r}")

    url = f"{_BASE_URL}/get_book_summary_by_currency"
    params = {"currency": currency, "kind": "option"}

    try:
        resp = httpx.get(url, params=params, timeout=30)
        resp.raise_for_status()
        result = resp.json().get("result", [])
    except Exception as exc:
        log.error("Deribit options fetch failed for %s: %s", currency, exc)
        return pd.DataFrame()

    if not result:
        return pd.DataFrame()

    rows = []
    now_dt = datetime.now(tz=timezone.utc)

    for item in result:
        instrument_name = item.get("instrument_name", "")
        # Parse expiry from instrument name: BTC-27JUN25-50000-C
        parts = instrument_name.split("-")
        if len(parts) < 4:
            continue

        option_type = "call" if parts[-1] == "C" else "put"

        # Expiry timestamp in ms
        expiry_ts_ms = item.get("expiration_timestamp", item.get("expires_at", 0))
        if expiry_ts_ms:
            expiry_dt = datetime.fromtimestamp(expiry_ts_ms / 1000, tz=timezone.utc)
            expiry_date = expiry_dt.strftime("%Y-%m-%d")
            dte = max((expiry_dt - now_dt).days, 0)
        else:
            expiry_date = ""
            dte = 0

        bid_iv = item.get("bid_iv", np.nan)
        ask_iv = item.get("ask_iv", np.nan)
        mid_iv = (bid_iv + ask_iv) / 2 if (bid_iv and ask_iv) else item.get("mark_iv", np.nan)

        rows.append({
            "instrument_name": instrument_name,
            "underlying_price": item.get("underlying_price", np.nan),
            "bid_iv": bid_iv,
            "ask_iv": ask_iv,
            "mid_iv": mid_iv,
            "delta": item.get("greeks", {}).get("delta", np.nan) if item.get("greeks") else np.nan,
            "gamma": item.get("greeks", {}).get("gamma", np.nan) if item.get("greeks") else np.nan,
            "open_interest": item.get("open_interest", 0.0),
            "volume": item.get("volume", 0.0),
            "expiry_timestamp": expiry_ts_ms,
            "option_type": option_type,
            "expiry_date": expiry_date,
            "dte": dte,
        })

    return pd.DataFrame(rows) if rows else pd.DataFrame()


def fetch_historical_options(
    currency: Literal["BTC", "ETH"],
    start: str,
    end: str,
    cache_store=None,
) -> pd.DataFrame:
    """Backfill options chain summary for each date in [start, end].

    Makes one API call per date per currency. Caches results to the DataStore
    if provided. Rate-limited to 10 req/s.

    Parameters
    ----------
    currency:
        "BTC" or "ETH".
    start, end:
        ISO date strings (inclusive).
    cache_store:
        Optional DataStore instance. When provided, newly fetched rows are
        upserted to the `options_chain` table.

    Returns
    -------
    pd.DataFrame
        Combined chain data across all dates. Columns include 'date' column.

    Notes
    -----
    The Deribit public summary endpoint returns CURRENT state. Historical
    backfill via this endpoint is not possible for past dates — you will only
    get today's active contracts. For true historical backfill, Laevitas
    ($99/mo) provides per-instrument gamma and historical chain snapshots.

    This function is provided as the infrastructure stub. In practice, the
    historical options chain table should be populated from Laevitas for the
    IS backtest period.
    """
    dates = pd.date_range(start=start, end=end, freq="D")
    all_frames: list[pd.DataFrame] = []

    for dt in dates:
        date_str = dt.strftime("%Y-%m-%d")
        log.info("Fetching Deribit options chain for %s on %s", currency, date_str)
        df = fetch_currency_summary(currency, date=date_str)
        if not df.empty:
            df["date"] = date_str
            df["currency"] = currency
            all_frames.append(df)
            if cache_store is not None:
                try:
                    cache_store.upsert_options_chain(df)
                except Exception as exc:
                    log.warning("Cache upsert failed for %s %s: %s", currency, date_str, exc)
        time.sleep(_RATE_LIMIT_DELAY)

    return pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# Feature computation functions
# ---------------------------------------------------------------------------

def compute_gex(
    chain_df: pd.DataFrame,
    spot_price: float,
    btc_market_cap: float | None = None,
) -> float:
    """Net dealer gamma exposure (GEX), normalised by BTC market cap.

    Dealer sign convention:
      Calls: dealers assumed short gamma (they wrote calls to retail buyers).
             sign = +1 for calls (positive gamma = dealers long).
             But dealers are SHORT calls → net effect is NEGATIVE GEX from calls.
             Implementation: dealer_sign = -1 for calls, +1 for puts.
    Wait — let me clarify the convention used:
      dealer_sign = +1 for calls (dealers written calls = short gamma from their perspective)
      dealer_sign = -1 for puts (dealers bought puts = long gamma)
    This means: when call OI > put OI, GEX > 0 (dealers net long gamma — dampening).
                when put OI > call OI, GEX < 0 (dealers net short gamma — amplifying).

    Actually the standard retail convention used in the spec:
      "dealers are assumed long gamma in calls they have written to retail buyers"
      "dealers are assumed short gamma in puts they have bought"
    So: dealer_sign = +1 for calls (dealers long gamma from sold calls)
                    = -1 for puts (dealers short gamma from bought puts)

    Formula: GEX = Σ_i (gamma_i × OI_i × spot² × dealer_sign_i) / btc_market_cap

    Parameters
    ----------
    chain_df:
        Options chain DataFrame with columns: gamma, open_interest, option_type.
    spot_price:
        Current BTC spot price in USD.
    btc_market_cap:
        BTC market cap in USD. When None, GEX is not normalised (returns raw GEX).

    Returns
    -------
    float
        Normalised GEX. NaN when chain_df is empty or missing required columns.
    """
    required = {"gamma", "open_interest", "option_type"}
    if chain_df.empty or not required.issubset(chain_df.columns):
        return float("nan")

    df = chain_df.dropna(subset=["gamma", "open_interest"])
    if df.empty:
        return float("nan")

    dealer_sign = df["option_type"].map({"call": 1.0, "put": -1.0})
    gex_raw = (df["gamma"] * df["open_interest"] * spot_price ** 2 * dealer_sign).sum()

    if btc_market_cap and btc_market_cap > 0:
        return float(gex_raw / btc_market_cap)
    return float(gex_raw)


def compute_iv_skew_25d(
    chain_df: pd.DataFrame,
    min_oi_usd: float = _MIN_OI_USD,
) -> float:
    """25-delta IV skew: put IV minus call IV at nearest liquid expiry.

    Finds the nearest expiry with ≥7 DTE and total OI ≥ min_oi_usd.
    Within that expiry, finds the option with delta closest to -0.25 (put)
    and +0.25 (call). Returns put_mid_iv - call_mid_iv.

    High put skew (positive raw) → downside fear → contrarian long after sign inversion.

    Parameters
    ----------
    chain_df:
        Options chain with columns: delta, mid_iv, open_interest, option_type,
        dte, underlying_price.
    min_oi_usd:
        Minimum total OI in USD at the target expiry. Default $1M.

    Returns
    -------
    float
        put_mid_iv - call_mid_iv. NaN when liquidity criteria are not met.
    """
    required = {"delta", "mid_iv", "open_interest", "option_type", "dte"}
    if chain_df.empty or not required.issubset(chain_df.columns):
        return float("nan")

    df = chain_df.dropna(subset=["delta", "mid_iv", "open_interest"]).copy()
    df = df[df["dte"] >= 7]
    if df.empty:
        return float("nan")

    # Find nearest liquid expiry
    spot = df["underlying_price"].iloc[0] if "underlying_price" in df.columns else 1.0
    expiry_oi = df.groupby("dte")["open_interest"].sum() * spot

    liquid_expiries = expiry_oi[expiry_oi >= min_oi_usd].index
    if liquid_expiries.empty:
        return float("nan")

    nearest_dte = liquid_expiries.min()
    expiry_df = df[df["dte"] == nearest_dte]

    # Find closest to 25-delta put (-0.25)
    puts = expiry_df[expiry_df["option_type"] == "put"].copy()
    calls = expiry_df[expiry_df["option_type"] == "call"].copy()

    if puts.empty or calls.empty:
        return float("nan")

    puts["delta_dist"] = (puts["delta"] - (-0.25)).abs()
    calls["delta_dist"] = (calls["delta"] - 0.25).abs()

    put_iv = puts.loc[puts["delta_dist"].idxmin(), "mid_iv"]
    call_iv = calls.loc[calls["delta_dist"].idxmin(), "mid_iv"]

    if pd.isna(put_iv) or pd.isna(call_iv):
        return float("nan")

    return float(put_iv - call_iv)


def compute_pc_oi_ratio(
    chain_df: pd.DataFrame,
    min_dte: int = 7,
) -> float:
    """Put OI / call OI across all active expiries with ≥ min_dte days to expiry.

    High ratio = excess bearish positioning = potential contrarian long after
    sign inversion in the CT book.

    Parameters
    ----------
    chain_df:
        Options chain with columns: open_interest, option_type, dte.
    min_dte:
        Minimum DTE. Options expiring sooner are excluded. Default 7.

    Returns
    -------
    float
        put_oi / call_oi. NaN when either is zero or chain_df is empty.
    """
    required = {"open_interest", "option_type", "dte"}
    if chain_df.empty or not required.issubset(chain_df.columns):
        return float("nan")

    df = chain_df[chain_df["dte"] >= min_dte].dropna(subset=["open_interest"])
    if df.empty:
        return float("nan")

    put_oi = df[df["option_type"] == "put"]["open_interest"].sum()
    call_oi = df[df["option_type"] == "call"]["open_interest"].sum()

    if call_oi < 1e-10:
        return float("nan")

    return float(put_oi / call_oi)


def compute_term_structure(
    chain_df: pd.DataFrame,
    near_dte: tuple[int, int] = (7, 14),
    far_dte: tuple[int, int] = (60, 90),
    min_oi_usd: float = 10_000_000.0,
) -> float:
    """Near-term ATM IV minus far-term ATM IV.

    Near ATM: options within near_dte DTE range, |delta| closest to 0.50, median IV.
    Far ATM: options within far_dte DTE range, |delta| closest to 0.50, median IV.

    Negative difference (near < far = normal backwardation/contango) → carry environment
    is durable → positive signal after sign inversion in FC book.

    Parameters
    ----------
    chain_df:
        Options chain with columns: delta, mid_iv, open_interest, dte.
    near_dte:
        (min_dte, max_dte) for near-term bucket. Default (7, 14).
    far_dte:
        (min_dte, max_dte) for far-term bucket. Default (60, 90).
    min_oi_usd:
        Minimum total OI in USD required in EACH bucket. Default $10M.
        Returns NaN if either bucket is below threshold.

    Returns
    -------
    float
        near_atm_iv - far_atm_iv. NaN when either bucket is illiquid or empty.
    """
    required = {"delta", "mid_iv", "open_interest", "dte"}
    if chain_df.empty or not required.issubset(chain_df.columns):
        return float("nan")

    df = chain_df.dropna(subset=["delta", "mid_iv", "open_interest"]).copy()
    spot = df["underlying_price"].iloc[0] if "underlying_price" in df.columns else 1.0

    def _bucket_atm_iv(dte_min: int, dte_max: int) -> float:
        bucket = df[(df["dte"] >= dte_min) & (df["dte"] <= dte_max)].copy()
        if bucket.empty:
            return float("nan")
        total_oi_usd = bucket["open_interest"].sum() * spot
        if total_oi_usd < min_oi_usd:
            return float("nan")
        bucket["delta_dist"] = (bucket["delta"].abs() - 0.50).abs()
        return float(bucket.nsmallest(max(1, len(bucket) // 5), "delta_dist")["mid_iv"].median())

    near_iv = _bucket_atm_iv(*near_dte)
    far_iv = _bucket_atm_iv(*far_dte)

    if pd.isna(near_iv) or pd.isna(far_iv):
        return float("nan")

    return float(near_iv - far_iv)


def compute_call_put_volume(
    chain_df: pd.DataFrame,
    lookback_days: int = 5,
) -> float:
    """(Call volume - Put volume) / total volume.

    Positive = call flow dominant = bullish directional conviction.
    Used as the `options_call_put_volume` feature in the TF book.

    Parameters
    ----------
    chain_df:
        Options chain with columns: volume, option_type.
        When this is a single-day snapshot, lookback is implicit (5d rolling
        computed upstream, not here — this function computes from the snapshot).
    lookback_days:
        Included for interface consistency. Not used in computation from a
        single snapshot — the caller should aggregate over multiple days.

    Returns
    -------
    float
        (call_vol - put_vol) / (call_vol + put_vol). NaN when total is zero.
    """
    required = {"volume", "option_type"}
    if chain_df.empty or not required.issubset(chain_df.columns):
        return float("nan")

    df = chain_df.dropna(subset=["volume"])
    call_vol = df[df["option_type"] == "call"]["volume"].sum()
    put_vol = df[df["option_type"] == "put"]["volume"].sum()
    total_vol = call_vol + put_vol

    if total_vol < 1e-10:
        return float("nan")

    return float((call_vol - put_vol) / total_vol)

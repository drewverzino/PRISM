"""On-chain data expansion via the CoinMetrics Community (free) API.

Closes the BTC/ETH-only on-chain gap. Verified free coverage (probed 2026-06-26):

* ``CapMVRVCur`` — free for a 12-asset cohort (NOT sol/avax/near/rune/fil/inj).
  The project currently stores MVRV for only BTC/ETH; this expands it to all 12.
* ``AdrActCnt`` — active addresses, free for the same 12-asset cohort.
* ``FlowInExUSD`` / ``FlowOutExUSD`` — exchange flows, free for BTC/ETH only.

On-chain is therefore a PARTIAL-UNIVERSE overlay (12 of 18 assets at most). The
6 uncovered assets are left with no on-chain rows — never backfilled with 0.0 or
synthetic values (graceful NaN-degradation is the project's rule).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import httpx
import pandas as pd

from src.config import DB_PATH
from src.data.store import DataStore

log = logging.getLogger(__name__)

_BASE_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
_PAGE_SIZE = 10000

# Free 12-asset on-chain cohort (PRISM symbols). CM asset id == symbol.lower().
ONCHAIN_12: list[str] = [
    "BTC", "ETH", "LINK", "XRP", "DOT", "DOGE",
    "LTC", "ADA", "BCH", "UNI", "ICP", "AAVE",
]
# Exchange flows free for BTC/ETH only.
FLOW_2: list[str] = ["BTC", "ETH"]


def _paginate(assets: list[str], metrics: list[str], start: str, end: str) -> list[dict]:
    """Page through CoinMetrics for *metrics* across *assets* (comma-joined)."""
    rows: list[dict] = []
    params: dict = {
        "assets": ",".join(a.lower() for a in assets),
        "metrics": ",".join(metrics),
        "frequency": "1d",
        "start_time": start,
        "end_time": end,
        "page_size": _PAGE_SIZE,
    }
    while True:
        resp = httpx.get(_BASE_URL, params=params, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        rows.extend(payload.get("data", []))
        token = payload.get("next_page_token")
        if not token:
            break
        params["next_page_token"] = token
    return rows


def _to_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["time"]).dt.strftime("%Y-%m-%d")
    df["symbol"] = df["asset"].str.upper()
    return df


def expand_onchain(db_path=None, start: str = "2010-01-01", end: str | None = None) -> dict[str, int]:
    """Fetch and upsert the free on-chain expansion. Returns rows-per-table."""
    db_path = db_path or DB_PATH
    end = end or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    store = DataStore(db_path)
    out: dict[str, int] = {}
    try:
        # --- MVRV (+ derived NUPL) for 12 assets ---
        rows = _paginate(ONCHAIN_12, ["CapMVRVCur"], start, end)
        df = _to_frame(rows)
        if not df.empty:
            df["mvrv"] = pd.to_numeric(df["CapMVRVCur"], errors="coerce")
            df = df.dropna(subset=["mvrv"])
            df["source"] = "coinmetrics"
            out["mvrv"] = store.upsert("mvrv", df[["symbol", "date", "mvrv", "source"]])
            nupl = df.copy()
            nupl["nupl"] = (nupl["mvrv"] - 1.0) / nupl["mvrv"]
            out["nupl"] = store.upsert("nupl", nupl[["symbol", "date", "nupl", "source"]])
            log.info("on-chain MVRV/NUPL: %d assets, %d rows", df["symbol"].nunique(), len(df))

        # --- Active addresses for 12 assets ---
        rows = _paginate(ONCHAIN_12, ["AdrActCnt"], start, end)
        df = _to_frame(rows)
        if not df.empty:
            df["active_addresses"] = pd.to_numeric(df["AdrActCnt"], errors="coerce")
            df = df.dropna(subset=["active_addresses"])
            df["source"] = "coinmetrics"
            out["addr_active"] = store.upsert(
                "addr_active", df[["symbol", "date", "active_addresses", "source"]])
            log.info("on-chain AdrActCnt: %d assets, %d rows", df["symbol"].nunique(), len(df))

        # --- Exchange flows for BTC/ETH ---
        rows = _paginate(FLOW_2, ["FlowInExUSD", "FlowOutExUSD"], start, end)
        df = _to_frame(rows)
        if not df.empty:
            df["flow_in_usd"] = pd.to_numeric(df.get("FlowInExUSD"), errors="coerce")
            df["flow_out_usd"] = pd.to_numeric(df.get("FlowOutExUSD"), errors="coerce")
            df = df.dropna(subset=["flow_in_usd", "flow_out_usd"], how="all")
            df["source"] = "coinmetrics"
            out["exchange_flow"] = store.upsert(
                "exchange_flow", df[["symbol", "date", "flow_in_usd", "flow_out_usd", "source"]])
            log.info("on-chain flows: %d assets, %d rows", df["symbol"].nunique(), len(df))
    finally:
        store.close()
    return out

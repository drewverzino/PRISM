"""Coinalyze API fetcher — cross-exchange aggregated liquidation history.

Coinalyze (https://coinalyze.net) aggregates derivatives data across exchanges.
Its ``.A`` aggregated perpetual symbols provide liquidation history back to
~2022-05 — materially deeper than the single-exchange Gate feed (2023-10) and
more representative (cross-exchange) for the CTL liquidation-cascade component.

Endpoint: GET /v1/liquidation-history?symbols=...&interval=daily&from=&to=&convert_to_usd=true
Response: ``[{"symbol": "...", "history": [{"t": <unix_s>, "l": <long_usd>, "s": <short_usd>}, ...]}]``
where ``l`` = long liquidations (longs forced out) and ``s`` = short liquidations,
both in USD when ``convert_to_usd=true``.

Free tier: ~40 requests/minute. We issue one request per symbol (18 total).
Auth: ``api_key`` request header (COINALYZE_API_KEY).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import httpx
import pandas as pd

from src.config import COINALYZE_API_KEY, COINALYZE_SYMBOL_MAP
from src.data.fetchers.base import BaseFetcher

log = logging.getLogger(__name__)

_BASE_URL = "https://api.coinalyze.net/v1"


def _to_unix_s(date_str: str) -> int:
    return int(datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc).timestamp())


def parse_liquidation_history(payload: list[dict], symbol: str) -> pd.DataFrame:
    """Convert a Coinalyze liquidation-history payload to the liquidations schema.

    Returns columns [symbol, date, liq_long, liq_short, liq_total, source].
    """
    if not payload:
        return pd.DataFrame()
    history = payload[0].get("history", [])
    if not history:
        return pd.DataFrame()
    df = pd.DataFrame(history)
    df["date"] = pd.to_datetime(df["t"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    df["liq_long"] = pd.to_numeric(df["l"], errors="coerce")
    df["liq_short"] = pd.to_numeric(df["s"], errors="coerce")
    df["liq_total"] = df["liq_long"].fillna(0) + df["liq_short"].fillna(0)
    df["symbol"] = symbol
    df["source"] = "coinalyze"
    return df[["symbol", "date", "liq_long", "liq_short", "liq_total", "source"]].reset_index(drop=True)


class CoinalyzeFetcher(BaseFetcher):
    """Fetch cross-exchange aggregated liquidation history from Coinalyze.

    Tables produced
    ---------------
    liquidations  — symbol, date, liq_long, liq_short, liq_total, source
    """

    source_name: str = "coinalyze"
    tables: list[str] = ["liquidations"]
    requires_api_key: bool = True
    rate_limit_delay: float = 1.6  # ~37 req/min, under the 40/min free-tier cap

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        if not COINALYZE_API_KEY:
            log.warning("CoinalyzeFetcher: COINALYZE_API_KEY not set — skipping.")
            return {"liquidations": pd.DataFrame()}

        mapped = COINALYZE_SYMBOL_MAP.get(symbol)
        if mapped is None:
            log.warning("CoinalyzeFetcher: no mapping for %r — skipping.", symbol)
            return {"liquidations": pd.DataFrame()}

        params = {
            "symbols": mapped,
            "interval": "daily",
            "from": _to_unix_s(start),
            "to": _to_unix_s(end),
            "convert_to_usd": "true",
        }
        try:
            resp = httpx.get(
                f"{_BASE_URL}/liquidation-history",
                headers={"api_key": COINALYZE_API_KEY},
                params=params,
                timeout=60,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            log.error("CoinalyzeFetcher: HTTP %s for %s: %s",
                      e.response.status_code, mapped, e.response.text[:150])
            return {"liquidations": pd.DataFrame()}
        except httpx.RequestError as e:
            log.error("CoinalyzeFetcher: request error for %s: %s", mapped, e)
            return {"liquidations": pd.DataFrame()}

        df = parse_liquidation_history(resp.json(), symbol)
        df = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True) if not df.empty else df
        log.info("CoinalyzeFetcher: %s — %d daily liquidation rows%s", symbol, len(df),
                 f" ({df['date'].min()}..{df['date'].max()})" if not df.empty else "")
        return {"liquidations": df}

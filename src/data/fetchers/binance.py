"""Binance public API fetcher — historical perpetual funding rates.

Fills the pre-Gate.io gap (2019-2021) for BTC, ETH, SOL, AVAX, LINK.
Uses the public Binance Futures API — no API key required.

NOTE: The /fapi/ endpoints may be geo-blocked from US IPs (451 Forbidden).
If this happens, the fetcher logs a warning and returns empty DataFrames.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

import httpx
import pandas as pd

from src.config import BINANCE_SYMBOL_MAP
from src.data.fetchers.base import BaseFetcher

log = logging.getLogger(__name__)

_FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
_PAGE_LIMIT = 1000


def _date_to_ms(date_str: str) -> int:
    """Convert ISO date string to unix milliseconds (start of day UTC)."""
    dt = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _ms_to_date(ms: int) -> str:
    """Convert unix milliseconds to normalized UTC date string."""
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


class BinanceFetcher(BaseFetcher):
    """Fetch historical perpetual funding rates from Binance public API.

    Paginates forward from ``startTime`` to ``endTime``, 1000 records per page.
    Aggregates 8-hourly rates to daily mean (matching Gate.io convention).

    Tables produced
    ---------------
    funding_rate  — symbol, date, rate, source
    """

    source_name: str = "binance"
    tables: list[str] = ["funding_rate"]
    requires_api_key: bool = False
    rate_limit_delay: float = 0.3  # conservative; Binance allows 1200 req/min

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch funding rates for a single symbol.

        Parameters
        ----------
        symbol:
            PRISM symbol (e.g. ``"BTC"``). Mapped via BINANCE_SYMBOL_MAP.
        start:
            ISO-8601 start date (inclusive).
        end:
            ISO-8601 end date (inclusive).

        Returns
        -------
        dict
            ``{"funding_rate": DataFrame}`` with columns
            [symbol, date, rate, source].
        """
        contract = BINANCE_SYMBOL_MAP.get(symbol)
        if contract is None:
            log.warning(
                "BinanceFetcher: no mapping for symbol %r — returning empty",
                symbol,
            )
            return {"funding_rate": pd.DataFrame()}

        start_ms = _date_to_ms(start)
        end_ms = _date_to_ms(end) + 86_400_000  # inclusive: add one day

        rows: list[dict] = []
        current_start = start_ms
        page_num = 0

        while current_start < end_ms:
            params = {
                "symbol": contract,
                "startTime": current_start,
                "endTime": end_ms,
                "limit": _PAGE_LIMIT,
            }

            try:
                resp = httpx.get(_FUNDING_URL, params=params, timeout=30)

                # Handle Binance geo-block (451 or 403)
                if resp.status_code in (403, 451):
                    log.warning(
                        "BinanceFetcher: geo-blocked (HTTP %d) for %s. "
                        "Binance Futures API is restricted from US IPs.",
                        resp.status_code,
                        contract,
                    )
                    return {"funding_rate": pd.DataFrame()}

                resp.raise_for_status()
                page: list[dict] = resp.json()
            except httpx.HTTPStatusError as e:
                log.error("BinanceFetcher: HTTP error %s for %s: %s", e.response.status_code, contract, e)
                return {"funding_rate": pd.DataFrame()}
            except httpx.RequestError as e:
                log.error("BinanceFetcher: request error for %s: %s", contract, e)
                return {"funding_rate": pd.DataFrame()}

            if not page:
                break

            for item in page:
                ts_ms = int(item["fundingTime"])
                rows.append({
                    "ts_ms": ts_ms,
                    "funding_rate_8h": float(item["fundingRate"]),
                })

            page_num += 1
            if page_num % 50 == 0:
                log.info(
                    "BinanceFetcher: %s page %d, %d rows so far, latest %s",
                    contract, page_num, len(rows),
                    _ms_to_date(rows[-1]["ts_ms"]) if rows else "N/A",
                )

            # Advance past the last record
            last_ts = int(page[-1]["fundingTime"])
            if len(page) < _PAGE_LIMIT:
                break  # last page
            current_start = last_ts + 1

            # Respect rate limits
            time.sleep(self.rate_limit_delay)

        if not rows:
            log.info("BinanceFetcher: no data for %s in [%s, %s]", contract, start, end)
            return {"funding_rate": pd.DataFrame()}

        df = pd.DataFrame(rows)
        df["date"] = df["ts_ms"].apply(_ms_to_date)

        # Daily rate: average the (up to 3) 8-hour payments in each day
        df = df.groupby("date", as_index=False)["funding_rate_8h"].mean()
        df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
        df["symbol"] = symbol
        df["source"] = "binance"
        df = df.rename(columns={"funding_rate_8h": "rate"})
        df = df[["symbol", "date", "rate", "source"]]

        log.info(
            "BinanceFetcher: %s — %d daily rows from %s to %s",
            symbol, len(df),
            df["date"].min() if not df.empty else "N/A",
            df["date"].max() if not df.empty else "N/A",
        )
        return {"funding_rate": df.reset_index(drop=True)}

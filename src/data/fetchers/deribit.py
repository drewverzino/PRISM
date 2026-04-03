"""Deribit public API fetcher — DVOL implied volatility index."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import httpx
import pandas as pd

from src.config import DERIBIT_SYMBOL_MAP
from src.data.fetchers.base import BaseFetcher

log = logging.getLogger(__name__)

_BASE_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"


def _date_to_ms(date_str: str) -> int:
    """Convert ISO date string to unix milliseconds (start of day UTC)."""
    dt = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


class DeribitFetcher(BaseFetcher):
    """Fetch DVOL (Deribit 30-day implied volatility index) for BTC and ETH.

    Only BTC and ETH are supported. Returns empty for other symbols.

    Tables produced
    ---------------
    dvol  — symbol, date, dvol, source
    """

    source_name: str = "deribit"
    tables: list[str] = ["dvol"]
    requires_api_key: bool = False
    rate_limit_delay: float = 1.0

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch DVOL for a single symbol.

        Parameters
        ----------
        symbol:
            PRISM symbol (e.g. ``"BTC"``). Only BTC and ETH are supported.
        start:
            ISO-8601 start date (inclusive).
        end:
            ISO-8601 end date (inclusive).

        Returns
        -------
        dict
            ``{"dvol": DataFrame}``. Empty DataFrame when symbol is not
            supported or no data is returned.
        """
        currency = DERIBIT_SYMBOL_MAP.get(symbol)
        if currency is None:
            log.warning(
                "DeribitFetcher: %r not in DERIBIT_SYMBOL_MAP (only BTC/ETH supported) "
                "— returning empty DataFrame",
                symbol,
            )
            return {"dvol": pd.DataFrame()}

        start_ms = _date_to_ms(start)
        # end: inclusive — advance by one day in ms
        end_ms = _date_to_ms(end) + 86_400_000

        # Deribit caps at 1000 records per call — paginate backwards from end
        all_rows: list[list] = []
        current_end_ms = end_ms
        _MAX_PER_PAGE = 1000

        while True:
            params = {
                "currency": currency,
                "resolution": 86400,  # daily (seconds)
                "start_timestamp": start_ms,
                "end_timestamp": current_end_ms,
            }
            resp = httpx.get(_BASE_URL, params=params, timeout=30)
            resp.raise_for_status()
            raw_data = resp.json().get("result", {}).get("data", [])

            if not raw_data:
                break

            all_rows = raw_data + all_rows  # prepend older data
            oldest_ms = raw_data[0][0]

            if len(raw_data) < _MAX_PER_PAGE or oldest_ms <= start_ms:
                break

            # Next page: fetch data before the oldest record on this page
            current_end_ms = oldest_ms - 1

        if not all_rows:
            return {"dvol": pd.DataFrame()}

        # Each element: [timestamp_ms, open, high, low, close]
        df = pd.DataFrame(all_rows, columns=["ts_ms", "open", "high", "low", "dvol"])
        # Use close as the daily DVOL snapshot; drop OHLC intermediates
        df = df[["ts_ms", "dvol"]]
        df["date"] = (
            pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
            .dt.normalize()
            .dt.strftime("%Y-%m-%d")
        )
        df = df.drop_duplicates(subset=["date"], keep="first")
        df = df[(df["date"] >= start) & (df["date"] <= end)].copy()

        df["symbol"] = symbol
        df["source"] = "deribit"
        df = df[["symbol", "date", "dvol", "source"]].reset_index(drop=True)

        return {"dvol": df}

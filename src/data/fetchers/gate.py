"""Gate.io fetcher — funding rates, open interest, liquidations, L/S ratio."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import httpx
import pandas as pd

from src.config import GATE_SYMBOL_MAP
from src.data.fetchers.base import BaseFetcher

log = logging.getLogger(__name__)

_FUNDING_URL = "https://api.gateio.ws/api/v4/futures/usdt/funding_rate"
_STATS_URL = "https://api.gateio.ws/api/v4/futures/usdt/contract_stats"

_PAGE_LIMIT = 1000


def _ts_to_date(ts: int) -> str:
    """Convert unix timestamp (seconds) to normalized UTC date string."""
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def _date_to_ts(date_str: str) -> int:
    """Convert ISO date string to unix timestamp (seconds, start of day UTC)."""
    dt = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def _normalize_dates(ts_series: pd.Series) -> pd.Series:
    """Convert unix-second timestamps to normalized UTC date strings."""
    return (
        pd.to_datetime(ts_series, unit="s", utc=True)
        .dt.normalize()
        .dt.strftime("%Y-%m-%d")
    )


class GateFetcher(BaseFetcher):
    """Fetch funding rates, OI, liquidations, and long/short ratio from Gate.io.

    Tables produced
    ---------------
    funding_rate      — symbol, date, funding_rate_8h, funding_rate_ann, source
    open_interest     — symbol, date, open_interest_usd, source
    liquidations      — symbol, date, long_liq_usd, short_liq_usd, source
    long_short_ratio  — symbol, date, lsr_account, source
    """

    source_name: str = "gate"
    tables: list[str] = ["funding_rate", "open_interest", "liquidations", "long_short_ratio"]
    requires_api_key: bool = False
    rate_limit_delay: float = 0.5

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch all Gate.io tables for a single symbol.

        Parameters
        ----------
        symbol:
            PRISM symbol (e.g. ``"BTC"``). Mapped via GATE_SYMBOL_MAP.
        start:
            ISO-8601 start date (inclusive).
        end:
            ISO-8601 end date (inclusive).

        Returns
        -------
        dict
            Keys: funding_rate, open_interest, liquidations, long_short_ratio.
            Each is an empty DataFrame when the symbol is not mapped or no data.
        """
        contract = GATE_SYMBOL_MAP.get(symbol)
        if contract is None:
            log.warning("GateFetcher: no mapping for symbol %r — returning empty", symbol)
            empty = pd.DataFrame()
            return {t: empty for t in self.tables}

        funding_df = self._fetch_funding(symbol, contract, start, end)
        stats = self._fetch_contract_stats(symbol, contract, start, end)

        return {
            "funding_rate": funding_df,
            "open_interest": stats["open_interest"],
            "liquidations": stats["liquidations"],
            "long_short_ratio": stats["long_short_ratio"],
        }

    # ------------------------------------------------------------------
    # Internal fetch methods
    # ------------------------------------------------------------------

    def _fetch_funding(
        self, symbol: str, contract: str, start: str, end: str
    ) -> pd.DataFrame:
        """Paginate Gate.io funding_rate endpoint backward via `to` param.

        Gate.io caps funding_rate at ~90 records per call regardless of `limit`.
        We detect the actual page size on the first call and use it to decide
        when pagination is exhausted.
        CRITICAL: only pass `to` param — never both `from` and `to` here.
        """
        end_ts = _date_to_ts(end) + 86400  # inclusive: add one day
        start_ts = _date_to_ts(start)

        rows: list[dict] = []
        to_ts = end_ts
        page_size: int | None = None  # detected from first non-empty page

        while True:
            params = {"contract": contract, "limit": _PAGE_LIMIT, "to": to_ts}
            resp = httpx.get(_FUNDING_URL, params=params, timeout=30)
            resp.raise_for_status()
            page: list[dict] = resp.json()

            if not page:
                break

            # Detect actual page size from first response
            if page_size is None:
                page_size = len(page)

            # Gate.io returns newest-first with `to`
            for item in page:
                t = int(item["t"])
                if t < start_ts:
                    break
                rows.append({"ts": t, "funding_rate_8h": float(item["r"])})

            oldest_ts = int(page[-1]["t"])
            if oldest_ts <= start_ts or len(page) < page_size:
                break

            to_ts = oldest_ts - 1  # next page: go further back

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        df["date"] = _normalize_dates(df["ts"])
        # Daily rate: average the (up to 3) 8-hour payments in each day
        df = df.groupby("date", as_index=False)["funding_rate_8h"].mean()
        df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
        df["symbol"] = symbol
        df["source"] = "gate"
        df = df.rename(columns={"funding_rate_8h": "rate"})
        df = df[["symbol", "date", "rate", "source"]]
        return df.reset_index(drop=True)

    def _fetch_contract_stats(
        self, symbol: str, contract: str, start: str, end: str
    ) -> dict[str, pd.DataFrame]:
        """Paginate Gate.io contract_stats endpoint backward from `end`.

        Returns three DataFrames: open_interest, liquidations, long_short_ratio.
        CRITICAL: only pass `to` param — never both `from` and `to`.
        """
        end_ts = _date_to_ts(end) + 86400
        start_ts = _date_to_ts(start)

        rows: list[dict] = []
        to_ts = end_ts

        while True:
            params = {
                "contract": contract,
                "limit": _PAGE_LIMIT,
                "to": to_ts,
                "interval": "1d",
            }
            resp = httpx.get(_STATS_URL, params=params, timeout=30)
            resp.raise_for_status()
            page: list[dict] = resp.json()

            if not page:
                break

            # Gate returns pages ASCENDING (oldest first) for large limits but
            # DESCENDING (newest first) for small ones — filter every item
            # rather than breaking on an assumed sort order.
            for item in page:
                t = int(item["time"])
                if t < start_ts:
                    continue
                rows.append({
                    "ts": t,
                    "open_interest": float(item.get("open_interest", 0)),
                    "lsr_account": float(item.get("lsr_account", 1.0)),
                    "long_liq_usd": float(item.get("long_liq_usd", 0)),
                    "short_liq_usd": float(item.get("short_liq_usd", 0)),
                })

            oldest_ts = min(int(item["time"]) for item in page)
            if oldest_ts <= start_ts or len(page) < _PAGE_LIMIT:
                break

            to_ts = oldest_ts - 1

        if not rows:
            empty = pd.DataFrame()
            return {"open_interest": empty, "liquidations": empty, "long_short_ratio": empty}

        df = pd.DataFrame(rows)
        df["date"] = _normalize_dates(df["ts"])
        df = df.drop_duplicates(subset=["date"], keep="first")
        df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
        df["symbol"] = symbol
        df["source"] = "gate"

        oi_df = df[["symbol", "date", "open_interest", "source"]].rename(
            columns={"open_interest": "oi"}
        ).reset_index(drop=True)

        df["liq_total"] = df["long_liq_usd"] + df["short_liq_usd"]
        liq_df = df[["symbol", "date", "long_liq_usd", "short_liq_usd", "liq_total", "source"]].rename(
            columns={"long_liq_usd": "liq_long", "short_liq_usd": "liq_short"}
        ).reset_index(drop=True)

        ls_df = df[["symbol", "date", "lsr_account", "source"]].rename(
            columns={"lsr_account": "ratio"}
        ).reset_index(drop=True)

        return {"open_interest": oi_df, "liquidations": liq_df, "long_short_ratio": ls_df}

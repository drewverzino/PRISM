"""Coin Metrics Community API fetcher — MVRV and NUPL on-chain metrics."""

from __future__ import annotations

import logging

import httpx
import pandas as pd

from src.config import CM_SYMBOL_MAP
from src.data.fetchers.base import BaseFetcher

log = logging.getLogger(__name__)

_BASE_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
# CapRealUSD is no longer available on the Community free tier (paywalled as of 2026).
# Use CapMVRVCur (precomputed MVRV) instead. NUPL is derived as (MVRV - 1) / MVRV.
_METRICS = "CapMVRVCur"
_PAGE_SIZE = 10000


class CoinMetricsFetcher(BaseFetcher):
    """Fetch MVRV and NUPL from Coin Metrics Community API (free tier).

    Only BTC and ETH are supported (Community API coverage).

    Tables produced
    ---------------
    mvrv  — symbol, date, mvrv, source
    nupl  — symbol, date, nupl, source

    Rate limit: 10 req / 6 sec → delay 0.7 s between per-symbol fetches.
    """

    source_name: str = "coinmetrics"
    tables: list[str] = ["mvrv", "nupl"]
    requires_api_key: bool = False
    rate_limit_delay: float = 0.7

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch MVRV and NUPL for a single symbol.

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
            ``{"mvrv": DataFrame, "nupl": DataFrame}``. Both are empty when
            the symbol is not supported.
        """
        cm_asset = CM_SYMBOL_MAP.get(symbol)
        if cm_asset is None:
            log.warning(
                "CoinMetricsFetcher: %r not in CM_SYMBOL_MAP (only BTC/ETH supported) "
                "— returning empty DataFrames",
                symbol,
            )
            return {"mvrv": pd.DataFrame(), "nupl": pd.DataFrame()}

        rows = self._paginate(cm_asset, start, end)

        if not rows:
            return {"mvrv": pd.DataFrame(), "nupl": pd.DataFrame()}

        df = pd.DataFrame(rows)
        # Parse dates — strip nanosecond-precision suffix
        df["date"] = pd.to_datetime(df["time"]).dt.strftime("%Y-%m-%d")
        df["CapMVRVCur"] = pd.to_numeric(df["CapMVRVCur"], errors="coerce")
        df = df.dropna(subset=["CapMVRVCur"])

        # MVRV is CapMVRVCur directly; NUPL = (MVRV - 1) / MVRV
        df["mvrv"] = df["CapMVRVCur"]
        df["nupl"] = (df["CapMVRVCur"] - 1.0) / df["CapMVRVCur"]
        df["symbol"] = symbol
        df["source"] = "coinmetrics"

        mvrv_df = df[["symbol", "date", "mvrv", "source"]].reset_index(drop=True)
        nupl_df = df[["symbol", "date", "nupl", "source"]].reset_index(drop=True)

        return {"mvrv": mvrv_df, "nupl": nupl_df}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _paginate(self, asset: str, start: str, end: str) -> list[dict]:
        """Page through Coin Metrics results using next_page_token."""
        rows: list[dict] = []
        params: dict = {
            "assets": asset,
            "metrics": _METRICS,
            "frequency": "1d",
            "start_time": start,
            "end_time": end,
            "page_size": _PAGE_SIZE,
        }

        while True:
            resp = httpx.get(_BASE_URL, params=params, timeout=30)
            resp.raise_for_status()
            payload = resp.json()
            rows.extend(payload.get("data", []))

            next_token = payload.get("next_page_token")
            if not next_token:
                break
            params["next_page_token"] = next_token

        return rows

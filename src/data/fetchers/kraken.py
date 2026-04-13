"""Kraken Futures fetcher for Phase 2 universe data.

Wraps the helper functions from kraken_futures.py into a BaseFetcher subclass.
Produces two tables: funding_rate and ohlcv_spot.

Tables produced
---------------
funding_rate    — symbol, date, rate (annualised), source
ohlcv_spot      — symbol, date, open, high, low, close, volume, source
"""

from __future__ import annotations

import logging

import pandas as pd

from src.config import KRAKEN_SYMBOL_MAP
from src.data.fetchers.base import BaseFetcher

log = logging.getLogger(__name__)


class KrakenFuturesFetcher(BaseFetcher):
    """Fetch funding rates and OHLCV data from Kraken Futures (PF_* perpetuals).

    Supports 15 Phase 2 assets via symbol mapping (KRAKEN_SYMBOL_MAP).
    Handles symbol mapping automatically and returns empty dict for unmapped symbols.
    """

    source_name: str = "kraken"
    tables: list[str] = ["funding_rate", "ohlcv_spot"]
    requires_api_key: bool = False
    rate_limit_delay: float = 1.1  # Kraken rate limit: ~1 req/s

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch Kraken Futures funding rates and OHLCV for a single symbol.

        Parameters
        ----------
        symbol:
            PRISM symbol (e.g. "ATOM", "FIL", "NEAR"). Mapped via KRAKEN_SYMBOL_MAP.
        start:
            ISO-8601 start date (inclusive).
        end:
            ISO-8601 end date (inclusive).

        Returns
        -------
        dict
            Keys: funding_rate, ohlcv_spot.
            Empty DataFrame for each table if symbol is unmapped or fetch fails.
        """
        kraken_sym = self._map_symbol(symbol)
        if kraken_sym is None:
            log.warning("KrakenFuturesFetcher: no mapping for symbol %r", symbol)
            empty = pd.DataFrame()
            return {t: empty for t in self.tables}

        result: dict[str, pd.DataFrame] = {}

        # Fetch funding rates
        funding_df = self._fetch_funding_rates(symbol, kraken_sym, start, end)
        result["funding_rate"] = funding_df

        # Fetch OHLCV
        ohlcv_df = self._fetch_ohlcv(symbol, kraken_sym, start, end)
        result["ohlcv_spot"] = ohlcv_df

        return result

    # ------------------------------------------------------------------
    # Internal methods
    # ------------------------------------------------------------------

    def _map_symbol(self, symbol: str) -> str | None:
        """Map PRISM symbol to Kraken Futures symbol.

        Parameters
        ----------
        symbol:
            PRISM symbol (e.g. "ATOM").

        Returns
        -------
        str or None
            Kraken symbol (e.g. "PF_ATOMUSD") or None if unmapped.
        """
        return KRAKEN_SYMBOL_MAP.get(symbol)

    def _fetch_funding_rates(
        self, symbol: str, kraken_sym: str, start: str, end: str
    ) -> pd.DataFrame:
        """Fetch and normalize funding rates for a Kraken Futures perpetual.

        Parameters
        ----------
        symbol:
            PRISM symbol (e.g. "ATOM").
        kraken_sym:
            Kraken Futures symbol (e.g. "PF_ATOMUSD").
        start, end:
            ISO date strings (inclusive).

        Returns
        -------
        pd.DataFrame
            Columns: symbol, date, rate, source.
            Empty DataFrame if the fetch fails.
        """
        try:
            from src.data.fetchers.kraken_futures import fetch_funding_rates

            df = fetch_funding_rates(kraken_sym, start, end)
            if df.empty:
                return df

            # Ensure the symbol column contains the PRISM symbol (in case the
            # helper returned the Kraken symbol)
            df["symbol"] = symbol
            df = df[["symbol", "date", "rate", "source"]]
            return df.reset_index(drop=True)
        except Exception as e:
            log.warning(
                "KrakenFuturesFetcher._fetch_funding_rates failed for %s: %s",
                symbol,
                e,
            )
            return pd.DataFrame()

    def _fetch_ohlcv(
        self, symbol: str, kraken_sym: str, start: str, end: str
    ) -> pd.DataFrame:
        """Fetch and normalize OHLCV for a Kraken Futures perpetual.

        Parameters
        ----------
        symbol:
            PRISM symbol (e.g. "ATOM").
        kraken_sym:
            Kraken Futures symbol (e.g. "PF_ATOMUSD").
        start, end:
            ISO date strings (inclusive).

        Returns
        -------
        pd.DataFrame
            Columns: symbol, date, open, high, low, close, volume, source.
            Empty DataFrame if the fetch fails.
        """
        try:
            from src.data.fetchers.kraken_futures import fetch_ohlcv

            df = fetch_ohlcv(kraken_sym, start, end)
            if df.empty:
                return df

            # Ensure PRISM symbol, correct source
            df["symbol"] = symbol
            df["source"] = "kraken"
            df = df[["symbol", "date", "open", "high", "low", "close", "volume", "source"]]
            return df.reset_index(drop=True)
        except Exception as e:
            log.warning(
                "KrakenFuturesFetcher._fetch_ohlcv failed for %s: %s",
                symbol,
                e,
            )
            return pd.DataFrame()

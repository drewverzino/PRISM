"""CoinGlass API fetcher stub — aggregate leverage ratio.

This fetcher requires a COINGLASS_API_KEY (Hobbyist tier, $29/mo).
When the key is absent it logs a warning and returns empty DataFrames.
When the key is present it raises NotConfiguredError because the full
implementation is not yet written.
"""

from __future__ import annotations

import logging

import pandas as pd

from src.config import COINGLASS_API_KEY
from src.data.fetchers.base import BaseFetcher, NotConfiguredError

log = logging.getLogger(__name__)


class CoinGlassFetcher(BaseFetcher):
    """Fetch aggregate leverage ratio from CoinGlass (Hobbyist API).

    Status: **stub**. Returns empty DataFrames when API key is absent.
    Raises :class:`~src.data.fetchers.base.NotConfiguredError` when the key
    is present (implementation pending).

    Tables produced (when implemented)
    ------------------------------------
    leverage_ratio — symbol, date, leverage_ratio, source
    """

    source_name: str = "coinglass"
    tables: list[str] = ["leverage_ratio"]
    requires_api_key: bool = True
    rate_limit_delay: float = 0.5

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Stub: return empty DataFrames or raise NotConfiguredError.

        Parameters
        ----------
        symbol:
            PRISM symbol (e.g. ``"BTC"``).
        start:
            ISO-8601 start date.
        end:
            ISO-8601 end date.

        Returns
        -------
        dict
            Empty DataFrames for all tables when COINGLASS_API_KEY is absent.

        Raises
        ------
        NotConfiguredError
            When COINGLASS_API_KEY is set but the implementation is not yet
            complete.
        """
        if not COINGLASS_API_KEY:
            log.warning(
                "CoinGlassFetcher: COINGLASS_API_KEY not set — skipping CoinGlass data. "
                "Set COINGLASS_API_KEY in .env to enable leverage ratio fetching. "
                "CoinGlass Hobbyist tier ($29/mo) is required."
            )
            return {t: pd.DataFrame() for t in self.tables}

        raise NotConfiguredError(
            "CoinGlassFetcher has an API key configured but is not yet implemented. "
            "Full CoinGlass integration is planned for a future sprint."
        )

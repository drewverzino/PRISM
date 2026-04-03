"""FRED API fetcher stub — TIPS 10Y real yield and recession probability.

This fetcher requires a FRED_API_KEY. When the key is absent it logs a warning
and returns empty DataFrames. When the key is present it raises
NotConfiguredError because the full implementation is not yet written.
"""

from __future__ import annotations

import logging

import pandas as pd

from src.config import FRED_API_KEY
from src.data.fetchers.base import BaseFetcher, NotConfiguredError

log = logging.getLogger(__name__)


class FredFetcher(BaseFetcher):
    """Fetch TIPS 10Y real yield and recession probability from FRED.

    Status: **stub**. Returns empty DataFrames when API key is absent.
    Raises :class:`~src.data.fetchers.base.NotConfiguredError` when the key
    is present (implementation pending).

    Tables produced (when implemented)
    ------------------------------------
    tips_10y       — date, yield, source
    recession_prob — date, prob, source
    """

    source_name: str = "fred"
    tables: list[str] = ["tips_10y", "recession_prob"]
    requires_api_key: bool = True
    rate_limit_delay: float = 0.0

    # Market-wide: no symbol dimension.

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Stub: return empty DataFrames or raise NotConfiguredError.

        Parameters
        ----------
        symbol:
            Ignored — FRED series are market-wide.
        start:
            ISO-8601 start date.
        end:
            ISO-8601 end date.

        Returns
        -------
        dict
            Empty DataFrames for all tables when FRED_API_KEY is absent.

        Raises
        ------
        NotConfiguredError
            When FRED_API_KEY is set but the implementation is not yet complete.
        """
        if not FRED_API_KEY:
            log.warning(
                "FredFetcher: FRED_API_KEY not set — skipping FRED data. "
                "Set FRED_API_KEY in .env to enable TIPS 10Y / recession prob fetching."
            )
            return {t: pd.DataFrame() for t in self.tables}

        raise NotConfiguredError(
            "FredFetcher has an API key configured but is not yet implemented. "
            "Full FRED integration is planned for a future sprint."
        )

    def fetch_all(
        self, symbols: list[str], start: str, end: str
    ) -> dict[str, pd.DataFrame]:
        """Single fetch regardless of symbols — market-wide series."""
        return self.fetch("", start, end)

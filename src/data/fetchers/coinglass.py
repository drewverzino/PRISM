"""CoinGlass API fetcher stub — aggregate leverage ratio.

This fetcher requires a COINGLASS_API_KEY *on a tier that grants the historical
futures endpoints*. Probed 2026-06-27 with a configured key: the CoinGlass v4
historical endpoints (open-interest/history, global-long-short-account-ratio/
history, price/history) all return ``{"code":"401","msg":"Upgrade plan"}`` —
the key is recognized but its plan tier does not include historical data. So
``leverage_ratio`` cannot be populated without a CoinGlass plan upgrade.

Behavior: returns empty DataFrames (graceful degradation) whether the key is
absent OR present-but-insufficient-tier — never raises, so ``backfill_all`` is
safe to run with a low-tier key present.
"""

from __future__ import annotations

import logging

import pandas as pd

from src.config import COINGLASS_API_KEY
from src.data.fetchers.base import BaseFetcher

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
        """Return empty DataFrames (graceful degradation).

        ``leverage_ratio`` requires CoinGlass historical endpoints, which the
        currently-configured key's plan tier does not grant (probed 2026-06-27:
        "Upgrade plan"). Returns empty rather than raising so batch backfills are
        safe; implement the real ingestion once a sufficient-tier key is available.
        """
        if not COINGLASS_API_KEY:
            log.warning(
                "CoinGlassFetcher: COINGLASS_API_KEY not set — skipping leverage_ratio."
            )
        else:
            log.warning(
                "CoinGlassFetcher: key present but plan tier lacks historical endpoints "
                "(CoinGlass returns 'Upgrade plan'). leverage_ratio left empty — upgrade "
                "the CoinGlass plan to enable it."
            )
        return {t: pd.DataFrame() for t in self.tables}

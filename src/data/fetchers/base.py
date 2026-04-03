"""Base class for all data source fetchers."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import pandas as pd


class NotConfiguredError(Exception):
    """Raised when a fetcher's required API key is missing."""


class BaseFetcher(ABC):
    """Uniform interface for all data source fetchers."""

    source_name: str
    tables: list[str]
    requires_api_key: bool = False
    rate_limit_delay: float = 0.0

    @abstractmethod
    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch data for one symbol. Returns {table_name: DataFrame}."""

    def fetch_all(
        self, symbols: list[str], start: str, end: str
    ) -> dict[str, pd.DataFrame]:
        """Fetch for multiple symbols, merging results per table."""
        merged: dict[str, list[pd.DataFrame]] = {}
        for i, symbol in enumerate(symbols):
            if i > 0 and self.rate_limit_delay > 0:
                time.sleep(self.rate_limit_delay)
            result = self.fetch(symbol, start, end)
            for table, df in result.items():
                merged.setdefault(table, []).append(df)
        return {
            table: pd.concat(dfs, ignore_index=True)
            for table, dfs in merged.items()
            if dfs
        }

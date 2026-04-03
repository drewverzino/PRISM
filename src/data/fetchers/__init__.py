"""Fetcher registry — maps source names to fetcher classes."""

from __future__ import annotations

from src.data.fetchers.yfinance import YFinanceFetcher

FETCHER_REGISTRY: dict[str, type] = {
    "yfinance": YFinanceFetcher,
}

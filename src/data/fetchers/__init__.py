"""Fetcher registry — maps source names to fetcher classes."""

from __future__ import annotations

from src.data.fetchers.alternative import AlternativeMeFetcher
from src.data.fetchers.binance import BinanceFetcher
from src.data.fetchers.coinalyze import CoinalyzeFetcher
from src.data.fetchers.coinmetrics import CoinMetricsFetcher
from src.data.fetchers.coinglass import CoinGlassFetcher
from src.data.fetchers.commodities import CommoditiesFetcher
from src.data.fetchers.deribit import DeribitFetcher
from src.data.fetchers.fred import FredFetcher
from src.data.fetchers.gate import GateFetcher
from src.data.fetchers.kraken import KrakenFuturesFetcher
from src.data.fetchers.pytrends_ import GoogleTrendsFetcher
from src.data.fetchers.yfinance import YFinanceFetcher

FETCHER_REGISTRY: dict[str, type] = {
    "yfinance": YFinanceFetcher,
    "gate": GateFetcher,
    "binance": BinanceFetcher,
    "coinmetrics": CoinMetricsFetcher,
    "coinalyze": CoinalyzeFetcher,
    "deribit": DeribitFetcher,
    "alternative": AlternativeMeFetcher,
    "pytrends": GoogleTrendsFetcher,
    "fred": FredFetcher,
    "coinglass": CoinGlassFetcher,
    "commodities": CommoditiesFetcher,
    "kraken": KrakenFuturesFetcher,
}

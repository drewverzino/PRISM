"""Project configuration: paths, constants, environment loading."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "prism.db"
FEATURE_STORE_DIR = PROJECT_ROOT / "feature_store"

# --- Universe ---
DEFAULT_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]

# --- API Keys (optional — fetchers check these at runtime) ---
FRED_API_KEY: str | None = os.getenv("FRED_API_KEY") or None
COINGLASS_API_KEY: str | None = os.getenv("COINGLASS_API_KEY") or None

# --- yfinance symbol mapping ---
YF_SYMBOL_MAP = {
    # Existing universe
    "BTC":  "BTC-USD",
    "ETH":  "ETH-USD",
    "SOL":  "SOL-USD",
    "AVAX": "AVAX-USD",
    "LINK": "LINK-USD",
    # Wave-2 candidates (universe expansion 2026-04-06)
    "ADA":  "ADA-USD",
    "APT":  "APT-USD",
    "ARB":  "ARB11841-USD",   # CoinMarketCap-disambiguated ticker
    "ATOM": "ATOM-USD",
    "DOGE": "DOGE-USD",
    "DOT":  "DOT-USD",
    "FIL":  "FIL-USD",
    "LTC":  "LTC-USD",
    "MATIC": "MATIC-USD",     # spot only; Gate.io perp rebranded to POL_USDT
    "NEAR": "NEAR-USD",
    "OP":   "OP-USD",
    "POL":  "POL-USD",
    "SUI":  "SUI-USD",
    "TRX":  "TRX-USD",
    "UNI":  "UNI-USD",
    "XRP":  "XRP-USD",
    # Legacy / backfill entries
    "HBAR": "HBAR-USD",
    "BNB":  "BNB-USD",
}

# --- Gate.io symbol mapping ---
# Contracts confirmed active via probe on 2026-04-06 (GET /futures/usdt/contracts).
# MATIC_USDT does not exist; use POL_USDT for Polygon after rebranding (Sep 2024).
GATE_SYMBOL_MAP = {
    # Existing universe
    "BTC":  "BTC_USDT",
    "ETH":  "ETH_USDT",
    "SOL":  "SOL_USDT",
    "AVAX": "AVAX_USDT",
    "LINK": "LINK_USDT",
    # Wave-2 candidates — 15 confirmed active contracts (2026-04-06)
    "ADA":  "ADA_USDT",
    "APT":  "APT_USDT",
    "ARB":  "ARB_USDT",
    "ATOM": "ATOM_USDT",
    "DOGE": "DOGE_USDT",
    "DOT":  "DOT_USDT",
    "FIL":  "FIL_USDT",
    "LTC":  "LTC_USDT",
    "NEAR": "NEAR_USDT",
    "OP":   "OP_USDT",
    "POL":  "POL_USDT",
    "SUI":  "SUI_USDT",
    "TRX":  "TRX_USDT",
    "UNI":  "UNI_USDT",
    "XRP":  "XRP_USDT",
}

# --- Coin Metrics symbol mapping ---
CM_SYMBOL_MAP = {
    "BTC": "btc",
    "ETH": "eth",
}

# --- Binance Futures symbol mapping ---
# Perp contract tickers for historical funding rate backfill.
# BTC perps launched Sep 2019, ETH Aug 2020, SOL Sep 2021.
BINANCE_SYMBOL_MAP = {
    "BTC":  "BTCUSDT",
    "ETH":  "ETHUSDT",
    "SOL":  "SOLUSDT",
    "AVAX": "AVAXUSDT",
    "LINK": "LINKUSDT",
}

# --- Deribit symbol mapping ---
DERIBIT_SYMBOL_MAP = {
    "BTC": "BTC",
    "ETH": "ETH",
}

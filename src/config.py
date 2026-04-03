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
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "SOL": "SOL-USD",
    "AVAX": "AVAX-USD",
    "LINK": "LINK-USD",
    "XRP": "XRP-USD",
    "DOT": "DOT-USD",
    "HBAR": "HBAR-USD",
    "LTC": "LTC-USD",
    "BNB": "BNB-USD",
    "NEAR": "NEAR-USD",
    "ARB": "ARB11841-USD",
}

# --- Gate.io symbol mapping ---
GATE_SYMBOL_MAP = {
    "BTC": "BTC_USDT",
    "ETH": "ETH_USDT",
    "SOL": "SOL_USDT",
    "AVAX": "AVAX_USDT",
    "LINK": "LINK_USDT",
}

# --- Coin Metrics symbol mapping ---
CM_SYMBOL_MAP = {
    "BTC": "btc",
    "ETH": "eth",
}

# --- Deribit symbol mapping ---
DERIBIT_SYMBOL_MAP = {
    "BTC": "BTC",
    "ETH": "ETH",
}

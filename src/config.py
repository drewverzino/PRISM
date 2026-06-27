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
# Phase 1: 10 assets executed via Coinbase CFM perpetual contracts.
PHASE1_SYMBOLS: list[str] = [
    "BTC", "ETH", "SOL", "AVAX", "LINK",
    "XRP", "DOT", "DOGE", "LTC", "ADA",
]

# Phase 2: 15 additional assets executed via Kraken Futures (PF_*USD).
PHASE2_ALL: list[str] = [
    "ATOM", "FIL", "NEAR", "TRX", "UNI",
    "OP", "APT", "ARB", "SUI", "BCH",
    "AAVE", "ETC", "INJ", "RUNE", "ICP",
]

# S32 selective expansion: per-asset IC screening found 18-asset sweet spot.
# Top 8 Phase 2 by total positive IC: BCH, UNI, NEAR, RUNE, ICP, AAVE, FIL, INJ.
# 18 assets: Sharpe 1.24 (vs 1.04 at 10), CPCV 100% positive, PBO 0.375 (vs 0.750).
# Blanket 25-asset expansion was net negative (Sharpe 0.54) — IC dilution from
# weak Phase 2 funding/momentum signals outweighed breadth gain.
PHASE2_SELECTED: list[str] = [
    "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ",
]

DEFAULT_SYMBOLS: list[str] = PHASE1_SYMBOLS + PHASE2_SELECTED

# --- API Keys (optional — fetchers check these at runtime) ---
FRED_API_KEY: str | None = os.getenv("FRED_API_KEY") or None
COINGLASS_API_KEY: str | None = os.getenv("COINGLASS_API_KEY") or None
COINALYZE_API_KEY: str | None = os.getenv("COINALYZE_API_KEY") or None

# --- Coinalyze symbol mapping ---
# Cross-exchange AGGREGATED perpetual symbols (".A" suffix). Coinalyze provides
# aggregated liquidation / long-short / funding / OI history. Used to deepen the
# liquidations table beyond Gate's 2023-10 floor (Coinalyze covers ~2022-05+,
# aggregated across exchanges). Verified live 2026-06-27.
COINALYZE_SYMBOL_MAP: dict[str, str] = {
    s: f"{s}USDT_PERP.A" for s in (
        "BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC",
        "ADA", "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ",
    )
}

# --- yfinance symbol mapping ---
YF_SYMBOL_MAP = {
    # Existing universe
    "BTC":  "BTC-USD",
    "ETH":  "ETH-USD",
    "SOL":  "SOL-USD",
    "AVAX": "AVAX-USD",
    "LINK": "LINK-USD",
    # Phase 2 candidates — Kraken Futures execution (confirmed 2026-04-07)
    "ADA":  "ADA-USD",
    "APT":  "APT-USD",
    "ARB":  "ARB11841-USD",   # CoinMarketCap-disambiguated ticker
    "ATOM": "ATOM-USD",
    "DOGE": "DOGE-USD",
    "DOT":  "DOT-USD",
    "FIL":  "FIL-USD",
    "LTC":  "LTC-USD",
    "NEAR": "NEAR-USD",
    "OP":   "OP-USD",
    "SUI":  "SUI-USD",
    "TRX":  "TRX-USD",
    # UNI-USD on yfinance is NOT Uniswap (delisted ticker with pre-2020 history
    # that predates Uniswap's Sep-2020 launch). Uniswap is UNI7083-USD.
    "UNI":  "UNI7083-USD",
    "XRP":  "XRP-USD",
    # Phase 2 Gate 3 selections — Kraken listed 2022, large-cap alts
    "BCH":  "BCH-USD",
    "AAVE": "AAVE-USD",
    "ETC":  "ETC-USD",
    "INJ":  "INJ-USD",
    "RUNE": "RUNE-USD",
    "ICP":  "ICP-USD",
    # Expansion causal-test candidates (2026-06-25) — established liquid alts, a-priori (not IC) selected
    "XLM":  "XLM-USD",
    "HBAR": "HBAR-USD",
    "ALGO": "ALGO-USD",
    "XTZ":  "XTZ-USD",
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
    # Phase 1 alts — confirmed active on Gate.io (2026-04-06)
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
    "SUI":  "SUI_USDT",
    "TRX":  "TRX_USDT",
    "UNI":  "UNI_USDT",
    "XRP":  "XRP_USDT",
    # Phase 2 Gate 3 selections — add to GATE_SYMBOL_MAP for funding data
    "BCH":  "BCH_USDT",
    "AAVE": "AAVE_USDT",
    "ETC":  "ETC_USDT",
    "INJ":  "INJ_USDT",
    "RUNE": "RUNE_USDT",
    "ICP":  "ICP_USDT",
    # Expansion causal-test candidates (2026-06-25)
    "XLM":  "XLM_USDT",
    "HBAR": "HBAR_USDT",
    "ALGO": "ALGO_USDT",
    "XTZ":  "XTZ_USDT",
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
    # Extended to the full 18-asset universe for the flat-file lake (S2 remediation).
    "XRP":  "XRPUSDT",
    "DOT":  "DOTUSDT",
    "DOGE": "DOGEUSDT",
    "LTC":  "LTCUSDT",
    "ADA":  "ADAUSDT",
    "BCH":  "BCHUSDT",
    "UNI":  "UNIUSDT",
    "NEAR": "NEARUSDT",
    "RUNE": "RUNEUSDT",
    "ICP":  "ICPUSDT",
    "AAVE": "AAVEUSDT",
    "FIL":  "FILUSDT",
    "INJ":  "INJUSDT",
}

# ---------------------------------------------------------------------------
# Intraday flat-file lake (Spec #2 — data remediation, 2026-06-26)
# ---------------------------------------------------------------------------
# Raw 5-minute klines / 8h funding / 5m OI-metrics from Binance public flat-file
# CDNs. Binance GLOBAL (data.binance.vision) is the primary depth source and the
# ONLY source of futures funding/OI; Binance.US (data.binance.us) is a US-clean
# spot QC cross-check only (shallow for alts). Funding/OI are GLOBAL-perp PROXY
# data, NOT the live tradable venue (Coinbase CFM / Kraken Futures).
# Total transaction-cost model (Spec #2, 2026-06-27). Per-side TAKER fees by venue.
# APPROXIMATE — verify against current Coinbase CFM / Kraken Futures schedules
# (Rule 10: fee schedules change). Used by src/data/lake/transaction_cost.py.
FEE_BPS_BY_VENUE: dict[str, float] = {
    "CFM": 10.0,      # Coinbase Financial Markets nano perps (Phase 1) — verify
    "KRAKEN": 5.0,    # Kraken Futures taker ~0.05% base tier (Phase 2) — verify
}
# Square-root market-impact coefficient: impact = eta * sigma * sqrt(Q/ADV).
# Calibrated 2026-06-27 against real Binance bookDepth book-walk (BTC/SOL/INJ
# sample): median 0.543. NOTE the true coefficient is size-convex (eta ~0.18 @
# $100K, ~0.57 @ $1M, ~2.3 @ $10M) — the book is thin beyond the touch, so large
# orders face more-than-sqrt impact. 0.543 is the central estimate; at PRISM's
# retail trade size (~$2.5K) impact is sub-0.1bp regardless.
IMPACT_ETA: float = 0.543

LAKE_DIR = PROJECT_ROOT / "data" / "lake"
BINANCE_VISION_BASE = "https://data.binance.vision/data"
BINANCE_US_BASE = "https://data.binance.us/public_data"
BINANCE_S3_LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BINANCE_GLOBAL_TAG = "binance_global"
BINANCE_US_TAG = "binance_us"

# --- Deribit symbol mapping ---
DERIBIT_SYMBOL_MAP = {
    "BTC": "BTC",
    "ETH": "ETH",
}

# ---------------------------------------------------------------------------
# v4 Execution — All-Perp Model (Amendment B)
# ---------------------------------------------------------------------------

# Venue routing: Phase 1 assets execute on CFM; Phase 2 on Kraken Futures.
# Phase 2 assets populated after Step 0E Gate 3 selection is complete.
VENUE_ROUTING: dict[str, str] = {
    # Phase 1 — Coinbase Financial Markets (CFM)
    "BTC": "CFM", "ETH": "CFM", "SOL": "CFM", "AVAX": "CFM", "LINK": "CFM",
    "XRP": "CFM", "DOT": "CFM", "DOGE": "CFM", "LTC": "CFM", "ADA": "CFM",
    # Phase 2 — Kraken Futures (Gate 3 selection confirmed 2026-04-07)
    "ATOM": "KRAKEN", "FIL": "KRAKEN", "NEAR": "KRAKEN", "TRX": "KRAKEN",
    "UNI": "KRAKEN", "OP": "KRAKEN", "APT": "KRAKEN", "ARB": "KRAKEN",
    "SUI": "KRAKEN", "BCH": "KRAKEN", "AAVE": "KRAKEN", "ETC": "KRAKEN",
    "INJ": "KRAKEN", "RUNE": "KRAKEN", "ICP": "KRAKEN",
}

# CFM contract multipliers (contracts per unit of underlying).
# BTC: confirmed 1/100 (nano perp). All others: MUST BE VERIFIED from CFM
# documentation before the backtest is run (Step 0C prerequisite).
# Do not assume 1 unit per contract for the Dec 2025 expansion contracts.
CFM_CONTRACT_MULTIPLIERS: dict[str, float] = {
    "BTC":  0.01,    # 1/100 BTC nano perp — confirmed
    "ETH":  0.1,     # PLACEHOLDER — verify from CFM docs
    "SOL":  1.0,     # PLACEHOLDER — verify from CFM docs
    "AVAX": 1.0,     # PLACEHOLDER — verify from CFM docs
    "LINK": 1.0,     # PLACEHOLDER — verify from CFM docs
    "XRP":  1.0,     # PLACEHOLDER — verify from CFM docs (Dec 2025 contract)
    "DOT":  1.0,     # PLACEHOLDER — verify from CFM docs (Dec 2025 contract)
    "DOGE": 1.0,     # PLACEHOLDER — verify from CFM docs (Dec 2025 contract)
    "LTC":  1.0,     # PLACEHOLDER — verify from CFM docs (Dec 2025 contract)
    "ADA":  1.0,     # PLACEHOLDER — verify from CFM docs (Dec 2025 contract)
}

# CFM initial margin rates per contract (approximate — verify before live trading).
CFM_MARGIN_RATES: dict[str, float] = {
    "BTC": 0.10, "ETH": 0.10, "SOL": 0.10, "AVAX": 0.10, "LINK": 0.10,
    "XRP": 0.10, "DOT": 0.10, "DOGE": 0.10, "LTC": 0.10, "ADA": 0.10,
}

# ---------------------------------------------------------------------------
# v4 Phase 2 — Kraken Futures (Amendment F)
# ---------------------------------------------------------------------------

# Kraken Futures symbol convention: PF_{BASE}USD for USD-margined perpetuals.
KRAKEN_SYMBOL_MAP: dict[str, str] = {
    # Phase 2 — 15 assets confirmed from /instruments on 2026-04-07
    # All PF perpetuals: contract_size=1, margin_rate=0.02 (uniform across all)
    "ATOM": "PF_ATOMUSD",
    "FIL":  "PF_FILUSD",
    "NEAR": "PF_NEARUSD",
    "TRX":  "PF_TRXUSD",
    "UNI":  "PF_UNIUSD",
    "OP":   "PF_OPUSD",
    "APT":  "PF_APTUSD",
    "ARB":  "PF_ARBUSD",
    "SUI":  "PF_SUIUSD",
    "BCH":  "PF_BCHUSD",
    "AAVE": "PF_AAVEUSD",
    "ETC":  "PF_ETCUSD",
    "INJ":  "PF_INJUSD",
    "RUNE": "PF_RUNEUSD",
    "ICP":  "PF_ICPUSD",
}

# Kraken contract multipliers — verified from /instruments on 2026-04-07.
# All PF perpetuals use contract_size=1 (one unit of underlying per contract).
KRAKEN_CONTRACT_MULTIPLIERS: dict[str, float] = {sym: 1.0 for sym in KRAKEN_SYMBOL_MAP}

# Kraken initial margin rates — verified from /instruments on 2026-04-07.
# All PF perpetuals: initialMargin=0.02 (2% across all listed instruments).
KRAKEN_MARGIN_RATES: dict[str, float] = {sym: 0.02 for sym in KRAKEN_SYMBOL_MAP}

# ---------------------------------------------------------------------------
# v4 Transaction costs (round-trip basis points)
# ---------------------------------------------------------------------------

COST_BPS: dict[str, int] = {
    # Phase 1 — CFM nano perps
    "BTC": 10, "ETH": 10,
    "SOL": 25, "AVAX": 25,
    "LINK": 40, "XRP": 40, "DOT": 40, "DOGE": 40, "LTC": 40, "ADA": 40,
    # Phase 2 — Kraken Futures (50bps default; calibrate from observed spreads)
    "ATOM": 50, "FIL": 50, "NEAR": 50, "TRX": 50, "UNI": 50,
    "OP": 50, "APT": 50, "ARB": 50, "SUI": 50,
    "BCH": 40, "AAVE": 40, "ETC": 40,   # liquid large-caps — slightly tighter
    "INJ": 60, "RUNE": 60, "ICP": 60,   # mid-tier liquidity — slightly wider
}

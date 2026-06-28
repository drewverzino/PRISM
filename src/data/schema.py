"""SQLite schema definitions for all PRISM data tables.

Tables with a symbol column (composite PK on symbol + date):
    ohlcv_spot, funding_rate, open_interest, liquidations, long_short_ratio,
    leverage_ratio, mvrv, nupl, dvol

Market-wide tables (date-only PK, no symbol column):
    fear_greed, google_trends, cme_basis, vix, dxy, tips_10y, recession_prob

Plus:
    backfill_log — audit log for all data ingestion runs
"""

from __future__ import annotations

import sqlite3

ALL_TABLES: list[str] = [
    "ohlcv_spot",
    "funding_rate",
    "open_interest",
    "liquidations",
    "long_short_ratio",
    "leverage_ratio",
    "mvrv",
    "nupl",
    "fear_greed",
    "google_trends",
    "dvol",
    "cme_basis",
    "vix",
    "dxy",
    "tips_10y",
    "recession_prob",
    "commodity_prices",
    "credit_spread",
    "risk_free_rate",
    "options_chain",
    "kraken_funding_rate",
    "kraken_ohlcv",
    "realized_vol",
    "addr_active",
    "exchange_flow",
    "order_flow",
    "perp_basis",
    "stablecoin_supply",
    "crypto_macro",
    "book_depth",
    "spread_estimate",
    "transaction_cost",
]

_SCHEMA_SQL: str = """
-- ---------------------------------------------------------------------------
-- Symbol tables (composite PK: symbol + date)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS ohlcv_spot (
    symbol  TEXT    NOT NULL,
    date    TEXT    NOT NULL,
    open    REAL    NOT NULL,
    high    REAL    NOT NULL,
    low     REAL    NOT NULL,
    close   REAL    NOT NULL,
    volume  REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'yfinance',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS funding_rate (
    symbol  TEXT    NOT NULL,
    date    TEXT    NOT NULL,
    rate    REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'gate',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS open_interest (
    symbol  TEXT    NOT NULL,
    date    TEXT    NOT NULL,
    oi      REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'gate',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS liquidations (
    symbol          TEXT    NOT NULL,
    date            TEXT    NOT NULL,
    liq_long        REAL,
    liq_short       REAL,
    liq_total       REAL,
    source          TEXT    NOT NULL DEFAULT 'gate',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS long_short_ratio (
    symbol  TEXT    NOT NULL,
    date    TEXT    NOT NULL,
    ratio   REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'gate',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS leverage_ratio (
    symbol  TEXT    NOT NULL,
    date    TEXT    NOT NULL,
    ratio   REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'coinglass',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS mvrv (
    symbol  TEXT    NOT NULL,
    date    TEXT    NOT NULL,
    mvrv    REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'coinmetrics',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS nupl (
    symbol  TEXT    NOT NULL,
    date    TEXT    NOT NULL,
    nupl    REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'coinmetrics',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS dvol (
    symbol  TEXT    NOT NULL,
    date    TEXT    NOT NULL,
    dvol    REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'deribit',
    PRIMARY KEY (symbol, date)
);

-- ---------------------------------------------------------------------------
-- Market-wide tables (date-only PK, no symbol column)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS fear_greed (
    date            TEXT    NOT NULL PRIMARY KEY,
    value           INTEGER NOT NULL,
    classification  TEXT,
    source          TEXT    NOT NULL DEFAULT 'alternative.me'
);

CREATE TABLE IF NOT EXISTS google_trends (
    date    TEXT    NOT NULL PRIMARY KEY,
    svi     INTEGER NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'pytrends'
);

CREATE TABLE IF NOT EXISTS cme_basis (
    date    TEXT    NOT NULL PRIMARY KEY,
    basis   REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'yfinance'
);

CREATE TABLE IF NOT EXISTS vix (
    date    TEXT    NOT NULL PRIMARY KEY,
    close   REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'yfinance'
);

CREATE TABLE IF NOT EXISTS dxy (
    date    TEXT    NOT NULL PRIMARY KEY,
    close   REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'yfinance'
);

CREATE TABLE IF NOT EXISTS tips_10y (
    date        TEXT    NOT NULL PRIMARY KEY,
    yield_value REAL    NOT NULL,
    source      TEXT    NOT NULL DEFAULT 'fred'
);

CREATE TABLE IF NOT EXISTS recession_prob (
    date    TEXT    NOT NULL PRIMARY KEY,
    prob    REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'fred'
);

-- Effective Federal Funds Rate (FRED DFF, daily, percent). Powers the idle-cash
-- yield accounting (spec §8.3): idle perp collateral earns DFF − 10bps.
CREATE TABLE IF NOT EXISTS risk_free_rate (
    date    TEXT    NOT NULL PRIMARY KEY,
    rate    REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'fred'
);

CREATE TABLE IF NOT EXISTS commodity_prices (
    date    TEXT    NOT NULL PRIMARY KEY,
    copper  REAL    NOT NULL,
    gold    REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'yfinance'
);

CREATE TABLE IF NOT EXISTS credit_spread (
    date    TEXT    NOT NULL PRIMARY KEY,
    oas     REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'fred'
);

-- ---------------------------------------------------------------------------
-- Options chain (Deribit, Amendment D)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS options_chain (
    date            TEXT    NOT NULL,
    currency        TEXT    NOT NULL,
    instrument_name TEXT    NOT NULL,
    mid_iv          REAL,
    delta           REAL,
    gamma           REAL,
    open_interest   REAL,
    volume          REAL,
    expiry_date     TEXT,
    option_type     TEXT,
    dte             INTEGER,
    underlying_price REAL,
    source          TEXT    NOT NULL DEFAULT 'deribit',
    PRIMARY KEY (date, instrument_name)
);

-- ---------------------------------------------------------------------------
-- Kraken Futures (Amendment F — Phase 2 venue)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS kraken_funding_rate (
    symbol  TEXT    NOT NULL,
    date    TEXT    NOT NULL,
    rate    REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'kraken_futures',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS kraken_ohlcv (
    symbol  TEXT    NOT NULL,
    date    TEXT    NOT NULL,
    open    REAL    NOT NULL,
    high    REAL    NOT NULL,
    low     REAL    NOT NULL,
    close   REAL    NOT NULL,
    volume  REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'kraken_futures',
    PRIMARY KEY (symbol, date)
);

-- ---------------------------------------------------------------------------
-- Intraday flat-file lake derived tables (Spec #2 — data remediation 2026-06-26)
-- ---------------------------------------------------------------------------

-- Annualized realized volatility from 5-minute returns (sum of squared 5m log
-- returns over the UTC day, rolled and annualized on the 365-day crypto clock).
-- Principled upgrade to Parkinson vol; consumed via FeatureStore.realized_vol().
CREATE TABLE IF NOT EXISTS realized_vol (
    symbol  TEXT    NOT NULL,
    date    TEXT    NOT NULL,
    rv_5m   REAL    NOT NULL,
    n_bars  INTEGER NOT NULL,   -- # 5m bars contributing that day (quality flag)
    source  TEXT    NOT NULL DEFAULT 'binance_global',
    PRIMARY KEY (symbol, date)
);

-- On-chain active addresses (CoinMetrics community, free 12-asset cohort).
CREATE TABLE IF NOT EXISTS addr_active (
    symbol          TEXT    NOT NULL,
    date            TEXT    NOT NULL,
    active_addresses REAL   NOT NULL,
    source          TEXT    NOT NULL DEFAULT 'coinmetrics',
    PRIMARY KEY (symbol, date)
);

-- On-chain exchange flows (CoinMetrics community, free for BTC/ETH only).
CREATE TABLE IF NOT EXISTS exchange_flow (
    symbol       TEXT   NOT NULL,
    date         TEXT   NOT NULL,
    flow_in_usd  REAL,
    flow_out_usd REAL,
    source       TEXT   NOT NULL DEFAULT 'coinmetrics',
    PRIMARY KEY (symbol, date)
);

-- ---------------------------------------------------------------------------
-- Tier-1/2 data expansion (2026-06-27): microstructure, basis, stablecoins,
-- crypto-macro, order-book depth. Daily series derived from the 5m lake or
-- free APIs. NOT wired into the strategy books (data layer only).
-- ---------------------------------------------------------------------------

-- (1) Order flow / taker imbalance, derived from 5m spot klines.
CREATE TABLE IF NOT EXISTS order_flow (
    symbol          TEXT    NOT NULL,
    date            TEXT    NOT NULL,
    taker_buy_ratio REAL    NOT NULL,   -- sum(taker_buy_base)/sum(volume), 0..1
    net_taker_base  REAL    NOT NULL,   -- 2*taker_buy_base - volume (daily CVD delta, base units)
    quote_volume    REAL,               -- daily USD volume
    n_trades        INTEGER,
    source          TEXT    NOT NULL DEFAULT 'binance_global',
    PRIMARY KEY (symbol, date)
);

-- (2) Perp-spot basis. Small for perpetuals (funding is the primary carry); the
-- premium's level/volatility still carries directional/stress information.
CREATE TABLE IF NOT EXISTS perp_basis (
    symbol      TEXT    NOT NULL,
    date        TEXT    NOT NULL,
    perp_close  REAL    NOT NULL,
    spot_close  REAL    NOT NULL,
    basis       REAL    NOT NULL,   -- (perp_close - spot_close) / spot_close
    source      TEXT    NOT NULL DEFAULT 'binance_global',
    PRIMARY KEY (symbol, date)
);

-- (3) Stablecoin circulating supply (liquidity / dry-powder regime). Market-wide.
CREATE TABLE IF NOT EXISTS stablecoin_supply (
    date    TEXT    NOT NULL PRIMARY KEY,
    usdt    REAL,
    usdc    REAL,
    total   REAL    NOT NULL,
    source  TEXT    NOT NULL DEFAULT 'coinmetrics'
);

-- (4) Crypto-macro conditioners. btc_dominance_proxy is BTC's share of the
-- 18-asset universe mcap (NOT true all-market dominance — that needs paid data).
CREATE TABLE IF NOT EXISTS crypto_macro (
    date                 TEXT   NOT NULL PRIMARY KEY,
    btc_mcap_usd         REAL,
    btc_dominance_proxy  REAL,   -- BTC mcap / sum(universe mcap), within-universe proxy
    eth_btc              REAL,   -- ETH/BTC price ratio
    source               TEXT   NOT NULL DEFAULT 'coinmetrics'
);

-- (5) Order-book depth imbalance from Binance bookDepth (perp, ~2023-06+).
CREATE TABLE IF NOT EXISTS book_depth (
    symbol          TEXT    NOT NULL,
    date            TEXT    NOT NULL,
    bid_notional    REAL,               -- mean USD depth on bid side (within +/-5%)
    ask_notional    REAL,               -- mean USD depth on ask side
    depth_imbalance REAL,               -- (bid - ask) / (bid + ask)
    source          TEXT    NOT NULL DEFAULT 'binance_global',
    PRIMARY KEY (symbol, date)
);

-- Effective bid-ask spread estimates (bps) from OHLC, for realistic cost
-- modeling. Tick-level L1 history is not freely available (Binance bookTicker
-- flat files: futures-only, 2023-05..2024-03, then discontinued; ~188MB/day), so
-- these academic estimators are the principled substitute. Causal (each day uses
-- only data <= that day), time-varying (widen in stress via high-low ranges).
CREATE TABLE IF NOT EXISTS spread_estimate (
    symbol        TEXT    NOT NULL,
    date          TEXT    NOT NULL,
    cs_spread_bps REAL,               -- Corwin-Schultz (2012)
    ar_spread_bps REAL,               -- Abdi-Ranaldo (2017)
    source        TEXT    NOT NULL DEFAULT 'estimator',
    PRIMARY KEY (symbol, date)
);

-- Total transaction-cost estimate (bps) at a reference trade size. Components:
-- venue fee + half-spread (spread_estimate) + Almgren sqrt market-impact
-- (eta calibrated vs book_depth book-walk) + per-day funding carry. Time-varying
-- (sigma/ADV/spread vary daily so cost spikes in stress) and size-aware.
CREATE TABLE IF NOT EXISTS transaction_cost (
    symbol           TEXT    NOT NULL,
    date             TEXT    NOT NULL,
    fee_bps          REAL,            -- one-way taker fee (venue)
    spread_bps       REAL,            -- half-spread
    impact_bps       REAL,            -- one-way sqrt-impact at ref_notional
    funding_bps_day  REAL,            -- per-day funding carry (perp legs)
    total_bps        REAL    NOT NULL,-- one-way trade cost = fee + spread + impact
    ref_notional_usd REAL    NOT NULL,
    source           TEXT    NOT NULL DEFAULT 'model',
    PRIMARY KEY (symbol, date)
);

-- ---------------------------------------------------------------------------
-- Backfill audit log
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS backfill_log (
    id              INTEGER PRIMARY KEY,
    table_name      TEXT    NOT NULL,
    symbol          TEXT,
    source          TEXT    NOT NULL,
    start_date      TEXT    NOT NULL,
    end_date        TEXT    NOT NULL,
    rows_upserted   INTEGER NOT NULL DEFAULT 0,
    duration_sec    REAL    NOT NULL DEFAULT 0.0,
    status          TEXT    NOT NULL DEFAULT 'ok',
    error_msg       TEXT,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- ---------------------------------------------------------------------------
-- Performance indexes — date-range queries (S32 merge optimization)
-- ---------------------------------------------------------------------------
-- The composite PKs (symbol, date) are ordered symbol-first, so
-- WHERE date >= ? AND date <= ? queries cannot use the PK index
-- efficiently. These secondary indexes on date alone give the query
-- planner a date-ordered B-tree to seek into.

CREATE INDEX IF NOT EXISTS idx_ohlcv_date ON ohlcv_spot(date);
CREATE INDEX IF NOT EXISTS idx_funding_date ON funding_rate(date);
CREATE INDEX IF NOT EXISTS idx_oi_date ON open_interest(date);
CREATE INDEX IF NOT EXISTS idx_liq_date ON liquidations(date);
CREATE INDEX IF NOT EXISTS idx_lsr_date ON long_short_ratio(date);
CREATE INDEX IF NOT EXISTS idx_mvrv_date ON mvrv(date);
CREATE INDEX IF NOT EXISTS idx_nupl_date ON nupl(date);
CREATE INDEX IF NOT EXISTS idx_dvol_date ON dvol(date);
CREATE INDEX IF NOT EXISTS idx_kraken_fund_date ON kraken_funding_rate(date);
CREATE INDEX IF NOT EXISTS idx_kraken_ohlcv_date ON kraken_ohlcv(date);
CREATE INDEX IF NOT EXISTS idx_rv_date ON realized_vol(date);
CREATE INDEX IF NOT EXISTS idx_addr_date ON addr_active(date);
CREATE INDEX IF NOT EXISTS idx_flow_date ON exchange_flow(date);
CREATE INDEX IF NOT EXISTS idx_orderflow_date ON order_flow(date);
CREATE INDEX IF NOT EXISTS idx_basis_date ON perp_basis(date);
CREATE INDEX IF NOT EXISTS idx_bookdepth_date ON book_depth(date);
CREATE INDEX IF NOT EXISTS idx_spread_date ON spread_estimate(date);
"""


def create_all_tables(conn: sqlite3.Connection) -> None:
    """Execute all CREATE TABLE IF NOT EXISTS statements against *conn*.

    Safe to call multiple times (idempotent).

    Parameters
    ----------
    conn:
        An open :class:`sqlite3.Connection`.  The caller retains ownership and
        is responsible for closing it.
    """
    conn.executescript(_SCHEMA_SQL)
    conn.commit()

# PRISM Data Layer — Design Specification

**Date:** 2026-04-03
**Scope:** Data ingestion, storage, integrity, and export pipeline
**Approach:** Source-by-source (horizontal), starting with yfinance OHLCV
**Prerequisites:** Free data sources only; FRED and CoinGlass deferred as stubs

---

## 1. Project Scaffold

```
PRISM/
├── pyproject.toml              # uv-managed, editable install
├── .env.example                # template for API keys
├── .gitignore
├── CLAUDE.md
├── PRISM_spec.md
├── src/
│   ├── __init__.py
│   ├── __main__.py             # python -m src entry point
│   ├── cli.py                  # argparse CLI (data subcommand first)
│   ├── config.py               # env var loading, paths, constants
│   ├── data/
│   │   ├── __init__.py
│   │   ├── schema.py           # SQLite DDL for all tables
│   │   ├── store.py            # DataStore class: upsert/query/export
│   │   ├── integrity.py        # gap detection, staleness, volume sanity
│   │   ├── backfill.py         # orchestrator: calls fetchers, stores results
│   │   ├── fetchers/
│   │   │   ├── __init__.py
│   │   │   ├── base.py         # BaseFetcher ABC
│   │   │   ├── yfinance.py     # OHLCV spot + VIX + DXY + CME basis
│   │   │   ├── gate.py         # funding, OI, liquidations, L/S ratio
│   │   │   ├── coinmetrics.py  # MVRV, NUPL (CapMrktEstUSD / CapRealUSD)
│   │   │   ├── deribit.py      # DVOL (BTC/ETH 30-day implied vol)
│   │   │   ├── alternative.py  # Fear & Greed Index
│   │   │   ├── pytrends_.py    # Google Trends SVI "Bitcoin"
│   │   │   ├── fred.py         # TIPS 10Y, recession prob (STUB)
│   │   │   └── coinglass.py    # leverage ratio, OI, liquidations (STUB)
│   │   └── universe.py         # point-in-time universe construction
│   └── db/                     # empty placeholder for signal/regime/portfolio DBs
├── tests/
│   ├── __init__.py
│   ├── conftest.py             # shared fixtures (in-memory DB, sample data)
│   ├── test_schema.py
│   ├── test_store.py
│   └── test_fetchers/
│       ├── __init__.py
│       ├── test_yfinance.py
│       ├── test_gate.py
│       ├── test_coinmetrics.py
│       ├── test_deribit.py
│       ├── test_alternative.py
│       └── test_pytrends.py
├── data/
│   └── prism.db                # SQLite database (gitignored)
├── feature_store/              # Parquet exports (gitignored)
│   ├── price/
│   ├── derivatives/
│   ├── onchain/
│   ├── macro/
│   ├── sentiment/
│   ├── volatility/
│   └── basis/
└── docs/
    └── superpowers/specs/      # design docs
```

---

## 2. Dependencies

```toml
[project]
name = "prism"
version = "0.1.0"
requires-python = ">=3.10"

dependencies = [
    "pandas>=2.0",
    "numpy>=1.24",
    "yfinance>=0.2.30",
    "httpx>=0.27",
    "pytrends>=4.9",
    "python-dotenv>=1.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.23",
    "ruff>=0.4",
]
```

CCXT (Binance backup), hmmlearn, and sklearn are not included — they belong to
later layers (signal, regime, portfolio).

---

## 3. SQLite Schema

All tables use `(symbol, date)` as composite primary key. Dates stored as ISO TEXT
strings (YYYY-MM-DD), UTC-normalized. Market-wide tables (fear_greed, vix, dxy,
google_trends, tips_10y, recession_prob) use symbol='_MARKET' or omit symbol.

### 3.1 Core tables

```sql
CREATE TABLE IF NOT EXISTS ohlcv_spot (
    symbol  TEXT NOT NULL,
    date    TEXT NOT NULL,
    open    REAL,
    high    REAL,
    low     REAL,
    close   REAL,
    volume  REAL,
    source  TEXT DEFAULT 'yfinance',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS funding_rate (
    symbol          TEXT NOT NULL,
    date            TEXT NOT NULL,
    funding_rate_8h REAL,
    funding_rate_ann REAL,
    source          TEXT DEFAULT 'gate',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS open_interest (
    symbol  TEXT NOT NULL,
    date    TEXT NOT NULL,
    oi_usd  REAL,
    source  TEXT DEFAULT 'gate',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS liquidations (
    symbol      TEXT NOT NULL,
    date        TEXT NOT NULL,
    liq_long_usd  REAL,
    liq_short_usd REAL,
    source      TEXT DEFAULT 'gate',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS long_short_ratio (
    symbol   TEXT NOT NULL,
    date     TEXT NOT NULL,
    ls_ratio REAL,
    source   TEXT DEFAULT 'gate',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS leverage_ratio (
    symbol         TEXT NOT NULL,
    date           TEXT NOT NULL,
    leverage_ratio REAL,
    source         TEXT DEFAULT 'coinglass',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS mvrv (
    symbol            TEXT NOT NULL,
    date              TEXT NOT NULL,
    cap_mrkt_est_usd  REAL,
    cap_real_usd      REAL,
    mvrv              REAL,
    source            TEXT DEFAULT 'coinmetrics',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS nupl (
    symbol            TEXT NOT NULL,
    date              TEXT NOT NULL,
    nupl              REAL,
    source            TEXT DEFAULT 'coinmetrics',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS fear_greed (
    date        TEXT NOT NULL PRIMARY KEY,
    value       INTEGER,
    classification TEXT,
    source      TEXT DEFAULT 'alternative.me'
);

CREATE TABLE IF NOT EXISTS google_trends (
    date    TEXT NOT NULL PRIMARY KEY,
    svi     REAL,
    keyword TEXT DEFAULT 'Bitcoin',
    source  TEXT DEFAULT 'pytrends'
);

CREATE TABLE IF NOT EXISTS dvol (
    symbol  TEXT NOT NULL,
    date    TEXT NOT NULL,
    dvol    REAL,
    source  TEXT DEFAULT 'deribit',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS cme_basis (
    date           TEXT NOT NULL PRIMARY KEY,
    futures_close  REAL,
    spot_close     REAL,
    basis_raw      REAL,
    basis_ann      REAL,
    source         TEXT DEFAULT 'yfinance'
);

CREATE TABLE IF NOT EXISTS vix (
    date   TEXT NOT NULL PRIMARY KEY,
    close  REAL,
    source TEXT DEFAULT 'yfinance'
);

CREATE TABLE IF NOT EXISTS dxy (
    date   TEXT NOT NULL PRIMARY KEY,
    close  REAL,
    source TEXT DEFAULT 'yfinance'
);

CREATE TABLE IF NOT EXISTS tips_10y (
    date   TEXT NOT NULL PRIMARY KEY,
    yield  REAL,
    source TEXT DEFAULT 'fred'
);

CREATE TABLE IF NOT EXISTS recession_prob (
    date   TEXT NOT NULL PRIMARY KEY,
    prob   REAL,
    source TEXT DEFAULT 'fred'
);
```

### 3.2 Metadata table

```sql
CREATE TABLE IF NOT EXISTS backfill_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    table_name    TEXT NOT NULL,
    symbol        TEXT,
    source        TEXT NOT NULL,
    start_date    TEXT NOT NULL,
    end_date      TEXT NOT NULL,
    rows_upserted INTEGER,
    duration_sec  REAL,
    status        TEXT DEFAULT 'success',
    error_msg     TEXT,
    created_at    TEXT DEFAULT (datetime('now'))
);
```

---

## 4. DataStore API

```python
class DataStore:
    """SQLite-backed data store with Parquet export capability."""

    def __init__(self, db_path: Path):
        """Open or create SQLite DB; run schema creation."""

    def upsert(self, table: str, df: pd.DataFrame) -> int:
        """INSERT OR REPLACE rows from DataFrame. Returns rows upserted.
        DataFrame columns must match table columns (minus auto-increment).
        """

    def query(self, table: str, symbol: str | None = None,
              start: str | None = None, end: str | None = None) -> pd.DataFrame:
        """Retrieve rows with optional symbol/date filters.
        Returns DataFrame with date as index.
        """

    def export_parquet(self, table: str, output_dir: Path,
                       symbol: str | None = None) -> Path:
        """Export one table (optionally filtered by symbol) to Parquet.
        File naming follows spec: {category}/{metric}_{symbol}.parquet
        or {category}/{metric}.parquet for market-wide tables.
        """

    def export_all_parquet(self, feature_store_dir: Path) -> dict[str, Path]:
        """Export all tables to feature_store/ directory structure.
        Returns mapping of table name to output path.
        """

    def last_date(self, table: str, symbol: str | None = None) -> str | None:
        """Most recent date in table for given symbol. Used for incremental backfill."""

    def gap_report(self, table: str, symbol: str,
                   max_gap_days: int = 2) -> list[tuple[str, str, int]]:
        """Find date gaps > max_gap_days. Returns (gap_start, gap_end, gap_days)."""

    def log_backfill(self, table_name: str, symbol: str | None,
                     source: str, start_date: str, end_date: str,
                     rows_upserted: int, duration_sec: float,
                     status: str = 'success', error_msg: str | None = None):
        """Write a row to backfill_log."""
```

---

## 5. Fetcher Interface

```python
from abc import ABC, abstractmethod

class BaseFetcher(ABC):
    """Uniform interface for all data source fetchers."""

    source_name: str              # e.g. 'yfinance', 'gate', 'coinmetrics'
    tables: list[str]             # SQLite tables this fetcher populates
    requires_api_key: bool = False
    rate_limit_delay: float = 0.0 # seconds between API calls

    @abstractmethod
    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch data for one symbol over [start, end].
        Returns {table_name: DataFrame} where each DataFrame has columns
        matching the target SQLite table (excluding auto-increment fields).
        """

    def fetch_all(self, symbols: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
        """Iterate symbols with rate limiting. Merges per-symbol results.
        Default implementation calls self.fetch() per symbol with sleep().
        """
```

Stub fetchers (FRED, CoinGlass) raise `NotConfiguredError` with a helpful message
when their API key is missing from the environment.

---

## 6. Source-Specific Fetcher Details

### 6.1 yfinance (`yfinance.py`)

**Tables:** ohlcv_spot, vix, dxy, cme_basis

**Symbol mapping:**
- BTC → BTC-USD, ETH → ETH-USD, SOL → SOL-USD, AVAX → AVAX-USD, LINK → LINK-USD
- VIX → ^VIX, DXY → UUP (ETF proxy), CME basis → BTC=F

**Quirks:**
- yfinance returns timezone-aware datetimes; normalize: `.tz_localize(None)` then
  `.strftime('%Y-%m-%d')`
- CME basis computation: `basis_raw = BTC_F_close / BTC_USD_close - 1`.
  Annualized: `basis_ann = basis_raw * (365 / DTE)` where DTE is estimated from
  front-month contract expiry (last Friday of each month).
- VIX and UUP are equity-calendar (no weekends). Store as-is; downstream feature
  engineering handles alignment.

**No rate limit delay needed** for a 5-symbol backfill.

### 6.2 Gate.io (`gate.py`)

**Tables:** funding_rate, open_interest, liquidations, long_short_ratio

**Endpoints:**
- `https://api.gateio.ws/api/v4/futures/usdt/funding_rate` — funding rate history
- `https://api.gateio.ws/api/v4/futures/usdt/contract_stats` — OI, L/S ratio,
  liquidation stats (combined endpoint)

**Critical pagination rule (from CLAUDE.md):**
`contract_stats` must be called with `to_ts=end` only. Do NOT pass both `from_ts`
and `to_ts` — this triggers oldest-first mode and refetches early rows on every page.
Paginate backward using only `to_ts`.

**Symbol mapping:** BTC → BTC_USDT, ETH → ETH_USDT, SOL → SOL_USDT, etc.

**Datetime normalization:** Gate.io uses 00:00 UTC for daily data. Apply:
```python
df.index = df.index.normalize().as_unit("us")
df = df[~df.index.duplicated(keep="first")]
```

**Annualization:** `funding_rate_ann = funding_rate_8h * 3 * 365`

**Rate limit:** 0.5s delay between calls.

### 6.3 Coin Metrics Community (`coinmetrics.py`)

**Tables:** mvrv, nupl

**Endpoint:** `https://community-api.coinmetrics.io/v4/timeseries/asset-metrics`
**Params:** `assets=btc`, `metrics=CapMrktEstUSD,CapRealUSD`, `frequency=1d`

**Computation:**
- `MVRV = CapMrktEstUSD / CapRealUSD`
- `NUPL = (CapMrktEstUSD - CapRealUSD) / CapMrktEstUSD`

**Symbols:** BTC and ETH only (spec constraint; on-chain metrics unavailable for alts
on Community tier).

**Rate limit:** 10 requests per 6 seconds. Use `time.sleep(0.7)` between calls.
Backfill BTC and ETH in separate requests.

### 6.4 Deribit (`deribit.py`)

**Tables:** dvol

**Endpoint:** `https://www.deribit.com/api/v2/public/get_volatility_index_data`
**Params:** `currency=BTC`, `resolution=24` (daily), `start_timestamp`, `end_timestamp`

**Symbols:** BTC, ETH (30-day implied vol index)
**History:** 2021+ only. Earlier dates return no data.

**Rate limit:** IP-based; 1.0s delay between calls.

### 6.5 Alternative.me (`alternative.py`)

**Tables:** fear_greed

**Endpoint:** `https://api.alternative.me/fng/?limit=0&format=json`
Returns full history (Feb 2018+) in a single call.

**No symbol dimension** — single market-wide index, value 0–100.

**No pagination needed** — single request returns all data.

### 6.6 pytrends (`pytrends_.py`)

**Tables:** google_trends

**Library:** `pytrends.TrendReq().interest_over_time()`
**Keyword:** "Bitcoin"
**Timeframe:** `'today 5-y'` for maximum range

**Critical quirks (from CLAUDE.md):**
- Weekly resolution only (not daily)
- Non-deterministic results on repeated calls (Google renormalizes each pull)
- Pull once, store, and use the cached version
- SVI is already normalized 0–100 by Google — store raw values
- Feature engineering (pct_change(4) → z-score) happens in the feature layer, NOT here

### 6.7 FRED (`fred.py`) — STUB

**Tables:** tips_10y (FRED series: DFII10), recession_prob (FRED series: RECPROUSM156N)

**Status:** Stub. When `FRED_API_KEY` is not in environment, logs a warning and
returns empty DataFrames. Interface is fully defined so it can be activated by
simply adding the API key to `.env`.

### 6.8 CoinGlass (`coinglass.py`) — STUB

**Tables:** leverage_ratio (primary), plus overlapping OI/liquidations/L-S data

**Status:** Stub. When `COINGLASS_API_KEY` is not in environment, logs a warning.
Gate.io provides OI/liquidations/L-S data as the free alternative. CoinGlass adds
the leverage ratio metric and potentially higher-quality aggregate data.

---

## 7. Data Integrity

```python
class DataIntegrityChecker:
    """Run data quality checks across the store."""

    def gap_report(self, table: str, symbol: str,
                   max_gap_days: int = 2) -> list[DateGap]:
        """Identify date gaps exceeding threshold.
        Crypto trades 365 days/year — weekends are NOT gaps.
        Equity-calendar tables (VIX, DXY) skip weekends normally.
        """

    def staleness_check(self, table: str, symbol: str | None = None,
                        max_stale_days: int = 3) -> bool:
        """True if most recent row is within max_stale_days of today."""

    def volume_sanity(self, symbol: str,
                      min_daily_volume: float = 1_000_000) -> list[str]:
        """Flag dates where OHLCV volume < threshold."""

    def coverage_report(self, symbols: list[str]) -> pd.DataFrame:
        """Per-source, per-symbol summary: first_date, last_date,
        total_rows, gap_count, staleness_status.
        """
```

**Rule from spec:** Gaps are **flagged and reported, never interpolated**. Forward-fill
is limited to 5 days maximum and only for on-chain data (MVRV, NUPL). All other
sources: missing is missing.

---

## 8. Backfill Orchestration

```python
class BackfillOrchestrator:
    """Coordinates fetching across sources and symbols."""

    def backfill_source(self, source: str, symbols: list[str],
                        start: str, end: str) -> BackfillResult:
        """Run one source's fetcher for given symbols and date range.
        Stores results via DataStore.upsert().
        Logs to backfill_log table.
        Returns BackfillResult with row counts and any errors.
        """

    def backfill_all(self, symbols: list[str],
                     start: str, end: str) -> dict[str, BackfillResult]:
        """Run all non-stub sources sequentially.
        Order: yfinance → gate → coinmetrics → deribit → alternative → pytrends
        Returns per-source results.
        """

    def incremental_backfill(self, source: str,
                             symbols: list[str]) -> BackfillResult:
        """Check DataStore.last_date() per symbol; fetch only new data from
        (last_date + 1 day) to today.
        """
```

---

## 9. CLI Interface

```
uv run python -m src data backfill --start 2022-01-01 --end 2026-01-01
uv run python -m src data backfill --source yfinance --symbols BTC ETH SOL AVAX LINK
uv run python -m src data backfill --source gate --symbols BTC ETH --incremental
uv run python -m src data qc --symbols BTC ETH SOL AVAX LINK
uv run python -m src data export --output feature_store/
```

CLI structure: `python -m src {data,signals,regime,portfolio,validate,report,live}`
Only the `data` subcommand is implemented in this phase.

---

## 10. Testing Strategy

- **Unit tests per fetcher:** Mock HTTP responses (httpx mock or `respx`), verify
  DataFrame output shape, dtypes, column names, date range
- **DataStore integration tests:** In-memory SQLite (`:memory:`), test upsert
  idempotency, query filters, Parquet round-trip, gap detection, backfill logging
- **Schema tests:** Verify all 16 tables + backfill_log are created correctly
- **No live API tests in CI** — all fetcher tests use canned/mocked responses
- **Fixture strategy:** `conftest.py` provides sample DataFrames for each table schema
  and an in-memory DataStore instance

---

## 11. Build Order

Source-by-source, each fully tested before moving to the next:

1. **Project scaffold** — pyproject.toml, directory structure, config.py, .env.example
2. **SQLite schema + DataStore** — schema.py, store.py, tests
3. **BaseFetcher + yfinance** — base.py, yfinance.py, OHLCV + VIX + DXY + CME basis
4. **Backfill CLI** — cli.py, backfill.py, __main__.py (test with yfinance end-to-end)
5. **Gate.io fetcher** — gate.py, funding/OI/liquidations/L-S
6. **Coin Metrics fetcher** — coinmetrics.py, MVRV/NUPL
7. **Deribit fetcher** — deribit.py, DVOL
8. **Alternative.me fetcher** — alternative.py, Fear & Greed
9. **pytrends fetcher** — pytrends_.py, Google Trends SVI
10. **FRED + CoinGlass stubs** — fred.py, coinglass.py
11. **Integrity checker** — integrity.py, QC CLI command
12. **Parquet export** — export CLI command, full feature_store/ materialization

---

## 12. Out of Scope (deferred to later layers)

- Feature engineering (z-scores, tanh normalization, rolling returns, Parkinson vol)
- Signal computation (all 4 books)
- Regime identification (rule-based gate, HMM)
- Portfolio construction and backtesting
- Validation framework (CPCV, PBO, DSR)
- Universe construction (point-in-time filtering)
- Any live/paper trading functionality

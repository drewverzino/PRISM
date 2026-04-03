# PRISM Data Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the complete data ingestion pipeline — fetch from 6 free sources, store in SQLite, export to Parquet, validate integrity — so downstream signal/regime/portfolio layers have clean data to work with.

**Architecture:** Each data source has a fetcher class (inheriting `BaseFetcher`) that returns DataFrames. A `DataStore` handles SQLite persistence and Parquet export. A `BackfillOrchestrator` coordinates fetcher→store flow. An argparse CLI exposes `data backfill`, `data qc`, and `data export` subcommands.

**Tech Stack:** Python 3.10+, pandas, numpy, yfinance, httpx, pytrends, python-dotenv, SQLite, pytest. Managed by `uv`.

**Spec:** `docs/superpowers/specs/2026-04-03-data-layer-design.md`

---

## File Map

| File | Responsibility |
|---|---|
| `pyproject.toml` | Project metadata, dependencies, editable install config |
| `.env.example` | Template for API keys |
| `.gitignore` | Ignore data/, feature_store/, .env, __pycache__, etc. |
| `src/__init__.py` | Package marker |
| `src/__main__.py` | `python -m src` entry point, delegates to cli |
| `src/cli.py` | argparse CLI: `data backfill`, `data qc`, `data export` |
| `src/config.py` | Loads .env, defines paths (DB_PATH, FEATURE_STORE_DIR), symbols list |
| `src/data/__init__.py` | Package marker |
| `src/data/schema.py` | All CREATE TABLE statements, `create_all_tables(conn)` |
| `src/data/store.py` | `DataStore` class: upsert, query, export_parquet, last_date, gap_report, log_backfill |
| `src/data/integrity.py` | `DataIntegrityChecker`: gap_report, staleness_check, volume_sanity, coverage_report |
| `src/data/backfill.py` | `BackfillOrchestrator`: backfill_source, backfill_all, incremental_backfill |
| `src/data/fetchers/__init__.py` | Registry: `FETCHER_REGISTRY` dict mapping source name → class |
| `src/data/fetchers/base.py` | `BaseFetcher` ABC, `NotConfiguredError` |
| `src/data/fetchers/yfinance.py` | `YFinanceFetcher`: OHLCV, VIX, DXY, CME basis |
| `src/data/fetchers/gate.py` | `GateFetcher`: funding, OI, liquidations, L/S ratio |
| `src/data/fetchers/coinmetrics.py` | `CoinMetricsFetcher`: MVRV, NUPL |
| `src/data/fetchers/deribit.py` | `DeribitFetcher`: DVOL |
| `src/data/fetchers/alternative.py` | `AlternativeMeFetcher`: Fear & Greed |
| `src/data/fetchers/pytrends_.py` | `GoogleTrendsFetcher`: SVI "Bitcoin" |
| `src/data/fetchers/fred.py` | `FredFetcher` (STUB) |
| `src/data/fetchers/coinglass.py` | `CoinGlassFetcher` (STUB) |
| `tests/__init__.py` | Package marker |
| `tests/conftest.py` | Shared fixtures: in-memory DataStore, sample DataFrames |
| `tests/test_schema.py` | Schema creation tests |
| `tests/test_store.py` | DataStore CRUD + export tests |
| `tests/test_backfill.py` | BackfillOrchestrator tests |
| `tests/test_integrity.py` | DataIntegrityChecker tests |
| `tests/test_fetchers/__init__.py` | Package marker |
| `tests/test_fetchers/test_yfinance.py` | YFinanceFetcher tests (mocked) |
| `tests/test_fetchers/test_gate.py` | GateFetcher tests (mocked) |
| `tests/test_fetchers/test_coinmetrics.py` | CoinMetricsFetcher tests (mocked) |
| `tests/test_fetchers/test_deribit.py` | DeribitFetcher tests (mocked) |
| `tests/test_fetchers/test_alternative.py` | AlternativeMeFetcher tests (mocked) |
| `tests/test_fetchers/test_pytrends.py` | GoogleTrendsFetcher tests (mocked) |

---

## Task 1: Project Scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `src/__init__.py`
- Create: `src/__main__.py`
- Create: `src/config.py`
- Create: `src/data/__init__.py`
- Create: `src/data/fetchers/__init__.py`
- Create: `src/db/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/test_fetchers/__init__.py`

- [ ] **Step 1: Create pyproject.toml**

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "prism"
version = "0.1.0"
description = "Probabilistic Regime-Integrated Signal Management"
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
    "ruff>=0.4",
    "respx>=0.22",
]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Create .gitignore**

```
__pycache__/
*.pyc
*.egg-info/
.env
data/
feature_store/
.venv/
*.db
.ruff_cache/
```

- [ ] **Step 3: Create .env.example**

```
# PRISM API Keys
# Copy this file to .env and fill in your keys

# Free — register at https://fred.stlouisfed.org/docs/api/api_key.html
FRED_API_KEY=

# $29/month — https://www.coinglass.com/pricing
COINGLASS_API_KEY=
```

- [ ] **Step 4: Create src/__init__.py**

```python
"""PRISM — Probabilistic Regime-Integrated Signal Management."""
```

- [ ] **Step 5: Create src/config.py**

```python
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
```

- [ ] **Step 6: Create src/__main__.py**

```python
"""Entry point for `python -m src`."""

from src.cli import main

main()
```

- [ ] **Step 7: Create empty __init__.py files**

Create these empty files:
- `src/data/__init__.py`
- `src/data/fetchers/__init__.py`
- `src/db/__init__.py`
- `tests/__init__.py`
- `tests/test_fetchers/__init__.py`

- [ ] **Step 8: Create data/ and feature_store/ directories**

```bash
mkdir -p data feature_store/price feature_store/derivatives feature_store/onchain feature_store/macro feature_store/sentiment feature_store/volatility feature_store/basis
```

- [ ] **Step 9: Install dependencies**

```bash
uv pip install -e ".[dev]"
```

Expected: Successful install of prism + all dependencies.

- [ ] **Step 10: Verify import works**

```bash
uv run python -c "from src.config import DB_PATH; print(DB_PATH)"
```

Expected: Prints the absolute path to `data/prism.db`.

- [ ] **Step 11: Commit**

```bash
git add pyproject.toml .gitignore .env.example src/ tests/__init__.py tests/test_fetchers/__init__.py
git commit -m "feat: project scaffold with config, dependencies, directory structure"
```

---

## Task 2: SQLite Schema

**Files:**
- Create: `src/data/schema.py`
- Create: `tests/test_schema.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_schema.py`:

```python
"""Tests for SQLite schema creation."""

import sqlite3

from src.data.schema import create_all_tables, ALL_TABLES


def test_create_all_tables_creates_expected_tables():
    conn = sqlite3.connect(":memory:")
    create_all_tables(conn)
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )
    tables = sorted(row[0] for row in cursor.fetchall())
    expected = sorted(ALL_TABLES + ["backfill_log"])
    assert tables == expected


def test_create_all_tables_is_idempotent():
    conn = sqlite3.connect(":memory:")
    create_all_tables(conn)
    create_all_tables(conn)  # should not raise
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )
    tables = sorted(row[0] for row in cursor.fetchall())
    expected = sorted(ALL_TABLES + ["backfill_log"])
    assert tables == expected


def test_ohlcv_spot_columns():
    conn = sqlite3.connect(":memory:")
    create_all_tables(conn)
    cursor = conn.execute("PRAGMA table_info(ohlcv_spot)")
    columns = [row[1] for row in cursor.fetchall()]
    assert columns == ["symbol", "date", "open", "high", "low", "close", "volume", "source"]


def test_backfill_log_has_autoincrement():
    conn = sqlite3.connect(":memory:")
    create_all_tables(conn)
    conn.execute(
        "INSERT INTO backfill_log (table_name, source, start_date, end_date, rows_upserted, duration_sec) "
        "VALUES ('ohlcv_spot', 'yfinance', '2022-01-01', '2022-01-31', 31, 1.5)"
    )
    conn.execute(
        "INSERT INTO backfill_log (table_name, source, start_date, end_date, rows_upserted, duration_sec) "
        "VALUES ('ohlcv_spot', 'yfinance', '2022-02-01', '2022-02-28', 28, 1.2)"
    )
    rows = conn.execute("SELECT id FROM backfill_log ORDER BY id").fetchall()
    assert rows[0][0] == 1
    assert rows[1][0] == 2
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_schema.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'src.data.schema'`

- [ ] **Step 3: Implement schema.py**

Create `src/data/schema.py`:

```python
"""SQLite schema definitions for all PRISM data tables."""

from __future__ import annotations

import sqlite3

ALL_TABLES = [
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
]

_SCHEMA_SQL = """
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
    symbol           TEXT NOT NULL,
    date             TEXT NOT NULL,
    funding_rate_8h  REAL,
    funding_rate_ann REAL,
    source           TEXT DEFAULT 'gate',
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
    symbol        TEXT NOT NULL,
    date          TEXT NOT NULL,
    liq_long_usd  REAL,
    liq_short_usd REAL,
    source        TEXT DEFAULT 'gate',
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
    symbol           TEXT NOT NULL,
    date             TEXT NOT NULL,
    cap_mrkt_est_usd REAL,
    cap_real_usd     REAL,
    mvrv             REAL,
    source           TEXT DEFAULT 'coinmetrics',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS nupl (
    symbol TEXT NOT NULL,
    date   TEXT NOT NULL,
    nupl   REAL,
    source TEXT DEFAULT 'coinmetrics',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS fear_greed (
    date           TEXT NOT NULL PRIMARY KEY,
    value          INTEGER,
    classification TEXT,
    source         TEXT DEFAULT 'alternative.me'
);

CREATE TABLE IF NOT EXISTS google_trends (
    date    TEXT NOT NULL PRIMARY KEY,
    svi     REAL,
    keyword TEXT DEFAULT 'Bitcoin',
    source  TEXT DEFAULT 'pytrends'
);

CREATE TABLE IF NOT EXISTS dvol (
    symbol TEXT NOT NULL,
    date   TEXT NOT NULL,
    dvol   REAL,
    source TEXT DEFAULT 'deribit',
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS cme_basis (
    date          TEXT NOT NULL PRIMARY KEY,
    futures_close REAL,
    spot_close    REAL,
    basis_raw     REAL,
    basis_ann     REAL,
    source        TEXT DEFAULT 'yfinance'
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
    yield_value REAL,
    source TEXT DEFAULT 'fred'
);

CREATE TABLE IF NOT EXISTS recession_prob (
    date   TEXT NOT NULL PRIMARY KEY,
    prob   REAL,
    source TEXT DEFAULT 'fred'
);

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
"""


def create_all_tables(conn: sqlite3.Connection) -> None:
    """Create all PRISM data tables. Idempotent (IF NOT EXISTS)."""
    conn.executescript(_SCHEMA_SQL)
```

Note: `yield` is a Python keyword, so the column is named `yield_value` in `tips_10y`.

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/test_schema.py -v
```

Expected: 4 tests PASS. (Update `test_ohlcv_spot_columns` if column order differs — but the schema defines them in that order.)

- [ ] **Step 5: Commit**

```bash
git add src/data/schema.py tests/test_schema.py
git commit -m "feat: SQLite schema for all 16 data tables + backfill_log"
```

---

## Task 3: DataStore — Core CRUD

**Files:**
- Create: `src/data/store.py`
- Create: `tests/conftest.py`
- Create: `tests/test_store.py`

- [ ] **Step 1: Write shared fixtures in conftest.py**

Create `tests/conftest.py`:

```python
"""Shared test fixtures for PRISM tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from src.data.schema import create_all_tables
from src.data.store import DataStore


@pytest.fixture
def mem_store(tmp_path: Path) -> DataStore:
    """DataStore backed by an in-memory SQLite database."""
    store = DataStore(":memory:")
    return store


@pytest.fixture
def sample_ohlcv() -> pd.DataFrame:
    """Sample OHLCV DataFrame for BTC, 3 rows."""
    return pd.DataFrame({
        "symbol": ["BTC", "BTC", "BTC"],
        "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "open": [42000.0, 42500.0, 43000.0],
        "high": [42800.0, 43200.0, 43500.0],
        "low": [41500.0, 42000.0, 42800.0],
        "close": [42500.0, 43000.0, 43200.0],
        "volume": [1e9, 1.1e9, 9e8],
        "source": ["yfinance", "yfinance", "yfinance"],
    })


@pytest.fixture
def sample_fear_greed() -> pd.DataFrame:
    """Sample Fear & Greed DataFrame, 3 rows (no symbol column)."""
    return pd.DataFrame({
        "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "value": [25, 30, 45],
        "classification": ["Extreme Fear", "Fear", "Fear"],
        "source": ["alternative.me", "alternative.me", "alternative.me"],
    })
```

- [ ] **Step 2: Write failing tests for DataStore**

Create `tests/test_store.py`:

```python
"""Tests for DataStore CRUD operations."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.store import DataStore


class TestUpsert:
    def test_upsert_inserts_rows(self, mem_store: DataStore, sample_ohlcv: pd.DataFrame):
        count = mem_store.upsert("ohlcv_spot", sample_ohlcv)
        assert count == 3

    def test_upsert_is_idempotent(self, mem_store: DataStore, sample_ohlcv: pd.DataFrame):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        count = mem_store.upsert("ohlcv_spot", sample_ohlcv)
        assert count == 3
        result = mem_store.query("ohlcv_spot", symbol="BTC")
        assert len(result) == 3  # not 6

    def test_upsert_updates_existing_rows(self, mem_store: DataStore, sample_ohlcv: pd.DataFrame):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        updated = sample_ohlcv.copy()
        updated.loc[0, "close"] = 99999.0
        mem_store.upsert("ohlcv_spot", updated)
        result = mem_store.query("ohlcv_spot", symbol="BTC")
        assert result.loc["2024-01-01", "close"] == 99999.0

    def test_upsert_market_wide_table(self, mem_store: DataStore, sample_fear_greed: pd.DataFrame):
        count = mem_store.upsert("fear_greed", sample_fear_greed)
        assert count == 3


class TestQuery:
    def test_query_all(self, mem_store: DataStore, sample_ohlcv: pd.DataFrame):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        result = mem_store.query("ohlcv_spot")
        assert len(result) == 3

    def test_query_by_symbol(self, mem_store: DataStore, sample_ohlcv: pd.DataFrame):
        eth_row = pd.DataFrame({
            "symbol": ["ETH"], "date": ["2024-01-01"],
            "open": [2200.0], "high": [2300.0], "low": [2100.0],
            "close": [2250.0], "volume": [5e8], "source": ["yfinance"],
        })
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        mem_store.upsert("ohlcv_spot", eth_row)
        result = mem_store.query("ohlcv_spot", symbol="BTC")
        assert len(result) == 3
        assert all(result["symbol"] == "BTC") if "symbol" in result.columns else True

    def test_query_by_date_range(self, mem_store: DataStore, sample_ohlcv: pd.DataFrame):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        result = mem_store.query("ohlcv_spot", start="2024-01-02", end="2024-01-03")
        assert len(result) == 2

    def test_query_empty_table_returns_empty_df(self, mem_store: DataStore):
        result = mem_store.query("ohlcv_spot")
        assert len(result) == 0
        assert isinstance(result, pd.DataFrame)


class TestLastDate:
    def test_last_date_returns_most_recent(self, mem_store: DataStore, sample_ohlcv: pd.DataFrame):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        assert mem_store.last_date("ohlcv_spot", symbol="BTC") == "2024-01-03"

    def test_last_date_returns_none_when_empty(self, mem_store: DataStore):
        assert mem_store.last_date("ohlcv_spot", symbol="BTC") is None

    def test_last_date_market_wide_table(self, mem_store: DataStore, sample_fear_greed: pd.DataFrame):
        mem_store.upsert("fear_greed", sample_fear_greed)
        assert mem_store.last_date("fear_greed") == "2024-01-03"


class TestLogBackfill:
    def test_log_backfill_writes_row(self, mem_store: DataStore):
        mem_store.log_backfill(
            table_name="ohlcv_spot", symbol="BTC", source="yfinance",
            start_date="2024-01-01", end_date="2024-01-31",
            rows_upserted=31, duration_sec=2.5,
        )
        rows = mem_store._conn.execute("SELECT * FROM backfill_log").fetchall()
        assert len(rows) == 1

    def test_log_backfill_error(self, mem_store: DataStore):
        mem_store.log_backfill(
            table_name="funding_rate", symbol="BTC", source="gate",
            start_date="2024-01-01", end_date="2024-01-31",
            rows_upserted=0, duration_sec=0.5,
            status="error", error_msg="Connection timeout",
        )
        row = mem_store._conn.execute("SELECT status, error_msg FROM backfill_log").fetchone()
        assert row[0] == "error"
        assert row[1] == "Connection timeout"
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
uv run pytest tests/test_store.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'src.data.store'`

- [ ] **Step 4: Implement DataStore**

Create `src/data/store.py`:

```python
"""DataStore — SQLite-backed persistence with Parquet export."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from src.data.schema import create_all_tables

# Tables that have a 'symbol' column vs market-wide tables
_SYMBOL_TABLES = {
    "ohlcv_spot", "funding_rate", "open_interest", "liquidations",
    "long_short_ratio", "leverage_ratio", "mvrv", "nupl", "dvol",
}


class DataStore:
    """SQLite-backed data store with Parquet export capability."""

    def __init__(self, db_path: str | Path) -> None:
        if str(db_path) == ":memory:":
            self._conn = sqlite3.connect(":memory:")
        else:
            db_path = Path(db_path)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        create_all_tables(self._conn)

    def upsert(self, table: str, df: pd.DataFrame) -> int:
        """INSERT OR REPLACE rows. Returns number of rows upserted."""
        if df.empty:
            return 0
        cols = list(df.columns)
        placeholders = ", ".join(["?"] * len(cols))
        col_names = ", ".join(cols)
        sql = f"INSERT OR REPLACE INTO {table} ({col_names}) VALUES ({placeholders})"
        rows = df.values.tolist()
        self._conn.executemany(sql, rows)
        self._conn.commit()
        return len(rows)

    def query(
        self,
        table: str,
        symbol: str | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        """Retrieve rows with optional filters. Returns DataFrame with date index."""
        has_symbol = table in _SYMBOL_TABLES
        conditions: list[str] = []
        params: list[str] = []

        if symbol and has_symbol:
            conditions.append("symbol = ?")
            params.append(symbol)
        if start:
            conditions.append("date >= ?")
            params.append(start)
        if end:
            conditions.append("date <= ?")
            params.append(end)

        where = (" WHERE " + " AND ".join(conditions)) if conditions else ""
        sql = f"SELECT * FROM {table}{where} ORDER BY date"
        df = pd.read_sql_query(sql, self._conn, params=params)
        if "date" in df.columns and not df.empty:
            df = df.set_index("date")
        return df

    def last_date(self, table: str, symbol: str | None = None) -> str | None:
        """Most recent date for a given table/symbol."""
        has_symbol = table in _SYMBOL_TABLES
        if symbol and has_symbol:
            sql = f"SELECT MAX(date) FROM {table} WHERE symbol = ?"
            row = self._conn.execute(sql, (symbol,)).fetchone()
        else:
            sql = f"SELECT MAX(date) FROM {table}"
            row = self._conn.execute(sql).fetchone()
        return row[0] if row and row[0] else None

    def log_backfill(
        self,
        table_name: str,
        symbol: str | None,
        source: str,
        start_date: str,
        end_date: str,
        rows_upserted: int,
        duration_sec: float,
        status: str = "success",
        error_msg: str | None = None,
    ) -> None:
        """Write a row to backfill_log."""
        self._conn.execute(
            "INSERT INTO backfill_log "
            "(table_name, symbol, source, start_date, end_date, rows_upserted, "
            "duration_sec, status, error_msg) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (table_name, symbol, source, start_date, end_date,
             rows_upserted, duration_sec, status, error_msg),
        )
        self._conn.commit()

    def export_parquet(self, table: str, output_dir: Path, symbol: str | None = None) -> Path:
        """Export table to a Parquet file under output_dir."""
        df = self.query(table, symbol=symbol)
        output_dir.mkdir(parents=True, exist_ok=True)
        if symbol:
            path = output_dir / f"{table}_{symbol.lower()}.parquet"
        else:
            path = output_dir / f"{table}.parquet"
        df.to_parquet(path)
        return path

    def close(self) -> None:
        self._conn.close()
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
uv run pytest tests/test_store.py -v
```

Expected: All 11 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/data/store.py tests/conftest.py tests/test_store.py
git commit -m "feat: DataStore with upsert, query, last_date, log_backfill, export_parquet"
```

---

## Task 4: BaseFetcher + YFinanceFetcher

**Files:**
- Create: `src/data/fetchers/base.py`
- Create: `src/data/fetchers/yfinance.py`
- Create: `tests/test_fetchers/test_yfinance.py`

- [ ] **Step 1: Create BaseFetcher**

Create `src/data/fetchers/base.py`:

```python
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
```

- [ ] **Step 2: Write failing tests for YFinanceFetcher**

Create `tests/test_fetchers/test_yfinance.py`:

```python
"""Tests for YFinanceFetcher (mocked yfinance calls)."""

from __future__ import annotations

from unittest.mock import patch, MagicMock

import pandas as pd
import numpy as np
import pytest

from src.data.fetchers.yfinance import YFinanceFetcher


@pytest.fixture
def fetcher() -> YFinanceFetcher:
    return YFinanceFetcher()


@pytest.fixture
def mock_yf_data() -> pd.DataFrame:
    """Mock yfinance download result for BTC-USD."""
    dates = pd.date_range("2024-01-01", periods=3, freq="D", tz="America/New_York")
    return pd.DataFrame(
        {
            "Open": [42000.0, 42500.0, 43000.0],
            "High": [42800.0, 43200.0, 43500.0],
            "Low": [41500.0, 42000.0, 42800.0],
            "Close": [42500.0, 43000.0, 43200.0],
            "Volume": [1e9, 1.1e9, 9e8],
        },
        index=dates,
    )


class TestYFinanceFetcherOHLCV:
    def test_fetch_returns_ohlcv_spot_table(self, fetcher, mock_yf_data):
        with patch("src.data.fetchers.yfinance.yf.download", return_value=mock_yf_data):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")
        assert "ohlcv_spot" in result

    def test_fetch_ohlcv_has_correct_columns(self, fetcher, mock_yf_data):
        with patch("src.data.fetchers.yfinance.yf.download", return_value=mock_yf_data):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")
        df = result["ohlcv_spot"]
        expected_cols = {"symbol", "date", "open", "high", "low", "close", "volume", "source"}
        assert set(df.columns) == expected_cols

    def test_fetch_ohlcv_normalizes_dates_to_strings(self, fetcher, mock_yf_data):
        with patch("src.data.fetchers.yfinance.yf.download", return_value=mock_yf_data):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")
        df = result["ohlcv_spot"]
        assert df["date"].iloc[0] == "2024-01-01"
        assert df["symbol"].iloc[0] == "BTC"

    def test_fetch_ohlcv_handles_empty_response(self, fetcher):
        empty_df = pd.DataFrame()
        with patch("src.data.fetchers.yfinance.yf.download", return_value=empty_df):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")
        assert result["ohlcv_spot"].empty


class TestYFinanceFetcherMacro:
    def test_fetch_vix(self, fetcher):
        dates = pd.date_range("2024-01-02", periods=3, freq="B", tz="America/New_York")
        vix_data = pd.DataFrame({"Close": [13.5, 14.2, 13.8]}, index=dates)
        with patch("src.data.fetchers.yfinance.yf.download", return_value=vix_data):
            result = fetcher.fetch_vix("2024-01-01", "2024-01-05")
        assert "vix" in result
        assert "close" in result["vix"].columns
        assert len(result["vix"]) == 3

    def test_fetch_dxy(self, fetcher):
        dates = pd.date_range("2024-01-02", periods=3, freq="B", tz="America/New_York")
        dxy_data = pd.DataFrame({"Close": [28.1, 28.3, 28.0]}, index=dates)
        with patch("src.data.fetchers.yfinance.yf.download", return_value=dxy_data):
            result = fetcher.fetch_dxy("2024-01-01", "2024-01-05")
        assert "dxy" in result
        assert len(result["dxy"]) == 3
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
uv run pytest tests/test_fetchers/test_yfinance.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'src.data.fetchers.yfinance'`

- [ ] **Step 4: Implement YFinanceFetcher**

Create `src/data/fetchers/yfinance.py`:

```python
"""YFinance fetcher — OHLCV spot prices, VIX, DXY (UUP), CME basis."""

from __future__ import annotations

import yfinance as yf
import pandas as pd
import numpy as np

from src.config import YF_SYMBOL_MAP
from src.data.fetchers.base import BaseFetcher


class YFinanceFetcher(BaseFetcher):
    source_name = "yfinance"
    tables = ["ohlcv_spot", "vix", "dxy", "cme_basis"]
    requires_api_key = False
    rate_limit_delay = 0.0

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch OHLCV for a single crypto asset."""
        yf_ticker = YF_SYMBOL_MAP.get(symbol, f"{symbol}-USD")
        raw = yf.download(yf_ticker, start=start, end=end, progress=False)
        if raw.empty:
            return {"ohlcv_spot": pd.DataFrame()}
        df = self._normalize_ohlcv(raw, symbol)
        return {"ohlcv_spot": df}

    def fetch_vix(self, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch VIX daily close."""
        raw = yf.download("^VIX", start=start, end=end, progress=False)
        if raw.empty:
            return {"vix": pd.DataFrame()}
        df = pd.DataFrame({
            "date": self._dates_to_str(raw.index),
            "close": raw["Close"].values.flatten(),
            "source": "yfinance",
        })
        return {"vix": df}

    def fetch_dxy(self, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch UUP ETF as DXY proxy."""
        raw = yf.download("UUP", start=start, end=end, progress=False)
        if raw.empty:
            return {"dxy": pd.DataFrame()}
        df = pd.DataFrame({
            "date": self._dates_to_str(raw.index),
            "close": raw["Close"].values.flatten(),
            "source": "yfinance",
        })
        return {"dxy": df}

    def fetch_cme_basis(self, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch CME BTC futures basis vs spot."""
        futures = yf.download("BTC=F", start=start, end=end, progress=False)
        spot = yf.download("BTC-USD", start=start, end=end, progress=False)
        if futures.empty or spot.empty:
            return {"cme_basis": pd.DataFrame()}
        # Align on common dates
        common = futures.index.intersection(spot.index)
        f_close = futures.loc[common, "Close"].values.flatten()
        s_close = spot.loc[common, "Close"].values.flatten()
        basis_raw = (f_close / s_close) - 1.0
        # Approximate DTE as 30 days (front-month average)
        basis_ann = basis_raw * (365.0 / 30.0)
        df = pd.DataFrame({
            "date": self._dates_to_str(common),
            "futures_close": f_close,
            "spot_close": s_close,
            "basis_raw": basis_raw,
            "basis_ann": basis_ann,
            "source": "yfinance",
        })
        return {"cme_basis": df}

    def fetch_all(
        self, symbols: list[str], start: str, end: str
    ) -> dict[str, pd.DataFrame]:
        """Fetch OHLCV for all symbols + macro (VIX, DXY, CME basis)."""
        # OHLCV per symbol
        ohlcv_dfs: list[pd.DataFrame] = []
        for symbol in symbols:
            result = self.fetch(symbol, start, end)
            if not result["ohlcv_spot"].empty:
                ohlcv_dfs.append(result["ohlcv_spot"])

        merged: dict[str, pd.DataFrame] = {}
        if ohlcv_dfs:
            merged["ohlcv_spot"] = pd.concat(ohlcv_dfs, ignore_index=True)

        # Macro — single fetch each
        for method, table in [
            (self.fetch_vix, "vix"),
            (self.fetch_dxy, "dxy"),
            (self.fetch_cme_basis, "cme_basis"),
        ]:
            result = method(start, end)
            if not result[table].empty:
                merged[table] = result[table]

        return merged

    @staticmethod
    def _dates_to_str(index: pd.DatetimeIndex) -> list[str]:
        """Convert DatetimeIndex to list of ISO date strings, stripping timezone."""
        if index.tz is not None:
            index = index.tz_localize(None)
        return [d.strftime("%Y-%m-%d") for d in index]

    @staticmethod
    def _normalize_ohlcv(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Convert yfinance OHLCV to our schema format."""
        dates = YFinanceFetcher._dates_to_str(raw.index)
        # yfinance may return MultiIndex columns for single ticker; flatten
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        return pd.DataFrame({
            "symbol": symbol,
            "date": dates,
            "open": raw["Open"].values.flatten(),
            "high": raw["High"].values.flatten(),
            "low": raw["Low"].values.flatten(),
            "close": raw["Close"].values.flatten(),
            "volume": raw["Volume"].values.flatten(),
            "source": "yfinance",
        })
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
uv run pytest tests/test_fetchers/test_yfinance.py -v
```

Expected: All 6 tests PASS.

- [ ] **Step 6: Create fetcher registry**

Update `src/data/fetchers/__init__.py`:

```python
"""Fetcher registry — maps source names to fetcher classes."""

from __future__ import annotations

from src.data.fetchers.yfinance import YFinanceFetcher

FETCHER_REGISTRY: dict[str, type] = {
    "yfinance": YFinanceFetcher,
}
```

- [ ] **Step 7: Commit**

```bash
git add src/data/fetchers/ tests/test_fetchers/test_yfinance.py
git commit -m "feat: BaseFetcher ABC + YFinanceFetcher (OHLCV, VIX, DXY, CME basis)"
```

---

## Task 5: Backfill Orchestrator + CLI

**Files:**
- Create: `src/data/backfill.py`
- Create: `src/cli.py`
- Modify: `src/__main__.py`
- Create: `tests/test_backfill.py`

- [ ] **Step 1: Write failing tests for BackfillOrchestrator**

Create `tests/test_backfill.py`:

```python
"""Tests for BackfillOrchestrator."""

from __future__ import annotations

from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

from src.data.backfill import BackfillOrchestrator, BackfillResult
from src.data.store import DataStore


@pytest.fixture
def orchestrator(mem_store: DataStore) -> BackfillOrchestrator:
    return BackfillOrchestrator(mem_store)


@pytest.fixture
def mock_ohlcv_result() -> dict[str, pd.DataFrame]:
    return {
        "ohlcv_spot": pd.DataFrame({
            "symbol": ["BTC", "BTC"],
            "date": ["2024-01-01", "2024-01-02"],
            "open": [42000.0, 42500.0],
            "high": [42800.0, 43200.0],
            "low": [41500.0, 42000.0],
            "close": [42500.0, 43000.0],
            "volume": [1e9, 1.1e9],
            "source": ["yfinance", "yfinance"],
        })
    }


class TestBackfillSource:
    def test_backfill_yfinance_stores_data(self, orchestrator, mock_ohlcv_result):
        with patch(
            "src.data.backfill.FETCHER_REGISTRY",
            {"yfinance": MagicMock(return_value=MagicMock(fetch_all=MagicMock(return_value=mock_ohlcv_result)))},
        ):
            result = orchestrator.backfill_source("yfinance", ["BTC"], "2024-01-01", "2024-01-02")
        assert result.status == "success"
        assert result.total_rows > 0

    def test_backfill_unknown_source_raises(self, orchestrator):
        with pytest.raises(ValueError, match="Unknown source"):
            orchestrator.backfill_source("nonexistent", ["BTC"], "2024-01-01", "2024-01-02")

    def test_backfill_logs_to_backfill_log(self, orchestrator, mock_ohlcv_result):
        with patch(
            "src.data.backfill.FETCHER_REGISTRY",
            {"yfinance": MagicMock(return_value=MagicMock(fetch_all=MagicMock(return_value=mock_ohlcv_result)))},
        ):
            orchestrator.backfill_source("yfinance", ["BTC"], "2024-01-01", "2024-01-02")
        rows = orchestrator.store._conn.execute("SELECT * FROM backfill_log").fetchall()
        assert len(rows) >= 1
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_backfill.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'src.data.backfill'`

- [ ] **Step 3: Implement BackfillOrchestrator**

Create `src/data/backfill.py`:

```python
"""Backfill orchestrator — coordinates fetching and storage."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date, timedelta

from src.data.fetchers import FETCHER_REGISTRY
from src.data.store import DataStore

logger = logging.getLogger(__name__)


@dataclass
class BackfillResult:
    source: str
    status: str = "success"
    total_rows: int = 0
    tables_written: dict[str, int] = field(default_factory=dict)
    error_msg: str | None = None


class BackfillOrchestrator:
    """Coordinates fetching across sources and symbols."""

    def __init__(self, store: DataStore) -> None:
        self.store = store

    def backfill_source(
        self,
        source: str,
        symbols: list[str],
        start: str,
        end: str,
    ) -> BackfillResult:
        """Run one source's fetcher, store results, log to backfill_log."""
        if source not in FETCHER_REGISTRY:
            raise ValueError(f"Unknown source: {source!r}. Available: {list(FETCHER_REGISTRY)}")

        fetcher_cls = FETCHER_REGISTRY[source]
        fetcher = fetcher_cls()
        result = BackfillResult(source=source)
        t0 = time.time()

        try:
            data = fetcher.fetch_all(symbols, start, end)
            for table, df in data.items():
                if df.empty:
                    continue
                count = self.store.upsert(table, df)
                result.tables_written[table] = count
                result.total_rows += count
                # Determine symbol for log (None for market-wide)
                sym = None if table in ("vix", "dxy", "cme_basis", "fear_greed", "google_trends") else ",".join(symbols)
                self.store.log_backfill(
                    table_name=table, symbol=sym, source=source,
                    start_date=start, end_date=end,
                    rows_upserted=count, duration_sec=time.time() - t0,
                )
        except Exception as e:
            result.status = "error"
            result.error_msg = str(e)
            self.store.log_backfill(
                table_name="(all)", symbol=",".join(symbols), source=source,
                start_date=start, end_date=end,
                rows_upserted=0, duration_sec=time.time() - t0,
                status="error", error_msg=str(e),
            )
            logger.error("Backfill failed for %s: %s", source, e)

        duration = time.time() - t0
        logger.info(
            "Backfill %s: %s, %d rows in %.1fs",
            source, result.status, result.total_rows, duration,
        )
        return result

    def backfill_all(
        self,
        symbols: list[str],
        start: str,
        end: str,
    ) -> dict[str, BackfillResult]:
        """Run all non-stub sources sequentially."""
        results = {}
        for source in FETCHER_REGISTRY:
            logger.info("Starting backfill: %s", source)
            results[source] = self.backfill_source(source, symbols, start, end)
        return results

    def incremental_backfill(
        self,
        source: str,
        symbols: list[str],
    ) -> BackfillResult:
        """Fetch from (last_date + 1 day) to today for each symbol."""
        if source not in FETCHER_REGISTRY:
            raise ValueError(f"Unknown source: {source!r}")

        fetcher_cls = FETCHER_REGISTRY[source]
        fetcher = fetcher_cls()
        today = date.today().isoformat()

        # Find earliest start across all tables for this source
        start = today  # default: nothing to fetch
        for table in fetcher.tables:
            for symbol in symbols:
                last = self.store.last_date(table, symbol=symbol)
                if last is None:
                    # No data at all — need full backfill, use a sensible default
                    start = "2022-01-01"
                    break
                next_day = (date.fromisoformat(last) + timedelta(days=1)).isoformat()
                if next_day < start:
                    start = next_day

        if start >= today:
            logger.info("Incremental backfill %s: already up to date", source)
            return BackfillResult(source=source, status="up_to_date")

        return self.backfill_source(source, symbols, start, today)
```

- [ ] **Step 4: Implement CLI**

Create `src/cli.py`:

```python
"""PRISM command-line interface."""

from __future__ import annotations

import argparse
import logging
import sys

from src.config import DB_PATH, DEFAULT_SYMBOLS, FEATURE_STORE_DIR


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def cmd_data_backfill(args: argparse.Namespace) -> None:
    from src.data.store import DataStore
    from src.data.backfill import BackfillOrchestrator

    store = DataStore(DB_PATH)
    orch = BackfillOrchestrator(store)
    symbols = args.symbols or DEFAULT_SYMBOLS

    if args.incremental:
        if not args.source:
            print("Error: --incremental requires --source", file=sys.stderr)
            sys.exit(1)
        result = orch.incremental_backfill(args.source, symbols)
        print(f"{args.source}: {result.status}, {result.total_rows} rows")
    elif args.source:
        result = orch.backfill_source(args.source, symbols, args.start, args.end)
        print(f"{args.source}: {result.status}, {result.total_rows} rows")
        for table, count in result.tables_written.items():
            print(f"  {table}: {count} rows")
    else:
        results = orch.backfill_all(symbols, args.start, args.end)
        for source, result in results.items():
            print(f"{source}: {result.status}, {result.total_rows} rows")

    store.close()


def cmd_data_qc(args: argparse.Namespace) -> None:
    from src.data.store import DataStore
    from src.data.integrity import DataIntegrityChecker

    store = DataStore(DB_PATH)
    checker = DataIntegrityChecker(store)
    symbols = args.symbols or DEFAULT_SYMBOLS
    report = checker.coverage_report(symbols)
    print(report.to_string())
    store.close()


def cmd_data_export(args: argparse.Namespace) -> None:
    from pathlib import Path
    from src.data.store import DataStore

    store = DataStore(DB_PATH)
    output = Path(args.output) if args.output else FEATURE_STORE_DIR
    paths = store.export_all_parquet(output)
    for table, path in paths.items():
        print(f"  {table} → {path}")
    store.close()


def main() -> None:
    _setup_logging()
    parser = argparse.ArgumentParser(prog="prism", description="PRISM CLI")
    subparsers = parser.add_subparsers(dest="command")

    # --- data ---
    data_parser = subparsers.add_parser("data", help="Data pipeline commands")
    data_sub = data_parser.add_subparsers(dest="data_command")

    # data backfill
    bf = data_sub.add_parser("backfill", help="Backfill data from sources")
    bf.add_argument("--start", default="2022-01-01", help="Start date (YYYY-MM-DD)")
    bf.add_argument("--end", default="2026-01-01", help="End date (YYYY-MM-DD)")
    bf.add_argument("--source", help="Single source to backfill")
    bf.add_argument("--symbols", nargs="+", help="Symbols to fetch")
    bf.add_argument("--incremental", action="store_true", help="Fetch only new data")
    bf.set_defaults(func=cmd_data_backfill)

    # data qc
    qc = data_sub.add_parser("qc", help="Data quality report")
    qc.add_argument("--symbols", nargs="+", help="Symbols to check")
    qc.set_defaults(func=cmd_data_qc)

    # data export
    exp = data_sub.add_parser("export", help="Export to Parquet")
    exp.add_argument("--output", help="Output directory")
    exp.set_defaults(func=cmd_data_export)

    args = parser.parse_args()
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()
```

Update `src/__main__.py`:

```python
"""Entry point for `python -m src`."""

from src.cli import main

main()
```

- [ ] **Step 5: Run tests**

```bash
uv run pytest tests/test_backfill.py -v
```

Expected: All 3 tests PASS.

- [ ] **Step 6: Smoke test CLI**

```bash
uv run python -m src data backfill --help
```

Expected: Prints help text with --start, --end, --source, --symbols, --incremental options.

- [ ] **Step 7: Commit**

```bash
git add src/data/backfill.py src/cli.py src/__main__.py tests/test_backfill.py
git commit -m "feat: BackfillOrchestrator + argparse CLI (data backfill/qc/export)"
```

---

## Task 6: Gate.io Fetcher

**Files:**
- Create: `src/data/fetchers/gate.py`
- Create: `tests/test_fetchers/test_gate.py`
- Modify: `src/data/fetchers/__init__.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_fetchers/test_gate.py`:

```python
"""Tests for GateFetcher (mocked httpx calls)."""

from __future__ import annotations

from unittest.mock import patch, AsyncMock, MagicMock

import pandas as pd
import pytest

from src.data.fetchers.gate import GateFetcher


@pytest.fixture
def fetcher() -> GateFetcher:
    return GateFetcher()


@pytest.fixture
def mock_funding_response() -> list[dict]:
    """Mock Gate.io funding rate API response."""
    return [
        {"t": 1704067200, "r": "0.0001"},  # 2024-01-01 00:00 UTC
        {"t": 1704153600, "r": "0.00015"},  # 2024-01-02 00:00 UTC
    ]


@pytest.fixture
def mock_contract_stats_response() -> list[dict]:
    """Mock Gate.io contract_stats API response."""
    return [
        {
            "time": 1704067200,
            "open_interest": "500000000",
            "lsr_account": "1.25",
            "long_liq_usd": "5000000",
            "short_liq_usd": "3000000",
        },
        {
            "time": 1704153600,
            "open_interest": "520000000",
            "lsr_account": "1.30",
            "long_liq_usd": "2000000",
            "short_liq_usd": "4000000",
        },
    ]


class TestGateFetcherFunding:
    def test_fetch_returns_funding_rate_table(self, fetcher, mock_funding_response):
        mock_resp = MagicMock()
        mock_resp.json.return_value = mock_funding_response
        mock_resp.raise_for_status = MagicMock()
        with patch("src.data.fetchers.gate.httpx.get", return_value=mock_resp):
            result = fetcher._fetch_funding("BTC", "2024-01-01", "2024-01-03")
        assert "funding_rate" in result
        df = result["funding_rate"]
        assert len(df) == 2
        assert "funding_rate_8h" in df.columns
        assert "funding_rate_ann" in df.columns
        assert df["symbol"].iloc[0] == "BTC"


class TestGateFetcherContractStats:
    def test_fetch_returns_oi_liquidations_ls(self, fetcher, mock_contract_stats_response):
        mock_resp = MagicMock()
        mock_resp.json.return_value = mock_contract_stats_response
        mock_resp.raise_for_status = MagicMock()
        with patch("src.data.fetchers.gate.httpx.get", return_value=mock_resp):
            result = fetcher._fetch_contract_stats("BTC", "2024-01-01", "2024-01-03")
        assert "open_interest" in result
        assert "liquidations" in result
        assert "long_short_ratio" in result
        assert len(result["open_interest"]) == 2
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_fetchers/test_gate.py -v
```

Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement GateFetcher**

Create `src/data/fetchers/gate.py`:

```python
"""Gate.io fetcher — funding rates, OI, liquidations, L/S ratio."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import httpx
import pandas as pd

from src.config import GATE_SYMBOL_MAP
from src.data.fetchers.base import BaseFetcher

_BASE = "https://api.gateio.ws/api/v4/futures/usdt"


class GateFetcher(BaseFetcher):
    source_name = "gate"
    tables = ["funding_rate", "open_interest", "liquidations", "long_short_ratio"]
    requires_api_key = False
    rate_limit_delay = 0.5

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch all Gate.io data for one symbol."""
        merged: dict[str, pd.DataFrame] = {}
        funding = self._fetch_funding(symbol, start, end)
        merged.update(funding)
        time.sleep(self.rate_limit_delay)
        stats = self._fetch_contract_stats(symbol, start, end)
        merged.update(stats)
        return merged

    def _fetch_funding(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch funding rate history."""
        contract = GATE_SYMBOL_MAP.get(symbol, f"{symbol}_USDT")
        end_ts = int(datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
        start_ts = int(datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())

        all_rows: list[dict] = []
        current_to = end_ts
        while current_to > start_ts:
            resp = httpx.get(
                f"{_BASE}/funding_rate",
                params={"contract": contract, "limit": 1000, "to": current_to},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            if not data:
                break
            all_rows.extend(data)
            oldest_ts = min(int(r["t"]) for r in data)
            if oldest_ts <= start_ts:
                break
            current_to = oldest_ts - 1
            time.sleep(self.rate_limit_delay)

        if not all_rows:
            return {"funding_rate": pd.DataFrame()}

        df = pd.DataFrame(all_rows)
        df["date"] = pd.to_datetime(df["t"].astype(int), unit="s", utc=True)
        df["date"] = df["date"].dt.normalize()
        df = df.drop_duplicates(subset=["date"], keep="first")
        # Filter to requested range
        df = df[(df["date"] >= start) & (df["date"] <= end)]
        rate_8h = df["r"].astype(float)
        result = pd.DataFrame({
            "symbol": symbol,
            "date": df["date"].dt.strftime("%Y-%m-%d"),
            "funding_rate_8h": rate_8h.values,
            "funding_rate_ann": (rate_8h * 3 * 365).values,
            "source": "gate",
        })
        return {"funding_rate": result.reset_index(drop=True)}

    def _fetch_contract_stats(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch OI, L/S ratio, liquidations from contract_stats.

        CRITICAL: Only pass to_ts, NOT from_ts. Passing both triggers
        oldest-first mode per CLAUDE.md.
        """
        contract = GATE_SYMBOL_MAP.get(symbol, f"{symbol}_USDT")
        end_ts = int(datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
        start_ts = int(datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())

        all_rows: list[dict] = []
        current_to = end_ts
        while current_to > start_ts:
            resp = httpx.get(
                f"{_BASE}/contract_stats",
                params={"contract": contract, "limit": 1000, "to": current_to},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            if not data:
                break
            all_rows.extend(data)
            oldest_ts = min(int(r["time"]) for r in data)
            if oldest_ts <= start_ts:
                break
            current_to = oldest_ts - 1
            time.sleep(self.rate_limit_delay)

        if not all_rows:
            empty = pd.DataFrame()
            return {"open_interest": empty, "liquidations": empty, "long_short_ratio": empty}

        df = pd.DataFrame(all_rows)
        df["date"] = pd.to_datetime(df["time"].astype(int), unit="s", utc=True)
        df["date"] = df["date"].dt.normalize()
        df = df.drop_duplicates(subset=["date"], keep="first")
        df = df[(df["date"] >= start) & (df["date"] <= end)]
        date_str = df["date"].dt.strftime("%Y-%m-%d").values

        oi = pd.DataFrame({
            "symbol": symbol, "date": date_str,
            "oi_usd": df["open_interest"].astype(float).values,
            "source": "gate",
        })
        liq = pd.DataFrame({
            "symbol": symbol, "date": date_str,
            "liq_long_usd": df["long_liq_usd"].astype(float).values,
            "liq_short_usd": df["short_liq_usd"].astype(float).values,
            "source": "gate",
        })
        ls = pd.DataFrame({
            "symbol": symbol, "date": date_str,
            "ls_ratio": df["lsr_account"].astype(float).values,
            "source": "gate",
        })
        return {
            "open_interest": oi.reset_index(drop=True),
            "liquidations": liq.reset_index(drop=True),
            "long_short_ratio": ls.reset_index(drop=True),
        }
```

- [ ] **Step 4: Register in fetcher registry**

Update `src/data/fetchers/__init__.py`:

```python
"""Fetcher registry — maps source names to fetcher classes."""

from __future__ import annotations

from src.data.fetchers.yfinance import YFinanceFetcher
from src.data.fetchers.gate import GateFetcher

FETCHER_REGISTRY: dict[str, type] = {
    "yfinance": YFinanceFetcher,
    "gate": GateFetcher,
}
```

- [ ] **Step 5: Run tests**

```bash
uv run pytest tests/test_fetchers/test_gate.py -v
```

Expected: All 3 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/data/fetchers/gate.py src/data/fetchers/__init__.py tests/test_fetchers/test_gate.py
git commit -m "feat: GateFetcher — funding rates, OI, liquidations, L/S ratio"
```

---

## Task 7: Coin Metrics Fetcher

**Files:**
- Create: `src/data/fetchers/coinmetrics.py`
- Create: `tests/test_fetchers/test_coinmetrics.py`
- Modify: `src/data/fetchers/__init__.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_fetchers/test_coinmetrics.py`:

```python
"""Tests for CoinMetricsFetcher (mocked httpx calls)."""

from __future__ import annotations

from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

from src.data.fetchers.coinmetrics import CoinMetricsFetcher


@pytest.fixture
def fetcher() -> CoinMetricsFetcher:
    return CoinMetricsFetcher()


@pytest.fixture
def mock_cm_response() -> dict:
    return {
        "data": [
            {"time": "2024-01-01T00:00:00.000000000Z", "CapMrktEstUSD": "850000000000", "CapRealUSD": "400000000000"},
            {"time": "2024-01-02T00:00:00.000000000Z", "CapMrktEstUSD": "860000000000", "CapRealUSD": "405000000000"},
        ]
    }


class TestCoinMetricsFetcher:
    def test_fetch_returns_mvrv_and_nupl(self, fetcher, mock_cm_response):
        mock_resp = MagicMock()
        mock_resp.json.return_value = mock_cm_response
        mock_resp.raise_for_status = MagicMock()
        with patch("src.data.fetchers.coinmetrics.httpx.get", return_value=mock_resp):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-02")
        assert "mvrv" in result
        assert "nupl" in result

    def test_mvrv_computation_correct(self, fetcher, mock_cm_response):
        mock_resp = MagicMock()
        mock_resp.json.return_value = mock_cm_response
        mock_resp.raise_for_status = MagicMock()
        with patch("src.data.fetchers.coinmetrics.httpx.get", return_value=mock_resp):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-02")
        mvrv_val = result["mvrv"]["mvrv"].iloc[0]
        expected = 850000000000 / 400000000000  # 2.125
        assert abs(mvrv_val - expected) < 0.001

    def test_nupl_computation_correct(self, fetcher, mock_cm_response):
        mock_resp = MagicMock()
        mock_resp.json.return_value = mock_cm_response
        mock_resp.raise_for_status = MagicMock()
        with patch("src.data.fetchers.coinmetrics.httpx.get", return_value=mock_resp):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-02")
        nupl_val = result["nupl"]["nupl"].iloc[0]
        expected = (850000000000 - 400000000000) / 850000000000
        assert abs(nupl_val - expected) < 0.001

    def test_unsupported_symbol_returns_empty(self, fetcher):
        result = fetcher.fetch("SOL", "2024-01-01", "2024-01-02")
        assert result["mvrv"].empty
        assert result["nupl"].empty
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_fetchers/test_coinmetrics.py -v
```

- [ ] **Step 3: Implement CoinMetricsFetcher**

Create `src/data/fetchers/coinmetrics.py`:

```python
"""Coin Metrics Community fetcher — MVRV, NUPL."""

from __future__ import annotations

import logging
import time

import httpx
import pandas as pd

from src.config import CM_SYMBOL_MAP
from src.data.fetchers.base import BaseFetcher

logger = logging.getLogger(__name__)

_BASE = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"


class CoinMetricsFetcher(BaseFetcher):
    source_name = "coinmetrics"
    tables = ["mvrv", "nupl"]
    requires_api_key = False
    rate_limit_delay = 0.7  # 10 req / 6s

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch MVRV and NUPL for one symbol (BTC or ETH only)."""
        cm_asset = CM_SYMBOL_MAP.get(symbol)
        if cm_asset is None:
            logger.warning("Coin Metrics: no data for %s (BTC/ETH only)", symbol)
            return {"mvrv": pd.DataFrame(), "nupl": pd.DataFrame()}

        all_rows: list[dict] = []
        next_page: str | None = None

        while True:
            params: dict = {
                "assets": cm_asset,
                "metrics": "CapMrktEstUSD,CapRealUSD",
                "frequency": "1d",
                "start_time": start,
                "end_time": end,
                "page_size": 10000,
            }
            if next_page:
                params["next_page_token"] = next_page

            resp = httpx.get(_BASE, params=params, timeout=30)
            resp.raise_for_status()
            body = resp.json()
            all_rows.extend(body.get("data", []))
            next_page = body.get("next_page_token")
            if not next_page:
                break
            time.sleep(self.rate_limit_delay)

        if not all_rows:
            return {"mvrv": pd.DataFrame(), "nupl": pd.DataFrame()}

        df = pd.DataFrame(all_rows)
        df["date"] = pd.to_datetime(df["time"]).dt.strftime("%Y-%m-%d")
        cap_mrkt = df["CapMrktEstUSD"].astype(float)
        cap_real = df["CapRealUSD"].astype(float)

        mvrv_df = pd.DataFrame({
            "symbol": symbol,
            "date": df["date"],
            "cap_mrkt_est_usd": cap_mrkt,
            "cap_real_usd": cap_real,
            "mvrv": cap_mrkt / cap_real,
            "source": "coinmetrics",
        })

        nupl_df = pd.DataFrame({
            "symbol": symbol,
            "date": df["date"],
            "nupl": (cap_mrkt - cap_real) / cap_mrkt,
            "source": "coinmetrics",
        })

        return {"mvrv": mvrv_df.reset_index(drop=True), "nupl": nupl_df.reset_index(drop=True)}
```

- [ ] **Step 4: Register in fetcher registry**

Add to `src/data/fetchers/__init__.py`:

```python
from src.data.fetchers.coinmetrics import CoinMetricsFetcher

# Add to FETCHER_REGISTRY:
    "coinmetrics": CoinMetricsFetcher,
```

- [ ] **Step 5: Run tests**

```bash
uv run pytest tests/test_fetchers/test_coinmetrics.py -v
```

Expected: All 4 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/data/fetchers/coinmetrics.py src/data/fetchers/__init__.py tests/test_fetchers/test_coinmetrics.py
git commit -m "feat: CoinMetricsFetcher — MVRV and NUPL from Community API"
```

---

## Task 8: Deribit Fetcher

**Files:**
- Create: `src/data/fetchers/deribit.py`
- Create: `tests/test_fetchers/test_deribit.py`
- Modify: `src/data/fetchers/__init__.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_fetchers/test_deribit.py`:

```python
"""Tests for DeribitFetcher (mocked httpx calls)."""

from __future__ import annotations

from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

from src.data.fetchers.deribit import DeribitFetcher


@pytest.fixture
def fetcher() -> DeribitFetcher:
    return DeribitFetcher()


@pytest.fixture
def mock_deribit_response() -> dict:
    return {
        "result": {
            "data": [
                [1704067200000, 55.2],  # 2024-01-01 00:00 UTC, DVOL=55.2
                [1704153600000, 53.8],  # 2024-01-02
            ]
        }
    }


class TestDeribitFetcher:
    def test_fetch_returns_dvol_table(self, fetcher, mock_deribit_response):
        mock_resp = MagicMock()
        mock_resp.json.return_value = mock_deribit_response
        mock_resp.raise_for_status = MagicMock()
        with patch("src.data.fetchers.deribit.httpx.get", return_value=mock_resp):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-02")
        assert "dvol" in result
        df = result["dvol"]
        assert len(df) == 2
        assert df["dvol"].iloc[0] == 55.2
        assert df["symbol"].iloc[0] == "BTC"

    def test_unsupported_symbol_returns_empty(self, fetcher):
        result = fetcher.fetch("SOL", "2024-01-01", "2024-01-02")
        assert result["dvol"].empty
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_fetchers/test_deribit.py -v
```

- [ ] **Step 3: Implement DeribitFetcher**

Create `src/data/fetchers/deribit.py`:

```python
"""Deribit fetcher — DVOL (30-day implied volatility index)."""

from __future__ import annotations

import logging

import httpx
import pandas as pd

from src.config import DERIBIT_SYMBOL_MAP
from src.data.fetchers.base import BaseFetcher

logger = logging.getLogger(__name__)

_ENDPOINT = "https://www.deribit.com/api/v2/public/get_volatility_index_data"


class DeribitFetcher(BaseFetcher):
    source_name = "deribit"
    tables = ["dvol"]
    requires_api_key = False
    rate_limit_delay = 1.0

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch DVOL for BTC or ETH."""
        currency = DERIBIT_SYMBOL_MAP.get(symbol)
        if currency is None:
            logger.warning("Deribit DVOL: only BTC/ETH supported, got %s", symbol)
            return {"dvol": pd.DataFrame()}

        start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
        end_ms = int(pd.Timestamp(end, tz="UTC").timestamp() * 1000)

        resp = httpx.get(
            _ENDPOINT,
            params={"currency": currency, "resolution": 24,
                    "start_timestamp": start_ms, "end_timestamp": end_ms},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json().get("result", {}).get("data", [])
        if not data:
            return {"dvol": pd.DataFrame()}

        df = pd.DataFrame(data, columns=["timestamp_ms", "dvol_value"])
        df["date"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
        df = df.drop_duplicates(subset=["date"], keep="first")

        result = pd.DataFrame({
            "symbol": symbol,
            "date": df["date"].values,
            "dvol": df["dvol_value"].values,
            "source": "deribit",
        })
        return {"dvol": result.reset_index(drop=True)}
```

- [ ] **Step 4: Register and run tests**

Add `DeribitFetcher` to `src/data/fetchers/__init__.py`.

```bash
uv run pytest tests/test_fetchers/test_deribit.py -v
```

Expected: 2 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/data/fetchers/deribit.py src/data/fetchers/__init__.py tests/test_fetchers/test_deribit.py
git commit -m "feat: DeribitFetcher — DVOL implied volatility index"
```

---

## Task 9: Alternative.me Fetcher

**Files:**
- Create: `src/data/fetchers/alternative.py`
- Create: `tests/test_fetchers/test_alternative.py`
- Modify: `src/data/fetchers/__init__.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_fetchers/test_alternative.py`:

```python
"""Tests for AlternativeMeFetcher (mocked httpx calls)."""

from __future__ import annotations

from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

from src.data.fetchers.alternative import AlternativeMeFetcher


@pytest.fixture
def fetcher() -> AlternativeMeFetcher:
    return AlternativeMeFetcher()


@pytest.fixture
def mock_fng_response() -> dict:
    return {
        "data": [
            {"value": "45", "value_classification": "Fear", "timestamp": "1704153600"},
            {"value": "30", "value_classification": "Fear", "timestamp": "1704067200"},
            {"value": "25", "value_classification": "Extreme Fear", "timestamp": "1703980800"},
        ]
    }


class TestAlternativeMeFetcher:
    def test_fetch_returns_fear_greed(self, fetcher, mock_fng_response):
        mock_resp = MagicMock()
        mock_resp.json.return_value = mock_fng_response
        mock_resp.raise_for_status = MagicMock()
        with patch("src.data.fetchers.alternative.httpx.get", return_value=mock_resp):
            result = fetcher.fetch("_MARKET", "2023-12-31", "2024-01-03")
        assert "fear_greed" in result
        df = result["fear_greed"]
        assert len(df) == 3
        assert "value" in df.columns
        assert "classification" in df.columns

    def test_fetch_ignores_symbol(self, fetcher, mock_fng_response):
        """Fear & Greed is market-wide; symbol is ignored."""
        mock_resp = MagicMock()
        mock_resp.json.return_value = mock_fng_response
        mock_resp.raise_for_status = MagicMock()
        with patch("src.data.fetchers.alternative.httpx.get", return_value=mock_resp):
            result = fetcher.fetch("BTC", "2023-12-31", "2024-01-03")
        assert len(result["fear_greed"]) == 3
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_fetchers/test_alternative.py -v
```

- [ ] **Step 3: Implement AlternativeMeFetcher**

Create `src/data/fetchers/alternative.py`:

```python
"""Alternative.me fetcher — Fear & Greed Index."""

from __future__ import annotations

import httpx
import pandas as pd

from src.data.fetchers.base import BaseFetcher

_ENDPOINT = "https://api.alternative.me/fng/"


class AlternativeMeFetcher(BaseFetcher):
    source_name = "alternative"
    tables = ["fear_greed"]
    requires_api_key = False
    rate_limit_delay = 0.0

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch full Fear & Greed history (single call), filter to date range."""
        resp = httpx.get(_ENDPOINT, params={"limit": 0, "format": "json"}, timeout=30)
        resp.raise_for_status()
        data = resp.json().get("data", [])
        if not data:
            return {"fear_greed": pd.DataFrame()}

        df = pd.DataFrame(data)
        df["date"] = pd.to_datetime(df["timestamp"].astype(int), unit="s").dt.strftime("%Y-%m-%d")
        df = df[(df["date"] >= start) & (df["date"] <= end)]
        df = df.drop_duplicates(subset=["date"], keep="first")

        result = pd.DataFrame({
            "date": df["date"].values,
            "value": df["value"].astype(int).values,
            "classification": df["value_classification"].values,
            "source": "alternative.me",
        })
        return {"fear_greed": result.reset_index(drop=True)}

    def fetch_all(self, symbols: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
        """Market-wide — single fetch regardless of symbols."""
        return self.fetch("_MARKET", start, end)
```

- [ ] **Step 4: Register and run tests**

Add `AlternativeMeFetcher` to `src/data/fetchers/__init__.py`.

```bash
uv run pytest tests/test_fetchers/test_alternative.py -v
```

Expected: 2 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/data/fetchers/alternative.py src/data/fetchers/__init__.py tests/test_fetchers/test_alternative.py
git commit -m "feat: AlternativeMeFetcher — Fear & Greed Index"
```

---

## Task 10: pytrends Fetcher

**Files:**
- Create: `src/data/fetchers/pytrends_.py`
- Create: `tests/test_fetchers/test_pytrends.py`
- Modify: `src/data/fetchers/__init__.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_fetchers/test_pytrends.py`:

```python
"""Tests for GoogleTrendsFetcher (mocked pytrends calls)."""

from __future__ import annotations

from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

from src.data.fetchers.pytrends_ import GoogleTrendsFetcher


@pytest.fixture
def fetcher() -> GoogleTrendsFetcher:
    return GoogleTrendsFetcher()


@pytest.fixture
def mock_trends_data() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=4, freq="W-SUN")
    return pd.DataFrame({"Bitcoin": [45, 52, 38, 61], "isPartial": [False, False, False, True]}, index=dates)


class TestGoogleTrendsFetcher:
    def test_fetch_returns_google_trends(self, fetcher, mock_trends_data):
        mock_pytrends = MagicMock()
        mock_pytrends.interest_over_time.return_value = mock_trends_data
        with patch("src.data.fetchers.pytrends_.TrendReq", return_value=mock_pytrends):
            result = fetcher.fetch("_MARKET", "2024-01-01", "2024-02-01")
        assert "google_trends" in result
        df = result["google_trends"]
        assert "svi" in df.columns
        assert "date" in df.columns
        assert len(df) >= 3  # partial row may be excluded

    def test_excludes_partial_data(self, fetcher, mock_trends_data):
        mock_pytrends = MagicMock()
        mock_pytrends.interest_over_time.return_value = mock_trends_data
        with patch("src.data.fetchers.pytrends_.TrendReq", return_value=mock_pytrends):
            result = fetcher.fetch("_MARKET", "2024-01-01", "2024-02-01")
        df = result["google_trends"]
        assert len(df) == 3  # 4th row is partial
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_fetchers/test_pytrends.py -v
```

- [ ] **Step 3: Implement GoogleTrendsFetcher**

Create `src/data/fetchers/pytrends_.py`:

```python
"""Google Trends fetcher — SVI for "Bitcoin"."""

from __future__ import annotations

import logging

import pandas as pd
from pytrends.request import TrendReq

from src.data.fetchers.base import BaseFetcher

logger = logging.getLogger(__name__)


class GoogleTrendsFetcher(BaseFetcher):
    source_name = "pytrends"
    tables = ["google_trends"]
    requires_api_key = False
    rate_limit_delay = 0.0

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch Google Trends SVI for 'Bitcoin'. Weekly resolution.

        Quirks per CLAUDE.md:
        - Weekly resolution only
        - Non-deterministic; pull once and cache
        - 5-year max per pull
        - SVI 0-100 is raw; do NOT z-score here
        """
        pytrends = TrendReq(hl="en-US", tz=360)
        pytrends.build_payload(["Bitcoin"], timeframe="today 5-y")
        df = pytrends.interest_over_time()

        if df.empty:
            return {"google_trends": pd.DataFrame()}

        # Remove partial data
        if "isPartial" in df.columns:
            df = df[~df["isPartial"]]

        df["date"] = df.index.strftime("%Y-%m-%d")
        df = df[(df["date"] >= start) & (df["date"] <= end)]

        result = pd.DataFrame({
            "date": df["date"].values,
            "svi": df["Bitcoin"].values.astype(float),
            "keyword": "Bitcoin",
            "source": "pytrends",
        })
        return {"google_trends": result.reset_index(drop=True)}

    def fetch_all(self, symbols: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
        """Market-wide — single fetch regardless of symbols."""
        return self.fetch("_MARKET", start, end)
```

- [ ] **Step 4: Register and run tests**

Add `GoogleTrendsFetcher` to `src/data/fetchers/__init__.py`.

```bash
uv run pytest tests/test_fetchers/test_pytrends.py -v
```

Expected: 2 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/data/fetchers/pytrends_.py src/data/fetchers/__init__.py tests/test_fetchers/test_pytrends.py
git commit -m "feat: GoogleTrendsFetcher — Bitcoin SVI from pytrends"
```

---

## Task 11: FRED + CoinGlass Stubs

**Files:**
- Create: `src/data/fetchers/fred.py`
- Create: `src/data/fetchers/coinglass.py`
- Modify: `src/data/fetchers/__init__.py`

- [ ] **Step 1: Implement FredFetcher stub**

Create `src/data/fetchers/fred.py`:

```python
"""FRED fetcher — TIPS 10Y yield, recession probability. STUB until API key configured."""

from __future__ import annotations

import logging

import pandas as pd

from src.config import FRED_API_KEY
from src.data.fetchers.base import BaseFetcher, NotConfiguredError

logger = logging.getLogger(__name__)


class FredFetcher(BaseFetcher):
    source_name = "fred"
    tables = ["tips_10y", "recession_prob"]
    requires_api_key = True
    rate_limit_delay = 0.5

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        if not FRED_API_KEY:
            logger.warning(
                "FRED_API_KEY not configured. Skipping FRED data. "
                "Register for a free key at https://fred.stlouisfed.org/docs/api/api_key.html"
            )
            return {"tips_10y": pd.DataFrame(), "recession_prob": pd.DataFrame()}
        raise NotConfiguredError("FRED fetcher not yet implemented — API key present but fetch logic is TODO")

    def fetch_all(self, symbols: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
        return self.fetch("_MARKET", start, end)
```

- [ ] **Step 2: Implement CoinGlassFetcher stub**

Create `src/data/fetchers/coinglass.py`:

```python
"""CoinGlass fetcher — leverage ratio, OI, liquidations. STUB until subscription active."""

from __future__ import annotations

import logging

import pandas as pd

from src.config import COINGLASS_API_KEY
from src.data.fetchers.base import BaseFetcher, NotConfiguredError

logger = logging.getLogger(__name__)


class CoinGlassFetcher(BaseFetcher):
    source_name = "coinglass"
    tables = ["leverage_ratio"]
    requires_api_key = True
    rate_limit_delay = 2.0  # 30 req/min

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        if not COINGLASS_API_KEY:
            logger.warning(
                "COINGLASS_API_KEY not configured. Skipping CoinGlass data. "
                "Subscribe at https://www.coinglass.com/pricing ($29/mo Hobbyist)"
            )
            return {"leverage_ratio": pd.DataFrame()}
        raise NotConfiguredError("CoinGlass fetcher not yet implemented — API key present but fetch logic is TODO")
```

- [ ] **Step 3: Register stubs (but exclude from default backfill)**

Update `src/data/fetchers/__init__.py` to its final form:

```python
"""Fetcher registry — maps source names to fetcher classes."""

from __future__ import annotations

from src.data.fetchers.yfinance import YFinanceFetcher
from src.data.fetchers.gate import GateFetcher
from src.data.fetchers.coinmetrics import CoinMetricsFetcher
from src.data.fetchers.deribit import DeribitFetcher
from src.data.fetchers.alternative import AlternativeMeFetcher
from src.data.fetchers.pytrends_ import GoogleTrendsFetcher
from src.data.fetchers.fred import FredFetcher
from src.data.fetchers.coinglass import CoinGlassFetcher

FETCHER_REGISTRY: dict[str, type] = {
    "yfinance": YFinanceFetcher,
    "gate": GateFetcher,
    "coinmetrics": CoinMetricsFetcher,
    "deribit": DeribitFetcher,
    "alternative": AlternativeMeFetcher,
    "pytrends": GoogleTrendsFetcher,
    "fred": FredFetcher,
    "coinglass": CoinGlassFetcher,
}
```

- [ ] **Step 4: Run all tests**

```bash
uv run pytest tests/ -v
```

Expected: All existing tests still pass.

- [ ] **Step 5: Commit**

```bash
git add src/data/fetchers/fred.py src/data/fetchers/coinglass.py src/data/fetchers/__init__.py
git commit -m "feat: FRED and CoinGlass fetcher stubs (skip gracefully when unconfigured)"
```

---

## Task 12: Data Integrity Checker

**Files:**
- Create: `src/data/integrity.py`
- Create: `tests/test_integrity.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_integrity.py`:

```python
"""Tests for DataIntegrityChecker."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.integrity import DataIntegrityChecker
from src.data.store import DataStore


@pytest.fixture
def checker(mem_store: DataStore) -> DataIntegrityChecker:
    return DataIntegrityChecker(mem_store)


@pytest.fixture
def ohlcv_with_gap(mem_store: DataStore) -> None:
    """Insert OHLCV with a 5-day gap."""
    rows = []
    for day in ["2024-01-01", "2024-01-02", "2024-01-03",
                # gap: 04, 05, 06, 07, 08
                "2024-01-09", "2024-01-10"]:
        rows.append({
            "symbol": "BTC", "date": day,
            "open": 42000.0, "high": 43000.0, "low": 41000.0,
            "close": 42500.0, "volume": 1e9, "source": "yfinance",
        })
    mem_store.upsert("ohlcv_spot", pd.DataFrame(rows))


class TestGapReport:
    def test_detects_gap(self, checker, ohlcv_with_gap):
        gaps = checker.gap_report("ohlcv_spot", "BTC", max_gap_days=2)
        assert len(gaps) == 1
        assert gaps[0][0] == "2024-01-03"  # gap start
        assert gaps[0][1] == "2024-01-09"  # gap end
        assert gaps[0][2] == 6             # gap days

    def test_no_gap_when_clean(self, checker, mem_store, sample_ohlcv):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        gaps = checker.gap_report("ohlcv_spot", "BTC", max_gap_days=2)
        assert len(gaps) == 0


class TestStalenessCheck:
    def test_stale_data(self, checker, mem_store, sample_ohlcv):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)  # dates from 2024-01
        assert checker.staleness_check("ohlcv_spot", "BTC", max_stale_days=3) is False

    def test_empty_table_is_stale(self, checker):
        assert checker.staleness_check("ohlcv_spot", "BTC") is False


class TestVolumeSanity:
    def test_flags_low_volume(self, checker, mem_store):
        rows = pd.DataFrame({
            "symbol": ["BTC", "BTC"],
            "date": ["2024-01-01", "2024-01-02"],
            "open": [42000.0, 42500.0], "high": [43000.0, 43200.0],
            "low": [41000.0, 42000.0], "close": [42500.0, 43000.0],
            "volume": [500_000.0, 1e9],  # first row below threshold
            "source": ["yfinance", "yfinance"],
        })
        mem_store.upsert("ohlcv_spot", rows)
        flagged = checker.volume_sanity("BTC", min_daily_volume=1_000_000)
        assert "2024-01-01" in flagged
        assert "2024-01-02" not in flagged


class TestCoverageReport:
    def test_coverage_report_structure(self, checker, mem_store, sample_ohlcv, sample_fear_greed):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        mem_store.upsert("fear_greed", sample_fear_greed)
        report = checker.coverage_report(["BTC"])
        assert isinstance(report, pd.DataFrame)
        assert "first_date" in report.columns
        assert "last_date" in report.columns
        assert "total_rows" in report.columns
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_integrity.py -v
```

- [ ] **Step 3: Implement DataIntegrityChecker**

Create `src/data/integrity.py`:

```python
"""Data integrity checks — gaps, staleness, volume sanity, coverage."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd

from src.data.schema import ALL_TABLES
from src.data.store import DataStore, _SYMBOL_TABLES


class DataIntegrityChecker:
    """Run data quality checks across the store."""

    def __init__(self, store: DataStore) -> None:
        self.store = store

    def gap_report(
        self, table: str, symbol: str, max_gap_days: int = 2
    ) -> list[tuple[str, str, int]]:
        """Find date gaps exceeding threshold. Returns (gap_start, gap_end, gap_days)."""
        df = self.store.query(table, symbol=symbol)
        if df.empty:
            return []
        dates = sorted(df.index.tolist())
        gaps = []
        for i in range(len(dates) - 1):
            d1 = datetime.strptime(dates[i], "%Y-%m-%d").date()
            d2 = datetime.strptime(dates[i + 1], "%Y-%m-%d").date()
            delta = (d2 - d1).days
            if delta > max_gap_days:
                gaps.append((dates[i], dates[i + 1], delta))
        return gaps

    def staleness_check(
        self, table: str, symbol: str | None = None, max_stale_days: int = 3
    ) -> bool:
        """True if most recent row is within max_stale_days of today."""
        last = self.store.last_date(table, symbol=symbol)
        if last is None:
            return False
        last_date = datetime.strptime(last, "%Y-%m-%d").date()
        return (date.today() - last_date).days <= max_stale_days

    def volume_sanity(
        self, symbol: str, min_daily_volume: float = 1_000_000
    ) -> list[str]:
        """Flag dates where OHLCV volume < threshold."""
        df = self.store.query("ohlcv_spot", symbol=symbol)
        if df.empty:
            return []
        low = df[df["volume"] < min_daily_volume]
        return low.index.tolist()

    def coverage_report(self, symbols: list[str]) -> pd.DataFrame:
        """Per-table, per-symbol summary."""
        rows = []
        for table in ALL_TABLES:
            has_symbol = table in _SYMBOL_TABLES
            if has_symbol:
                for symbol in symbols:
                    df = self.store.query(table, symbol=symbol)
                    gaps = self.gap_report(table, symbol)
                    rows.append({
                        "table": table,
                        "symbol": symbol,
                        "first_date": df.index.min() if not df.empty else None,
                        "last_date": df.index.max() if not df.empty else None,
                        "total_rows": len(df),
                        "gap_count": len(gaps),
                    })
            else:
                df = self.store.query(table)
                rows.append({
                    "table": table,
                    "symbol": "_MARKET",
                    "first_date": df.index.min() if not df.empty else None,
                    "last_date": df.index.max() if not df.empty else None,
                    "total_rows": len(df),
                    "gap_count": 0,
                })
        return pd.DataFrame(rows)
```

- [ ] **Step 4: Run tests**

```bash
uv run pytest tests/test_integrity.py -v
```

Expected: All 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/data/integrity.py tests/test_integrity.py
git commit -m "feat: DataIntegrityChecker — gap detection, staleness, volume sanity, coverage report"
```

---

## Task 13: Parquet Export + export_all_parquet

**Files:**
- Modify: `src/data/store.py`
- Add tests to: `tests/test_store.py`

- [ ] **Step 1: Write failing tests for export_all_parquet**

Add to `tests/test_store.py`:

```python
class TestParquetExport:
    def test_export_parquet_creates_file(self, mem_store: DataStore, sample_ohlcv, tmp_path):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        path = mem_store.export_parquet("ohlcv_spot", tmp_path, symbol="BTC")
        assert path.exists()
        df = pd.read_parquet(path)
        assert len(df) == 3

    def test_export_parquet_market_wide(self, mem_store: DataStore, sample_fear_greed, tmp_path):
        mem_store.upsert("fear_greed", sample_fear_greed)
        path = mem_store.export_parquet("fear_greed", tmp_path)
        assert path.exists()
        assert "fear_greed.parquet" in str(path)

    def test_export_all_parquet(self, mem_store: DataStore, sample_ohlcv, sample_fear_greed, tmp_path):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        mem_store.upsert("fear_greed", sample_fear_greed)
        paths = mem_store.export_all_parquet(tmp_path)
        assert len(paths) > 0
        for path in paths.values():
            assert path.exists()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_store.py::TestParquetExport -v
```

Expected: FAIL — `export_all_parquet` not yet implemented.

- [ ] **Step 3: Implement export_all_parquet**

Add this method to `DataStore` in `src/data/store.py`:

```python
    # Table → (feature_store_subdir, needs_per_symbol_split)
    _EXPORT_MAP: dict[str, tuple[str, bool]] = {
        "ohlcv_spot": ("price", True),
        "funding_rate": ("derivatives", True),
        "open_interest": ("derivatives", True),
        "liquidations": ("derivatives", True),
        "long_short_ratio": ("derivatives", True),
        "leverage_ratio": ("derivatives", True),
        "mvrv": ("onchain", True),
        "nupl": ("onchain", True),
        "fear_greed": ("sentiment", False),
        "google_trends": ("sentiment", False),
        "dvol": ("volatility", True),
        "cme_basis": ("basis", False),
        "vix": ("macro", False),
        "dxy": ("macro", False),
        "tips_10y": ("macro", False),
        "recession_prob": ("macro", False),
    }

    def export_all_parquet(self, feature_store_dir: Path) -> dict[str, Path]:
        """Export all tables to feature_store/ directory structure."""
        from src.data.schema import ALL_TABLES

        results: dict[str, Path] = {}
        for table in ALL_TABLES:
            subdir, per_symbol = self._EXPORT_MAP.get(table, ("other", False))
            out_dir = feature_store_dir / subdir

            if per_symbol:
                # Get distinct symbols
                rows = self._conn.execute(
                    f"SELECT DISTINCT symbol FROM {table}"
                ).fetchall()
                for (sym,) in rows:
                    path = self.export_parquet(table, out_dir, symbol=sym)
                    results[f"{table}_{sym}"] = path
            else:
                df = self.query(table)
                if not df.empty:
                    path = self.export_parquet(table, out_dir)
                    results[table] = path
        return results
```

- [ ] **Step 4: Run tests**

```bash
uv run pytest tests/test_store.py -v
```

Expected: All tests PASS (original 11 + 3 new export tests).

- [ ] **Step 5: Commit**

```bash
git add src/data/store.py tests/test_store.py
git commit -m "feat: export_all_parquet — full feature_store/ materialization"
```

---

## Task 14: End-to-End Smoke Test

**Files:**
- Create: `tests/test_e2e.py`

- [ ] **Step 1: Write the e2e test**

Create `tests/test_e2e.py`:

```python
"""End-to-end smoke test: scaffold → backfill (mocked) → export → QC."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

from src.data.store import DataStore
from src.data.backfill import BackfillOrchestrator
from src.data.integrity import DataIntegrityChecker


@pytest.fixture
def full_pipeline(tmp_path: Path):
    """Set up a complete pipeline with mocked fetchers."""
    db_path = tmp_path / "test.db"
    store = DataStore(db_path)
    orch = BackfillOrchestrator(store)
    checker = DataIntegrityChecker(store)
    return store, orch, checker, tmp_path


def _mock_yfinance_fetch_all(symbols, start, end):
    rows = []
    for sym in symbols:
        for i, day in enumerate(["2024-01-01", "2024-01-02", "2024-01-03"]):
            rows.append({
                "symbol": sym, "date": day,
                "open": 42000.0 + i * 100, "high": 43000.0 + i * 100,
                "low": 41000.0 + i * 100, "close": 42500.0 + i * 100,
                "volume": 1e9, "source": "yfinance",
            })
    return {
        "ohlcv_spot": pd.DataFrame(rows),
        "vix": pd.DataFrame({
            "date": ["2024-01-02", "2024-01-03"],
            "close": [13.5, 14.2], "source": "yfinance",
        }),
    }


class TestEndToEnd:
    def test_backfill_store_export_qc(self, full_pipeline):
        store, orch, checker, tmp_path = full_pipeline

        # Mock yfinance fetcher
        mock_fetcher = MagicMock()
        mock_fetcher.return_value.fetch_all = _mock_yfinance_fetch_all

        with patch("src.data.backfill.FETCHER_REGISTRY", {"yfinance": mock_fetcher}):
            result = orch.backfill_source("yfinance", ["BTC", "ETH"], "2024-01-01", "2024-01-03")

        assert result.status == "success"
        assert result.total_rows > 0

        # Verify data in store
        btc = store.query("ohlcv_spot", symbol="BTC")
        assert len(btc) == 3
        eth = store.query("ohlcv_spot", symbol="ETH")
        assert len(eth) == 3

        # Export to parquet
        feature_dir = tmp_path / "feature_store"
        paths = store.export_all_parquet(feature_dir)
        assert len(paths) > 0

        # QC
        report = checker.coverage_report(["BTC", "ETH"])
        assert len(report) > 0
        btc_ohlcv = report[(report["table"] == "ohlcv_spot") & (report["symbol"] == "BTC")]
        assert btc_ohlcv["total_rows"].iloc[0] == 3

        # Verify backfill log
        log = store._conn.execute("SELECT * FROM backfill_log").fetchall()
        assert len(log) >= 1

        store.close()
```

- [ ] **Step 2: Run the e2e test**

```bash
uv run pytest tests/test_e2e.py -v -s
```

Expected: 1 test PASS.

- [ ] **Step 3: Run full test suite**

```bash
uv run pytest tests/ -v
```

Expected: All tests pass (schema: 4, store: 14, backfill: 3, integrity: 6, fetchers: ~17, e2e: 1 = ~45 tests).

- [ ] **Step 4: Commit**

```bash
git add tests/test_e2e.py
git commit -m "test: end-to-end smoke test — backfill, store, export, QC"
```

---

## Task 15: Final Cleanup + Verification

- [ ] **Step 1: Run full test suite one more time**

```bash
uv run pytest tests/ -v --tb=short
```

Expected: All tests pass.

- [ ] **Step 2: Verify CLI help works**

```bash
uv run python -m src --help
uv run python -m src data --help
uv run python -m src data backfill --help
```

Expected: Help text displays for all commands.

- [ ] **Step 3: Verify import structure**

```bash
uv run python -c "
from src.data.fetchers import FETCHER_REGISTRY
print('Registered fetchers:', list(FETCHER_REGISTRY.keys()))
from src.data.store import DataStore
from src.data.integrity import DataIntegrityChecker
from src.data.backfill import BackfillOrchestrator
print('All imports OK')
"
```

Expected: Prints 8 fetcher names and "All imports OK".

- [ ] **Step 4: Commit any remaining files**

```bash
git status
git add -A
git commit -m "chore: data layer implementation complete — all tests passing"
```

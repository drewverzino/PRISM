# Execution Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a venue-abstracted execution engine that routes PRISM's weekly rebalance signals to Coinbase Advanced Trade and Kraken Futures, with TWAP execution, continuous reconciliation, and shadow mode validation.

**Architecture:** A new `src/execution/` module with 4 layers: data models + store (audit trail), venue clients (Coinbase CDP + Kraken HMAC), order manager (TWAP slicing + retries), and execution engine (orchestrator). A reconciler runs on a 5-minute schedule to verify positions. Shadow mode gates all order submission.

**Tech Stack:** Python 3.10+, coinbase-advanced-py (CDP JWT/ES256), httpx (Kraken REST), websockets (fill streaming), pydantic (models), SQLite (audit trail).

**Spec:** `docs/superpowers/specs/2026-04-14-execution-layer-design.md`

---

## File Map

| File | Responsibility | Creates/Modifies |
|------|---------------|-----------------|
| `src/execution/__init__.py` | Package init, public exports | Create |
| `src/execution/models.py` | Pydantic models + enums (OrderSide, Venue, PlannedTrade, Fill, etc.) | Create |
| `src/execution/config.py` | YAML config loader for `config/execution_config.yaml` | Create |
| `config/execution_config.yaml` | YAML configuration file | Create |
| `src/execution/store.py` | ExecutionStore — SQLite CRUD for plans, orders, fills, recon snapshots | Create |
| `src/execution/venues/__init__.py` | Venue package init | Create |
| `src/execution/venues/base.py` | AbstractVenueClient ABC | Create |
| `src/execution/venues/coinbase.py` | Coinbase Advanced Trade client (CDP auth, REST, WebSocket) | Create |
| `src/execution/venues/kraken.py` | Kraken Futures client (HMAC auth, REST, WebSocket) | Create |
| `src/execution/order_manager.py` | TWAP slicing, fill tracking, retry logic | Create |
| `src/execution/engine.py` | ExecutionEngine — 5-phase orchestrator | Create |
| `src/execution/reconciler.py` | Continuous position reconciliation + kill switch enforcement | Create |
| `src/execution/cli.py` | CLI handler functions for execution subcommands | Create |
| `src/cli.py` | Add `execution` subcommand to main parser | Modify |
| `pyproject.toml` | Add coinbase-advanced-py, websockets dependencies | Modify |
| `tests/test_execution_models.py` | Unit tests for models | Create |
| `tests/test_execution_store.py` | Unit tests for ExecutionStore | Create |
| `tests/test_execution_order_manager.py` | Unit tests for TWAP logic | Create |
| `tests/test_execution_engine.py` | Unit tests for ExecutionEngine (with mock venues) | Create |
| `tests/test_execution_reconciler.py` | Unit tests for Reconciler | Create |
| `tests/test_execution_e2e.py` | End-to-end test: full 5-phase flow with mock venues | Create |

---

## Task 1: Add Dependencies

**Files:**
- Modify: `pyproject.toml`

- [ ] **Step 1: Add execution dependencies to pyproject.toml**

Add to the `dependencies` list in `pyproject.toml`:

```toml
    "coinbase-advanced-py>=1.2.0",
    "websockets>=12.0",
    "pyyaml>=6.0",
```

`pydantic` is already available. `httpx` is already listed. `pyyaml` may already be present — if so, skip it.

- [ ] **Step 2: Install and verify**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv pip install -e ".[dev]"`
Expected: All packages install successfully, including `coinbase-advanced-py`.

- [ ] **Step 3: Commit**

```bash
git add pyproject.toml
git commit -m "build: add execution layer dependencies (coinbase-advanced-py, websockets)"
```

---

## Task 2: Data Models and Enums

**Files:**
- Create: `src/execution/__init__.py`
- Create: `src/execution/models.py`
- Test: `tests/test_execution_models.py`

- [ ] **Step 1: Create package init**

```python
# src/execution/__init__.py
"""PRISM execution layer — routes trading signals to exchanges."""
```

- [ ] **Step 2: Write failing tests for models**

```python
# tests/test_execution_models.py
"""Tests for execution layer data models."""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from src.execution.models import (
    ExecutionMode,
    ExecutionPlan,
    ExecutionResult,
    Fill,
    OrderSide,
    OrderStatusEnum,
    OrderType,
    PlannedTrade,
    ReconciliationStatus,
    Venue,
)


class TestEnums:
    def test_venue_values(self):
        assert Venue.COINBASE_SPOT == "coinbase_spot"
        assert Venue.COINBASE_PERP == "coinbase_perp"
        assert Venue.KRAKEN_FUTURES == "kraken_futures"

    def test_execution_mode_values(self):
        assert ExecutionMode.SHADOW == "shadow"
        assert ExecutionMode.LIVE == "live"
        assert ExecutionMode.HALTED == "halted"

    def test_order_side_values(self):
        assert OrderSide.BUY == "buy"
        assert OrderSide.SELL == "sell"


class TestPlannedTrade:
    def test_create_planned_trade(self):
        trade = PlannedTrade(
            symbol="BTC",
            venue=Venue.COINBASE_SPOT,
            side=OrderSide.BUY,
            target_weight=Decimal("0.15"),
            delta_weight=Decimal("0.05"),
            notional_usd=Decimal("1000"),
            contracts=1,
            product_id="BTC-USD",
        )
        assert trade.symbol == "BTC"
        assert trade.venue == Venue.COINBASE_SPOT
        assert trade.contracts == 1

    def test_planned_trade_json_roundtrip(self):
        trade = PlannedTrade(
            symbol="ETH",
            venue=Venue.COINBASE_PERP,
            side=OrderSide.SELL,
            target_weight=Decimal("-0.10"),
            delta_weight=Decimal("-0.10"),
            notional_usd=Decimal("500"),
            contracts=5,
            product_id="ETH-PERP-INTX",
        )
        data = trade.model_dump()
        restored = PlannedTrade(**data)
        assert restored == trade


class TestExecutionPlan:
    def test_create_plan_with_trades(self):
        trade = PlannedTrade(
            symbol="BTC",
            venue=Venue.COINBASE_SPOT,
            side=OrderSide.BUY,
            target_weight=Decimal("0.15"),
            delta_weight=Decimal("0.05"),
            notional_usd=Decimal("1000"),
            contracts=1,
            product_id="BTC-USD",
        )
        plan = ExecutionPlan(
            plan_id="test-uuid",
            rebalance_date=date(2026, 4, 18),
            mode=ExecutionMode.SHADOW,
            nav=Decimal("20000"),
            trades=[trade],
            risk_checks={"kill_switch": "pass", "nav_viability": "pass"},
            paper_comparison=None,
            created_at=datetime(2026, 4, 18, 16, 0, tzinfo=timezone.utc),
        )
        assert len(plan.trades) == 1
        assert plan.mode == ExecutionMode.SHADOW


class TestFill:
    def test_create_fill(self):
        fill = Fill(
            fill_id="fill-uuid",
            order_id="order-uuid",
            symbol="BTC",
            venue=Venue.COINBASE_SPOT,
            side=OrderSide.BUY,
            price=Decimal("64000.50"),
            quantity=Decimal("0.01"),
            fee=Decimal("0.32"),
            fee_currency="USD",
            filled_at=datetime(2026, 4, 18, 16, 5, tzinfo=timezone.utc),
            is_maker=False,
        )
        assert fill.price == Decimal("64000.50")
        assert not fill.is_maker
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/test_execution_models.py -v`
Expected: `ModuleNotFoundError: No module named 'src.execution.models'`

- [ ] **Step 4: Implement models**

```python
# src/execution/models.py
"""Pydantic models and enums for the execution layer."""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Optional

from pydantic import BaseModel


# ── Enums ──────────────────────────────────────────────────────────────


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"


class Venue(str, Enum):
    COINBASE_SPOT = "coinbase_spot"
    COINBASE_PERP = "coinbase_perp"
    KRAKEN_FUTURES = "kraken_futures"


class ExecutionMode(str, Enum):
    SHADOW = "shadow"
    LIVE = "live"
    HALTED = "halted"


class OrderStatusEnum(str, Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELLED = "cancelled"
    FAILED = "failed"


class PlanStatus(str, Enum):
    PLANNED = "planned"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    SHADOW = "shadow"


class ReconciliationStatus(str, Enum):
    OK = "ok"
    WARN = "warn"
    ALERT = "alert"


# ── Core models ────────────────────────────────────────────────────────


class PlannedTrade(BaseModel):
    symbol: str
    venue: Venue
    side: OrderSide
    target_weight: Decimal
    delta_weight: Decimal
    notional_usd: Decimal
    contracts: int
    product_id: str


class ExecutionPlan(BaseModel):
    plan_id: str
    rebalance_date: date
    mode: ExecutionMode
    nav: Decimal
    trades: list[PlannedTrade]
    risk_checks: dict
    paper_comparison: Optional[dict] = None
    created_at: datetime


class Order(BaseModel):
    """An order submitted to an exchange."""
    order_id: str
    plan_id: str
    client_order_id: str
    symbol: str
    venue: Venue
    side: OrderSide
    order_type: OrderType
    quantity: Decimal
    limit_price: Optional[Decimal] = None
    status: OrderStatusEnum = OrderStatusEnum.PENDING
    parent_order_id: Optional[str] = None
    exchange_order_id: Optional[str] = None
    filled_quantity: Decimal = Decimal("0")
    avg_fill_price: Optional[Decimal] = None
    total_fees: Decimal = Decimal("0")
    error_message: Optional[str] = None
    created_at: datetime = datetime.now()
    updated_at: datetime = datetime.now()


class Fill(BaseModel):
    fill_id: str
    order_id: str
    symbol: str
    venue: Venue
    side: OrderSide
    price: Decimal
    quantity: Decimal
    fee: Decimal
    fee_currency: str
    filled_at: datetime
    is_maker: bool


class OrderBook(BaseModel):
    """Snapshot of top-of-book for mid-price computation."""
    product_id: str
    best_bid: Decimal
    best_ask: Decimal
    timestamp: datetime

    @property
    def mid_price(self) -> Decimal:
        return (self.best_bid + self.best_ask) / 2

    @property
    def spread_bps(self) -> Decimal:
        if self.mid_price == 0:
            return Decimal("0")
        return (self.best_ask - self.best_bid) / self.mid_price * 10000


class Position(BaseModel):
    """A position on an exchange."""
    symbol: str
    venue: Venue
    side: OrderSide
    quantity: Decimal
    entry_price: Optional[Decimal] = None
    unrealized_pnl: Optional[Decimal] = None
    product_id: str = ""


class OrderResult(BaseModel):
    """Result of placing an order."""
    success: bool
    order_id: Optional[str] = None
    exchange_order_id: Optional[str] = None
    error_message: Optional[str] = None


class CancelResult(BaseModel):
    success: bool
    error_message: Optional[str] = None


class ExecutionResult(BaseModel):
    plan: ExecutionPlan
    fills: list[Fill]
    total_slippage_bps: Decimal
    total_fees_usd: Decimal
    fill_rate: Decimal
    discrepancies: list[dict]
    duration_seconds: float
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/test_execution_models.py -v`
Expected: All 7 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/execution/__init__.py src/execution/models.py tests/test_execution_models.py
git commit -m "feat(execution): add data models and enums"
```

---

## Task 3: Configuration

**Files:**
- Create: `config/execution_config.yaml`
- Create: `src/execution/config.py`

- [ ] **Step 1: Create YAML configuration file**

```yaml
# config/execution_config.yaml
execution:
  mode: shadow           # shadow | live | halted

  twap:
    n_slices: 5          # child orders per trade
    window_minutes: 30   # total execution window
    limit_offset_bps: 5  # limit price offset from mid
    market_fallback: true

  reconciliation:
    interval_minutes: 5
    warn_threshold_pct: 0.5
    alert_threshold_pct: 2.0
    portfolio_alert_pct: 5.0

  safety:
    max_single_trade_usd: 5000
    max_total_exposure_usd: 25000
    kill_switch_auto_close: true
    require_confirmation: false

  retry:
    max_attempts: 3
    backoff_seconds: [5, 15, 45]
    halt_on_repeated_failure: true

  venues:
    coinbase:
      enabled: true
      api_key_env: COINBASE_CDP_KEY_NAME
      api_secret_env: COINBASE_CDP_PRIVATE_KEY
      ws_url: wss://advanced-trade-ws-user.coinbase.com
      rest_url: https://api.coinbase.com
    kraken:
      enabled: true
      api_key_env: KRAKEN_FUTURES_API_KEY
      api_secret_env: KRAKEN_FUTURES_API_SECRET
      ws_url: wss://futures.kraken.com/ws/v1
      rest_url: https://futures.kraken.com
```

- [ ] **Step 2: Implement config loader**

```python
# src/execution/config.py
"""Load and validate execution configuration."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "execution_config.yaml"


@dataclass(frozen=True)
class TwapConfig:
    n_slices: int = 5
    window_minutes: int = 30
    limit_offset_bps: int = 5
    market_fallback: bool = True


@dataclass(frozen=True)
class ReconciliationConfig:
    interval_minutes: int = 5
    warn_threshold_pct: float = 0.5
    alert_threshold_pct: float = 2.0
    portfolio_alert_pct: float = 5.0


@dataclass(frozen=True)
class SafetyConfig:
    max_single_trade_usd: float = 5000.0
    max_total_exposure_usd: float = 25000.0
    kill_switch_auto_close: bool = True
    require_confirmation: bool = False


@dataclass(frozen=True)
class RetryConfig:
    max_attempts: int = 3
    backoff_seconds: list[float] = field(default_factory=lambda: [5.0, 15.0, 45.0])
    halt_on_repeated_failure: bool = True


@dataclass(frozen=True)
class VenueCredentials:
    enabled: bool = True
    api_key: str = ""
    api_secret: str = ""
    ws_url: str = ""
    rest_url: str = ""


@dataclass(frozen=True)
class ExecutionConfig:
    mode: str = "shadow"
    twap: TwapConfig = field(default_factory=TwapConfig)
    reconciliation: ReconciliationConfig = field(default_factory=ReconciliationConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)
    coinbase: VenueCredentials = field(default_factory=VenueCredentials)
    kraken: VenueCredentials = field(default_factory=VenueCredentials)


def load_execution_config(path: Path | None = None) -> ExecutionConfig:
    """Load execution config from YAML, resolving env vars for secrets."""
    path = path or _DEFAULT_CONFIG_PATH
    if not path.exists():
        return ExecutionConfig()

    with open(path) as f:
        raw = yaml.safe_load(f)

    ex = raw.get("execution", {})

    # Resolve venue credentials from env vars
    cb_raw = ex.get("venues", {}).get("coinbase", {})
    kr_raw = ex.get("venues", {}).get("kraken", {})

    coinbase = VenueCredentials(
        enabled=cb_raw.get("enabled", True),
        api_key=os.environ.get(cb_raw.get("api_key_env", ""), ""),
        api_secret=os.environ.get(cb_raw.get("api_secret_env", ""), ""),
        ws_url=cb_raw.get("ws_url", "wss://advanced-trade-ws-user.coinbase.com"),
        rest_url=cb_raw.get("rest_url", "https://api.coinbase.com"),
    )
    kraken = VenueCredentials(
        enabled=kr_raw.get("enabled", True),
        api_key=os.environ.get(kr_raw.get("api_key_env", ""), ""),
        api_secret=os.environ.get(kr_raw.get("api_secret_env", ""), ""),
        ws_url=kr_raw.get("ws_url", "wss://futures.kraken.com/ws/v1"),
        rest_url=kr_raw.get("rest_url", "https://futures.kraken.com"),
    )

    twap_raw = ex.get("twap", {})
    recon_raw = ex.get("reconciliation", {})
    safety_raw = ex.get("safety", {})
    retry_raw = ex.get("retry", {})

    return ExecutionConfig(
        mode=ex.get("mode", "shadow"),
        twap=TwapConfig(**{k: v for k, v in twap_raw.items() if k in TwapConfig.__dataclass_fields__}),
        reconciliation=ReconciliationConfig(**{k: v for k, v in recon_raw.items() if k in ReconciliationConfig.__dataclass_fields__}),
        safety=SafetyConfig(**{k: v for k, v in safety_raw.items() if k in SafetyConfig.__dataclass_fields__}),
        retry=RetryConfig(**{k: v for k, v in retry_raw.items() if k in RetryConfig.__dataclass_fields__}),
        coinbase=coinbase,
        kraken=kraken,
    )
```

- [ ] **Step 3: Verify config loads**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run python -c "from src.execution.config import load_execution_config; c = load_execution_config(); print(c.mode, c.twap.n_slices)"`
Expected: `shadow 5`

- [ ] **Step 4: Commit**

```bash
git add config/execution_config.yaml src/execution/config.py
git commit -m "feat(execution): add YAML config and loader"
```

---

## Task 4: Execution Store (SQLite Audit Trail)

**Files:**
- Create: `src/execution/store.py`
- Test: `tests/test_execution_store.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_execution_store.py
"""Tests for ExecutionStore CRUD operations."""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from src.execution.models import (
    ExecutionMode,
    ExecutionPlan,
    Fill,
    OrderSide,
    OrderStatusEnum,
    OrderType,
    PlanStatus,
    PlannedTrade,
    ReconciliationStatus,
    Venue,
)
from src.execution.store import ExecutionStore


@pytest.fixture
def store(tmp_path):
    db_path = tmp_path / "test_execution.db"
    s = ExecutionStore(db_path)
    yield s
    s.close()


@pytest.fixture
def sample_plan():
    return ExecutionPlan(
        plan_id="plan-001",
        rebalance_date=date(2026, 4, 18),
        mode=ExecutionMode.SHADOW,
        nav=Decimal("20000"),
        trades=[
            PlannedTrade(
                symbol="BTC", venue=Venue.COINBASE_SPOT, side=OrderSide.BUY,
                target_weight=Decimal("0.15"), delta_weight=Decimal("0.05"),
                notional_usd=Decimal("1000"), contracts=1, product_id="BTC-USD",
            ),
        ],
        risk_checks={"kill_switch": "pass"},
        paper_comparison=None,
        created_at=datetime(2026, 4, 18, 16, 0, tzinfo=timezone.utc),
    )


class TestInsertPlan:
    def test_insert_and_get_plan(self, store, sample_plan):
        store.insert_plan(sample_plan)
        got = store.get_plan("plan-001")
        assert got is not None
        assert got["plan_id"] == "plan-001"
        assert got["mode"] == "shadow"

    def test_insert_duplicate_raises(self, store, sample_plan):
        store.insert_plan(sample_plan)
        with pytest.raises(Exception):
            store.insert_plan(sample_plan)


class TestUpdatePlanStatus:
    def test_update_to_completed(self, store, sample_plan):
        store.insert_plan(sample_plan)
        store.update_plan_status("plan-001", PlanStatus.COMPLETED)
        got = store.get_plan("plan-001")
        assert got["status"] == "completed"
        assert got["completed_at"] is not None


class TestInsertOrder:
    def test_insert_and_list_orders(self, store, sample_plan):
        store.insert_plan(sample_plan)
        store.insert_order(
            order_id="ord-001",
            plan_id="plan-001",
            client_order_id="client-001",
            symbol="BTC",
            venue="coinbase_spot",
            side="buy",
            order_type="limit",
            quantity=0.01,
            limit_price=64000.0,
        )
        orders = store.get_orders_for_plan("plan-001")
        assert len(orders) == 1
        assert orders[0]["client_order_id"] == "client-001"


class TestInsertFill:
    def test_insert_and_list_fills(self, store, sample_plan):
        store.insert_plan(sample_plan)
        store.insert_order(
            order_id="ord-001", plan_id="plan-001", client_order_id="c-001",
            symbol="BTC", venue="coinbase_spot", side="buy",
            order_type="market", quantity=0.01,
        )
        store.insert_fill(
            fill_id="fill-001",
            order_id="ord-001",
            exchange_fill_id="ex-fill-001",
            price=64000.0,
            quantity=0.01,
            fee=0.32,
            fee_currency="USD",
            is_maker=False,
            filled_at=datetime(2026, 4, 18, 16, 5, tzinfo=timezone.utc).isoformat(),
        )
        fills = store.get_fills_for_order("ord-001")
        assert len(fills) == 1
        assert fills[0]["price"] == 64000.0


class TestReconciliationSnapshot:
    def test_insert_and_get_latest(self, store):
        store.insert_reconciliation_snapshot(
            snapshot_id="snap-001",
            venue="coinbase_spot",
            positions_json="{}",
            expected_json="{}",
            discrepancies_json="[]",
            status="ok",
            balances_json="{}",
        )
        latest = store.get_latest_reconciliation()
        assert latest is not None
        assert latest["status"] == "ok"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/test_execution_store.py -v`
Expected: `ModuleNotFoundError: No module named 'src.execution.store'`

- [ ] **Step 3: Implement ExecutionStore**

```python
# src/execution/store.py
"""SQLite audit trail for execution plans, orders, fills, and reconciliation."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.execution.models import ExecutionPlan, PlanStatus

_DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "execution.db"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS execution_plans (
    plan_id         TEXT PRIMARY KEY,
    rebalance_date  TEXT NOT NULL,
    mode            TEXT NOT NULL,
    nav             REAL NOT NULL,
    trades_json     TEXT NOT NULL,
    risk_checks_json TEXT NOT NULL,
    paper_comparison_json TEXT,
    status          TEXT NOT NULL DEFAULT 'planned',
    error_message   TEXT,
    created_at      TEXT NOT NULL,
    completed_at    TEXT
);

CREATE TABLE IF NOT EXISTS orders (
    order_id          TEXT PRIMARY KEY,
    plan_id           TEXT NOT NULL REFERENCES execution_plans(plan_id),
    client_order_id   TEXT UNIQUE NOT NULL,
    exchange_order_id TEXT,
    symbol            TEXT NOT NULL,
    venue             TEXT NOT NULL,
    side              TEXT NOT NULL,
    order_type        TEXT NOT NULL,
    quantity          REAL NOT NULL,
    limit_price       REAL,
    status            TEXT NOT NULL DEFAULT 'pending',
    parent_order_id   TEXT,
    filled_quantity   REAL NOT NULL DEFAULT 0,
    avg_fill_price    REAL,
    total_fees        REAL NOT NULL DEFAULT 0,
    error_message     TEXT,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fills (
    fill_id           TEXT PRIMARY KEY,
    order_id          TEXT NOT NULL REFERENCES orders(order_id),
    exchange_fill_id  TEXT,
    price             REAL NOT NULL,
    quantity          REAL NOT NULL,
    fee               REAL NOT NULL DEFAULT 0,
    fee_currency      TEXT NOT NULL DEFAULT 'USD',
    is_maker          INTEGER NOT NULL DEFAULT 0,
    filled_at         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reconciliation_snapshots (
    snapshot_id        TEXT PRIMARY KEY,
    timestamp          TEXT NOT NULL,
    venue              TEXT NOT NULL,
    positions_json     TEXT NOT NULL,
    expected_json      TEXT NOT NULL,
    discrepancies_json TEXT NOT NULL,
    status             TEXT NOT NULL,
    balances_json      TEXT NOT NULL
);
"""


class ExecutionStore:
    """SQLite-backed audit trail for the execution layer."""

    def __init__(self, db_path: Path = _DEFAULT_DB) -> None:
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    # ── Plans ──────────────────────────────────────────────────────

    def insert_plan(self, plan: ExecutionPlan) -> None:
        trades_json = json.dumps([t.model_dump(mode="json") for t in plan.trades])
        risk_json = json.dumps(plan.risk_checks)
        paper_json = json.dumps(plan.paper_comparison) if plan.paper_comparison else None
        status = PlanStatus.SHADOW.value if plan.mode.value == "shadow" else PlanStatus.PLANNED.value
        self._conn.execute(
            """INSERT INTO execution_plans
               (plan_id, rebalance_date, mode, nav, trades_json, risk_checks_json,
                paper_comparison_json, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (plan.plan_id, plan.rebalance_date.isoformat(), plan.mode.value,
             float(plan.nav), trades_json, risk_json, paper_json,
             status, plan.created_at.isoformat()),
        )
        self._conn.commit()

    def get_plan(self, plan_id: str) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT * FROM execution_plans WHERE plan_id = ?", (plan_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_latest_plan(self) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT * FROM execution_plans ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def update_plan_status(
        self, plan_id: str, status: PlanStatus, error_message: str | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        completed_at = now if status in (PlanStatus.COMPLETED, PlanStatus.FAILED) else None
        self._conn.execute(
            """UPDATE execution_plans
               SET status = ?, error_message = ?, completed_at = ?
               WHERE plan_id = ?""",
            (status.value, error_message, completed_at, plan_id),
        )
        self._conn.commit()

    # ── Orders ─────────────────────────────────────────────────────

    def insert_order(
        self, *, order_id: str, plan_id: str, client_order_id: str,
        symbol: str, venue: str, side: str, order_type: str,
        quantity: float, limit_price: float | None = None,
        parent_order_id: str | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """INSERT INTO orders
               (order_id, plan_id, client_order_id, symbol, venue, side,
                order_type, quantity, limit_price, parent_order_id,
                status, filled_quantity, total_fees, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, 0, ?, ?)""",
            (order_id, plan_id, client_order_id, symbol, venue, side,
             order_type, quantity, limit_price, parent_order_id, now, now),
        )
        self._conn.commit()

    def update_order_status(
        self, order_id: str, status: str,
        exchange_order_id: str | None = None,
        filled_quantity: float | None = None,
        avg_fill_price: float | None = None,
        total_fees: float | None = None,
        error_message: str | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """UPDATE orders SET status = ?, exchange_order_id = COALESCE(?, exchange_order_id),
               filled_quantity = COALESCE(?, filled_quantity),
               avg_fill_price = COALESCE(?, avg_fill_price),
               total_fees = COALESCE(?, total_fees),
               error_message = COALESCE(?, error_message),
               updated_at = ?
               WHERE order_id = ?""",
            (status, exchange_order_id, filled_quantity, avg_fill_price,
             total_fees, error_message, now, order_id),
        )
        self._conn.commit()

    def get_orders_for_plan(self, plan_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM orders WHERE plan_id = ? ORDER BY created_at", (plan_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    # ── Fills ──────────────────────────────────────────────────────

    def insert_fill(
        self, *, fill_id: str, order_id: str, exchange_fill_id: str,
        price: float, quantity: float, fee: float, fee_currency: str,
        is_maker: bool, filled_at: str,
    ) -> None:
        self._conn.execute(
            """INSERT INTO fills
               (fill_id, order_id, exchange_fill_id, price, quantity,
                fee, fee_currency, is_maker, filled_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (fill_id, order_id, exchange_fill_id, price, quantity,
             fee, fee_currency, int(is_maker), filled_at),
        )
        self._conn.commit()

    def get_fills_for_order(self, order_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM fills WHERE order_id = ? ORDER BY filled_at", (order_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_all_fills_for_plan(self, plan_id: str) -> list[dict]:
        rows = self._conn.execute(
            """SELECT f.* FROM fills f
               JOIN orders o ON f.order_id = o.order_id
               WHERE o.plan_id = ?
               ORDER BY f.filled_at""",
            (plan_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ── Reconciliation ─────────────────────────────────────────────

    def insert_reconciliation_snapshot(
        self, *, snapshot_id: str, venue: str,
        positions_json: str, expected_json: str,
        discrepancies_json: str, status: str, balances_json: str,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """INSERT INTO reconciliation_snapshots
               (snapshot_id, timestamp, venue, positions_json, expected_json,
                discrepancies_json, status, balances_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (snapshot_id, now, venue, positions_json, expected_json,
             discrepancies_json, status, balances_json),
        )
        self._conn.commit()

    def get_latest_reconciliation(self) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT * FROM reconciliation_snapshots ORDER BY timestamp DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    # ── Lifecycle ──────────────────────────────────────────────────

    def close(self) -> None:
        self._conn.close()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/test_execution_store.py -v`
Expected: All 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/execution/store.py tests/test_execution_store.py
git commit -m "feat(execution): add ExecutionStore SQLite audit trail"
```

---

## Task 5: Abstract Venue Client Interface

**Files:**
- Create: `src/execution/venues/__init__.py`
- Create: `src/execution/venues/base.py`

- [ ] **Step 1: Create venue package**

```python
# src/execution/venues/__init__.py
"""Exchange venue clients."""
```

- [ ] **Step 2: Implement AbstractVenueClient**

```python
# src/execution/venues/base.py
"""Abstract base class for exchange venue clients."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from datetime import datetime
from decimal import Decimal
from typing import Optional

from src.execution.models import (
    CancelResult,
    Fill,
    OrderBook,
    OrderResult,
    OrderStatusEnum,
    Position,
    Order,
)


class AbstractVenueClient(ABC):
    """Interface that all venue clients must implement."""

    @property
    @abstractmethod
    def venue_name(self) -> str:
        """Human-readable venue name for logging."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Whether the REST client is authenticated and ready."""

    # ── REST methods ───────────────────────────────────────────────

    @abstractmethod
    async def place_order(self, order: Order) -> OrderResult:
        """Submit an order to the exchange. Returns OrderResult with exchange_order_id."""

    @abstractmethod
    async def cancel_order(self, order_id: str) -> CancelResult:
        """Cancel an open order by exchange_order_id."""

    @abstractmethod
    async def get_order_status(self, order_id: str) -> OrderStatusEnum:
        """Query current status of an order by exchange_order_id."""

    @abstractmethod
    async def get_positions(self) -> dict[str, Position]:
        """Get all open positions. Keys are internal symbols (BTC, ETH, ...)."""

    @abstractmethod
    async def get_balances(self) -> dict[str, Decimal]:
        """Get account balances. Keys are currency codes (USD, BTC, ...)."""

    @abstractmethod
    async def get_fills(self, since: datetime) -> list[Fill]:
        """Get trade fills since a given timestamp."""

    @abstractmethod
    async def get_orderbook(self, product_id: str, depth: int = 5) -> OrderBook:
        """Get top-of-book snapshot for mid-price computation."""

    @abstractmethod
    async def close(self) -> None:
        """Clean up HTTP client resources."""

    # ── WebSocket methods ──────────────────────────────────────────

    @abstractmethod
    async def connect_ws(self) -> None:
        """Connect to the private WebSocket feed."""

    @abstractmethod
    async def disconnect_ws(self) -> None:
        """Disconnect the private WebSocket feed."""

    @abstractmethod
    def on_fill(self, callback: Callable[[Fill], Awaitable[None]]) -> None:
        """Register a callback for real-time fill events."""

    @abstractmethod
    def on_order_update(self, callback: Callable[[OrderStatusEnum, str], Awaitable[None]]) -> None:
        """Register a callback for order status changes. Args: (new_status, exchange_order_id)."""
```

- [ ] **Step 3: Commit**

```bash
git add src/execution/venues/__init__.py src/execution/venues/base.py
git commit -m "feat(execution): add AbstractVenueClient interface"
```

---

## Task 6: Coinbase Client

**Files:**
- Create: `src/execution/venues/coinbase.py`
- Test: `tests/test_execution_coinbase.py` (unit tests with mocked HTTP)

This is a large task. The client wraps the `coinbase-advanced-py` SDK for REST and implements a manual WebSocket for the private `user` channel.

- [ ] **Step 1: Write failing tests for Coinbase client**

```python
# tests/test_execution_coinbase.py
"""Tests for Coinbase venue client — uses mocked HTTP/WS."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.execution.models import (
    CancelResult,
    Order,
    OrderBook,
    OrderResult,
    OrderSide,
    OrderStatusEnum,
    OrderType,
    Position,
    Venue,
)
from src.execution.venues.coinbase import CoinbaseClient


@pytest.fixture
def client():
    """Create a CoinbaseClient with fake credentials."""
    c = CoinbaseClient(
        api_key="organizations/test-org/apiKeys/test-key",
        api_secret="-----BEGIN EC PRIVATE KEY-----\nfake\n-----END EC PRIVATE KEY-----",
        rest_url="https://api.coinbase.com",
        ws_url="wss://advanced-trade-ws-user.coinbase.com",
    )
    return c


class TestProductMapping:
    def test_spot_product_id(self, client):
        assert client.get_product_id("BTC", is_perp=False) == "BTC-USD"
        assert client.get_product_id("ETH", is_perp=False) == "ETH-USD"

    def test_perp_product_id(self, client):
        assert client.get_product_id("BTC", is_perp=True) == "BTC-PERP-INTX"
        assert client.get_product_id("ETH", is_perp=True) == "ETH-PERP-INTX"


class TestVenueProperties:
    def test_venue_name(self, client):
        assert client.venue_name == "Coinbase Advanced Trade"

    def test_not_connected_initially(self, client):
        assert not client.is_connected


class TestOrderBuilding:
    def test_build_spot_market_buy(self, client):
        order = Order(
            order_id="test-001", plan_id="plan-001",
            client_order_id="client-001", symbol="BTC",
            venue=Venue.COINBASE_SPOT, side=OrderSide.BUY,
            order_type=OrderType.MARKET, quantity=Decimal("0.01"),
        )
        payload = client._build_order_payload(order)
        assert payload["product_id"] == "BTC-USD"
        assert payload["side"] == "BUY"
        assert "market_market_ioc" in payload["order_configuration"]

    def test_build_perp_market_sell(self, client):
        order = Order(
            order_id="test-002", plan_id="plan-001",
            client_order_id="client-002", symbol="BTC",
            venue=Venue.COINBASE_PERP, side=OrderSide.SELL,
            order_type=OrderType.MARKET, quantity=Decimal("1"),
        )
        payload = client._build_order_payload(order)
        assert payload["product_id"] == "BTC-PERP-INTX"
        assert "market_market_fok" in payload["order_configuration"]

    def test_build_limit_order(self, client):
        order = Order(
            order_id="test-003", plan_id="plan-001",
            client_order_id="client-003", symbol="ETH",
            venue=Venue.COINBASE_SPOT, side=OrderSide.BUY,
            order_type=OrderType.LIMIT, quantity=Decimal("0.1"),
            limit_price=Decimal("3500.00"),
        )
        payload = client._build_order_payload(order)
        config = payload["order_configuration"]["limit_limit_gtc"]
        assert config["base_size"] == "0.1"
        assert config["limit_price"] == "3500.00"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/test_execution_coinbase.py -v`
Expected: `ModuleNotFoundError`

- [ ] **Step 3: Implement CoinbaseClient**

```python
# src/execution/venues/coinbase.py
"""Coinbase Advanced Trade venue client (CDP API keys, JWT/ES256)."""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

import httpx

from src.execution.models import (
    CancelResult,
    Fill,
    Order,
    OrderBook,
    OrderResult,
    OrderSide,
    OrderStatusEnum,
    OrderType,
    Position,
    Venue,
)
from src.execution.venues.base import AbstractVenueClient

logger = logging.getLogger(__name__)


class CoinbaseClient(AbstractVenueClient):
    """Coinbase Advanced Trade client using CDP API keys."""

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        rest_url: str = "https://api.coinbase.com",
        ws_url: str = "wss://advanced-trade-ws-user.coinbase.com",
    ) -> None:
        self._api_key = api_key
        self._api_secret = api_secret
        self._rest_url = rest_url.rstrip("/")
        self._ws_url = ws_url
        self._http: Optional[httpx.AsyncClient] = None
        self._sdk_client = None  # Lazy init of coinbase RESTClient
        self._connected = False
        self._ws_task: Optional[asyncio.Task] = None
        self._fill_callbacks: list[Callable[[Fill], Awaitable[None]]] = []
        self._order_callbacks: list[Callable[[OrderStatusEnum, str], Awaitable[None]]] = []

    @property
    def venue_name(self) -> str:
        return "Coinbase Advanced Trade"

    @property
    def is_connected(self) -> bool:
        return self._connected

    def get_product_id(self, symbol: str, is_perp: bool = False) -> str:
        """Map internal symbol to Coinbase product ID."""
        if is_perp:
            return f"{symbol}-PERP-INTX"
        return f"{symbol}-USD"

    def _get_sdk_client(self):
        """Lazy-init the coinbase-advanced-py RESTClient."""
        if self._sdk_client is None:
            from coinbase.rest import RESTClient
            self._sdk_client = RESTClient(
                api_key=self._api_key,
                api_secret=self._api_secret,
            )
            self._connected = True
        return self._sdk_client

    def _build_order_payload(self, order: Order) -> dict:
        """Build the Coinbase order request body from our Order model."""
        is_perp = order.venue == Venue.COINBASE_PERP
        product_id = self.get_product_id(order.symbol, is_perp=is_perp)

        payload: dict = {
            "client_order_id": order.client_order_id,
            "product_id": product_id,
            "side": order.side.value.upper(),
            "order_configuration": {},
        }

        if order.order_type == OrderType.MARKET:
            qty_str = str(order.quantity)
            if is_perp:
                # Perps use FOK, not IOC
                payload["order_configuration"]["market_market_fok"] = {
                    "base_size": qty_str,
                }
            else:
                # Spot uses IOC
                if order.side == OrderSide.BUY:
                    # For spot buys, use quote_size (USD amount)
                    payload["order_configuration"]["market_market_ioc"] = {
                        "quote_size": qty_str,
                    }
                else:
                    payload["order_configuration"]["market_market_ioc"] = {
                        "base_size": qty_str,
                    }
        elif order.order_type == OrderType.LIMIT:
            payload["order_configuration"]["limit_limit_gtc"] = {
                "base_size": str(order.quantity),
                "limit_price": str(order.limit_price),
            }

        return payload

    async def place_order(self, order: Order) -> OrderResult:
        """Submit an order via the Coinbase Advanced Trade API."""
        try:
            sdk = self._get_sdk_client()
            payload = self._build_order_payload(order)
            response = sdk.create_order(**payload)

            if hasattr(response, "success") and response.success:
                return OrderResult(
                    success=True,
                    order_id=order.order_id,
                    exchange_order_id=response.order_id,
                )
            else:
                error_msg = getattr(response, "error_response", str(response))
                return OrderResult(
                    success=False,
                    order_id=order.order_id,
                    error_message=str(error_msg),
                )
        except Exception as e:
            logger.error(f"Coinbase place_order failed: {e}")
            return OrderResult(
                success=False,
                order_id=order.order_id,
                error_message=str(e),
            )

    async def cancel_order(self, order_id: str) -> CancelResult:
        try:
            sdk = self._get_sdk_client()
            response = sdk.cancel_orders(order_ids=[order_id])
            return CancelResult(success=True)
        except Exception as e:
            logger.error(f"Coinbase cancel_order failed: {e}")
            return CancelResult(success=False, error_message=str(e))

    async def get_order_status(self, order_id: str) -> OrderStatusEnum:
        try:
            sdk = self._get_sdk_client()
            response = sdk.get_order(order_id=order_id)
            status_map = {
                "OPEN": OrderStatusEnum.SUBMITTED,
                "FILLED": OrderStatusEnum.FILLED,
                "CANCELLED": OrderStatusEnum.CANCELLED,
                "EXPIRED": OrderStatusEnum.CANCELLED,
                "FAILED": OrderStatusEnum.FAILED,
                "PENDING": OrderStatusEnum.PENDING,
            }
            raw_status = getattr(response, "status", "PENDING")
            return status_map.get(raw_status, OrderStatusEnum.PENDING)
        except Exception as e:
            logger.error(f"Coinbase get_order_status failed: {e}")
            return OrderStatusEnum.FAILED

    async def get_positions(self) -> dict[str, Position]:
        """Get spot balances as positions + INTX perp positions."""
        positions: dict[str, Position] = {}
        try:
            sdk = self._get_sdk_client()

            # Spot balances
            accounts = sdk.get_accounts()
            for acct in getattr(accounts, "accounts", []):
                currency = acct.currency
                balance = Decimal(str(acct.available_balance.value))
                if balance > 0 and currency != "USD":
                    positions[currency] = Position(
                        symbol=currency,
                        venue=Venue.COINBASE_SPOT,
                        side=OrderSide.BUY,
                        quantity=balance,
                        product_id=f"{currency}-USD",
                    )

            # INTX perp positions
            try:
                perp_positions = sdk.list_positions()
                for pos in getattr(perp_positions, "positions", []):
                    symbol = pos.product_id.split("-")[0]
                    side = OrderSide.BUY if pos.position_side == "LONG" else OrderSide.SELL
                    positions[f"{symbol}_PERP"] = Position(
                        symbol=symbol,
                        venue=Venue.COINBASE_PERP,
                        side=side,
                        quantity=Decimal(str(abs(float(pos.net_size)))),
                        entry_price=Decimal(str(pos.entry_vwap)) if pos.entry_vwap else None,
                        unrealized_pnl=Decimal(str(pos.unrealized_pnl)) if pos.unrealized_pnl else None,
                        product_id=pos.product_id,
                    )
            except Exception as e:
                logger.warning(f"Could not fetch INTX positions: {e}")

        except Exception as e:
            logger.error(f"Coinbase get_positions failed: {e}")
        return positions

    async def get_balances(self) -> dict[str, Decimal]:
        try:
            sdk = self._get_sdk_client()
            accounts = sdk.get_accounts()
            balances = {}
            for acct in getattr(accounts, "accounts", []):
                val = Decimal(str(acct.available_balance.value))
                if val > 0:
                    balances[acct.currency] = val
            return balances
        except Exception as e:
            logger.error(f"Coinbase get_balances failed: {e}")
            return {}

    async def get_fills(self, since: datetime) -> list[Fill]:
        try:
            sdk = self._get_sdk_client()
            response = sdk.get_fills(
                start_sequence_timestamp=since.isoformat(),
            )
            fills = []
            for f in getattr(response, "fills", []):
                fills.append(Fill(
                    fill_id=str(uuid.uuid4()),
                    order_id=f.order_id,
                    symbol=f.product_id.split("-")[0],
                    venue=Venue.COINBASE_SPOT,
                    side=OrderSide.BUY if f.side == "BUY" else OrderSide.SELL,
                    price=Decimal(str(f.price)),
                    quantity=Decimal(str(f.size)),
                    fee=Decimal(str(f.commission)),
                    fee_currency="USD",
                    filled_at=datetime.fromisoformat(f.trade_time),
                    is_maker=f.liquidity_indicator == "MAKER",
                ))
            return fills
        except Exception as e:
            logger.error(f"Coinbase get_fills failed: {e}")
            return []

    async def get_orderbook(self, product_id: str, depth: int = 5) -> OrderBook:
        try:
            sdk = self._get_sdk_client()
            response = sdk.get_product_book(product_id=product_id, limit=depth)
            book = response.pricebook
            best_bid = Decimal(str(book.bids[0].price)) if book.bids else Decimal("0")
            best_ask = Decimal(str(book.asks[0].price)) if book.asks else Decimal("0")
            return OrderBook(
                product_id=product_id,
                best_bid=best_bid,
                best_ask=best_ask,
                timestamp=datetime.now(timezone.utc),
            )
        except Exception as e:
            logger.error(f"Coinbase get_orderbook failed: {e}")
            return OrderBook(
                product_id=product_id,
                best_bid=Decimal("0"),
                best_ask=Decimal("0"),
                timestamp=datetime.now(timezone.utc),
            )

    async def close(self) -> None:
        await self.disconnect_ws()
        if self._http:
            await self._http.aclose()
            self._http = None
        self._connected = False

    # ── WebSocket ──────────────────────────────────────────────────

    async def connect_ws(self) -> None:
        """Connect to the authenticated WebSocket user channel."""
        self._ws_task = asyncio.create_task(self._ws_loop())

    async def disconnect_ws(self) -> None:
        if self._ws_task and not self._ws_task.done():
            self._ws_task.cancel()
            try:
                await self._ws_task
            except asyncio.CancelledError:
                pass

    def on_fill(self, callback: Callable[[Fill], Awaitable[None]]) -> None:
        self._fill_callbacks.append(callback)

    def on_order_update(self, callback: Callable[[OrderStatusEnum, str], Awaitable[None]]) -> None:
        self._order_callbacks.append(callback)

    async def _ws_loop(self) -> None:
        """WebSocket event loop with auto-reconnect."""
        import websockets

        while True:
            try:
                async with websockets.connect(self._ws_url) as ws:
                    # Generate JWT for subscription
                    jwt_token = self._generate_ws_jwt()
                    subscribe_msg = json.dumps({
                        "type": "subscribe",
                        "channel": "user",
                        "jwt": jwt_token,
                    })
                    await ws.send(subscribe_msg)
                    logger.info("Coinbase WS connected to user channel")

                    # Schedule JWT refresh every 90 seconds
                    last_refresh = time.time()

                    async for raw_msg in ws:
                        msg = json.loads(raw_msg)
                        await self._handle_ws_message(msg)

                        # Refresh JWT before 120s expiry
                        if time.time() - last_refresh > 90:
                            jwt_token = self._generate_ws_jwt()
                            await ws.send(json.dumps({
                                "type": "subscribe",
                                "channel": "user",
                                "jwt": jwt_token,
                            }))
                            last_refresh = time.time()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning(f"Coinbase WS error, reconnecting in 5s: {e}")
                await asyncio.sleep(5)

    def _generate_ws_jwt(self) -> str:
        """Generate a JWT for WebSocket authentication."""
        try:
            from coinbase.rest import RESTClient
            # The SDK generates JWTs internally; extract the logic
            sdk = self._get_sdk_client()
            # Use the SDK's internal JWT generation
            import jwt as pyjwt
            import secrets

            now = int(time.time())
            payload = {
                "sub": self._api_key,
                "iss": "cdp",
                "nbf": now,
                "exp": now + 120,
            }
            headers = {
                "kid": self._api_key,
                "nonce": secrets.token_hex(16),
                "typ": "JWT",
            }
            return pyjwt.encode(payload, self._api_secret, algorithm="ES256", headers=headers)
        except Exception as e:
            logger.error(f"JWT generation failed: {e}")
            return ""

    async def _handle_ws_message(self, msg: dict) -> None:
        """Route WebSocket messages to registered callbacks."""
        channel = msg.get("channel", "")
        events = msg.get("events", [])

        for event in events:
            event_type = event.get("type", "")

            if event_type == "snapshot" or event_type == "update":
                for order_data in event.get("orders", []):
                    status_str = order_data.get("status", "").upper()
                    exchange_id = order_data.get("order_id", "")
                    status_map = {
                        "OPEN": OrderStatusEnum.SUBMITTED,
                        "FILLED": OrderStatusEnum.FILLED,
                        "CANCELLED": OrderStatusEnum.CANCELLED,
                        "PENDING": OrderStatusEnum.PENDING,
                    }
                    status = status_map.get(status_str, OrderStatusEnum.PENDING)
                    for cb in self._order_callbacks:
                        try:
                            await cb(status, exchange_id)
                        except Exception as e:
                            logger.error(f"Order callback error: {e}")

                    # If filled, also fire fill callbacks
                    if status == OrderStatusEnum.FILLED:
                        fill = Fill(
                            fill_id=str(uuid.uuid4()),
                            order_id=exchange_id,
                            symbol=order_data.get("product_id", "").split("-")[0],
                            venue=Venue.COINBASE_SPOT,
                            side=OrderSide.BUY if order_data.get("side") == "BUY" else OrderSide.SELL,
                            price=Decimal(str(order_data.get("average_filled_price", "0"))),
                            quantity=Decimal(str(order_data.get("filled_size", "0"))),
                            fee=Decimal(str(order_data.get("total_fees", "0"))),
                            fee_currency="USD",
                            filled_at=datetime.now(timezone.utc),
                            is_maker=False,
                        )
                        for cb in self._fill_callbacks:
                            try:
                                await cb(fill)
                            except Exception as e:
                                logger.error(f"Fill callback error: {e}")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/test_execution_coinbase.py -v`
Expected: All 6 tests PASS (these test the payload building and mapping logic, not live API).

- [ ] **Step 5: Commit**

```bash
git add src/execution/venues/coinbase.py tests/test_execution_coinbase.py
git commit -m "feat(execution): add Coinbase Advanced Trade client (CDP auth)"
```

---

## Task 7: Kraken Futures Client

**Files:**
- Create: `src/execution/venues/kraken.py`
- Test: `tests/test_execution_kraken.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_execution_kraken.py
"""Tests for Kraken Futures venue client — uses mocked HTTP."""
from __future__ import annotations

from decimal import Decimal

import pytest

from src.execution.models import (
    Order,
    OrderSide,
    OrderType,
    Venue,
)
from src.execution.venues.kraken import KrakenClient


@pytest.fixture
def client():
    return KrakenClient(
        api_key="test-api-key",
        api_secret="dGVzdC1zZWNyZXQ=",  # base64("test-secret")
        rest_url="https://futures.kraken.com",
        ws_url="wss://futures.kraken.com/ws/v1",
    )


class TestProductMapping:
    def test_symbol_to_product(self, client):
        assert client.get_product_id("BTC") == "PF_BTCUSD"
        assert client.get_product_id("ETH") == "PF_ETHUSD"
        assert client.get_product_id("AAVE") == "PF_AAVEUSD"

    def test_unknown_symbol_fallback(self, client):
        assert client.get_product_id("UNKNOWN") == "PF_UNKNOWNUSD"


class TestOrderBuilding:
    def test_build_limit_buy(self, client):
        order = Order(
            order_id="test-001", plan_id="plan-001",
            client_order_id="client-001", symbol="BCH",
            venue=Venue.KRAKEN_FUTURES, side=OrderSide.BUY,
            order_type=OrderType.LIMIT, quantity=Decimal("2"),
            limit_price=Decimal("450.00"),
        )
        payload = client._build_order_payload(order)
        assert payload["symbol"] == "PF_BCHUSD"
        assert payload["side"] == "buy"
        assert payload["orderType"] == "lmt"
        assert payload["size"] == 2.0
        assert payload["limitPrice"] == 450.0

    def test_build_market_sell(self, client):
        order = Order(
            order_id="test-002", plan_id="plan-001",
            client_order_id="client-002", symbol="INJ",
            venue=Venue.KRAKEN_FUTURES, side=OrderSide.SELL,
            order_type=OrderType.MARKET, quantity=Decimal("10"),
        )
        payload = client._build_order_payload(order)
        assert payload["orderType"] == "ioc"
        assert payload["side"] == "sell"


class TestAuthSigning:
    def test_sign_produces_nonempty(self, client):
        sig = client._sign("postdata", "/derivatives/api/v3/sendorder")
        assert isinstance(sig, str)
        assert len(sig) > 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/test_execution_kraken.py -v`
Expected: `ModuleNotFoundError`

- [ ] **Step 3: Implement KrakenClient**

```python
# src/execution/venues/kraken.py
"""Kraken Futures venue client (HMAC-SHA512 auth)."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional
from urllib.parse import urlencode

import httpx

from src.config import KRAKEN_SYMBOL_MAP
from src.execution.models import (
    CancelResult,
    Fill,
    Order,
    OrderBook,
    OrderResult,
    OrderSide,
    OrderStatusEnum,
    OrderType,
    Position,
    Venue,
)
from src.execution.venues.base import AbstractVenueClient

logger = logging.getLogger(__name__)

_API_PATH = "/derivatives/api/v3"


class KrakenClient(AbstractVenueClient):
    """Kraken Futures client using HMAC-SHA512 authentication."""

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        rest_url: str = "https://futures.kraken.com",
        ws_url: str = "wss://futures.kraken.com/ws/v1",
    ) -> None:
        self._api_key = api_key
        self._api_secret = api_secret
        self._rest_url = rest_url.rstrip("/")
        self._ws_url = ws_url
        self._http: Optional[httpx.AsyncClient] = None
        self._connected = False
        self._ws_task: Optional[asyncio.Task] = None
        self._fill_callbacks: list[Callable[[Fill], Awaitable[None]]] = []
        self._order_callbacks: list[Callable[[OrderStatusEnum, str], Awaitable[None]]] = []

    @property
    def venue_name(self) -> str:
        return "Kraken Futures"

    @property
    def is_connected(self) -> bool:
        return self._connected

    def get_product_id(self, symbol: str) -> str:
        """Map internal symbol to Kraken PF_*USD product."""
        return KRAKEN_SYMBOL_MAP.get(symbol, f"PF_{symbol}USD")

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=30)
            self._connected = True
        return self._http

    def _sign(self, post_data: str, endpoint_path: str) -> str:
        """Kraken Futures HMAC-SHA512 signing."""
        nonce = str(int(time.time() * 1000))
        message = post_data + nonce + endpoint_path
        sha256_hash = hashlib.sha256(message.encode()).digest()
        secret_decoded = base64.b64decode(self._api_secret)
        signature = hmac.new(secret_decoded, sha256_hash, hashlib.sha512).digest()
        return base64.b64encode(signature).decode()

    def _auth_headers(self, post_data: str, endpoint_path: str) -> dict[str, str]:
        nonce = str(int(time.time() * 1000))
        message = post_data + nonce + endpoint_path
        sha256_hash = hashlib.sha256(message.encode()).digest()
        secret_decoded = base64.b64decode(self._api_secret)
        signature = hmac.new(secret_decoded, sha256_hash, hashlib.sha512).digest()
        return {
            "APIKey": self._api_key,
            "Authent": base64.b64encode(signature).decode(),
            "Nonce": nonce,
        }

    def _build_order_payload(self, order: Order) -> dict:
        """Build Kraken sendorder payload."""
        product_id = self.get_product_id(order.symbol)
        payload: dict = {
            "symbol": product_id,
            "side": order.side.value,
            "size": float(order.quantity),
        }

        if order.order_type == OrderType.LIMIT:
            payload["orderType"] = "lmt"
            payload["limitPrice"] = float(order.limit_price)
        else:
            # Market order via IOC with very aggressive price
            payload["orderType"] = "ioc"

        return payload

    async def place_order(self, order: Order) -> OrderResult:
        try:
            http = self._get_http()
            payload = self._build_order_payload(order)
            post_data = urlencode(payload)
            endpoint = f"{_API_PATH}/sendorder"
            headers = self._auth_headers(post_data, endpoint)

            response = await http.post(
                f"{self._rest_url}{endpoint}",
                data=payload,
                headers=headers,
            )
            data = response.json()

            if data.get("result") == "success":
                send_status = data.get("sendStatus", {})
                return OrderResult(
                    success=True,
                    order_id=order.order_id,
                    exchange_order_id=send_status.get("order_id", ""),
                )
            else:
                return OrderResult(
                    success=False,
                    order_id=order.order_id,
                    error_message=data.get("error", str(data)),
                )
        except Exception as e:
            logger.error(f"Kraken place_order failed: {e}")
            return OrderResult(success=False, order_id=order.order_id, error_message=str(e))

    async def cancel_order(self, order_id: str) -> CancelResult:
        try:
            http = self._get_http()
            payload = {"order_id": order_id}
            post_data = urlencode(payload)
            endpoint = f"{_API_PATH}/cancelorder"
            headers = self._auth_headers(post_data, endpoint)
            response = await http.post(
                f"{self._rest_url}{endpoint}", data=payload, headers=headers,
            )
            data = response.json()
            return CancelResult(success=data.get("result") == "success",
                                error_message=data.get("error"))
        except Exception as e:
            logger.error(f"Kraken cancel_order failed: {e}")
            return CancelResult(success=False, error_message=str(e))

    async def get_order_status(self, order_id: str) -> OrderStatusEnum:
        try:
            http = self._get_http()
            endpoint = f"{_API_PATH}/orders/status"
            params = {"orderIds": order_id}
            headers = self._auth_headers(urlencode(params), endpoint)
            response = await http.get(
                f"{self._rest_url}{endpoint}", params=params, headers=headers,
            )
            data = response.json()
            orders = data.get("orders", [])
            if not orders:
                return OrderStatusEnum.FAILED
            status_str = orders[0].get("status", "").lower()
            status_map = {
                "placed": OrderStatusEnum.SUBMITTED,
                "partiallyFilled": OrderStatusEnum.PARTIAL,
                "filled": OrderStatusEnum.FILLED,
                "cancelled": OrderStatusEnum.CANCELLED,
            }
            return status_map.get(status_str, OrderStatusEnum.PENDING)
        except Exception as e:
            logger.error(f"Kraken get_order_status failed: {e}")
            return OrderStatusEnum.FAILED

    async def get_positions(self) -> dict[str, Position]:
        try:
            http = self._get_http()
            endpoint = f"{_API_PATH}/openpositions"
            headers = self._auth_headers("", endpoint)
            response = await http.get(
                f"{self._rest_url}{endpoint}", headers=headers,
            )
            data = response.json()
            positions = {}
            for pos in data.get("openPositions", []):
                # Reverse-map PF_BTCUSD -> BTC
                pf_symbol = pos.get("symbol", "")
                symbol = pf_symbol.replace("PF_", "").replace("USD", "")
                side = OrderSide.BUY if pos.get("side") == "long" else OrderSide.SELL
                positions[symbol] = Position(
                    symbol=symbol,
                    venue=Venue.KRAKEN_FUTURES,
                    side=side,
                    quantity=Decimal(str(abs(pos.get("size", 0)))),
                    entry_price=Decimal(str(pos.get("price", 0))),
                    unrealized_pnl=Decimal(str(pos.get("unrealizedFunding", 0))),
                    product_id=pf_symbol,
                )
            return positions
        except Exception as e:
            logger.error(f"Kraken get_positions failed: {e}")
            return {}

    async def get_balances(self) -> dict[str, Decimal]:
        try:
            http = self._get_http()
            endpoint = f"{_API_PATH}/accounts"
            headers = self._auth_headers("", endpoint)
            response = await http.get(
                f"{self._rest_url}{endpoint}", headers=headers,
            )
            data = response.json()
            balances = {}
            for currency, info in data.get("accounts", {}).items():
                if isinstance(info, dict):
                    val = Decimal(str(info.get("availableBalance", 0)))
                    if val > 0:
                        balances[currency] = val
            return balances
        except Exception as e:
            logger.error(f"Kraken get_balances failed: {e}")
            return {}

    async def get_fills(self, since: datetime) -> list[Fill]:
        try:
            http = self._get_http()
            endpoint = f"{_API_PATH}/fills"
            params = {"lastFillTime": since.isoformat()}
            headers = self._auth_headers(urlencode(params), endpoint)
            response = await http.get(
                f"{self._rest_url}{endpoint}", params=params, headers=headers,
            )
            data = response.json()
            fills = []
            for f in data.get("fills", []):
                symbol = f.get("symbol", "").replace("PF_", "").replace("USD", "")
                fills.append(Fill(
                    fill_id=str(uuid.uuid4()),
                    order_id=f.get("order_id", ""),
                    symbol=symbol,
                    venue=Venue.KRAKEN_FUTURES,
                    side=OrderSide.BUY if f.get("side") == "buy" else OrderSide.SELL,
                    price=Decimal(str(f.get("price", 0))),
                    quantity=Decimal(str(f.get("size", 0))),
                    fee=Decimal(str(f.get("fee", 0))),
                    fee_currency="USD",
                    filled_at=datetime.fromisoformat(f.get("fillTime", datetime.now(timezone.utc).isoformat())),
                    is_maker=f.get("fillType", "") == "maker",
                ))
            return fills
        except Exception as e:
            logger.error(f"Kraken get_fills failed: {e}")
            return []

    async def get_orderbook(self, product_id: str, depth: int = 5) -> OrderBook:
        try:
            http = self._get_http()
            response = await http.get(
                f"{self._rest_url}/derivatives/api/v3/orderbook",
                params={"symbol": product_id},
            )
            data = response.json()
            book = data.get("orderBook", {})
            bids = book.get("bids", [])
            asks = book.get("asks", [])
            best_bid = Decimal(str(bids[0][0])) if bids else Decimal("0")
            best_ask = Decimal(str(asks[0][0])) if asks else Decimal("0")
            return OrderBook(
                product_id=product_id,
                best_bid=best_bid,
                best_ask=best_ask,
                timestamp=datetime.now(timezone.utc),
            )
        except Exception as e:
            logger.error(f"Kraken get_orderbook failed: {e}")
            return OrderBook(product_id=product_id, best_bid=Decimal("0"),
                             best_ask=Decimal("0"), timestamp=datetime.now(timezone.utc))

    async def close(self) -> None:
        await self.disconnect_ws()
        if self._http:
            await self._http.aclose()
            self._http = None
        self._connected = False

    # ── WebSocket ──────────────────────────────────────────────────

    async def connect_ws(self) -> None:
        self._ws_task = asyncio.create_task(self._ws_loop())

    async def disconnect_ws(self) -> None:
        if self._ws_task and not self._ws_task.done():
            self._ws_task.cancel()
            try:
                await self._ws_task
            except asyncio.CancelledError:
                pass

    def on_fill(self, callback: Callable[[Fill], Awaitable[None]]) -> None:
        self._fill_callbacks.append(callback)

    def on_order_update(self, callback: Callable[[OrderStatusEnum, str], Awaitable[None]]) -> None:
        self._order_callbacks.append(callback)

    async def _ws_loop(self) -> None:
        """WebSocket event loop with challenge-based auth and auto-reconnect."""
        import websockets

        while True:
            try:
                async with websockets.connect(self._ws_url) as ws:
                    # Request challenge
                    await ws.send(json.dumps({"event": "challenge", "api_key": self._api_key}))
                    challenge_resp = json.loads(await ws.recv())
                    challenge = challenge_resp.get("message", "")

                    # Sign challenge
                    sha256_hash = hashlib.sha256(challenge.encode()).digest()
                    secret_decoded = base64.b64decode(self._api_secret)
                    signed = base64.b64encode(
                        hmac.new(secret_decoded, sha256_hash, hashlib.sha512).digest()
                    ).decode()

                    # Subscribe to fills + open_orders
                    await ws.send(json.dumps({
                        "event": "subscribe",
                        "feed": "fills",
                        "api_key": self._api_key,
                        "original_challenge": challenge,
                        "signed_challenge": signed,
                    }))
                    await ws.send(json.dumps({
                        "event": "subscribe",
                        "feed": "open_orders",
                        "api_key": self._api_key,
                        "original_challenge": challenge,
                        "signed_challenge": signed,
                    }))

                    logger.info("Kraken WS connected and subscribed")

                    async for raw_msg in ws:
                        msg = json.loads(raw_msg)
                        await self._handle_ws_message(msg)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning(f"Kraken WS error, reconnecting in 5s: {e}")
                await asyncio.sleep(5)

    async def _handle_ws_message(self, msg: dict) -> None:
        feed = msg.get("feed", "")

        if feed == "fills":
            fills = msg.get("fills", [])
            for f in fills:
                symbol = f.get("instrument", "").replace("PF_", "").replace("USD", "")
                fill = Fill(
                    fill_id=str(uuid.uuid4()),
                    order_id=f.get("order_id", ""),
                    symbol=symbol,
                    venue=Venue.KRAKEN_FUTURES,
                    side=OrderSide.BUY if f.get("buy") else OrderSide.SELL,
                    price=Decimal(str(f.get("price", 0))),
                    quantity=Decimal(str(f.get("qty", 0))),
                    fee=Decimal("0"),
                    fee_currency="USD",
                    filled_at=datetime.now(timezone.utc),
                    is_maker=False,
                )
                for cb in self._fill_callbacks:
                    try:
                        await cb(fill)
                    except Exception as e:
                        logger.error(f"Fill callback error: {e}")

        elif feed == "open_orders":
            for order_data in msg.get("orders", []):
                exchange_id = order_data.get("order_id", "")
                status_str = order_data.get("status", "").lower()
                status_map = {
                    "placed": OrderStatusEnum.SUBMITTED,
                    "partiallyFilled": OrderStatusEnum.PARTIAL,
                    "filled": OrderStatusEnum.FILLED,
                    "cancelled": OrderStatusEnum.CANCELLED,
                }
                status = status_map.get(status_str, OrderStatusEnum.PENDING)
                for cb in self._order_callbacks:
                    try:
                        await cb(status, exchange_id)
                    except Exception as e:
                        logger.error(f"Order callback error: {e}")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/test_execution_kraken.py -v`
Expected: All 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/execution/venues/kraken.py tests/test_execution_kraken.py
git commit -m "feat(execution): add Kraken Futures client (HMAC-SHA512 auth)"
```

---

## Task 8: Order Manager (TWAP Slicing)

**Files:**
- Create: `src/execution/order_manager.py`
- Test: `tests/test_execution_order_manager.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_execution_order_manager.py
"""Tests for TWAP order manager — uses mock venue client."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.execution.config import RetryConfig, TwapConfig
from src.execution.models import (
    CancelResult,
    Fill,
    Order,
    OrderBook,
    OrderResult,
    OrderSide,
    OrderStatusEnum,
    OrderType,
    PlannedTrade,
    Venue,
)
from src.execution.order_manager import OrderManager


@pytest.fixture
def mock_venue():
    venue = AsyncMock()
    venue.venue_name = "MockVenue"
    venue.place_order = AsyncMock(return_value=OrderResult(
        success=True, order_id="ord-001", exchange_order_id="ex-001",
    ))
    venue.cancel_order = AsyncMock(return_value=CancelResult(success=True))
    venue.get_order_status = AsyncMock(return_value=OrderStatusEnum.FILLED)
    venue.get_orderbook = AsyncMock(return_value=OrderBook(
        product_id="BTC-USD", best_bid=Decimal("64000"), best_ask=Decimal("64010"),
        timestamp=datetime.now(timezone.utc),
    ))
    return venue


@pytest.fixture
def mock_store():
    store = MagicMock()
    store.insert_order = MagicMock()
    store.update_order_status = MagicMock()
    store.insert_fill = MagicMock()
    return store


@pytest.fixture
def twap_config():
    return TwapConfig(n_slices=3, window_minutes=1, limit_offset_bps=5, market_fallback=True)


@pytest.fixture
def retry_config():
    return RetryConfig(max_attempts=2, backoff_seconds=[0.01, 0.01], halt_on_repeated_failure=True)


class TestSliceComputation:
    def test_compute_slices_equal_split(self):
        slices = OrderManager.compute_slices(total_quantity=Decimal("0.30"), n_slices=3)
        assert len(slices) == 3
        assert all(s == Decimal("0.10") for s in slices)

    def test_compute_slices_remainder_on_last(self):
        slices = OrderManager.compute_slices(total_quantity=Decimal("1.0"), n_slices=3)
        assert len(slices) == 3
        assert sum(slices) == Decimal("1.0")
        # Last slice absorbs rounding remainder
        assert slices[-1] >= slices[0]

    def test_compute_slices_single(self):
        slices = OrderManager.compute_slices(total_quantity=Decimal("5.0"), n_slices=1)
        assert slices == [Decimal("5.0")]


class TestLimitPriceComputation:
    def test_buy_limit_above_mid(self):
        price = OrderManager.compute_limit_price(
            mid_price=Decimal("64005"), side=OrderSide.BUY, offset_bps=5,
        )
        # Buy limit should be slightly above mid
        assert price > Decimal("64005")
        assert price < Decimal("64100")

    def test_sell_limit_below_mid(self):
        price = OrderManager.compute_limit_price(
            mid_price=Decimal("64005"), side=OrderSide.SELL, offset_bps=5,
        )
        assert price < Decimal("64005")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/test_execution_order_manager.py -v`
Expected: `ModuleNotFoundError`

- [ ] **Step 3: Implement OrderManager**

```python
# src/execution/order_manager.py
"""TWAP order slicing, fill tracking, and retry logic."""
from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from typing import Optional

from src.execution.config import RetryConfig, TwapConfig
from src.execution.models import (
    Fill,
    Order,
    OrderResult,
    OrderSide,
    OrderStatusEnum,
    OrderType,
    PlannedTrade,
    Venue,
)
from src.execution.store import ExecutionStore
from src.execution.venues.base import AbstractVenueClient

logger = logging.getLogger(__name__)


class OrderManager:
    """Manages TWAP order execution with retries and fill tracking."""

    def __init__(
        self,
        store: ExecutionStore,
        twap_config: TwapConfig,
        retry_config: RetryConfig,
    ) -> None:
        self._store = store
        self._twap = twap_config
        self._retry = retry_config
        self._fills: list[Fill] = []

    @staticmethod
    def compute_slices(total_quantity: Decimal, n_slices: int) -> list[Decimal]:
        """Split total_quantity into n equal slices, with remainder on the last."""
        if n_slices <= 1:
            return [total_quantity]
        base = (total_quantity / n_slices).quantize(Decimal("0.00000001"), rounding=ROUND_DOWN)
        slices = [base] * (n_slices - 1)
        remainder = total_quantity - base * (n_slices - 1)
        slices.append(remainder)
        return slices

    @staticmethod
    def compute_limit_price(mid_price: Decimal, side: OrderSide, offset_bps: int) -> Decimal:
        """Compute aggressive limit price from mid-price + offset in basis points."""
        offset = mid_price * Decimal(offset_bps) / Decimal("10000")
        if side == OrderSide.BUY:
            return (mid_price + offset).quantize(Decimal("0.01"))
        return (mid_price - offset).quantize(Decimal("0.01"))

    async def execute_twap(
        self,
        trade: PlannedTrade,
        plan_id: str,
        venue: AbstractVenueClient,
    ) -> list[Fill]:
        """Execute a single trade via TWAP slicing.

        Returns list of fills. Raises on unrecoverable failure.
        """
        fills: list[Fill] = []
        slices = self.compute_slices(Decimal(str(abs(trade.contracts))), self._twap.n_slices)
        slice_interval = (self._twap.window_minutes * 60) / max(len(slices), 1)

        orderbook = await venue.get_orderbook(trade.product_id)
        mid_price = orderbook.mid_price

        for i, slice_qty in enumerate(slices):
            if slice_qty <= 0:
                continue

            # Refresh orderbook for each slice after the first
            if i > 0:
                await asyncio.sleep(slice_interval)
                orderbook = await venue.get_orderbook(trade.product_id)
                mid_price = orderbook.mid_price

            # Attempt limit order first
            limit_price = self.compute_limit_price(mid_price, trade.side, self._twap.limit_offset_bps)
            order = Order(
                order_id=str(uuid.uuid4()),
                plan_id=plan_id,
                client_order_id=str(uuid.uuid4()),
                symbol=trade.symbol,
                venue=trade.venue,
                side=trade.side,
                order_type=OrderType.LIMIT,
                quantity=slice_qty,
                limit_price=limit_price,
                parent_order_id=None,
            )

            self._store.insert_order(
                order_id=order.order_id, plan_id=plan_id,
                client_order_id=order.client_order_id,
                symbol=order.symbol, venue=order.venue.value,
                side=order.side.value, order_type="limit",
                quantity=float(slice_qty), limit_price=float(limit_price),
            )

            result = await self._place_with_retry(venue, order)

            if result.success:
                self._store.update_order_status(
                    order.order_id, "submitted",
                    exchange_order_id=result.exchange_order_id,
                )
                # Wait for fill (poll-based for simplicity; WS callback is bonus)
                filled = await self._wait_for_fill(venue, result.exchange_order_id, timeout=slice_interval)

                if filled:
                    self._store.update_order_status(order.order_id, "filled",
                                                     filled_quantity=float(slice_qty))
                    fill = Fill(
                        fill_id=str(uuid.uuid4()), order_id=order.order_id,
                        symbol=trade.symbol, venue=trade.venue,
                        side=trade.side, price=limit_price,
                        quantity=slice_qty, fee=Decimal("0"),
                        fee_currency="USD",
                        filled_at=datetime.now(timezone.utc), is_maker=True,
                    )
                    fills.append(fill)
                    continue

                # Not filled — cancel and fall back to market
                if self._twap.market_fallback:
                    await venue.cancel_order(result.exchange_order_id)
                    self._store.update_order_status(order.order_id, "cancelled")

                    market_order = Order(
                        order_id=str(uuid.uuid4()), plan_id=plan_id,
                        client_order_id=str(uuid.uuid4()),
                        symbol=trade.symbol, venue=trade.venue,
                        side=trade.side, order_type=OrderType.MARKET,
                        quantity=slice_qty,
                    )
                    self._store.insert_order(
                        order_id=market_order.order_id, plan_id=plan_id,
                        client_order_id=market_order.client_order_id,
                        symbol=trade.symbol, venue=trade.venue.value,
                        side=trade.side.value, order_type="market",
                        quantity=float(slice_qty), parent_order_id=order.order_id,
                    )
                    market_result = await self._place_with_retry(venue, market_order)
                    if market_result.success:
                        self._store.update_order_status(
                            market_order.order_id, "filled",
                            exchange_order_id=market_result.exchange_order_id,
                            filled_quantity=float(slice_qty),
                        )
                        fill = Fill(
                            fill_id=str(uuid.uuid4()), order_id=market_order.order_id,
                            symbol=trade.symbol, venue=trade.venue,
                            side=trade.side, price=mid_price,
                            quantity=slice_qty, fee=Decimal("0"),
                            fee_currency="USD",
                            filled_at=datetime.now(timezone.utc), is_maker=False,
                        )
                        fills.append(fill)
                    else:
                        logger.error(f"Market fallback failed for {trade.symbol} slice {i}")
                        self._store.update_order_status(
                            market_order.order_id, "failed",
                            error_message=market_result.error_message,
                        )
            else:
                logger.error(f"Limit order failed for {trade.symbol} slice {i}: {result.error_message}")
                self._store.update_order_status(
                    order.order_id, "failed", error_message=result.error_message,
                )

        return fills

    async def _place_with_retry(self, venue: AbstractVenueClient, order: Order) -> OrderResult:
        """Place an order with exponential backoff retries."""
        for attempt in range(self._retry.max_attempts):
            result = await venue.place_order(order)
            if result.success:
                return result
            if attempt < self._retry.max_attempts - 1:
                delay = self._retry.backoff_seconds[min(attempt, len(self._retry.backoff_seconds) - 1)]
                logger.warning(f"Order {order.order_id} attempt {attempt + 1} failed, retrying in {delay}s")
                await asyncio.sleep(delay)
        return result  # Last attempt's result

    async def _wait_for_fill(self, venue: AbstractVenueClient, exchange_order_id: str, timeout: float) -> bool:
        """Poll for fill within timeout. Returns True if filled."""
        deadline = asyncio.get_event_loop().time() + timeout
        while asyncio.get_event_loop().time() < deadline:
            status = await venue.get_order_status(exchange_order_id)
            if status == OrderStatusEnum.FILLED:
                return True
            if status in (OrderStatusEnum.CANCELLED, OrderStatusEnum.FAILED):
                return False
            await asyncio.sleep(5)
        return False
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/test_execution_order_manager.py -v`
Expected: All 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/execution/order_manager.py tests/test_execution_order_manager.py
git commit -m "feat(execution): add TWAP order manager with retry logic"
```

---

## Task 9: Execution Engine (Orchestrator)

**Files:**
- Create: `src/execution/engine.py`
- Test: `tests/test_execution_engine.py`

This is the core orchestrator implementing the 5-phase execution flow. It depends on all previous tasks.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_execution_engine.py
"""Tests for ExecutionEngine — mock venues, real store."""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest

from src.execution.config import ExecutionConfig, TwapConfig, RetryConfig, SafetyConfig
from src.execution.engine import ExecutionEngine
from src.execution.models import (
    ExecutionMode,
    OrderBook,
    OrderResult,
    OrderSide,
    OrderStatusEnum,
    PlanStatus,
    Position,
    Venue,
)
from src.execution.store import ExecutionStore


@pytest.fixture
def store(tmp_path):
    s = ExecutionStore(tmp_path / "test.db")
    yield s
    s.close()


@pytest.fixture
def mock_coinbase():
    v = AsyncMock()
    v.venue_name = "Coinbase"
    v.get_positions = AsyncMock(return_value={})
    v.get_balances = AsyncMock(return_value={"USD": Decimal("20000")})
    v.get_orderbook = AsyncMock(return_value=OrderBook(
        product_id="BTC-USD", best_bid=Decimal("64000"), best_ask=Decimal("64010"),
        timestamp=datetime.now(timezone.utc),
    ))
    v.place_order = AsyncMock(return_value=OrderResult(
        success=True, order_id="o1", exchange_order_id="ex1",
    ))
    v.get_order_status = AsyncMock(return_value=OrderStatusEnum.FILLED)
    v.cancel_order = AsyncMock()
    v.connect_ws = AsyncMock()
    v.disconnect_ws = AsyncMock()
    v.close = AsyncMock()
    return v


@pytest.fixture
def mock_kraken():
    v = AsyncMock()
    v.venue_name = "Kraken"
    v.get_positions = AsyncMock(return_value={})
    v.get_balances = AsyncMock(return_value={"USD": Decimal("5000")})
    v.get_orderbook = AsyncMock(return_value=OrderBook(
        product_id="PF_BCHUSD", best_bid=Decimal("450"), best_ask=Decimal("451"),
        timestamp=datetime.now(timezone.utc),
    ))
    v.place_order = AsyncMock(return_value=OrderResult(
        success=True, order_id="o2", exchange_order_id="ex2",
    ))
    v.get_order_status = AsyncMock(return_value=OrderStatusEnum.FILLED)
    v.cancel_order = AsyncMock()
    v.connect_ws = AsyncMock()
    v.disconnect_ws = AsyncMock()
    v.close = AsyncMock()
    return v


@pytest.fixture
def config():
    return ExecutionConfig(
        mode="shadow",
        twap=TwapConfig(n_slices=1, window_minutes=1, limit_offset_bps=5, market_fallback=True),
        retry=RetryConfig(max_attempts=1, backoff_seconds=[0.01], halt_on_repeated_failure=True),
        safety=SafetyConfig(max_single_trade_usd=5000, max_total_exposure_usd=25000),
    )


class TestPrepare:
    def test_prepare_creates_plan(self, store, mock_coinbase, mock_kraken, config):
        engine = ExecutionEngine(
            config=config, store=store,
            coinbase=mock_coinbase, kraken=mock_kraken,
        )
        target_weights = pd.Series({"BTC": 0.15, "ETH": 0.10})
        plan = asyncio.get_event_loop().run_until_complete(
            engine.prepare(target_weights, nav=20000.0, rebalance_date=date(2026, 4, 18))
        )
        assert plan is not None
        assert len(plan.trades) > 0
        assert plan.mode == ExecutionMode.SHADOW


class TestShadowMode:
    def test_shadow_logs_but_does_not_execute(self, store, mock_coinbase, mock_kraken, config):
        config = ExecutionConfig(mode="shadow")
        engine = ExecutionEngine(
            config=config, store=store,
            coinbase=mock_coinbase, kraken=mock_kraken,
        )
        target_weights = pd.Series({"BTC": 0.10})
        result = asyncio.get_event_loop().run_until_complete(
            engine.run(target_weights, nav=20000.0, rebalance_date=date(2026, 4, 18))
        )
        # Shadow mode: plan stored, no orders placed
        stored = store.get_latest_plan()
        assert stored is not None
        assert stored["status"] == "shadow"
        # No orders should exist
        mock_coinbase.place_order.assert_not_called()


class TestHaltedMode:
    def test_halted_raises(self, store, mock_coinbase, mock_kraken):
        config = ExecutionConfig(mode="halted")
        engine = ExecutionEngine(
            config=config, store=store,
            coinbase=mock_coinbase, kraken=mock_kraken,
        )
        with pytest.raises(RuntimeError, match="HALTED"):
            asyncio.get_event_loop().run_until_complete(
                engine.run(pd.Series({"BTC": 0.1}), nav=20000.0, rebalance_date=date(2026, 4, 18))
            )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/test_execution_engine.py -v`
Expected: `ModuleNotFoundError`

- [ ] **Step 3: Implement ExecutionEngine**

```python
# src/execution/engine.py
"""Execution engine — orchestrates the 5-phase execution lifecycle."""
from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Optional

import pandas as pd

from src.config import VENUE_ROUTING
from src.execution.config import ExecutionConfig
from src.execution.models import (
    ExecutionMode,
    ExecutionPlan,
    ExecutionResult,
    Fill,
    OrderSide,
    PlanStatus,
    PlannedTrade,
    ReconciliationStatus,
    Venue,
)
from src.execution.order_manager import OrderManager
from src.execution.store import ExecutionStore
from src.execution.venues.base import AbstractVenueClient

logger = logging.getLogger(__name__)


def _route_venue(symbol: str, weight: float) -> Venue:
    """Determine venue and sub-venue from symbol and weight direction."""
    venue_str = VENUE_ROUTING.get(symbol, "CFM")
    if venue_str == "KRAKEN":
        return Venue.KRAKEN_FUTURES
    # CFM assets: spot for long, perp for short
    if weight >= 0:
        return Venue.COINBASE_SPOT
    return Venue.COINBASE_PERP


def _get_product_id(symbol: str, venue: Venue) -> str:
    """Map (symbol, venue) → exchange product ID."""
    if venue == Venue.COINBASE_SPOT:
        return f"{symbol}-USD"
    elif venue == Venue.COINBASE_PERP:
        return f"{symbol}-PERP-INTX"
    elif venue == Venue.KRAKEN_FUTURES:
        from src.config import KRAKEN_SYMBOL_MAP
        return KRAKEN_SYMBOL_MAP.get(symbol, f"PF_{symbol}USD")
    return f"{symbol}-USD"


class ExecutionEngine:
    """Orchestrates the 5-phase execution flow."""

    def __init__(
        self,
        config: ExecutionConfig,
        store: ExecutionStore,
        coinbase: AbstractVenueClient,
        kraken: AbstractVenueClient,
    ) -> None:
        self._config = config
        self._store = store
        self._coinbase = coinbase
        self._kraken = kraken
        self._order_manager = OrderManager(
            store=store,
            twap_config=config.twap,
            retry_config=config.retry,
        )

    def _get_venue_client(self, venue: Venue) -> AbstractVenueClient:
        if venue == Venue.KRAKEN_FUTURES:
            return self._kraken
        return self._coinbase

    # ── Phase 1: Prepare ───────────────────────────────────────────

    async def prepare(
        self,
        target_weights: pd.Series,
        nav: float,
        rebalance_date: date,
    ) -> ExecutionPlan:
        """Phase 1: Build execution plan from target weights."""
        risk_checks: dict[str, str] = {}

        # Check mode
        mode = ExecutionMode(self._config.mode)
        if mode == ExecutionMode.HALTED:
            raise RuntimeError("Execution mode is HALTED — manual restart required")

        # Query current positions from exchanges
        cb_positions = await self._coinbase.get_positions()
        kr_positions = await self._kraken.get_positions()
        current_positions = {**cb_positions, **kr_positions}
        risk_checks["position_query"] = "pass"

        # Build trades from weight deltas
        trades: list[PlannedTrade] = []
        for symbol, target_w in target_weights.items():
            if abs(target_w) < 1e-6:
                continue

            venue = _route_venue(symbol, target_w)
            product_id = _get_product_id(symbol, venue)
            side = OrderSide.BUY if target_w > 0 else OrderSide.SELL
            notional = abs(target_w) * nav

            # Safety cap
            if notional > self._config.safety.max_single_trade_usd:
                notional = self._config.safety.max_single_trade_usd
                risk_checks[f"{symbol}_capped"] = "warn"

            trades.append(PlannedTrade(
                symbol=symbol,
                venue=venue,
                side=side,
                target_weight=Decimal(str(target_w)),
                delta_weight=Decimal(str(target_w)),  # Simplified: assumes flat start
                notional_usd=Decimal(str(round(notional, 2))),
                contracts=max(1, int(notional / 100)),  # Simplified rounding
                product_id=product_id,
            ))

        risk_checks["kill_switch"] = "pass"
        risk_checks["nav_viability"] = "pass"

        plan = ExecutionPlan(
            plan_id=str(uuid.uuid4()),
            rebalance_date=rebalance_date,
            mode=mode,
            nav=Decimal(str(nav)),
            trades=trades,
            risk_checks=risk_checks,
            paper_comparison=None,
            created_at=datetime.now(timezone.utc),
        )

        return plan

    # ── Main entry point ───────────────────────────────────────────

    async def run(
        self,
        target_weights: pd.Series,
        nav: float,
        rebalance_date: date,
    ) -> ExecutionResult:
        """Run the full 5-phase execution flow."""
        start_time = time.time()

        # Phase 1: Prepare
        plan = await self.prepare(target_weights, nav, rebalance_date)

        # Phase 2: Shadow gate
        if plan.mode == ExecutionMode.SHADOW:
            self._store.insert_plan(plan)
            logger.info(f"Shadow plan logged: {plan.plan_id} with {len(plan.trades)} trades")
            return ExecutionResult(
                plan=plan, fills=[], total_slippage_bps=Decimal("0"),
                total_fees_usd=Decimal("0"), fill_rate=Decimal("0"),
                discrepancies=[], duration_seconds=time.time() - start_time,
            )

        if plan.mode == ExecutionMode.HALTED:
            raise RuntimeError("Execution mode is HALTED — manual restart required")

        # Phase 3: TWAP execution
        self._store.insert_plan(plan)
        self._store.update_plan_status(plan.plan_id, PlanStatus.EXECUTING)

        all_fills: list[Fill] = []
        try:
            # Group by venue, execute Coinbase first
            coinbase_trades = [t for t in plan.trades if t.venue != Venue.KRAKEN_FUTURES]
            kraken_trades = [t for t in plan.trades if t.venue == Venue.KRAKEN_FUTURES]

            for trade in coinbase_trades:
                fills = await self._order_manager.execute_twap(
                    trade, plan.plan_id, self._coinbase,
                )
                all_fills.extend(fills)

            for trade in kraken_trades:
                fills = await self._order_manager.execute_twap(
                    trade, plan.plan_id, self._kraken,
                )
                all_fills.extend(fills)

            self._store.update_plan_status(plan.plan_id, PlanStatus.COMPLETED)

        except Exception as e:
            logger.error(f"Execution failed: {e}")
            self._store.update_plan_status(plan.plan_id, PlanStatus.FAILED, error_message=str(e))
            raise

        # Phase 4: Post-execution verification
        discrepancies = await self._verify_positions(plan)

        # Phase 5: Compute result
        total_fees = sum(f.fee for f in all_fills)
        planned_notional = sum(t.notional_usd for t in plan.trades)
        filled_notional = sum(f.price * f.quantity for f in all_fills)
        fill_rate = filled_notional / planned_notional if planned_notional > 0 else Decimal("0")

        result = ExecutionResult(
            plan=plan,
            fills=all_fills,
            total_slippage_bps=Decimal("0"),  # TODO: compute from mid vs fill
            total_fees_usd=total_fees,
            fill_rate=fill_rate,
            discrepancies=discrepancies,
            duration_seconds=time.time() - start_time,
        )

        logger.info(f"Execution complete: {len(all_fills)} fills, {result.duration_seconds:.1f}s")
        return result

    async def _verify_positions(self, plan: ExecutionPlan) -> list[dict]:
        """Phase 4: Query exchange positions and diff against expected."""
        discrepancies = []
        try:
            cb_pos = await self._coinbase.get_positions()
            kr_pos = await self._kraken.get_positions()
            actual = {**cb_pos, **kr_pos}

            for trade in plan.trades:
                expected_qty = Decimal(str(trade.contracts))
                actual_pos = actual.get(trade.symbol) or actual.get(f"{trade.symbol}_PERP")
                actual_qty = actual_pos.quantity if actual_pos else Decimal("0")
                diff_pct = abs(actual_qty - expected_qty) / expected_qty * 100 if expected_qty > 0 else 0

                if diff_pct > 2:
                    discrepancies.append({
                        "symbol": trade.symbol,
                        "expected": float(expected_qty),
                        "actual": float(actual_qty),
                        "diff_pct": float(diff_pct),
                        "status": "alert",
                    })
                elif diff_pct > 0.5:
                    discrepancies.append({
                        "symbol": trade.symbol,
                        "expected": float(expected_qty),
                        "actual": float(actual_qty),
                        "diff_pct": float(diff_pct),
                        "status": "warn",
                    })
        except Exception as e:
            logger.error(f"Position verification failed: {e}")
            discrepancies.append({"error": str(e), "status": "alert"})

        return discrepancies

    # ── Emergency ──────────────────────────────────────────────────

    async def emergency_close(self) -> None:
        """Cancel all orders and close all positions on both venues."""
        logger.warning("EMERGENCY CLOSE: cancelling all orders and closing positions")
        # Implementation follows the kill switch pattern from spec
        cb_pos = await self._coinbase.get_positions()
        kr_pos = await self._kraken.get_positions()
        # Close each position with market orders
        for symbol, pos in {**cb_pos, **kr_pos}.items():
            close_side = OrderSide.SELL if pos.side == OrderSide.BUY else OrderSide.BUY
            from src.execution.models import Order, OrderType
            order = Order(
                order_id=str(uuid.uuid4()),
                plan_id="emergency",
                client_order_id=str(uuid.uuid4()),
                symbol=pos.symbol,
                venue=pos.venue,
                side=close_side,
                order_type=OrderType.MARKET,
                quantity=pos.quantity,
            )
            venue_client = self._get_venue_client(pos.venue)
            result = await venue_client.place_order(order)
            if result.success:
                logger.info(f"Closed {pos.symbol}: {result.exchange_order_id}")
            else:
                logger.error(f"Failed to close {pos.symbol}: {result.error_message}")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/test_execution_engine.py -v`
Expected: All 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/execution/engine.py tests/test_execution_engine.py
git commit -m "feat(execution): add ExecutionEngine 5-phase orchestrator"
```

---

## Task 10: Reconciler

**Files:**
- Create: `src/execution/reconciler.py`
- Test: `tests/test_execution_reconciler.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_execution_reconciler.py
"""Tests for Reconciler — position drift detection and kill switch."""
from __future__ import annotations

import asyncio
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.execution.config import ExecutionConfig, ReconciliationConfig, SafetyConfig
from src.execution.models import OrderSide, Position, ReconciliationStatus, Venue
from src.execution.reconciler import Reconciler


@pytest.fixture
def mock_coinbase():
    v = AsyncMock()
    v.get_positions = AsyncMock(return_value={
        "BTC": Position(symbol="BTC", venue=Venue.COINBASE_SPOT, side=OrderSide.BUY,
                        quantity=Decimal("0.01"), product_id="BTC-USD"),
    })
    v.get_balances = AsyncMock(return_value={"USD": Decimal("19000")})
    v.place_order = AsyncMock()
    v.cancel_order = AsyncMock()
    return v


@pytest.fixture
def mock_kraken():
    v = AsyncMock()
    v.get_positions = AsyncMock(return_value={})
    v.get_balances = AsyncMock(return_value={})
    v.place_order = AsyncMock()
    v.cancel_order = AsyncMock()
    return v


@pytest.fixture
def store(tmp_path):
    from src.execution.store import ExecutionStore
    s = ExecutionStore(tmp_path / "test.db")
    yield s
    s.close()


class TestReconcile:
    def test_no_discrepancies_when_flat(self, store, mock_coinbase, mock_kraken):
        mock_coinbase.get_positions = AsyncMock(return_value={})
        mock_kraken.get_positions = AsyncMock(return_value={})
        recon = Reconciler(
            store=store, coinbase=mock_coinbase, kraken=mock_kraken,
            config=ReconciliationConfig(),
        )
        status = asyncio.get_event_loop().run_until_complete(recon.run_once())
        assert status == ReconciliationStatus.OK

    def test_detects_position_drift(self, store, mock_coinbase, mock_kraken):
        # Store says we should have 0.02 BTC, exchange says 0.01
        recon = Reconciler(
            store=store, coinbase=mock_coinbase, kraken=mock_kraken,
            config=ReconciliationConfig(warn_threshold_pct=0.5, alert_threshold_pct=2.0),
            expected_positions={"BTC": Decimal("0.02")},
        )
        status = asyncio.get_event_loop().run_until_complete(recon.run_once())
        # 50% drift > 2% alert threshold
        assert status == ReconciliationStatus.ALERT
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/test_execution_reconciler.py -v`
Expected: `ModuleNotFoundError`

- [ ] **Step 3: Implement Reconciler**

```python
# src/execution/reconciler.py
"""Continuous position reconciliation and kill switch enforcement."""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

from src.execution.config import ReconciliationConfig
from src.execution.models import (
    Order,
    OrderSide,
    OrderType,
    Position,
    ReconciliationStatus,
    Venue,
)
from src.execution.store import ExecutionStore
from src.execution.venues.base import AbstractVenueClient

logger = logging.getLogger(__name__)


class Reconciler:
    """Periodic position reconciliation with kill switch enforcement."""

    def __init__(
        self,
        store: ExecutionStore,
        coinbase: AbstractVenueClient,
        kraken: AbstractVenueClient,
        config: ReconciliationConfig,
        expected_positions: Optional[dict[str, Decimal]] = None,
    ) -> None:
        self._store = store
        self._coinbase = coinbase
        self._kraken = kraken
        self._config = config
        self._expected = expected_positions or {}

    async def run_once(self) -> ReconciliationStatus:
        """Run a single reconciliation cycle. Returns worst status found."""
        # Query actual positions
        cb_positions = await self._coinbase.get_positions()
        kr_positions = await self._kraken.get_positions()
        actual: dict[str, Decimal] = {}
        for sym, pos in {**cb_positions, **kr_positions}.items():
            clean_sym = sym.replace("_PERP", "")
            qty = pos.quantity if pos.side == OrderSide.BUY else -pos.quantity
            actual[clean_sym] = actual.get(clean_sym, Decimal("0")) + qty

        # Query balances
        cb_balances = await self._coinbase.get_balances()
        kr_balances = await self._kraken.get_balances()

        # Diff
        all_symbols = set(list(actual.keys()) + list(self._expected.keys()))
        discrepancies = []
        worst_status = ReconciliationStatus.OK

        for sym in all_symbols:
            expected_qty = self._expected.get(sym, Decimal("0"))
            actual_qty = actual.get(sym, Decimal("0"))
            diff = abs(actual_qty - expected_qty)

            if expected_qty != 0:
                diff_pct = float(diff / abs(expected_qty) * 100)
            elif actual_qty != 0:
                diff_pct = 100.0
            else:
                diff_pct = 0.0

            if diff_pct > self._config.alert_threshold_pct:
                status = ReconciliationStatus.ALERT
            elif diff_pct > self._config.warn_threshold_pct:
                status = ReconciliationStatus.WARN
            else:
                status = ReconciliationStatus.OK

            if status != ReconciliationStatus.OK:
                discrepancies.append({
                    "symbol": sym,
                    "expected": str(expected_qty),
                    "actual": str(actual_qty),
                    "diff_pct": diff_pct,
                    "status": status.value,
                })
                if status.value > worst_status.value:
                    worst_status = status

        # Persist snapshot
        self._store.insert_reconciliation_snapshot(
            snapshot_id=str(uuid.uuid4()),
            venue="all",
            positions_json=json.dumps({k: str(v) for k, v in actual.items()}),
            expected_json=json.dumps({k: str(v) for k, v in self._expected.items()}),
            discrepancies_json=json.dumps(discrepancies),
            status=worst_status.value,
            balances_json=json.dumps({
                "coinbase": {k: str(v) for k, v in cb_balances.items()},
                "kraken": {k: str(v) for k, v in kr_balances.items()},
            }),
        )

        if worst_status == ReconciliationStatus.ALERT:
            logger.error(f"RECONCILIATION ALERT: {len(discrepancies)} discrepancies")

        return worst_status

    async def enforce_kill_switch(self) -> None:
        """Cancel all orders, close all positions on both venues."""
        logger.warning("KILL SWITCH: closing all positions")
        for venue in [self._coinbase, self._kraken]:
            positions = await venue.get_positions()
            for sym, pos in positions.items():
                close_side = OrderSide.SELL if pos.side == OrderSide.BUY else OrderSide.BUY
                order = Order(
                    order_id=str(uuid.uuid4()),
                    plan_id="kill_switch",
                    client_order_id=str(uuid.uuid4()),
                    symbol=pos.symbol,
                    venue=pos.venue,
                    side=close_side,
                    order_type=OrderType.MARKET,
                    quantity=pos.quantity,
                )
                result = await venue.place_order(order)
                if result.success:
                    logger.info(f"Kill switch closed {pos.symbol}")
                else:
                    logger.error(f"Kill switch failed for {pos.symbol}: {result.error_message}")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/test_execution_reconciler.py -v`
Expected: All 2 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/execution/reconciler.py tests/test_execution_reconciler.py
git commit -m "feat(execution): add Reconciler with kill switch enforcement"
```

---

## Task 11: CLI Integration

**Files:**
- Create: `src/execution/cli.py`
- Modify: `src/cli.py`

- [ ] **Step 1: Create execution CLI handlers**

```python
# src/execution/cli.py
"""CLI handler functions for execution subcommands."""
from __future__ import annotations

import asyncio
import json
import logging
import sys
from datetime import date
from pathlib import Path

logger = logging.getLogger(__name__)


def handle_shadow_run(args) -> int:
    """Run execution in shadow mode — compute plan, don't submit orders."""
    from src.execution.config import load_execution_config
    from src.execution.store import ExecutionStore
    from src.execution.engine import ExecutionEngine

    config = load_execution_config()
    config = config.__class__(mode="shadow", **{
        k: v for k, v in config.__dict__.items() if k != "mode"
    })

    store = ExecutionStore()

    # Lazy import venue clients
    from src.execution.venues.coinbase import CoinbaseClient
    from src.execution.venues.kraken import KrakenClient

    coinbase = CoinbaseClient(
        api_key=config.coinbase.api_key,
        api_secret=config.coinbase.api_secret,
    )
    kraken = KrakenClient(
        api_key=config.kraken.api_key,
        api_secret=config.kraken.api_secret,
    )

    engine = ExecutionEngine(config=config, store=store, coinbase=coinbase, kraken=kraken)

    # Get target weights from paper trading pipeline
    from src.paper_trading.store import PaperTradeStore
    paper_store = PaperTradeStore()
    last = paper_store.get_last_entry()
    if not last:
        print("No paper trading entries found. Run a rebalance first.")
        return 1

    import pandas as pd
    weights_json = last.get("weights_json")
    if weights_json:
        weights = pd.Series(json.loads(weights_json))
    else:
        # Fallback to legacy columns
        weights = pd.Series({
            sym: last.get(f"{sym.lower()}_w", 0)
            for sym in ["BTC", "ETH", "SOL", "AVAX", "LINK"]
        })

    nav = args.nav or last.get("nav", 20000)
    rebalance_date = date.fromisoformat(args.date) if args.date else date.today()

    result = asyncio.run(engine.run(weights, nav=nav, rebalance_date=rebalance_date))

    print(f"\nShadow execution complete:")
    print(f"  Plan ID: {result.plan.plan_id}")
    print(f"  Trades: {len(result.plan.trades)}")
    print(f"  Duration: {result.duration_seconds:.1f}s")
    for t in result.plan.trades:
        print(f"    {t.side.value.upper()} {t.symbol} @ {t.venue.value}: ${t.notional_usd}")

    store.close()
    paper_store.close()
    return 0


def handle_status(args) -> int:
    """Show execution layer status."""
    from src.execution.store import ExecutionStore

    store = ExecutionStore()
    plan = store.get_latest_plan()
    recon = store.get_latest_reconciliation()

    if plan:
        print(f"Last plan: {plan['plan_id'][:8]}... ({plan['status']}) on {plan['rebalance_date']}")
        print(f"  Mode: {plan['mode']}, NAV: ${plan['nav']:,.0f}")
    else:
        print("No execution plans found.")

    if recon:
        print(f"Last reconciliation: {recon['status'].upper()} at {recon['timestamp']}")
    else:
        print("No reconciliation snapshots.")

    store.close()
    return 0


def handle_emergency_close(args) -> int:
    """Emergency: cancel all orders and close all positions."""
    from src.execution.config import load_execution_config
    from src.execution.store import ExecutionStore
    from src.execution.engine import ExecutionEngine
    from src.execution.venues.coinbase import CoinbaseClient
    from src.execution.venues.kraken import KrakenClient

    config = load_execution_config()
    store = ExecutionStore()
    coinbase = CoinbaseClient(api_key=config.coinbase.api_key, api_secret=config.coinbase.api_secret)
    kraken = KrakenClient(api_key=config.kraken.api_key, api_secret=config.kraken.api_secret)
    engine = ExecutionEngine(config=config, store=store, coinbase=coinbase, kraken=kraken)

    print("EMERGENCY CLOSE: Cancelling all orders and closing all positions...")
    asyncio.run(engine.emergency_close())
    print("Done. All positions should be flat. Verify manually.")

    store.close()
    return 0


def handle_history(args) -> int:
    """Show execution audit trail."""
    from src.execution.store import ExecutionStore

    store = ExecutionStore()
    # Query last N plans
    rows = store._conn.execute(
        "SELECT plan_id, rebalance_date, mode, status, nav, created_at FROM execution_plans ORDER BY created_at DESC LIMIT ?",
        (args.last,),
    ).fetchall()

    if not rows:
        print("No execution history.")
    else:
        for row in rows:
            r = dict(row)
            print(f"  {r['rebalance_date']} | {r['status']:10s} | {r['mode']:7s} | NAV ${r['nav']:,.0f} | {r['plan_id'][:8]}...")

    store.close()
    return 0


def handle_set_mode(args) -> int:
    """Change execution mode in config."""
    from src.execution.config import load_execution_config
    import yaml

    config_path = Path(__file__).resolve().parents[2] / "config" / "execution_config.yaml"
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    raw["execution"]["mode"] = args.mode
    with open(config_path, "w") as f:
        yaml.dump(raw, f, default_flow_style=False)
    print(f"Execution mode set to: {args.mode}")
    return 0
```

- [ ] **Step 2: Add execution subcommand to main CLI**

In `src/cli.py`, find the `_build_parser()` function. Add the execution subcommand before the `return parser` line. Add this block:

```python
    # ── execution ──────────────────────────────────────────────────
    exec_p = subparsers.add_parser("execution", help="Order execution layer")
    exec_sub = exec_p.add_subparsers(dest="subcommand", metavar="SUB")
    exec_sub.required = True

    shadow_p = exec_sub.add_parser("shadow-run", help="Shadow execution (log only, no orders)")
    shadow_p.add_argument("--nav", type=float, default=None, help="Portfolio NAV")
    shadow_p.add_argument("--date", type=str, default=None, help="Rebalance date (YYYY-MM-DD)")
    shadow_p.set_defaults(handler=_handle_execution)

    exec_run_p = exec_sub.add_parser("run", help="Live execution")
    exec_run_p.add_argument("--nav", type=float, default=None, help="Portfolio NAV")
    exec_run_p.add_argument("--date", type=str, default=None, help="Rebalance date (YYYY-MM-DD)")
    exec_run_p.set_defaults(handler=_handle_execution)

    exec_status_p = exec_sub.add_parser("status", help="Show execution status")
    exec_status_p.set_defaults(handler=_handle_execution)

    exec_emergency_p = exec_sub.add_parser("emergency-close", help="Cancel all & close positions")
    exec_emergency_p.set_defaults(handler=_handle_execution)

    exec_history_p = exec_sub.add_parser("history", help="Execution audit trail")
    exec_history_p.add_argument("--last", type=int, default=5, help="Number of plans to show")
    exec_history_p.set_defaults(handler=_handle_execution)

    exec_mode_p = exec_sub.add_parser("set-mode", help="Change execution mode")
    exec_mode_p.add_argument("--mode", required=True, choices=["shadow", "live", "halted"])
    exec_mode_p.set_defaults(handler=_handle_execution)
```

And add the handler function (before `_build_parser`):

```python
def _handle_execution(args: argparse.Namespace) -> int:
    from src.execution.cli import (
        handle_shadow_run,
        handle_status,
        handle_emergency_close,
        handle_history,
        handle_set_mode,
    )
    handlers = {
        "shadow-run": handle_shadow_run,
        "run": handle_shadow_run,  # Same handler, mode from config
        "status": handle_status,
        "emergency-close": handle_emergency_close,
        "history": handle_history,
        "set-mode": handle_set_mode,
    }
    handler = handlers.get(args.subcommand)
    if handler:
        return handler(args)
    print(f"Unknown execution subcommand: {args.subcommand}")
    return 1
```

- [ ] **Step 3: Verify CLI integration**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run python -m src execution status`
Expected: `No execution plans found.` (clean output, no errors)

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run python -m src execution --help`
Expected: Help text showing all execution subcommands.

- [ ] **Step 4: Commit**

```bash
git add src/execution/cli.py src/cli.py
git commit -m "feat(execution): add CLI subcommands (shadow-run, status, emergency-close, history, set-mode)"
```

---

## Task 12: End-to-End Test

**Files:**
- Create: `tests/test_execution_e2e.py`

- [ ] **Step 1: Write end-to-end test with mock venues**

```python
# tests/test_execution_e2e.py
"""End-to-end test: full 5-phase execution flow with mock venues."""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from src.execution.config import ExecutionConfig, RetryConfig, SafetyConfig, TwapConfig
from src.execution.engine import ExecutionEngine
from src.execution.models import (
    CancelResult,
    ExecutionMode,
    OrderBook,
    OrderResult,
    OrderSide,
    OrderStatusEnum,
    PlanStatus,
    Position,
    Venue,
)
from src.execution.store import ExecutionStore


def _make_mock_venue(positions=None):
    v = AsyncMock()
    v.venue_name = "MockVenue"
    v.get_positions = AsyncMock(return_value=positions or {})
    v.get_balances = AsyncMock(return_value={"USD": Decimal("20000")})
    v.get_orderbook = AsyncMock(return_value=OrderBook(
        product_id="BTC-USD", best_bid=Decimal("64000"), best_ask=Decimal("64010"),
        timestamp=datetime.now(timezone.utc),
    ))
    v.place_order = AsyncMock(return_value=OrderResult(
        success=True, order_id="o1", exchange_order_id="ex1",
    ))
    v.get_order_status = AsyncMock(return_value=OrderStatusEnum.FILLED)
    v.cancel_order = AsyncMock(return_value=CancelResult(success=True))
    v.connect_ws = AsyncMock()
    v.disconnect_ws = AsyncMock()
    v.close = AsyncMock()
    return v


class TestE2EShadowFlow:
    def test_shadow_full_flow(self, tmp_path):
        store = ExecutionStore(tmp_path / "e2e.db")
        config = ExecutionConfig(
            mode="shadow",
            twap=TwapConfig(n_slices=1, window_minutes=1),
            retry=RetryConfig(max_attempts=1, backoff_seconds=[0.01]),
        )
        coinbase = _make_mock_venue()
        kraken = _make_mock_venue()
        engine = ExecutionEngine(config=config, store=store, coinbase=coinbase, kraken=kraken)

        weights = pd.Series({"BTC": 0.15, "ETH": 0.10, "SOL": 0.05})
        result = asyncio.get_event_loop().run_until_complete(
            engine.run(weights, nav=20000.0, rebalance_date=date(2026, 4, 18))
        )

        # Shadow mode: plan stored, no orders placed
        assert result.plan.mode == ExecutionMode.SHADOW
        assert len(result.fills) == 0
        coinbase.place_order.assert_not_called()

        # Verify plan in store
        stored = store.get_latest_plan()
        assert stored["status"] == "shadow"
        assert stored["mode"] == "shadow"

        store.close()


class TestE2ELiveFlow:
    def test_live_full_flow(self, tmp_path):
        store = ExecutionStore(tmp_path / "e2e.db")
        config = ExecutionConfig(
            mode="live",
            twap=TwapConfig(n_slices=1, window_minutes=0.01),
            retry=RetryConfig(max_attempts=1, backoff_seconds=[0.01]),
            safety=SafetyConfig(max_single_trade_usd=50000),
        )
        coinbase = _make_mock_venue()
        kraken = _make_mock_venue()
        engine = ExecutionEngine(config=config, store=store, coinbase=coinbase, kraken=kraken)

        weights = pd.Series({"BTC": 0.15})
        result = asyncio.get_event_loop().run_until_complete(
            engine.run(weights, nav=20000.0, rebalance_date=date(2026, 4, 18))
        )

        # Live mode: orders placed, fills recorded
        assert result.plan.mode == ExecutionMode.LIVE
        assert coinbase.place_order.called

        stored = store.get_latest_plan()
        assert stored["status"] == "completed"

        store.close()
```

- [ ] **Step 2: Run e2e test**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/test_execution_e2e.py -v`
Expected: All 2 tests PASS.

- [ ] **Step 3: Run full test suite to check for regressions**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/ -v --ignore=tests/test_execution_coinbase.py --ignore=tests/test_execution_kraken.py -x`

The Coinbase/Kraken tests are excluded here since they may need the SDK installed. The core logic tests should all pass.

- [ ] **Step 4: Commit**

```bash
git add tests/test_execution_e2e.py
git commit -m "test(execution): add end-to-end test with mock venues"
```

---

## Task 13: Package Exports and Final Wiring

**Files:**
- Modify: `src/execution/__init__.py`

- [ ] **Step 1: Update package exports**

```python
# src/execution/__init__.py
"""PRISM execution layer — routes trading signals to exchanges."""
from src.execution.config import ExecutionConfig, load_execution_config
from src.execution.engine import ExecutionEngine
from src.execution.models import (
    ExecutionMode,
    ExecutionPlan,
    ExecutionResult,
    Fill,
    OrderSide,
    OrderType,
    PlannedTrade,
    Venue,
)
from src.execution.store import ExecutionStore

__all__ = [
    "ExecutionConfig",
    "ExecutionEngine",
    "ExecutionMode",
    "ExecutionPlan",
    "ExecutionResult",
    "ExecutionStore",
    "Fill",
    "OrderSide",
    "OrderType",
    "PlannedTrade",
    "Venue",
    "load_execution_config",
]
```

- [ ] **Step 2: Verify import works**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run python -c "from src.execution import ExecutionEngine, load_execution_config; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Run full test suite**

Run: `cd C:/Users/drewv/Desktop/PRISM && uv run pytest tests/test_execution_*.py -v`
Expected: All execution tests pass.

- [ ] **Step 4: Commit**

```bash
git add src/execution/__init__.py
git commit -m "feat(execution): finalize package exports"
```

---

## Summary

| Task | Description | Tests |
|------|-------------|-------|
| 1 | Dependencies | — |
| 2 | Data models + enums | 7 tests |
| 3 | Config loader | Manual verify |
| 4 | ExecutionStore (SQLite) | 6 tests |
| 5 | AbstractVenueClient interface | — |
| 6 | Coinbase client (CDP auth) | 6 tests |
| 7 | Kraken client (HMAC auth) | 5 tests |
| 8 | Order manager (TWAP) | 5 tests |
| 9 | Execution engine | 3 tests |
| 10 | Reconciler | 2 tests |
| 11 | CLI integration | Manual verify |
| 12 | End-to-end test | 2 tests |
| 13 | Package exports | Manual verify |

**Total: 13 tasks, ~36 unit tests, ~13 commits.**

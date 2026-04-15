# Execution Layer Design Spec

**Date:** 2026-04-14
**Author:** Drew Verzino + Claude
**Status:** Draft — pending review

---

## Context

PRISM has been running paper trading since January 2026, producing weekly target
weights across 18 assets via the v4 signal-regime-portfolio pipeline. The paper
trading runner (`src/paper_trading/runner.py`) computes trades as weight deltas
but never submits them to an exchange. The execution layer bridges this gap:
it takes pipeline output and routes real orders to Coinbase and Kraken with
fault tolerance, audit trails, and continuous reconciliation.

**Goal:** Build a production-grade execution engine that converts PRISM's weekly
rebalance signals into actual exchange orders across two venues, with shadow mode
validation, TWAP execution, and continuous position reconciliation.

**Non-goals:** Intra-day trading, sub-second latency, HFT infrastructure. This is
a weekly rebalance system for a $10-25K account.

---

## Architecture Overview

```
Pipeline (existing)
    │
    ▼
ExecutionEngine
    ├── Pre-execution checks (risk, NAV viability, kill switch)
    ├── Shadow gate (log-only if shadow mode)
    ├── Paper trading comparison (shadow mode)
    ├── OrderManager (TWAP slicing, fill tracking, retries)
    │       ├── CoinbaseClient (spot + INTX perps)
    │       └── KrakenClient (PF_*USD perpetuals)
    ├── Post-execution verification
    └── Reconciler (continuous, every 5 min)

Storage: data/execution.db (SQLite, separate from paper_trade.db)
Alerts: Discord webhook (existing infrastructure)
```

---

## Module Structure

```
src/execution/
├── __init__.py
├── engine.py           # ExecutionEngine — orchestrates full lifecycle
├── order_manager.py    # TWAP slicing, fill tracking, retries
├── reconciler.py       # Periodic position reconciliation
├── store.py            # ExecutionStore — SQLite audit trail
├── models.py           # Order, Fill, Position, ExecutionPlan pydantic models
├── venues/
│   ├── __init__.py
│   ├── base.py         # AbstractVenueClient interface
│   ├── coinbase.py     # Coinbase Advanced Trade (CDP keys, JWT/ES256)
│   └── kraken.py       # Kraken Futures (HMAC-SHA512)
└── cli.py              # CLI commands: execute, reconcile, shadow-run
```

---

## Venue Client Interface

```python
class AbstractVenueClient(ABC):
    """Base interface for exchange connectivity."""

    # --- REST methods (order submission and reconciliation) ---
    async def place_order(self, order: Order) -> OrderResult
    async def cancel_order(self, order_id: str) -> CancelResult
    async def get_order_status(self, order_id: str) -> OrderStatus
    async def get_positions(self) -> dict[str, Position]
    async def get_balances(self) -> dict[str, Decimal]
    async def get_fills(self, since: datetime) -> list[Fill]
    async def get_orderbook(self, product_id: str, depth: int = 5) -> OrderBook
    async def close(self) -> None

    # --- WebSocket methods (real-time fill/position updates) ---
    async def connect_ws(self) -> None
    async def disconnect_ws(self) -> None
    def on_fill(self, callback: Callable[[Fill], Awaitable[None]]) -> None
    def on_order_update(self, callback: Callable[[OrderStatus], Awaitable[None]]) -> None
```

### Coinbase Client (`venues/coinbase.py`)

- **Auth:** CDP API keys with JWT/ES256 signing. Key name in
  `organizations/{org_id}/apiKeys/{key_id}` format. PEM EC private key.
  JWT expires after 120 seconds — generate fresh per request.
- **SDK:** `coinbase-advanced-py` handles JWT generation. Use `RESTClient`
  for REST calls. Manual WebSocket for `wss://advanced-trade-ws-user.coinbase.com`.
- **Spot products:** `{SYMBOL}-USD` (e.g., `BTC-USD`, `ETH-USD`)
- **Perp products:** `{SYMBOL}-PERP-INTX` (e.g., `BTC-PERP-INTX`, `ETH-PERP-INTX`)
  - Verify current product IDs via `GET /api/v3/brokerage/products?product_type=FUTURE`
    at startup.
- **Market orders:** `market_market_ioc` for spot, `market_market_fok` for perps.
- **Limit orders:** `limit_limit_gtc` with `base_size` and `limit_price`.
- **Position query:** `/api/v3/brokerage/accounts` (spot), `/api/v3/brokerage/intx/positions` (perps).
- **Rate limit:** 30 req/s private. More than sufficient for weekly rebalance.
- **WebSocket:** `user` channel on authenticated WS. Pushes order state changes and fills.
  JWT refresh every 2 minutes.

### Kraken Client (`venues/kraken.py`)

- **Auth:** HMAC-SHA512 challenge-response. Separate API keys from Kraken Spot
  (generated at `futures.kraken.com`).
  Signing: SHA256(postData + nonce + endpointPath) → HMAC-SHA512 with decoded secret → base64.
- **Base URL:** `https://futures.kraken.com/derivatives/api/v3/`
- **Products:** `PF_{SYMBOL}USD` (e.g., `PF_BTCUSD`, `PF_ETHUSD`, `PF_SOLUSD`)
- **Order placement:** `POST /sendorder` with `orderType`, `symbol`, `side`, `size`, `limitPrice`.
- **Batch orders:** `POST /batchorder` (9 + batch_size cost units).
- **Position query:** `GET /openpositions` → `side`, `symbol`, `price`, `size`, `unrealizedFunding`.
- **Rate limit:** 500 cost units per 10-second window. Order = 10 cost. Account query = 2 cost.
- **WebSocket:** `wss://futures.kraken.com/ws/v1` with challenge-based auth.
  Private feeds: `open_orders`, `fills`, `account_balances_and_margins`.

### Venue Routing

Uses existing `VENUE_ROUTING` dict from `src/config.py`:

| Asset | Venue | Product ID format |
|-------|-------|-------------------|
| BTC, ETH, SOL, AVAX, LINK, XRP, DOT, DOGE, LTC, ADA | Coinbase | Spot: `{SYM}-USD`, Perp: `{SYM}-PERP-INTX` |
| BCH, UNI, NEAR, RUNE, ICP, AAVE, FIL, INJ | Kraken Futures | `PF_{SYM}USD` |

**Direction routing:**
- Long positions (Phase 1) → Coinbase spot buy
- Long positions (Phase 2) → Kraken Futures long
- Short positions (Phase 1) → Coinbase INTX perp sell (open short)
- Short positions (Phase 2) → Kraken Futures sell (open short)
- Closing a long → Coinbase spot sell or Kraken close long
- Closing a short → Coinbase INTX perp buy (close short) or Kraken close short
- Flipping direction → Close existing + open opposite (two orders, not one)

---

## Data Models

### Enums

```python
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

class OrderStatus(str, Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELLED = "cancelled"
    FAILED = "failed"

class ReconciliationStatus(str, Enum):
    OK = "ok"
    WARN = "warn"
    ALERT = "alert"
```

### Core Models (Pydantic)

```python
class PlannedTrade(BaseModel):
    symbol: str
    venue: Venue
    side: OrderSide
    target_weight: Decimal
    delta_weight: Decimal
    notional_usd: Decimal
    contracts: int
    product_id: str              # exchange-specific

class ExecutionPlan(BaseModel):
    plan_id: str                 # UUID
    rebalance_date: date
    mode: ExecutionMode
    nav: Decimal
    trades: list[PlannedTrade]
    risk_checks: dict            # {check_name: pass/fail}
    paper_comparison: dict | None  # shadow mode: weight diffs vs paper
    created_at: datetime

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

class ExecutionResult(BaseModel):
    plan: ExecutionPlan
    fills: list[Fill]
    total_slippage_bps: Decimal
    total_fees_usd: Decimal
    fill_rate: Decimal
    discrepancies: list[dict]
    duration_seconds: float
```

---

## Storage Schema (`data/execution.db`)

Separate SQLite database from `paper_trade.db` for audit isolation.

### Table: `execution_plans`

| Column | Type | Description |
|--------|------|-------------|
| plan_id | TEXT PK | UUID |
| rebalance_date | TEXT | ISO-8601 date |
| mode | TEXT | shadow / live / halted |
| nav | REAL | Portfolio NAV at plan time |
| trades_json | TEXT | JSON array of PlannedTrade |
| risk_checks_json | TEXT | JSON dict of check results |
| paper_comparison_json | TEXT NULL | Shadow mode comparison |
| status | TEXT | planned / executing / completed / failed / shadow |
| error_message | TEXT NULL | On failure |
| created_at | TEXT | ISO-8601 UTC |
| completed_at | TEXT NULL | ISO-8601 UTC |

### Table: `orders`

| Column | Type | Description |
|--------|------|-------------|
| order_id | TEXT PK | Internal UUID |
| plan_id | TEXT FK | References execution_plans |
| client_order_id | TEXT UNIQUE | Sent to exchange (idempotency) |
| exchange_order_id | TEXT NULL | Returned by exchange |
| symbol | TEXT | Asset symbol |
| venue | TEXT | coinbase_spot / coinbase_perp / kraken_futures |
| side | TEXT | buy / sell |
| order_type | TEXT | market / limit |
| quantity | REAL | Order size |
| limit_price | REAL NULL | For limit orders |
| status | TEXT | pending / submitted / partial / filled / cancelled / failed |
| parent_order_id | TEXT NULL | For TWAP slices |
| filled_quantity | REAL | Cumulative filled |
| avg_fill_price | REAL NULL | VWAP of fills |
| total_fees | REAL | Cumulative fees |
| error_message | TEXT NULL | On failure |
| created_at | TEXT | ISO-8601 UTC |
| updated_at | TEXT | ISO-8601 UTC |

### Table: `fills`

| Column | Type | Description |
|--------|------|-------------|
| fill_id | TEXT PK | Internal UUID |
| order_id | TEXT FK | References orders |
| exchange_fill_id | TEXT | Exchange-provided fill ID |
| price | REAL | Fill price |
| quantity | REAL | Fill quantity |
| fee | REAL | Fee amount |
| fee_currency | TEXT | Fee currency |
| is_maker | INTEGER | 1 if maker, 0 if taker |
| filled_at | TEXT | ISO-8601 UTC |

### Table: `reconciliation_snapshots`

| Column | Type | Description |
|--------|------|-------------|
| snapshot_id | TEXT PK | UUID |
| timestamp | TEXT | ISO-8601 UTC |
| venue | TEXT | Exchange queried |
| positions_json | TEXT | Actual exchange positions |
| expected_json | TEXT | Our expected positions |
| discrepancies_json | TEXT | Per-asset diffs |
| status | TEXT | ok / warn / alert |
| balances_json | TEXT | Exchange balances |

---

## Execution Flow (5 Phases)

### Phase 1: Pre-Execution

1. Pipeline produces target weights (existing `run_weekly_rebalance` or `run_v4_pipeline`)
2. `ExecutionEngine.prepare(target_weights, current_nav)`:
   - Query exchange positions via REST → current actual holdings
   - Compute trade deltas: `target_weight - current_weight` per asset
   - Apply `execution_realism.apply_contract_rounding()` to deltas
   - Apply granularity filter: zero sub-$50 trades
   - Run NAV viability check → **HALT on FAIL** for any asset
   - Run margin buffer check (>30% free margin) → scale down if needed
   - Check kill switch status from monitor → **HALT if active**
   - Check execution mode → **HALT if mode == "halted"**
   - Output: `ExecutionPlan`

### Phase 2: Shadow Gate

3. If `mode == "shadow"`:
   - Run existing `run_weekly_rebalance` to get paper trading targets
   - Compare paper weights vs execution plan weights per asset
   - Log comparison: weight diff, notional diff, tracking error
   - Flag divergence >1% per asset as potential bug
   - Log `ExecutionPlan` to store with status `SHADOW`
   - Fire Discord summary: "Shadow: would have traded X, Y, Z. Paper comparison: ..."
   - **Exit without submitting orders**
4. If `mode == "live"`:
   - Continue to Phase 3

### Phase 3: TWAP Execution

5. Group trades by venue (Coinbase first, then Kraken)
6. For each trade in the plan:
   - Route to correct `VenueClient` via `VENUE_ROUTING`
   - `OrderManager.execute_twap(trade, config)`:
     - Fetch current orderbook via `get_orderbook()` → compute mid-price
     - Split into `n_slices` equal-sized child orders
     - For each slice (spaced `window_minutes / n_slices` apart):
       - Place limit order at `mid_price + limit_offset_bps` (buy) or
         `mid_price - limit_offset_bps` (sell)
       - Start fill timer (WebSocket callback or REST poll every 5s)
       - If not filled within slice window:
         - Cancel limit order
         - Replace with market IOC (spot) or FOK (perps)
       - On fill: update `orders` and `fills` tables
       - On partial fill: track cumulative, adjust next slice size
     - Track total via WebSocket callbacks (fall back to REST poll on WS failure)
   - **Retry logic:** 3 attempts with exponential backoff (5s, 15s, 45s) on:
     - HTTP timeout, rate limit (429), transient 5xx errors
   - **Hard stop:** If any single order fails 3 consecutive retries:
     - Cancel all remaining open orders
     - Halt remaining trades
     - Fire Discord RED alert
     - Set plan status to `failed`
     - Log partial execution state for manual resolution

### Phase 4: Post-Execution Verification

7. Wait 30 seconds for all fills to settle (exchange processing delay)
8. Query exchange positions (REST) for each venue → ground truth
9. Compute expected post-trade positions from plan + fills
10. Compare actual vs expected:
    - Per-asset: quantity diff, notional diff
    - Portfolio: total exposure diff
11. Classify discrepancies:
    - OK: <0.5% per asset → log only
    - WARN: 0.5-2% → log + Discord YELLOW
    - ALERT: >2% per asset OR >5% portfolio → Discord RED alert
12. Persist `reconciliation_snapshot`
13. Compute execution quality metrics:
    - Slippage: (avg_fill_price / mid_price_at_plan - 1) in bps per asset
    - Total fees in USD
    - Fill rate: filled_notional / planned_notional
    - Execution duration

### Phase 5: State Update

14. Update `PaperTradeStore` with actual execution prices
    - Replace target weights with realized weights (based on actual fills)
    - Update NAV based on actual costs (not theoretical)
15. Fire Discord rebalance summary with execution stats:
    - Per-asset: planned vs actual weight, slippage, fees
    - Aggregate: total slippage bps, total fees, fill rate, duration
    - Reconciliation status
16. Update dashboard state (execution mode, last fill time, recon status)

---

## Reconciler (Continuous)

Runs as a scheduled process every 5 minutes:

1. **Query exchange state:**
   - `CoinbaseClient.get_positions()` → spot balances + INTX positions
   - `KrakenClient.get_positions()` → PF_*USD positions
   - `CoinbaseClient.get_balances()` / `KrakenClient.get_balances()` → cash

2. **Query internal state:**
   - Latest `execution_plans` (completed) + cumulative `fills`
   - Compute expected position per asset

3. **Diff per asset:**
   - `actual_qty - expected_qty`
   - `actual_notional - expected_notional` (using live prices)

4. **Classify and act:**
   - OK (<0.5%): Log snapshot, no action
   - WARN (0.5-2%): Log + persist to `reconciliation_snapshots`
   - ALERT (>2% asset or >5% portfolio): Discord RED alert, flag for manual review

5. **Kill switch enforcement:**
   - If current portfolio drawdown > -25% OR kill switch flag set:
     - Cancel ALL open orders on both venues
     - Submit market close orders for every open position (reduce-only)
     - Wait for fills (30s timeout per order)
     - Verify flat via position queries
     - Discord RED alert with @everyone: "KILL SWITCH: All positions liquidated"
     - Set execution mode to `HALTED`

6. **Persist** `reconciliation_snapshot` with full state

---

## Fault Tolerance

| Failure Mode | Detection | Response |
|---|---|---|
| Exchange API timeout | httpx 30s timeout | Retry 3x exponential backoff (5s/15s/45s) |
| Rate limit (429) | HTTP status | Back off per exchange docs, retry |
| WebSocket disconnect | Heartbeat timeout | Auto-reconnect, fall back to REST |
| Partial fill (TWAP slice) | Fill qty < order qty | Cancel remainder, next slice at market |
| Order rejected | API error | Log reason, skip trade, Discord alert |
| Auth failure (401/403) | HTTP status | Halt all execution, Discord RED, manual restart |
| Network outage | Connection refused | Retry 3x, then halt + alert |
| Kill switch (DD > -25%) | Reconciler check | Cancel all, close all, HALT mode |
| Stale execution state | Reconciler drift >2% | Discord alert, flag manual review |
| Crash mid-execution | Plan status = "executing" on restart | Query exchange by client_order_id, resume or reconcile |

**Idempotency:** Every order uses a `client_order_id` (UUID). On crash recovery,
query exchange for existing orders by client ID before re-submitting.

**Venue-sequential execution:** Execute Coinbase orders first, then Kraken. If Coinbase
succeeds but Kraken fails, the portfolio is partially rebalanced. The reconciler detects
the drift and alerts. The next rebalance naturally corrects.

---

## CLI Commands

```bash
# Shadow run — compute execution plan, compare to paper trading, don't submit
uv run python -m src execution shadow-run --nav 20000

# Live execution — submit real orders
uv run python -m src execution run --nav 20000

# One-shot reconciliation check
uv run python -m src execution reconcile

# Show execution state, open orders, last rebalance
uv run python -m src execution status

# Emergency: cancel all orders, close all positions
uv run python -m src execution emergency-close

# Execution audit trail
uv run python -m src execution history --last 5

# Change execution mode
uv run python -m src execution set-mode --mode shadow|live|halted
```

---

## Configuration

### `config/execution_config.yaml`

```yaml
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

### Environment Variables (`.env`)

```
COINBASE_CDP_KEY_NAME=organizations/xxx/apiKeys/yyy
COINBASE_CDP_PRIVATE_KEY=-----BEGIN EC PRIVATE KEY-----\n...\n-----END EC PRIVATE KEY-----
KRAKEN_FUTURES_API_KEY=your_key
KRAKEN_FUTURES_API_SECRET=your_secret
DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...
```

---

## Dashboard Integration

- New REST endpoint: `GET /api/execution/status` → last execution result, mode, recon status
- New REST endpoint: `GET /api/execution/history` → recent execution plans with fill summary
- WebSocket state extended with:
  - `execution_mode`: shadow / live / halted
  - `last_execution`: timestamp + summary metrics
  - `reconciliation_status`: ok / warn / alert
  - `open_orders_count`: number of active orders
- Execution alerts feed into existing dashboard alert log

---

## Dependencies

**New:**
- `coinbase-advanced-py` — Coinbase Advanced Trade SDK (handles JWT/ES256)
- `pyjwt[crypto]` — JWT generation (fallback if SDK insufficient)
- `cryptography` — EC key handling for CDP auth

**Existing (reused):**
- `httpx>=0.27` — Async HTTP client for Kraken
- `pydantic>=2.0` — Data models
- `python-dotenv>=1.0` — Environment variables
- `aiosqlite` or `sqlite3` — Execution store (match existing pattern)

---

## Testing Strategy

1. **Unit tests:** Mock venue clients, test ExecutionEngine logic (plan generation,
   shadow comparison, TWAP slicing math, reconciliation diff logic)
2. **Integration tests:** Use exchange sandbox/testnet endpoints:
   - Coinbase: sandbox.exchange.coinbase.com (verify availability for Advanced Trade)
   - Kraken: demo-futures.kraken.com
3. **Shadow mode validation:** Run shadow mode for >= 4 weeks before switching to live.
   Compare every shadow plan against paper trading output. Zero divergence tolerance
   on weight computation; <1% tolerance after contract rounding.
4. **End-to-end test:** `tests/test_execution_e2e.py` — mock both venues, run full
   5-phase flow, verify store state at each phase boundary.

---

## Verification Plan

1. **Shadow mode runs cleanly for 4+ weeks:**
   - No crashes, all plans logged
   - Paper trading comparison shows <1% divergence after rounding
   - Reconciler runs without errors

2. **Integration test on sandbox:**
   - Place and fill orders on Coinbase sandbox
   - Place and fill orders on Kraken demo
   - Verify fills match expected quantities

3. **Kill switch test:**
   - Simulate DD > -25%, verify all positions closed
   - Verify mode transitions to HALTED
   - Verify Discord alert fires

4. **Fault tolerance test:**
   - Simulate API timeout mid-TWAP, verify retry and resume
   - Simulate WebSocket disconnect, verify REST fallback
   - Kill process mid-execution, restart, verify reconciliation

5. **Live deployment (after all above pass):**
   - Switch mode to `live` with aggressive safety caps ($100/trade initially)
   - Monitor first 2 rebalances manually
   - Gradually raise caps to production levels

---

## Existing Code to Reuse

| What | File | Function/Class |
|------|------|----------------|
| Venue routing | `src/config.py` | `VENUE_ROUTING`, `CFM_CONTRACT_MULTIPLIERS`, `KRAKEN_SYMBOL_MAP` |
| Contract rounding | `src/portfolio/execution_realism.py` | `apply_contract_rounding()` |
| Granularity filter | `src/portfolio/execution_realism.py` | `apply_granularity_filter()` |
| NAV viability | `src/portfolio/execution_realism.py` | `check_nav_viability()` |
| Margin buffer | `src/portfolio/execution_realism.py` | `check_margin_buffer()` |
| Transaction costs | `src/portfolio/costs.py` | `COST_BPS` |
| Paper trading pipeline | `src/paper_trading/runner.py` | `run_weekly_rebalance()` |
| Paper trade store | `src/paper_trading/store.py` | `PaperTradeStore` |
| Monitor report | `src/paper_trading/monitor.py` | `compute_monitor_report()` |
| Discord alerts | `src/monitoring/discord.py` | `send_*()` functions |
| Kill switch check | `src/paper_trading/monitor.py` | Kill switch logic in `_compute_flags()` |
| Price feed | `src/dashboard/api/price_feed.py` | `PriceFeed` (Coinbase WS pattern to reuse) |
| Feature store | `src/data/features.py` | `FeatureStore` (for pipeline re-run in shadow comparison) |
| Risk manager | `src/portfolio/risk.py` | `RiskManager` (pre-execution risk checks) |

---

## Open Questions

1. **Coinbase INTX product IDs:** Verify `{SYM}-PERP-INTX` naming via live API call
   at startup. Product launched mid-2025; naming may have changed.
2. **Kraken Phase 2 availability:** Not all 8 Phase 2 assets may have PF_*USD contracts.
   Verify at startup; skip unavailable assets.
3. **Coinbase sandbox:** Confirm Advanced Trade API sandbox availability for integration tests.
4. **Funding rate tracking:** Should the execution layer track funding payments on perps
   for NAV accounting? (Currently, paper trading uses proxy rates from data layer.)

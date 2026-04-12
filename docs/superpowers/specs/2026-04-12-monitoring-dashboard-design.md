# PRISM Monitoring & Dashboard System — Design Spec

**Date:** 2026-04-12
**Status:** Draft
**Author:** Drew + Claude

---

## Context

PRISM's paper trading infrastructure (running since Jan 2026) has a complete backend —
weekly rebalance orchestration, daily risk monitoring, signal pipeline — but the
presentation layer is CLI-only. There is no web dashboard, no push notifications, and
no way to check system status without SSH-ing in and running commands.

This design adds three capabilities:
1. **Monitoring service** — hourly risk checks with Discord webhook alerts
2. **REST API** — FastAPI backend exposing portfolio, regime, signal, and risk data
3. **Web dashboard** — React SPA with three views (Portfolio, Regime/Signals, Risk)

The system is designed for single-user paper trading today but structured for VPS
deployment and live trading tomorrow.

---

## Architecture Overview

Three independent processes share SQLite as the data layer:

```
┌─────────────────┐     ┌──────────────┐     ┌──────────────────┐
│  Monitor Service│     │  FastAPI      │     │  React SPA       │
│  (hourly cron)  │────▶│  API Server   │◀────│  (Vite+TS)       │
│                 │     │  :8000        │     │  :5173 (dev)     │
│  - Risk checks  │     │               │     │  :8000 (prod)    │
│  - Discord push │     │  Reads from:  │     │                  │
│  - DB writes    │     │  - paper_trade│     │  Polls /api/*    │
│                 │     │  - prism.db   │     │  every 60s       │
└────────┬────────┘     │  - monitor.db │     │                  │
         │              └──────────────┘     │  3 views:        │
         ▼                                    │  - Portfolio     │
  ┌──────────────┐                            │  - Regime/Signal │
  │  SQLite DBs  │                            │  - Risk          │
  │  + Discord   │                            └──────────────────┘
  └──────────────┘
```

**Key design principle:** Decoupled. The monitor writes to DB and fires webhooks.
The API reads from DB. The frontend polls the API. Each can restart independently.
No shared state beyond SQLite.

---

## 1. Monitor Service (`src/monitoring/`)

### 1.1 Purpose

Extend the existing `src/paper_trading/monitor.py` with:
- Persistent monitor history (not just latest snapshot)
- Discord webhook alerts on state transitions
- Hourly scheduling via Windows Task Scheduler (local) or cron/systemd (VPS)

### 1.2 Components

#### `scheduler.py` — Entry point

```python
# Invoked hourly: uv run python -m src.monitoring.scheduler
def run_monitor_cycle():
    """Single monitoring cycle: check → persist → alert."""
    # 1. Load configs and stores
    config = load_monitor_config()
    paper_store = PaperTradeStore(config.paper_trade_db_path)
    data_store = DataStore(config.prism_db_path)
    monitor_store = MonitorStore(config.monitor_db_path)

    # 2. Compute report (reuses existing compute_monitor_report)
    report = compute_monitor_report(paper_store, data_store, config.risk_config)

    # 3. Persist to monitor.db
    monitor_store.insert_snapshot(report)

    # 4. Check for state transitions → fire Discord alerts
    prev = monitor_store.get_previous_snapshot()
    alerts = compute_alerts(report, prev)
    if alerts:
        discord = DiscordClient(config.discord_webhook_url)
        for alert in alerts:
            discord.send(alert)
        monitor_store.log_alerts(alerts)
```

#### `discord.py` — Webhook client

Discord webhook integration with rich embeds. Reuses the pattern from Credit-Spread.

**Alert types and triggers:**

| Alert | Trigger | Embed Color | Mentions |
|-------|---------|-------------|----------|
| Regime change | `report.regime != prev.regime` | Blue | None |
| Drawdown YELLOW | DD crosses below -15% | Yellow | None |
| Kill switch RED | DD crosses below -25% | Red | @everyone |
| Rebalance summary | After `run_weekly_rebalance()` | Green | None |
| Data stale | Any source >3 days stale | Yellow | None |
| Sharpe warning | 13w rolling Sharpe < 0.0 | Yellow | None |
| Recovery | Overall status improves (RED→YELLOW or YELLOW→GREEN) | Green | None |

**Embed format (example — regime change):**

```
🔄 Regime Change: Trending → Stress
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Exposure scalar: 1.00 → 0.40
Book weights: TFL 0.55→0.20 | TFS 0.20→0.05 | CTL 0.15→0.55 | CTS 0.10→0.20
NAV: $21,432 | DD: -8.2% | 13w Sharpe: 0.62
Timestamp: 2026-04-12 14:00 ET
```

**Deduplication:** Alerts include a `alert_key` (type + date-hour). The `alert_log`
table tracks sent alerts. Same alert_key is not sent twice within 6 hours.

#### `store.py` — MonitorStore

New SQLite database: `data/monitor.db`

**Tables:**

```sql
CREATE TABLE monitor_snapshots (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT NOT NULL,           -- ISO-8601
    overall_status TEXT NOT NULL,        -- GREEN / YELLOW / RED
    nav         REAL,
    drawdown    REAL,
    rolling_sharpe REAL,
    regime_state TEXT,
    exposure_scalar REAL,
    kill_switch_active INTEGER DEFAULT 0,
    flags_json  TEXT,                    -- JSON array of MonitorFlag dicts
    data_freshness_json TEXT,            -- JSON dict of source staleness
    weeks_logged INTEGER
);

CREATE TABLE alert_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT NOT NULL,
    alert_type  TEXT NOT NULL,           -- regime_change, dd_yellow, kill_switch, etc.
    alert_key   TEXT NOT NULL,           -- dedup key (type + date-hour)
    payload_json TEXT,                   -- full alert content
    sent        INTEGER DEFAULT 1       -- 1 = sent successfully
);

CREATE INDEX idx_snapshots_ts ON monitor_snapshots(timestamp);
CREATE INDEX idx_alerts_key ON alert_log(alert_key);
```

#### `config.py` — Monitor configuration

```yaml
# config/monitor_config.yaml
discord_webhook_url: ${DISCORD_WEBHOOK_URL}  # from .env
schedule:
  start_hour: 8       # ET
  end_hour: 23         # ET
  overnight_hour: 3    # single overnight check
  interval_minutes: 60
alert_cooldown_hours: 6
```

### 1.3 Integration with existing rebalance

The Friday rebalance (`src/paper_trading/runner.py`) gains a post-rebalance hook:

```python
# In run_weekly_rebalance(), after insert_entry():
if discord_webhook_url:
    discord = DiscordClient(discord_webhook_url)
    discord.send_rebalance_summary(summary)
```

This is a lightweight addition — the runner imports from `src/monitoring/discord.py`.

---

## 2. FastAPI Backend (`src/dashboard/api/`)

### 2.1 Purpose

Read-only REST API that exposes PRISM data to the React frontend. No auth for V1
(localhost-only). CORS configured for `localhost:5173` (dev) and `localhost:8000` (prod).

### 2.2 Entry point

```python
# src/dashboard/api/main.py
app = FastAPI(title="PRISM Dashboard API", version="1.0.0")
app.include_router(portfolio_router, prefix="/api/portfolio")
app.include_router(regime_router, prefix="/api/regime")
app.include_router(signals_router, prefix="/api/signals")
app.include_router(risk_router, prefix="/api/risk")

# Run: uv run uvicorn src.dashboard.api.main:app --port 8000
```

### 2.3 Endpoints

#### Portfolio (`/api/portfolio/`)

| Method | Path | Response | Source |
|--------|------|----------|--------|
| GET | `/summary` | Current NAV, DD, Sharpe, cumret, positions | `paper_trade.db` (latest entry) |
| GET | `/history` | Equity curve array `[{date, nav, dd, weekly_ret, sharpe}]` | `paper_trade.db` (all entries) |
| GET | `/positions` | Current weights `[{symbol, weight, forecast, notional, direction}]` | `paper_trade.db` (latest entry) |
| GET | `/benchmark` | BTC buy-and-hold equity curve for overlay | `prism.db` (ohlcv_spot BTC) |

#### Regime (`/api/regime/`)

| Method | Path | Response | Source |
|--------|------|----------|--------|
| GET | `/current` | Current regime state, exposure scalar, book weights | `paper_trade.db` (latest) |
| GET | `/history` | Regime timeline `[{date, state, tfl_w, tfs_w, ctl_w, cts_w, scalar}]` | `paper_trade.db` (all) |

#### Signals (`/api/signals/`)

| Method | Path | Response | Source |
|--------|------|----------|--------|
| GET | `/latest` | Per-asset forecasts `[{symbol, tfl, tfs, ctl, cts, net}]` | `paper_trade.db` (latest) |
| GET | `/history?symbol=BTC` | Signal history for one asset | `paper_trade.db` (all) |

#### Risk (`/api/risk/`)

| Method | Path | Response | Source |
|--------|------|----------|--------|
| GET | `/status` | Current monitor report (flags, overall status, kill switch) | `monitor.db` (latest snapshot) |
| GET | `/history` | Monitor status timeline `[{ts, status, dd, sharpe, regime}]` | `monitor.db` (all snapshots) |
| GET | `/data-freshness` | Per-source staleness `{source: {last_date, days_stale, status}}` | `monitor.db` (latest) |
| GET | `/alerts` | Recent alerts `[{ts, type, payload}]` (last 50) | `monitor.db` (alert_log) |

#### Meta

| Method | Path | Response |
|--------|------|----------|
| GET | `/api/health` | `{"status": "ok", "paper_trade_db": true, "monitor_db": true}` |
| GET | `/api/config` | Read-only paper trading config (symbols, nav, vol target) |

### 2.4 Data access pattern

Each router creates a read-only SQLite connection per request (connection pooling not
needed for single-user polling). Uses the existing `PaperTradeStore.get_all()` and
`DataStore.query()` methods.

```python
# src/dashboard/api/deps.py
def get_paper_store() -> PaperTradeStore:
    return PaperTradeStore("data/paper_trade.db")

def get_monitor_store() -> MonitorStore:
    return MonitorStore("data/monitor.db")

def get_data_store() -> DataStore:
    return DataStore("data/prism.db")
```

### 2.5 Response models

All responses use Pydantic models for serialization and validation. Dates serialized
as ISO-8601 strings. Floats rounded to 4 decimal places for weights, 2 for USD values.

---

## 3. React Frontend (`src/dashboard/web/`)

### 3.1 Stack

| Tool | Purpose |
|------|---------|
| Vite | Build tool + dev server |
| React 18 | UI framework |
| TypeScript | Type safety |
| Tailwind CSS | Utility-first styling |
| Recharts | Charts (equity curve, drawdown, Sharpe, timelines) |
| React Router | Tab/page navigation |
| TanStack Query | Data fetching + polling + caching |

**Why TanStack Query:** Handles 60s polling, stale data indicators, error states, and
cache invalidation out of the box. Much cleaner than raw `useEffect` + `setInterval`.

### 3.2 Views

#### Tab 1 — Portfolio Overview

```
┌─────────────────────────────────────────────────────────┐
│  PRISM Paper Trading Dashboard                    [tabs]│
├─────────────────────────────────────────────────────────┤
│  ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐         │
│  │ NAV  │ │CumRet│ │ DD   │ │Sharpe│ │WkRet │         │
│  │$21.4K│ │+7.2% │ │-8.2% │ │ 0.62 │ │+1.1% │         │
│  └──────┘ └──────┘ └──────┘ └──────┘ └──────┘         │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Equity Curve (NAV)              [BTC overlay]  │   │
│  │  ▁▂▃▄▅▆▇█▇▆▅▄▃▂▃▄▅▆▇█▇▆▇█                    │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
│  ┌────────────────────────┐ ┌──────────────────────┐   │
│  │  Drawdown Chart        │ │ Rolling 13w Sharpe   │   │
│  │  ▇▆▅▄▃▂▁▂▃▄▅▆▇        │ │ ▁▂▃▄▅▆▇▆▅▄▃▂▃▄     │   │
│  └────────────────────────┘ └──────────────────────┘   │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Positions                                      │   │
│  │  Asset │ Weight │ Direction │ Notional │ Trade  │   │
│  │  BTC   │  0.25  │  LONG     │  $5,358  │ +0.03  │   │
│  │  ETH   │  0.18  │  LONG     │  $3,858  │ -0.02  │   │
│  │  SOL   │  0.12  │  SHORT    │  $2,572  │  0.00  │   │
│  │  ...   │  ...   │  ...      │  ...     │  ...   │   │
│  └─────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

#### Tab 2 — Regime & Signals

```
┌─────────────────────────────────────────────────────────┐
│  Regime & Signals                                       │
├─────────────────────────────────────────────────────────┤
│  Current: TRENDING  │  Exposure: 1.00×                  │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Regime Timeline                                │   │
│  │  ████████░░░░████████████░░░░░░████████████████ │   │
│  │  Trending  Choppy  Trending  Stress  Trending   │   │
│  │       ▲        ▲                                │   │
│  │    CUSUM    CUSUM                               │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
│  Book Weight Allocation (current regime):               │
│  ┌──────────────────────────────────────┐              │
│  │ TFL ████████████████ 0.55            │              │
│  │ TFS █████           0.20            │              │
│  │ CTL ████            0.15            │              │
│  │ CTS ███             0.10            │              │
│  └──────────────────────────────────────┘              │
│                                                         │
│  Signal Heatmap (latest forecasts):                     │
│  ┌──────────────────────────────────────┐              │
│  │       │ TFL  │ TFS  │ CTL  │ CTS  │ NET  │        │
│  │  BTC  │ +0.6 │ -0.2 │ +0.1 │ -0.1 │ +0.4 │        │
│  │  ETH  │ +0.4 │ -0.3 │ +0.2 │ -0.1 │ +0.3 │        │
│  │  SOL  │ +0.8 │  0.0 │  0.0 │  0.0 │ +0.6 │        │
│  │  ...  │      │      │      │      │      │        │
│  └──────────────────────────────────────┘              │
└─────────────────────────────────────────────────────────┘
```

#### Tab 3 — Risk Monitor

```
┌─────────────────────────────────────────────────────────┐
│  Risk Monitor                                           │
├─────────────────────────────────────────────────────────┤
│           ┌──────────────┐                              │
│           │   ● GREEN    │  Overall Status              │
│           │  All Clear   │                              │
│           └──────────────┘                              │
│                                                         │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐  │
│  │ Drawdown │ │ Sharpe   │ │ ES99     │ │ Regime   │  │
│  │ ● GREEN  │ │ ● GREEN  │ │ ● GREEN  │ │ ● GREEN  │  │
│  │ DD: -8%  │ │ SR: 0.62 │ │ No brch  │ │ Trending │  │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘  │
│                                                         │
│  Data Freshness:                                        │
│  ┌──────────────────────────────────────┐              │
│  │ Source      │ Last Date │ Stale? │ ● │              │
│  │ ohlcv_spot  │ Apr 12    │ 0d     │ G │              │
│  │ funding     │ Apr 12    │ 0d     │ G │              │
│  │ coin_metrics│ Apr 11    │ 1d     │ G │              │
│  │ fear_greed  │ Apr 10    │ 2d     │ G │              │
│  │ ...         │           │        │   │              │
│  └──────────────────────────────────────┘              │
│                                                         │
│  Recent Alerts:                                         │
│  ┌──────────────────────────────────────┐              │
│  │ Apr 11 14:00 │ Regime: Choppy→Trend │ 🔄           │
│  │ Apr 08 09:00 │ Data stale: dvol     │ ⚠️           │
│  │ Apr 04 17:00 │ Rebalance complete   │ ✅           │
│  └──────────────────────────────────────┘              │
└─────────────────────────────────────────────────────────┘
```

### 3.3 Polling strategy

Using TanStack Query with `refetchInterval`:

```typescript
// Portfolio data — polls every 60s
const { data } = useQuery({
  queryKey: ['portfolio', 'summary'],
  queryFn: () => fetch('/api/portfolio/summary').then(r => r.json()),
  refetchInterval: 60_000,
  staleTime: 30_000,
});
```

**Stale indicator:** If a query fails or data is >2 min old, show a yellow "stale data"
banner at the top of the page.

---

## 4. Project Structure

```
src/
├── monitoring/                 # NEW — monitor service
│   ├── __init__.py
│   ├── scheduler.py            # hourly entry point
│   ├── discord.py              # webhook client (rich embeds)
│   ├── store.py                # MonitorStore (monitor.db CRUD)
│   └── config.py               # alert thresholds, schedule, webhook URL
│
├── dashboard/                  # NEW — API + frontend
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py             # FastAPI app factory
│   │   ├── deps.py             # dependency injection (DB connections)
│   │   ├── models.py           # Pydantic response models
│   │   └── routers/
│   │       ├── __init__.py
│   │       ├── portfolio.py    # /api/portfolio/* endpoints
│   │       ├── regime.py       # /api/regime/* endpoints
│   │       ├── signals.py      # /api/signals/* endpoints
│   │       └── risk.py         # /api/risk/* endpoints
│   │
│   └── web/                    # React SPA
│       ├── package.json
│       ├── tsconfig.json
│       ├── vite.config.ts
│       ├── tailwind.config.js
│       ├── index.html
│       └── src/
│           ├── main.tsx
│           ├── App.tsx
│           ├── api/
│           │   └── client.ts   # typed API client
│           ├── hooks/
│           │   └── usePolling.ts
│           ├── pages/
│           │   ├── Portfolio.tsx
│           │   ├── Regime.tsx
│           │   └── Risk.tsx
│           ├── components/
│           │   ├── Layout.tsx
│           │   ├── StatsCard.tsx
│           │   ├── EquityCurve.tsx
│           │   ├── DrawdownChart.tsx
│           │   ├── SharpeChart.tsx
│           │   ├── PositionsTable.tsx
│           │   ├── RegimeTimeline.tsx
│           │   ├── BookWeights.tsx
│           │   ├── SignalHeatmap.tsx
│           │   ├── TrafficLight.tsx
│           │   ├── FlagCards.tsx
│           │   ├── FreshnessMatrix.tsx
│           │   ├── AlertLog.tsx
│           │   └── StaleBanner.tsx
│           └── types/
│               └── api.ts      # TypeScript interfaces matching Pydantic models
│
├── paper_trading/              # EXISTING — minor additions only
│   ├── runner.py               # +post-rebalance Discord hook
│   └── ...
│
├── data/                       # EXISTING databases
│   ├── prism.db
│   ├── paper_trade.db
│   └── monitor.db              # NEW
│
└── config/
    ├── paper_trading_config.yaml
    └── monitor_config.yaml     # NEW
```

---

## 5. Dependencies

### Python (add to pyproject.toml)

```toml
[project.optional-dependencies]
dashboard = [
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.30.0",
    "pydantic>=2.0",
    "httpx>=0.27.0",       # for Discord webhooks (already in deps)
]
```

No new core dependencies — `httpx` is already in the project for data fetching.
FastAPI + uvicorn are the only new additions.

### JavaScript (src/dashboard/web/package.json)

```json
{
  "dependencies": {
    "react": "^18.3",
    "react-dom": "^18.3",
    "react-router-dom": "^6.28",
    "@tanstack/react-query": "^5.60",
    "recharts": "^2.13",
    "clsx": "^2.1"
  },
  "devDependencies": {
    "typescript": "^5.6",
    "vite": "^6.0",
    "@vitejs/plugin-react": "^4.3",
    "tailwindcss": "^3.4",
    "autoprefixer": "^10.4",
    "postcss": "^8.4"
  }
}
```

---

## 6. Configuration & Secrets

```bash
# .env (add to existing)
DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...
```

```yaml
# config/monitor_config.yaml
monitor:
  db_path: data/monitor.db
  discord_webhook_url: ${DISCORD_WEBHOOK_URL}
  schedule:
    start_hour_et: 8
    end_hour_et: 23
    overnight_hour_et: 3
    interval_minutes: 60
  alert_cooldown_hours: 6

dashboard:
  api_host: 127.0.0.1
  api_port: 8000
  cors_origins:
    - http://localhost:5173
    - http://localhost:8000
```

---

## 7. Deployment

### Local (V1 — paper trading)

```bash
# Start API server
uv run uvicorn src.dashboard.api.main:app --host 127.0.0.1 --port 8000

# Start frontend dev server
cd src/dashboard/web && npm install && npm run dev

# Schedule monitor (Windows Task Scheduler)
# Task: "PRISM Monitor"
# Trigger: Every 1 hour, 8am-11pm ET
# Action: uv run python -m src.monitoring.scheduler
# Working dir: C:\Users\drewv\Desktop\PRISM
```

### VPS migration path (future)

```bash
# docker-compose.yml (future)
services:
  api:
    build: .
    command: uvicorn src.dashboard.api.main:app --host 0.0.0.0 --port 8000
    volumes:
      - ./data:/app/data
    ports:
      - "8000:8000"

  web:
    build: ./src/dashboard/web
    ports:
      - "80:80"

  monitor:
    build: .
    command: python -m src.monitoring.scheduler --daemon
    volumes:
      - ./data:/app/data
```

No Docker required for V1. The same Python + Node code runs locally or in containers.

### Dev mode proxy

In development, the Vite dev server proxies `/api/*` requests to the FastAPI backend:

```typescript
// vite.config.ts
export default defineConfig({
  server: {
    proxy: {
      '/api': 'http://localhost:8000',
    },
  },
});
```

This avoids CORS issues in dev and matches the production setup where both are served
from the same origin.

---

## 8. Verification Plan

### Unit tests
- `tests/test_monitoring/test_discord.py` — webhook payload formatting, dedup logic
- `tests/test_monitoring/test_store.py` — MonitorStore CRUD, snapshot persistence
- `tests/test_monitoring/test_scheduler.py` — alert computation from report diffs
- `tests/test_dashboard/test_api.py` — FastAPI endpoint responses (TestClient)

### Integration tests
- Monitor cycle: compute report → write DB → verify snapshot persisted
- API reads: seed paper_trade.db → hit endpoint → verify response shape
- Discord: mock webhook → verify embed format (no live sends in tests)

### Manual E2E
1. Run `uv run python -m src.monitoring.scheduler` — verify monitor.db populated
2. Run API server → hit each endpoint in browser → verify JSON
3. Open React app → verify all three tabs render with real data
4. Trigger a regime change in test data → verify Discord webhook fires
5. Verify 60s polling updates the dashboard without manual refresh

---

## 9. Scope Boundaries

### In scope (V1)
- Monitor service with hourly cron + Discord alerts
- FastAPI read-only API (no auth, localhost only)
- React SPA with 3 views (Portfolio, Regime/Signals, Risk)
- 60s polling on active tab
- MonitorStore for historical snapshots
- Post-rebalance Discord summary

### Out of scope (future)
- Authentication / multi-user access
- WebSocket real-time push
- Mobile-responsive design (desktop-first)
- Trade execution integration
- P&L attribution by signal/book
- Backtesting from the dashboard
- VPS deployment / Docker / CI/CD
- HTTPS / reverse proxy setup

---

## 10. Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| SQLite write contention (monitor + rebalance) | Separate DBs: `monitor.db` vs `paper_trade.db`. WAL mode on both. |
| Discord rate limits | 6-hour alert cooldown. Max ~4 alerts/hour even in stress. |
| Stale dashboard data | TanStack Query stale indicator + yellow "data stale" banner. |
| Frontend build complexity | Vite + Tailwind minimal config. No SSR, no complex state. |
| Monitor crashes silently | Exit code 1 on error. Task Scheduler can be configured to email on failure. |

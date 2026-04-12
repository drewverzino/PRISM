# Dashboard & Monitoring System

Built 2026-04-12. Provides real-time visibility into the PRISM paper trading system
via a React dashboard and hourly Discord health-check alerts.

---

## Components

### 1. Monitoring Service (`src/monitoring/`)

Hourly health-check designed for Windows Task Scheduler. Each cycle:
1. Computes a snapshot of portfolio, regime, and risk state from SQLite
2. Persists the snapshot to `data/monitor.db` (`monitor_snapshots` table)
3. Diffs against the previous snapshot
4. Fires Discord alerts when thresholds are crossed (`alert_log` table)

**Modules:**

| File | Purpose |
|------|---------|
| `store.py` | MonitorStore: `monitor_snapshots` + `alert_log` tables in `data/monitor.db` |
| `config.py` | YAML config + env var loading (`DISCORD_WEBHOOK_URL`, schedule, cooldown) |
| `discord.py` | Rich-embed Discord webhook client, 7 alert types |
| `scheduler.py` | Single-cycle entry point with 6-hour cooldown dedup |
| `__main__.py` | `python -m src.monitoring` entry |
| `config/monitor_config.yaml` | Default configuration |

**Alert types:** regime change, kill switch, drawdown warning, rebalance summary,
data stale, Sharpe warning, recovery.

**Cooldown:** 6-hour dedup per alert type to prevent Discord spam.

### 2. Dashboard API (`src/dashboard/api/`)

FastAPI backend serving both WebSocket and REST endpoints.

**Modules:**

| File | Purpose |
|------|---------|
| `main.py` | FastAPI app, CORS, WebSocket at `/ws`, Coinbase price feed startup, NAV snapshot task |
| `ws.py` | Builds full dashboard state from SQLite, 10s cache, pushes every 2s |
| `price_feed.py` | Coinbase Advanced Trade WebSocket for live spot prices |
| `nav_store.py` | NavSnapshotStore: multi-resolution NAV persistence (1m/1h/1d) in `paper_trade.db` |
| `deps.py` | DB connection dependency injection |
| `models.py` | Pydantic response models (v4: phi, posterior, IC routing, timeframe history) |
| `routers/portfolio.py` | 4 endpoints: summary, history, positions, benchmark |
| `routers/regime.py` | 2 endpoints: current v4 posterior + phi, history |
| `routers/signals.py` | 2 endpoints: latest with per-book IC, history |
| `routers/risk.py` | 4 endpoints: status, history, data-freshness, alerts |
| `routers/history.py` | Multi-timeframe endpoints: `/api/history/nav`, `/api/history/regime` |

**Architecture decisions:**
- WebSocket is the primary data channel (not polling). Single connection pushes full
  state every 2 seconds.
- REST endpoints are kept for debugging and ad-hoc queries.
- DB state is cached for 10 seconds to avoid SQLite contention under concurrent reads.
- Coinbase price feed is a separate async task started on FastAPI startup. Connects to
  `wss://advanced-trade-ws.coinbase.com` (public endpoint, no auth required).
  Subscribes to BTC, ETH, SOL, AVAX, LINK spot tickers.
- NAV snapshot task persists MTM NAV to `nav_snapshots` table every 60 seconds at
  1-minute resolution, plus 1-hour resolution on :00 boundaries. Enables multi-timeframe
  equity curves and drawdown charts. Retention: 1m=7d, 1h=90d, 1d=3yr.
- History endpoints (`/api/history/nav`, `/api/history/regime`) serve multi-resolution
  data with `?timeframe=1m|1h|1d|1w` parameter. Weekly data comes from `paper_trade_log`;
  sub-weekly from `nav_snapshots`.

### 3. React Frontend (`src/dashboard/web/`)

Vite + React 18 + TypeScript + Tailwind CSS v4 + Recharts.

**Tabs:**

| Tab | Content |
|-----|---------|
| Portfolio | Live NAV (mark-to-market), unrealized P&L, equity curve with timeframe selector (1M/1H/1D/1W), drawdown chart, rolling Sharpe, positions table with live prices + per-asset return + P&L contribution |
| Regime | Posterior stacked area chart with timeframe selector (1D/1W), phi bar chart (TF/CT/FC from SCALAR_MATRIX), BOCPD pi_t sparkline with alarm indicator, IC routing table |
| Risk | Traffic light status, flag cards, data freshness matrix, alert log |

**Live price ticker bar** at top with green pulsing connection indicator.
Auto-reconnect on WebSocket disconnect.

**Mark-to-market formula:**
```
live_nav = base_nav * (1 + sum(weight_i * (live_price_i / ref_price_i - 1)))
```

### 4. Paper Trading Runner v4 Migration

`src/paper_trading/runner.py::_real_pipeline()` migrated from v3 4-book
(TFL/TFS/CTL/CTS) to v4 3-book (TF/CT/FC).

- Uses `compute_net_forecast_v4` with SCALAR_MATRIX + IC-proportional routing + BOCPD
- Uses `RegimeBlender.blend_v4()` for soft posteriors
- Post-rebalance Discord webhook hook fires after each rebalance
- `src/paper_trading/store.py` schema updated with v4 columns:
  `p_trending`, `p_choppy`, `p_stress`, `dominant_regime`, `tf_phi`, `ct_phi`,
  `fc_phi`, `bocpd_pi_t`, `per_asset_ic_json`

---

## Commands

```bash
# Start API server (serves dashboard + WebSocket + Coinbase price feed)
uv run uvicorn src.dashboard.api.main:app --host 127.0.0.1 --port 8000

# Start frontend dev server (development only)
cd src/dashboard/web && npm run dev

# Build frontend for production
cd src/dashboard/web && npm run build

# Run one monitor cycle (for cron/Task Scheduler)
uv run python -m src.monitoring.scheduler

# Seed demo data for dashboard testing
uv run python scripts/seed_dashboard.py [--force]
```

---

## Tests

- 16 monitoring tests (store CRUD, Discord formatting, HTTP error handling)
- 13 API tests (all endpoints with seeded v4 data)
- All 953 existing tests still pass after addition

---

## Data Flow

```
Coinbase WS ──► price_feed.py ──► in-memory price dict
                                        │
                        ┌───────────────┤
                        ▼               ▼
              nav_store.py         ws.py (10s cache)
              (1m/1h/1d)                │
                  │               WebSocket /ws ──► React Frontend (2s push)
                  ▼                                      │
           paper_trade.db                                ▼
          (nav_snapshots)            REST /api/history/* (timeframe polling)
                                         │
SQLite (paper_trade.db, monitor.db) ─────┘
```

Monitor service (hourly, separate process):
```
SQLite ──► scheduler.py ──► snapshot diff ──► Discord webhook
                │
                ▼
          monitor.db (persist)
```

# PRISM Paper Trading — Setup & Operations Guide

## Prerequisites

All four validation gates must pass before starting paper trading:

| Gate | Threshold | Status |
|------|-----------|--------|
| CPCV | ≥60% positive paths | **PASSED (100%, mean Sharpe 1.365)** |
| PBO | < 0.30 | **PASSED (0.250)** |
| DSR | p < 0.05 | **PASSED (p≈0, 1 trial)** |
| Regime stability | ≥3/4 cells | **PASSED (4/4)** |

Do not deploy live capital until paper trading has run for ≥ 4 weeks.

---

## Quick Start

### 1. Install dependencies

```bash
cd C:\Users\drewv\Desktop\PRISM
uv pip install -e ".[dev]"
```

### 2. Verify data is fresh

```bash
uv run python -m src data qc --symbols BTC ETH SOL AVAX LINK
```

All sources should show data through this week. If gaps exist, backfill first:
```bash
uv run python -m src data backfill --incremental
```

### 3. Edit configuration (optional)

Edit `config/paper_trading_config.yaml` to match your actual capital:

```yaml
paper_trading:
  starting_nav: 20000   # set to your actual starting NAV
```

### 4. Run your first weekly rebalance

```bash
# Via script
uv run python scripts/paper_trade.py

# Via CLI
uv run python -m src live compute-rebalance --nav 20000
```

### 5. Run the daily monitor

```bash
# Via script (human-readable + JSON saved to data/monitor_latest.json)
uv run python scripts/monitor.py

# Via CLI
uv run python -m src live status

# JSON only (for automation)
uv run python scripts/monitor.py --json-only
```

---

## Weekly Rebalance Procedure

**When to run:** Every Friday between 16:00–18:00 ET.

**What happens:**
1. Fetches latest OHLCV, funding rates, OI, liquidations, L/S ratio for all 5 assets
2. Runs all 4 signal books (TFL, TFS, CTL, CTS) on the full history
3. Detects current regime via rule-based classifier + HMM blend
4. Constructs target weights: vol-targeting → Carver sizing → RiskManager
5. Back-fills last week's realized return from actual price data
6. Logs everything to `data/paper_trade.db` (table: `paper_trade_log`)
7. Prints a summary with target positions and implied trades

**After running:** Review the printed `TRADE` column and execute manually:
- Positive weight → buy on Coinbase Advanced (spot)
- Negative weight → short on Coinbase CFM via nano perps

**Idempotency:** Running the script twice on the same day is safe — it skips
and returns 0. Use `--force` to overwrite today's entry.

### Command reference

```bash
# Standard weekly run
uv run python scripts/paper_trade.py

# Override NAV
uv run python scripts/paper_trade.py --nav 25000

# Overwrite today's entry
uv run python scripts/paper_trade.py --force

# Back-fill a specific date
uv run python scripts/paper_trade.py --date 2026-01-09
```

---

## Daily Monitor

Run `scripts/monitor.py` each morning. It checks:

| Check | GREEN | YELLOW | RED |
|-------|-------|--------|-----|
| Drawdown | > -15% | -15% to -25% | ≤ -25% (kill switch) |
| Rolling Sharpe (13w) | ≥ 0 | < 0 | — |
| Single-week loss | > -11.74% | — | ≤ -11.74% (ES99) |
| Data freshness | ≤ 3 days stale | 3–7 days | > 7 days |
| Regime | Trending/Choppy | Stress | — |

**Exit codes:**
- `0` — GREEN or YELLOW (normal)
- `1` — RED (action required)

**For cron/automation:**
```bash
uv run python scripts/monitor.py || your_alert_script.sh
```

---

## Kill Switch Procedures

### YELLOW (Drawdown warning, -15% to -25%)

No position changes required yet. Do:
1. Run monitor daily
2. Confirm all data sources are fresh
3. Check which book is driving losses (`data/paper_trade.db`)
4. Do not add new positions

### RED (Kill switch triggered, ≤ -25%)

The monitor prints:
```
!! KILL SWITCH ACTIVE — LIQUIDATE ALL POSITIONS NOW !!
```

**Procedure:**
1. Close all CFM nano perp positions immediately (short leg)
2. Sell all spot positions on Coinbase Advanced
3. Do NOT restart paper trading until the cause is identified
4. Run `uv run python -m src validate full` to check if the strategy is still valid
5. Review the log: `data/paper_trade.db` (see Querying the Log below)

---

## Interpreting the Log

The paper trade log lives at `data/paper_trade.db`, table `paper_trade_log`.
One row per weekly rebalance.

**Key columns:**

| Column | Description |
|--------|-------------|
| `rebalance_date` | Friday of that week's rebalance |
| `regime_state` | Trending / Choppy / Stress |
| `exposure_scalar` | 0.4–1.0 (1.0 = full exposure) |
| `{btc,eth,sol,avax,link}_w` | Target weights (+ = long, - = short) |
| `{btc,eth,sol,avax,link}_forecast` | Net forecast driving sizing |
| `{btc,eth,sol,avax,link}_trade` | Implied weight change from last week |
| `gross_exposure` | Sum of \|weights\| |
| `net_exposure` | Sum of signed weights |
| `dd_scale` | Convex drawdown scale factor (1.0 = full, 0.10 = floor) |
| `realized_return` | Actual portfolio return (filled in next week) |
| `nav` | Portfolio NAV at rebalance time |
| `hwm` | High-water mark |
| `drawdown` | Current drawdown from HWM |
| `cumulative_return` | Since paper trading began |
| `rolling_13w_sharpe` | Annualised Sharpe over last 13 completed weeks |

**Querying from Python:**
```python
import sqlite3
import pandas as pd
conn = sqlite3.connect("data/paper_trade.db")
df = pd.read_sql("SELECT * FROM paper_trade_log ORDER BY rebalance_date", conn)
print(df[["rebalance_date", "regime_state", "nav", "drawdown", "realized_return"]])
```

---

## Holdout Evaluation Prerequisites

The final holdout (`uv run python -m src report holdout`) can only be run after ALL of:

1. CPCV gate passed ✅
2. DSR gate passed ✅
3. Paper trading running for **≥ 4 weeks** ← track this
4. Template weights frozen and committed ✅

At 4 weeks, re-read Rule 7 in `CLAUDE.md` before running the holdout.
The holdout touches the final 20% of historical data exactly ONCE.
Running it prematurely contaminates the out-of-sample estimate permanently.

---

## File Reference

| File | Purpose |
|------|---------|
| `config/paper_trading_config.yaml` | Configuration (NAV, thresholds) |
| `scripts/paper_trade.py` | Weekly rebalance entry point |
| `scripts/monitor.py` | Daily monitor entry point |
| `src/paper_trading/config.py` | Config dataclass + YAML loader |
| `src/paper_trading/store.py` | SQLite paper trade log |
| `src/paper_trading/runner.py` | Pipeline runner + realized return back-fill |
| `src/paper_trading/monitor.py` | Health checks + MonitorReport |
| `data/paper_trade.db` | Paper trade log database (created on first run) |
| `data/monitor_latest.json` | Latest monitor report in JSON (created daily) |

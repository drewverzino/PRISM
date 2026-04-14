"""FastAPI application for the PRISM dashboard.

Usage
-----
    uv run uvicorn src.dashboard.api.main:app --host 127.0.0.1 --port 8000

All endpoints are read-only. No authentication for V1 (localhost only).
WebSocket at /ws pushes full dashboard state every 2 seconds.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time as _time
from datetime import datetime, timezone

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.config import PROJECT_ROOT
from src.dashboard.api.deps import get_paper_store, get_data_store
from src.dashboard.api.models import HealthCheck, ConfigOut
from src.dashboard.api.nav_store import get_nav_store
from src.dashboard.api.routers import portfolio, regime, signals, risk, history
from src.dashboard.api.ws import build_dashboard_state, _extract_positions
from src.dashboard.api.price_feed import get_price_feed
from src.paper_trading.config import load_config

log = logging.getLogger(__name__)

app = FastAPI(
    title="PRISM Dashboard API",
    description="Read-only REST API for PRISM paper trading monitoring",
    version="1.0.0",
)

# CORS: allow local dev and production origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",   # Vite dev
        "http://localhost:8000",   # prod (served from same origin)
        "http://127.0.0.1:5173",
        "http://127.0.0.1:8000",
    ],
    allow_methods=["GET"],
    allow_headers=["*"],
)

# Mount routers (kept for direct REST access / debugging)
app.include_router(portfolio.router, prefix="/api")
app.include_router(regime.router, prefix="/api")
app.include_router(signals.router, prefix="/api")
app.include_router(risk.router, prefix="/api")
app.include_router(history.router, prefix="/api")


@app.get("/api/health", response_model=HealthCheck)
def health_check():
    paper_ok = (PROJECT_ROOT / "data" / "paper_trade.db").exists()
    monitor_ok = (PROJECT_ROOT / "data" / "monitor.db").exists()
    prism_ok = (PROJECT_ROOT / "data" / "prism.db").exists()
    return HealthCheck(
        status="ok",
        paper_trade_db=paper_ok,
        monitor_db=monitor_ok,
        prism_db=prism_ok,
    )


@app.get("/api/config", response_model=ConfigOut)
def get_config():
    cfg = load_config()
    return ConfigOut(
        symbols=cfg.symbols,
        starting_nav=cfg.starting_nav,
        vol_target=0.15,
        rebalance_day="Friday",
    )


# ---------------------------------------------------------------------------
# Lifecycle: start price feed on app startup
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup_event():
    feed = get_price_feed()
    asyncio.create_task(feed.run())
    log.info("Price feed task started")
    asyncio.create_task(_nav_snapshot_task())
    log.info("NAV snapshot task started")


async def _nav_snapshot_task() -> None:
    """Persist MTM NAV to nav_snapshots every 60 seconds.

    Writes a 1-minute resolution row on each tick and an additional
    1-hour resolution row on :00 minute boundaries.  Forward-fills
    regime posteriors from the latest paper_trade_log entry.  Prunes
    stale rows once per hour.
    """
    store = get_nav_store()
    _last_prune_hour: int = -1

    while True:
        await asyncio.sleep(60)
        try:
            feed = get_price_feed()
            live_prices = feed.get_prices()
            if not live_prices:
                continue

            paper = get_paper_store()
            try:
                last = paper.get_last_entry()
            finally:
                paper.close()

            if not last or last.get("nav") is None:
                continue

            positions = [
                p for p in _extract_positions(last) if abs(p["weight"]) > 0.001
            ]

            base_nav = float(last["nav"])
            mtm = _compute_mark_to_market(positions, live_prices, base_nav)

            now = datetime.now(timezone.utc)
            ts = now.strftime("%Y-%m-%dT%H:%M:00")

            # Drawdown against running HWM
            hwm = float(last.get("hwm") or base_nav)
            actual_hwm = max(hwm, mtm["mtm_nav"])
            dd = (mtm["mtm_nav"] / actual_hwm) - 1.0 if actual_hwm > 0 else 0.0

            # 1-minute snapshot
            store.insert_snapshot(
                timestamp=ts,
                resolution="1m",
                nav=mtm["mtm_nav"],
                drawdown=dd,
                base_nav=base_nav,
                unrealized_pnl=mtm["unrealized_pnl"],
                position_pnl_json=json.dumps(mtm["position_pnl"]),
                regime_state=last.get("dominant_regime"),
                p_trending=last.get("p_trending"),
                p_choppy=last.get("p_choppy"),
                p_stress=last.get("p_stress"),
            )

            # Hourly snapshot on :00 boundary
            if now.minute == 0:
                store.insert_snapshot(
                    timestamp=ts,
                    resolution="1h",
                    nav=mtm["mtm_nav"],
                    drawdown=dd,
                    base_nav=base_nav,
                    unrealized_pnl=mtm["unrealized_pnl"],
                    regime_state=last.get("dominant_regime"),
                    p_trending=last.get("p_trending"),
                    p_choppy=last.get("p_choppy"),
                    p_stress=last.get("p_stress"),
                )

            # Prune once per hour
            if now.hour != _last_prune_hour:
                _last_prune_hour = now.hour
                for res in ("1m", "1h"):
                    pruned = store.prune(res)
                    if pruned:
                        log.info("Pruned %d stale %s nav snapshots", pruned, res)

        except Exception as exc:
            log.warning("Nav snapshot error: %s", exc)


# ---------------------------------------------------------------------------
# WebSocket — pushes full dashboard state every 2 seconds
# ---------------------------------------------------------------------------

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    log.info("WebSocket client connected")
    feed = get_price_feed()
    try:
        while True:
            state = await asyncio.to_thread(build_dashboard_state)

            # Inject live prices + mark-to-market
            live_prices = feed.get_prices()
            state["live"] = {
                "prices": live_prices,
                "feed_connected": feed.connected,
                "last_price_update": feed.get_last_update_time(),
            }

            # Compute mark-to-market NAV if we have positions + live prices
            positions = state.get("portfolio", {}).get("summary", {}).get("positions", [])
            base_nav = state.get("portfolio", {}).get("summary", {}).get("nav")
            if positions and live_prices and base_nav is not None:
                mtm = await asyncio.to_thread(
                    _compute_mark_to_market, positions, live_prices, base_nav
                )
                state["live"]["mtm_nav"] = mtm["mtm_nav"]
                state["live"]["unrealized_pnl"] = mtm["unrealized_pnl"]
                state["live"]["unrealized_pnl_pct"] = mtm["unrealized_pnl_pct"]
                state["live"]["position_pnl"] = mtm["position_pnl"]

            await websocket.send_text(json.dumps(state, default=str))
            await asyncio.sleep(2)
    except WebSocketDisconnect:
        log.info("WebSocket client disconnected")
    except Exception as exc:
        log.warning("WebSocket error: %s", exc)


# Cache reference prices so we don't hit the DB on every tick
_ref_lock = threading.Lock()
_ref_prices: dict[str, float] = {}
_ref_prices_ts: float = 0.0


_ALL_SYMBOLS = [
    "BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
    "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ",
]


def _get_reference_prices() -> dict[str, float]:
    """Get the last available close prices from prism.db (cached 60s)."""
    global _ref_prices, _ref_prices_ts

    now = _time.time()
    with _ref_lock:
        if _ref_prices and (now - _ref_prices_ts) < 60:
            return dict(_ref_prices)

    ds = get_data_store()
    try:
        prices = {}
        for sym in _ALL_SYMBOLS:
            df = ds.query("ohlcv_spot", symbol=sym)
            if not df.empty:
                prices[sym] = float(df["close"].iloc[-1])
        with _ref_lock:
            _ref_prices = prices
            _ref_prices_ts = _time.time()
        return prices
    finally:
        ds.close()


def _compute_mark_to_market(
    positions: list[dict],
    live_prices: dict[str, float],
    base_nav: float,
) -> dict:
    """Compute real-time NAV from position weights and live vs reference prices.

    MTM NAV = base_nav × (1 + sum(weight_i × (live_price_i / ref_price_i - 1)))
    """
    ref_prices = _get_reference_prices()

    total_pnl = 0.0
    position_pnl = {}

    for pos in positions:
        sym = pos["symbol"]
        weight = pos["weight"]
        live_px = live_prices.get(sym)
        ref_px = ref_prices.get(sym)

        if live_px and ref_px and ref_px > 0:
            asset_return = (live_px / ref_px) - 1.0
            pnl_contribution = weight * asset_return
            total_pnl += pnl_contribution
            position_pnl[sym] = {
                "live_price": round(live_px, 2),
                "ref_price": round(ref_px, 2),
                "asset_return": round(asset_return, 6),
                "pnl_contribution": round(pnl_contribution, 6),
                "weight": weight,
                "direction": pos["direction"],
            }
        elif live_px:
            position_pnl[sym] = {
                "live_price": round(live_px, 2),
                "ref_price": None,
                "asset_return": None,
                "pnl_contribution": 0.0,
                "weight": weight,
                "direction": pos["direction"],
            }

    mtm_nav = base_nav * (1.0 + total_pnl)
    unrealized = mtm_nav - base_nav

    return {
        "mtm_nav": round(mtm_nav, 2),
        "unrealized_pnl": round(unrealized, 2),
        "unrealized_pnl_pct": round(total_pnl, 6),
        "position_pnl": position_pnl,
    }


# Serve built React SPA in production (if build dir exists).
# MUST be registered AFTER all API routes.
_WEB_DIST = PROJECT_ROOT / "src" / "dashboard" / "web" / "dist"
if _WEB_DIST.exists():
    from starlette.responses import FileResponse

    # Serve static assets (JS, CSS, images) from dist/assets/
    app.mount("/assets", StaticFiles(directory=str(_WEB_DIST / "assets")), name="assets")

    # SPA catch-all: any non-API route returns index.html for client-side routing
    @app.get("/{path:path}")
    async def spa_catchall(path: str):
        # Serve actual files (favicon.svg, etc.) if they exist
        file_path = _WEB_DIST / path
        if file_path.is_file():
            return FileResponse(str(file_path))
        # Otherwise return index.html for React Router
        return FileResponse(str(_WEB_DIST / "index.html"))

"""WebSocket state builder — reads all dashboard data with caching.

The DB state (paper trades, monitor snapshots) only changes when a rebalance
or monitor cycle runs. We cache the DB read for 10 seconds to avoid SQLite
contention from hitting it every 2 seconds on each WebSocket tick.

Live prices are injected separately — they don't touch SQLite.
"""
from __future__ import annotations

import json
import math
import time
import threading
from datetime import date
from typing import Optional


def _sanitize(val):
    """Replace NaN/Inf float values with None for JSON safety."""
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    return val

from src.dashboard.api.deps import get_paper_store, get_monitor_store

_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]

# Cache: DB state only refreshes every 10 seconds
_cache_lock = threading.Lock()
_cached_state: Optional[dict] = None
_cache_ts: float = 0.0
_CACHE_TTL = 10.0  # seconds


def _direction(w: float) -> str:
    if w > 0.001:
        return "LONG"
    if w < -0.001:
        return "SHORT"
    return "FLAT"


def _extract_positions(last: dict) -> list[dict]:
    """Extract position dicts from a paper_trade_log row.

    Reads from weights_json/forecasts_json/trades_json if available (18-asset),
    falls back to legacy {sym}_w columns (5-asset backward compat).
    """
    positions = []

    # Try JSON columns first (18-asset)
    weights_raw = last.get("weights_json")
    if weights_raw:
        weights = json.loads(weights_raw) if isinstance(weights_raw, str) else weights_raw
        forecasts_raw = last.get("forecasts_json")
        trades_raw = last.get("trades_json")
        forecasts = json.loads(forecasts_raw) if isinstance(forecasts_raw, str) and forecasts_raw else {}
        trades = json.loads(trades_raw) if isinstance(trades_raw, str) and trades_raw else {}

        for sym in sorted(weights.keys()):
            w = float(weights.get(sym, 0))
            f = float(forecasts.get(sym, 0))
            t = float(trades.get(sym, 0))
            positions.append({
                "symbol": sym, "weight": round(w, 4),
                "forecast": round(f, 4), "direction": _direction(w),
                "trade": round(t, 4),
            })
        return positions

    # Fallback: legacy 5-asset columns
    for sym in _SYMBOLS:
        sl = sym.lower()
        w = float(last.get(f"{sl}_w") or 0)
        f = float(last.get(f"{sl}_forecast") or 0)
        t = float(last.get(f"{sl}_trade") or 0)
        positions.append({
            "symbol": sym, "weight": round(w, 4),
            "forecast": round(f, 4), "direction": _direction(w),
            "trade": round(t, 4),
        })
    return positions


def _read_db_state() -> dict:
    """Read all dashboard data from SQLite. Called at most once per _CACHE_TTL."""
    paper_store = get_paper_store()
    monitor_store = get_monitor_store()

    try:
        df = paper_store.get_all()
        last = paper_store.get_last_entry()

        # --- Portfolio ---
        positions = _extract_positions(last) if last else []

        portfolio_summary = {
            "rebalance_date": last.get("rebalance_date") if last else None,
            "nav": last.get("nav") if last else None,
            "drawdown": last.get("drawdown") if last else None,
            "cumulative_return": last.get("cumulative_return") if last else None,
            "rolling_13w_sharpe": last.get("rolling_13w_sharpe") if last else None,
            "weekly_return": last.get("realized_return") if last else None,
            "gross_exposure": last.get("gross_exposure") if last else None,
            "net_exposure": last.get("net_exposure") if last else None,
            "regime_state": (last.get("dominant_regime") or last.get("regime_state")) if last else None,
            "positions": positions,
        }

        # Convert once — avoids two slow iterrows() passes
        records = df.to_dict("records") if not df.empty else []

        portfolio_history = [
            {
                "date": r["rebalance_date"],
                "nav": _sanitize(r.get("nav")),
                "drawdown": _sanitize(r.get("drawdown")),
                "weekly_return": _sanitize(r.get("realized_return")),
                "sharpe": _sanitize(r.get("rolling_13w_sharpe")),
                "gross_exposure": _sanitize(r.get("gross_exposure")),
            }
            for r in records
        ]

        # --- Regime (v4) ---
        regime_current = {}
        if last:
            regime_current = {
                "dominant_regime": last.get("dominant_regime") or last.get("regime_state"),
                "exposure_scalar": last.get("exposure_scalar"),
                "p_trending": last.get("p_trending"),
                "p_choppy": last.get("p_choppy"),
                "p_stress": last.get("p_stress"),
                "tf_phi": last.get("tf_phi"),
                "ct_phi": last.get("ct_phi"),
                "fc_phi": last.get("fc_phi"),
                "bocpd_pi_t": last.get("bocpd_pi_t"),
            }

        regime_history = [
            {
                "date": r["rebalance_date"],
                "dominant_regime": r.get("dominant_regime") or r.get("regime_state"),
                "p_trending": _sanitize(r.get("p_trending")),
                "p_choppy": _sanitize(r.get("p_choppy")),
                "p_stress": _sanitize(r.get("p_stress")),
                "tf_phi": _sanitize(r.get("tf_phi")),
                "ct_phi": _sanitize(r.get("ct_phi")),
                "fc_phi": _sanitize(r.get("fc_phi")),
                "exposure_scalar": _sanitize(r.get("exposure_scalar")),
                "bocpd_pi_t": _sanitize(r.get("bocpd_pi_t")),
            }
            for r in records
        ]

        # --- Signals ---
        signals_latest = []
        if last:
            per_asset_ic = {}
            ic_raw = last.get("per_asset_ic_json")
            if ic_raw and isinstance(ic_raw, str):
                try:
                    per_asset_ic = json.loads(ic_raw)
                except (json.JSONDecodeError, TypeError):
                    pass

            # Parse forecasts from JSON column or fall back to legacy columns
            forecasts_map = {}
            fj_raw = last.get("forecasts_json")
            if fj_raw and isinstance(fj_raw, str):
                try:
                    forecasts_map = json.loads(fj_raw)
                except (json.JSONDecodeError, TypeError):
                    pass

            # Determine symbol list from JSON columns or fall back to _SYMBOLS
            wj_raw = last.get("weights_json")
            if wj_raw and isinstance(wj_raw, str):
                try:
                    syms = sorted(json.loads(wj_raw).keys())
                except (json.JSONDecodeError, TypeError):
                    syms = _SYMBOLS
            else:
                syms = _SYMBOLS

            for sym in syms:
                net_fc = forecasts_map.get(sym) if forecasts_map else last.get(f"{sym.lower()}_forecast")
                signals_latest.append({
                    "symbol": sym,
                    "net_forecast": net_fc,
                    "tf_ic": per_asset_ic.get("tf", {}).get(sym),
                    "ct_ic": per_asset_ic.get("ct", {}).get(sym),
                    "fc_ic": per_asset_ic.get("fc", {}).get(sym),
                })

        # --- Risk ---
        snap = monitor_store.get_latest_snapshot()
        risk_status = {"overall_status": "GREEN", "flags": [], "kill_switch_active": False,
                       "timestamp": None, "nav": None, "drawdown": None,
                       "rolling_sharpe": None, "regime_state": None, "weeks_logged": 0}
        if snap:
            flags = [{"name": f["name"], "status": f["status"], "value": f["value"], "message": f["message"]}
                     for f in (snap.get("flags_json") or [])]
            risk_status = {
                "timestamp": snap.get("timestamp"),
                "overall_status": snap.get("overall_status", "GREEN"),
                "nav": snap.get("nav"),
                "drawdown": snap.get("drawdown"),
                "rolling_sharpe": snap.get("rolling_sharpe"),
                "regime_state": snap.get("regime_state"),
                "kill_switch_active": bool(snap.get("kill_switch_active")),
                "weeks_logged": snap.get("weeks_logged", 0),
                "flags": flags,
            }

        data_freshness = []
        if snap:
            today = date.today()
            for source, symbols in (snap.get("data_freshness_json") or {}).items():
                for sym_key, last_date_str in symbols.items():
                    if last_date_str == "NEVER":
                        days, status = 999, "RED"
                    else:
                        try:
                            days = (today - date.fromisoformat(last_date_str)).days
                        except ValueError:
                            days, status = 999, "RED"
                            continue
                        status = "RED" if days >= 7 else "YELLOW" if days >= 3 else "GREEN"
                    data_freshness.append({
                        "source": source, "symbol": sym_key if sym_key != "_market" else None,
                        "last_date": last_date_str, "days_stale": days, "status": status,
                    })

        alerts = [{"timestamp": a["timestamp"], "alert_type": a["alert_type"],
                   "payload": a.get("payload_json") or {}}
                  for a in monitor_store.get_recent_alerts(limit=20)]

        return {
            "portfolio": {"summary": portfolio_summary, "history": portfolio_history},
            "regime": {"current": regime_current, "history": regime_history},
            "signals": {"latest": signals_latest},
            "risk": {"status": risk_status, "data_freshness": data_freshness, "alerts": alerts},
        }

    finally:
        paper_store.close()
        monitor_store.close()


def build_dashboard_state() -> dict:
    """Return the cached DB state, refreshing if stale."""
    global _cached_state, _cache_ts

    now = time.time()
    if _cached_state is None or (now - _cache_ts) > _CACHE_TTL:
        with _cache_lock:
            # Double-check after acquiring lock
            if _cached_state is None or (now - _cache_ts) > _CACHE_TTL:
                try:
                    _cached_state = _read_db_state()
                    _cache_ts = now
                except Exception:
                    # On DB error, return last good state if we have one
                    if _cached_state is not None:
                        return dict(_cached_state)
                    raise

    return dict(_cached_state)

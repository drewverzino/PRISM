"""Signal endpoints: latest forecasts with v4 IC routing weights."""
from __future__ import annotations

import json

from fastapi import APIRouter, Query

from src.dashboard.api.deps import get_paper_store
from src.dashboard.api.models import SignalLatest

router = APIRouter(prefix="/signals", tags=["signals"])

_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]


@router.get("/latest", response_model=list[SignalLatest])
def get_latest_signals():
    """Per-asset net forecasts and IC routing weights from the latest rebalance."""
    store = get_paper_store()
    try:
        last = store.get_last_entry()
        if last is None:
            return []

        # Parse per-asset IC JSON (v4 field)
        per_asset_ic = {}
        ic_raw = last.get("per_asset_ic_json")
        if ic_raw and isinstance(ic_raw, str):
            try:
                per_asset_ic = json.loads(ic_raw)
            except (json.JSONDecodeError, TypeError):
                pass

        results = []
        for sym in _SYMBOLS:
            results.append(SignalLatest(
                symbol=sym,
                net_forecast=last.get(f"{sym.lower()}_forecast"),
                tf_ic=per_asset_ic.get("tf", {}).get(sym),
                ct_ic=per_asset_ic.get("ct", {}).get(sym),
                fc_ic=per_asset_ic.get("fc", {}).get(sym),
            ))
        return results
    finally:
        store.close()


@router.get("/history")
def get_signal_history(symbol: str = Query(..., description="Asset symbol (e.g., BTC)")):
    """Signal forecast history for a single asset."""
    store = get_paper_store()
    try:
        sym = symbol.upper()
        if sym not in _SYMBOLS:
            return []

        df = store.get_all()
        if df.empty:
            return []

        forecast_col = f"{sym.lower()}_forecast"
        weight_col = f"{sym.lower()}_w"

        return [
            {
                "date": row["rebalance_date"],
                "forecast": row.get(forecast_col),
                "weight": row.get(weight_col),
                "dominant_regime": row.get("dominant_regime") or row.get("regime_state"),
            }
            for _, row in df.iterrows()
        ]
    finally:
        store.close()

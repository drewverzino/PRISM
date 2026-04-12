"""Portfolio endpoints: summary, history, positions, benchmark."""
from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, HTTPException

from src.dashboard.api.deps import get_paper_store, get_data_store
from src.dashboard.api.models import (
    PortfolioSummary,
    PortfolioHistoryPoint,
    PositionOut,
)

router = APIRouter(prefix="/portfolio", tags=["portfolio"])

_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]


def _direction(w: float) -> str:
    if w > 0.001:
        return "LONG"
    if w < -0.001:
        return "SHORT"
    return "FLAT"


@router.get("/summary", response_model=PortfolioSummary)
def get_summary():
    store = get_paper_store()
    try:
        last = store.get_last_entry()
        if last is None:
            return PortfolioSummary()

        positions = []
        for sym in _SYMBOLS:
            w = float(last.get(f"{sym.lower()}_w") or 0)
            f = float(last.get(f"{sym.lower()}_forecast") or 0)
            t = float(last.get(f"{sym.lower()}_trade") or 0)
            positions.append(PositionOut(
                symbol=sym, weight=round(w, 4), forecast=round(f, 4),
                direction=_direction(w), trade=round(t, 4),
            ))

        return PortfolioSummary(
            rebalance_date=last.get("rebalance_date"),
            nav=last.get("nav"),
            drawdown=last.get("drawdown"),
            cumulative_return=last.get("cumulative_return"),
            rolling_13w_sharpe=last.get("rolling_13w_sharpe"),
            weekly_return=last.get("realized_return"),
            gross_exposure=last.get("gross_exposure"),
            net_exposure=last.get("net_exposure"),
            regime_state=last.get("regime_state"),
            positions=positions,
        )
    finally:
        store.close()


@router.get("/history", response_model=list[PortfolioHistoryPoint])
def get_history():
    store = get_paper_store()
    try:
        df = store.get_all()
        if df.empty:
            return []

        return [
            PortfolioHistoryPoint(
                date=row["rebalance_date"],
                nav=row.get("nav"),
                drawdown=row.get("drawdown"),
                weekly_return=row.get("realized_return"),
                sharpe=row.get("rolling_13w_sharpe"),
                gross_exposure=row.get("gross_exposure"),
            )
            for _, row in df.iterrows()
        ]
    finally:
        store.close()


@router.get("/positions", response_model=list[PositionOut])
def get_positions():
    store = get_paper_store()
    try:
        last = store.get_last_entry()
        if last is None:
            return []

        return [
            PositionOut(
                symbol=sym,
                weight=round(float(last.get(f"{sym.lower()}_w") or 0), 4),
                forecast=round(float(last.get(f"{sym.lower()}_forecast") or 0), 4),
                direction=_direction(float(last.get(f"{sym.lower()}_w") or 0)),
                trade=round(float(last.get(f"{sym.lower()}_trade") or 0), 4),
            )
            for sym in _SYMBOLS
        ]
    finally:
        store.close()


@router.get("/benchmark")
def get_benchmark():
    """BTC buy-and-hold equity curve for overlay comparison."""
    data_store = get_data_store()
    try:
        df = data_store.query("ohlcv_spot", symbol="BTC")
        if df.empty:
            return []

        # DataStore.query() returns date as the index (string).
        # Convert to DatetimeIndex for resampling.
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        weekly = df["close"].resample("W-FRI").last().dropna()

        if weekly.empty:
            return []

        base = float(weekly.iloc[0])
        return [
            {"date": dt.strftime("%Y-%m-%d"), "nav": round(float(v) / base * 20000, 2)}
            for dt, v in weekly.items()
        ]
    finally:
        data_store.close()

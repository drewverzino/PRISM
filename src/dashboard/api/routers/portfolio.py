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
from src.dashboard.api.ws import _extract_positions

router = APIRouter(prefix="/portfolio", tags=["portfolio"])


@router.get("/summary", response_model=PortfolioSummary)
def get_summary():
    store = get_paper_store()
    try:
        last = store.get_last_entry()
        if last is None:
            return PortfolioSummary()

        positions = [PositionOut(**p) for p in _extract_positions(last)]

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
                date=r["rebalance_date"],
                nav=r.get("nav"),
                drawdown=r.get("drawdown"),
                weekly_return=r.get("realized_return"),
                sharpe=r.get("rolling_13w_sharpe"),
                gross_exposure=r.get("gross_exposure"),
            )
            for r in df.to_dict("records")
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

        return [PositionOut(**p) for p in _extract_positions(last)]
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

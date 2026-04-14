"""REST endpoints for multi-timeframe NAV and regime history.

GET /api/history/nav?timeframe=1m|1h|1d|1w&start=...&end=...&limit=500
GET /api/history/regime?timeframe=1d|1w&start=...&end=...&limit=500
GET /api/history/benchmarks?timeframe=1d|1w
"""
from __future__ import annotations

import logging
import time
from datetime import datetime

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from src.dashboard.api.deps import get_paper_store, get_data_store
from src.dashboard.api.nav_store import get_nav_store
from src.dashboard.api.models import NavSnapshotOut, RegimeSnapshotOut, TimeframeResponse

log = logging.getLogger(__name__)

router = APIRouter(prefix="/history", tags=["history"])

_VALID_NAV_TF = {"1m", "1h", "1d", "1w"}
_VALID_REGIME_TF = {"1d", "1w"}


@router.get("/nav", response_model=TimeframeResponse)
def get_nav_history(
    timeframe: str = Query("1w", description="1m | 1h | 1d | 1w"),
    start: str | None = Query(None, description="ISO-8601 start bound"),
    end: str | None = Query(None, description="ISO-8601 end bound"),
    limit: int = Query(500, le=5000, description="Max rows"),
):
    """Return NAV history at the requested timeframe."""
    if timeframe not in _VALID_NAV_TF:
        raise HTTPException(400, f"Invalid timeframe '{timeframe}'. Use: {_VALID_NAV_TF}")

    if timeframe == "1w":
        # Weekly data from paper_trade_log (existing)
        paper = get_paper_store()
        try:
            df = paper.get_all()
        finally:
            paper.close()

        rows = [
            NavSnapshotOut(
                timestamp=r["rebalance_date"],
                nav=r.get("nav"),
                drawdown=r.get("drawdown"),
                unrealized_pnl=None,
            )
            for r in df.to_dict("records")
        ] if not df.empty else []
        if limit:
            rows = rows[-limit:]
        return TimeframeResponse(timeframe=timeframe, count=len(rows), data=rows)

    # Sub-weekly: read from nav_snapshots (singleton, no per-request overhead)
    store = get_nav_store()
    raw = store.query(resolution=timeframe, start=start, end=end, limit=limit)

    data = [
        NavSnapshotOut(
            timestamp=r["timestamp"],
            nav=r["nav"],
            drawdown=r.get("drawdown"),
            unrealized_pnl=r.get("unrealized_pnl"),
        )
        for r in raw
    ]
    return TimeframeResponse(timeframe=timeframe, count=len(data), data=data)


@router.get("/regime")
def get_regime_history(
    timeframe: str = Query("1w", description="1d | 1w"),
    start: str | None = Query(None),
    end: str | None = Query(None),
    limit: int = Query(500, le=5000),
):
    """Regime posteriors at the requested timeframe.

    - 1w: directly from paper_trade_log (native resolution)
    - 1d: from nav_snapshots with forward-filled regime state
    """
    if timeframe not in _VALID_REGIME_TF:
        raise HTTPException(400, f"Regime history only supports: {_VALID_REGIME_TF}")

    if timeframe == "1w":
        paper = get_paper_store()
        try:
            df = paper.get_all()
        finally:
            paper.close()

        rows = [
            RegimeSnapshotOut(
                timestamp=r["rebalance_date"],
                regime_state=r.get("dominant_regime") or r.get("regime_state"),
                p_trending=r.get("p_trending"),
                p_choppy=r.get("p_choppy"),
                p_stress=r.get("p_stress"),
            )
            for r in df.to_dict("records")
        ] if not df.empty else []
        if limit:
            rows = rows[-limit:]
        return {"timeframe": timeframe, "count": len(rows), "data": [r.model_dump() for r in rows]}

    # Daily: from nav_snapshots (singleton)
    store = get_nav_store()
    raw = store.query(resolution="1d", start=start, end=end, limit=limit)

    data = [
        RegimeSnapshotOut(
            timestamp=r["timestamp"],
            regime_state=r.get("regime_state"),
            p_trending=r.get("p_trending"),
            p_choppy=r.get("p_choppy"),
            p_stress=r.get("p_stress"),
        ).model_dump()
        for r in raw
    ]
    return {"timeframe": timeframe, "count": len(data), "data": data}


# ---------------------------------------------------------------------------
# Benchmarks: BTC buy-and-hold + SPY buy-and-hold
# ---------------------------------------------------------------------------

# Cache SPY data for 1 hour (avoid repeated yfinance calls)
_spy_cache: dict = {"data": None, "ts": 0.0}
_SPY_CACHE_TTL = 3600.0  # seconds


def _get_spy_daily() -> pd.Series:
    """Fetch SPY daily closes from yfinance with 1-hour cache."""
    now = time.time()
    if _spy_cache["data"] is not None and (now - _spy_cache["ts"]) < _SPY_CACHE_TTL:
        return _spy_cache["data"]

    try:
        import yfinance as yf
        df = yf.download("SPY", start="2019-01-01", progress=False, auto_adjust=True)
        if df.empty:
            return pd.Series(dtype=float)
        # yfinance may return MultiIndex columns with ticker; flatten
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        series = df["Close"].dropna().sort_index()
        _spy_cache["data"] = series
        _spy_cache["ts"] = now
        return series
    except Exception as exc:
        log.warning("Failed to fetch SPY data: %s", exc)
        if _spy_cache["data"] is not None:
            return _spy_cache["data"]
        return pd.Series(dtype=float)


_btc_cache: dict = {"data": None, "ts": 0.0}
_BTC_CACHE_TTL = 3600.0


def _get_btc_daily() -> pd.Series:
    """Get BTC daily closes — DB first, then yfinance for recent days."""
    now = time.time()
    if _btc_cache["data"] is not None and (now - _btc_cache["ts"]) < _BTC_CACHE_TTL:
        return _btc_cache["data"]

    # Start from DB
    ds = get_data_store()
    try:
        df = ds.query("ohlcv_spot", symbol="BTC")
    finally:
        ds.close()

    if not df.empty:
        df.index = pd.to_datetime(df.index)
        db_series = df["close"].sort_index()
    else:
        db_series = pd.Series(dtype=float)

    # Extend with yfinance for any gap between DB end and today
    try:
        import yfinance as yf
        start = db_series.index[-1].strftime("%Y-%m-%d") if not db_series.empty else "2019-01-01"
        yf_df = yf.download("BTC-USD", start=start, progress=False, auto_adjust=True)
        if not yf_df.empty:
            if isinstance(yf_df.columns, pd.MultiIndex):
                yf_df.columns = yf_df.columns.get_level_values(0)
            yf_series = yf_df["Close"].dropna().sort_index()
            # Merge: DB data + yfinance for any new dates
            combined = pd.concat([db_series, yf_series])
            combined = combined[~combined.index.duplicated(keep="first")].sort_index()
            _btc_cache["data"] = combined
            _btc_cache["ts"] = now
            return combined
    except Exception as exc:
        log.warning("yfinance BTC-USD fetch failed: %s", exc)

    _btc_cache["data"] = db_series
    _btc_cache["ts"] = now
    return db_series


def _index_to_nav(
    prices: pd.Series,
    start_date: str,
    starting_nav: float,
    resample: str | None = None,
) -> list[dict]:
    """Convert a price series to a NAV series indexed to starting_nav at start_date.

    If *resample* is given (e.g. ``"W-FRI"``), downsample to that frequency first.
    Uses the closest available price on or before start_date as the base.
    """
    ts = pd.Timestamp(start_date)

    # Find base price: closest available on or before start_date
    mask_before = prices.index <= ts
    if mask_before.any():
        base_price = float(prices[mask_before].iloc[-1])
    elif not prices.empty:
        # All data is after start_date — use first available
        base_price = float(prices.iloc[0])
    else:
        return []

    if base_price <= 0:
        return []

    # Include a few days before start for context, but at minimum start at ts
    prices = prices[prices.index >= ts - pd.Timedelta(days=1)]
    if prices.empty:
        return []

    if resample:
        prices = prices.resample(resample).last().dropna()

    if prices.empty:
        return []

    return [
        {"date": dt.strftime("%Y-%m-%d"), "nav": round(float(v) / base_price * starting_nav, 2)}
        for dt, v in prices.items()
    ]


@router.get("/benchmarks")
def get_benchmarks(
    timeframe: str = Query("1w", description="1d | 1w"),
):
    """BTC and SPY buy-and-hold equity curves for overlay comparison.

    Both are indexed to the same starting NAV as PRISM at the first
    paper_trade_log date. Only 1d and 1w resolutions are meaningful.
    """
    if timeframe not in {"1d", "1w"}:
        raise HTTPException(400, "Benchmarks only support 1d and 1w timeframes")

    # Determine PRISM start date and starting NAV
    paper = get_paper_store()
    try:
        df_log = paper.get_all()
    finally:
        paper.close()

    if df_log.empty:
        return {"btc": [], "spy": []}

    first_row = df_log.iloc[0]
    start_date = first_row["rebalance_date"]
    starting_nav = float(first_row.get("nav") or 20000)

    resample = "W-FRI" if timeframe == "1w" else None

    btc = _index_to_nav(_get_btc_daily(), start_date, starting_nav, resample)
    spy = _index_to_nav(_get_spy_daily(), start_date, starting_nav, resample)

    return {"btc": btc, "spy": spy}

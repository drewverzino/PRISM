"""Effective bid-ask spread estimation from OHLC, for realistic cost modeling.

Tick-level L1 quotes are not freely available for the live period (Binance
bookTicker flat files are futures-only, 2023-05..2024-03, then discontinued, and
~188 MB/day). These daily-OHLC estimators are the standard academic substitute:

* Corwin & Schultz (2012), "A Simple Way to Estimate Bid-Ask Spreads from Daily
  High and Low Prices", Journal of Finance 67(2).
* Abdi & Ranaldo (2017), "A Simple Estimation of Bid-Ask Spreads from Daily
  Close, High, and Low Prices", Review of Financial Studies 30(12).

Both return a *proportional* spread; we store basis points (×10000). Estimators
are CAUSAL: the value at day t uses only data available through day t (the
pair terms use the previous day, and the rolling mean is trailing). Crypto trades
24/7, so no overnight-gap correction is applied.

The estimates can be validated against a small real-bookTicker sample over the
2023-2024 window (see :func:`validate_against_l1`).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src import config
from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.store import DataStore

log = logging.getLogger(__name__)

_K = 3.0 - 2.0 * np.sqrt(2.0)  # Corwin-Schultz constant


def corwin_schultz(high: pd.Series, low: pd.Series, window: int = 21) -> pd.Series:
    """Corwin-Schultz proportional spread, trailing-averaged over *window* days.

    Causal: the pair at day t uses days t and t-1; the rolling mean is trailing.
    Negative single-pair spreads are floored at 0 (standard CS practice).
    """
    h, l = np.log(high), np.log(low)
    hl_sq = (h - l) ** 2
    beta = hl_sq + hl_sq.shift(1)                       # (ln H/L)^2 over days t-1, t
    h2 = np.maximum(high, high.shift(1))
    l2 = np.minimum(low, low.shift(1))
    gamma = (np.log(h2 / l2)) ** 2                      # 2-day high/low
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / _K - np.sqrt(gamma / _K)
    s = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    s = s.clip(lower=0.0)
    return s.rolling(window, min_periods=max(2, window // 2)).mean()


def abdi_ranaldo(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 21) -> pd.Series:
    """Abdi-Ranaldo proportional spread, trailing-averaged over *window* days.

    Causal: the cross-product couples days t and t+1 and is assigned to t+1
    (known once t+1 is observed); the rolling mean is trailing.
    """
    c = np.log(close)
    eta = (np.log(high) + np.log(low)) / 2.0
    prod = (c - eta) * (c - eta.shift(-1))             # couples t, t+1
    prod = prod.shift(1)                                # assign to t+1 -> causal
    mean = prod.rolling(window, min_periods=max(2, window // 2)).mean()
    return 2.0 * np.sqrt(np.maximum(0.0, mean))


def build_spread_estimates(db_path=None, lake_dir=None, bar_window: int = 12,
                           symbols: list[str] | None = None) -> int:
    """Compute daily CS + AR spread (bps) per symbol from **5-minute** bars.

    The estimators must run on short-interval bars: on daily bars the high-low
    range (~2-4% for crypto) dwarfs the spread, so CS returns ~the range and AR
    floors to 0. On 5m bars the per-bar range is close to the spread, which is the
    regime these estimators are designed for. We apply a ``bar_window`` rolling
    estimate over the 5m series, then take the daily median. Causal and 24/7.

    Processes one symbol at a time (bounded memory).
    """
    import duckdb

    db_path = db_path or DB_PATH
    lake_dir = lake_dir or config.LAKE_DIR
    symbols = symbols or DEFAULT_SYMBOLS
    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'")
    con.execute("SET threads=4")
    store = DataStore(db_path)
    total = 0
    n_syms = 0
    try:
        for sym in symbols:
            glob = f"{lake_dir}/spot_klines_5m/symbol={sym}/**/*.parquet"
            try:
                df = con.execute(
                    f"SELECT open_time, high, low, close FROM read_parquet('{glob}', "
                    f"hive_partitioning=true) WHERE high > 0 AND low > 0 ORDER BY open_time"
                ).fetch_df()
            except Exception as e:
                log.warning("spread %s: %s", sym, e)
                continue
            if df.empty:
                continue
            df = df.set_index("open_time")
            cs = corwin_schultz(df["high"], df["low"], bar_window) * 1e4
            ar = abdi_ranaldo(df["high"], df["low"], df["close"], bar_window) * 1e4
            daily = pd.DataFrame({"cs": cs, "ar": ar})
            daily["date"] = daily.index.strftime("%Y-%m-%d")
            agg = daily.groupby("date").agg(
                cs_spread_bps=("cs", "median"), ar_spread_bps=("ar", "median")
            ).reset_index()
            agg = agg.dropna(subset=["cs_spread_bps", "ar_spread_bps"], how="all")
            agg["symbol"] = sym
            agg["source"] = "estimator"
            total += store.upsert(
                "spread_estimate", agg[["symbol", "date", "cs_spread_bps", "ar_spread_bps", "source"]])
            n_syms += 1
            log.info("spread %s: %d daily rows", sym, len(agg))
    finally:
        store.close()
        con.close()
    log.info("spread_estimate: %d rows across %d symbols (5m, bar_window=%d)", total, n_syms, bar_window)
    return total


def validate_against_l1(symbols: list[str], dates: list[str], db_path=None) -> pd.DataFrame:
    """Validate estimators against real bookTicker (L1) for a few sample days.

    Downloads daily bookTicker (~188 MB/day each), computes the observed mean
    quoted spread (bps), and compares to the stored estimator value. Returns a
    per-(symbol, date) comparison. Caller is responsible for the download cost;
    files are streamed and not retained.
    """
    from src.config import BINANCE_VISION_BASE
    from src.data.lake import flatfile_client as fc

    db_path = db_path or DB_PATH
    store = DataStore(db_path)
    rows: list[dict] = []
    try:
        for sym in symbols:
            for ymd in dates:
                url = (f"{BINANCE_VISION_BASE}/futures/um/daily/bookTicker/"
                       f"{sym}USDT/{sym}USDT-bookTicker-{ymd}.zip")
                try:
                    csv = fc.download_verified_csv(url, verify=False)
                except Exception as e:
                    log.warning("bookTicker %s %s: %s", sym, ymd, e)
                    csv = None
                if csv is None:
                    rows.append({"symbol": sym, "date": ymd, "observed_bps": None})
                    continue
                import io
                # Read only the two price columns (files are ~1.9GB uncompressed,
                # ~20M rows) to keep memory bounded.
                bt = pd.read_csv(io.BytesIO(csv),
                                 usecols=["best_bid_price", "best_ask_price"],
                                 dtype="float64")
                bid = bt["best_bid_price"]
                ask = bt["best_ask_price"]
                mid = (bid + ask) / 2.0
                obs_bps = float((((ask - bid) / mid).clip(lower=0).mean()) * 1e4)
                del bt, bid, ask, mid
                est = store.query("spread_estimate", symbol=sym, start=ymd, end=ymd)
                rows.append({
                    "symbol": sym, "date": ymd, "observed_bps": round(obs_bps, 2),
                    "cs_bps": round(float(est["cs_spread_bps"].iloc[0]), 2) if not est.empty else None,
                    "ar_bps": round(float(est["ar_spread_bps"].iloc[0]), 2) if not est.empty else None,
                })
    finally:
        store.close()
    return pd.DataFrame(rows)

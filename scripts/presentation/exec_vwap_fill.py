"""VWAP-fill execution realism — real 5m intraday replay over a 2-hour post-signal window.

The canonical $1MM backtest assumes an instantaneous fill at the daily close (arrival price).
This script replaces that with a realistic execution model:

  - Decision at the daily close of rebalance day D (causal — the signal needs that close).
  - The order is worked over the 2 HOURS immediately following, on REAL Binance 5-minute bars
    ([D+1 00:00, D+1 02:00) UTC — the first session after the daily-close boundary).
  - We assume a small-participant order achieves the window VWAP (quote-volume weighted).
  - Realized execution slippage vs the arrival price = VWAP/arrival - 1, signed by trade side.
  - A conservative volatility buffer kappa * sigma_2h (kappa=0.5) is offered as an OPTIONAL
    extra adverse-selection allowance on top of the measured VWAP (transparently separated so it
    is not silently double-counting the VWAP dispersion the replay already measures).

The existing cost model (fee + 1/2-spread + sqrt-impact) is UNCHANGED and already in the baseline;
1/2-spread is NOT re-charged here (that would double count). This isolates execution *timing/price*.

Method (returns-level, no canonical-code change; same guardrails as exec_lag_sensitivity.py):
  1. Run run_v4_pipeline at the $1MM config -> daily_weights W, daily_returns d, rebal_dates.
  2. Reconstruct baseline MTM from W.shift(1) * simple_r; require corr(recon, d) > 0.98.
  3. Per-asset Delta-w at each rebalance from W diffs; cross-check Sum|Dw| ~ turnover_per_rebal.
  4. For each (rebal date, traded asset): load the 2h 5m window, arrival = first bar open,
     VWAP = Sum(close*quote_vol)/Sum(quote_vol), sigma_2h = std(5m logret)*sqrt(N).
     drift_cost_D = Sum_i Dw_i * (VWAP_i/arrival_i - 1)   [measured, signed]
     volbuf_D     = Sum_i |Dw_i| * kappa * sigma_2h_i     [optional conservative buffer]
  5. Book each cost on the day AFTER D (matches the pipeline's pending-cost timing) and
     recompute Sharpe (W-SUN deck basis + [::7] native) and CAGR for: baseline, +VWAP, +VWAP+buf.

8-HOUR VARIANT (cited on the cost slide since 2026-07-06; run via --window-hours 8):
measured drift statistically ZERO — mean -0.71 bps/fill (median +0.28, per-fill SE ~5 bps),
dSharpe(W-SUN) -0.0235, annual drag ~30 bps/yr, 99.2% coverage. The 2h default measures the
tight-window case: ~+6 bps/trade adverse, dSharpe -0.06.
"""
from __future__ import annotations

import argparse
import glob
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("exec_vwap")

START, END = "2019-11-01", "2026-06-26"
LAKE = Path(__file__).resolve().parents[2] / "data" / "lake" / "spot_klines_5m"
WINDOW_HOURS = 2.0
KAPPA = 0.5  # fraction of the 2h price-move std charged as an extra adverse-selection buffer

COMBINED_E2_BV26: dict = {
    "base_vol_target": 0.26,
    "regime_conditional_cusum": {"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    "max_rebal_interval_days": 14,
    "enable_cusum_gating": True,
    "enable_daily_mode": True,
    "enable_risk_manager": False,
    "cost_model": "empirical", "cost_nav": 1_000_000, "participation_cap": 0.10,
}

_LAKE_CACHE: dict[tuple[str, int], pd.DataFrame] = {}


def _load_5m(symbol: str, year: int) -> pd.DataFrame | None:
    key = (symbol, year)
    if key in _LAKE_CACHE:
        return _LAKE_CACHE[key]
    files = glob.glob(str(LAKE / f"symbol={symbol}" / f"year={year}" / "*.parquet"))
    if not files:
        _LAKE_CACHE[key] = None
        return None
    df = pd.read_parquet(files[0], columns=["open_time", "open", "close", "quote_volume"])
    df = df.set_index("open_time").sort_index()
    _LAKE_CACHE[key] = df
    return df


def _window_fill(symbol: str, close_day: pd.Timestamp) -> tuple[float, float] | None:
    """Return (vwap/arrival - 1, sigma_2h) for the 2h window after close_day's daily close.
    Window = [close_day + 1d 00:00, +WINDOW_HOURS). Arrival = first bar open. None if no data."""
    w0 = close_day.normalize() + pd.Timedelta(days=1)
    w1 = w0 + pd.Timedelta(hours=WINDOW_HOURS)
    df = _load_5m(symbol, w0.year)
    if df is None:
        return None
    win = df.loc[(df.index >= w0) & (df.index < w1)]
    if len(win) < 3 or win["quote_volume"].sum() <= 0:
        return None
    arrival = float(win["open"].iloc[0])
    if not np.isfinite(arrival) or arrival <= 0:
        return None
    vwap = float((win["close"] * win["quote_volume"]).sum() / win["quote_volume"].sum())
    logret = np.log(win["close"] / win["close"].shift(1)).dropna()
    sigma_2h = float(logret.std() * np.sqrt(len(logret))) if len(logret) > 1 else 0.0
    return (vwap / arrival - 1.0, sigma_2h)


def weekly_bucketed(daily: pd.Series) -> pd.Series:
    idx = pd.DatetimeIndex(pd.to_datetime(daily.index))
    daily = pd.Series(daily.values, index=idx)
    buckets = idx[::7]
    v, i = [], []
    for k in range(len(buckets) - 1):
        m = (daily.index > buckets[k]) & (daily.index <= buckets[k + 1])
        v.append(float((1.0 + daily.loc[m]).prod() - 1.0)); i.append(buckets[k])
    return pd.Series(v, index=pd.DatetimeIndex(i))


def sh_native(daily: pd.Series) -> float:
    w = weekly_bucketed(daily).dropna()
    return float(w.mean() / w.std() * np.sqrt(52)) if len(w) > 1 and w.std() else float("nan")


def sh_wsun(daily: pd.Series) -> float:
    idx = pd.DatetimeIndex(pd.to_datetime(daily.index))
    w = ((1.0 + pd.Series(daily.values, index=idx)).resample("W-SUN").prod() - 1.0).dropna()
    return float(w.mean() / w.std() * np.sqrt(52)) if len(w) > 1 and w.std() else float("nan")


def cagr(daily: pd.Series) -> float:
    d = daily.dropna(); tot = float((1.0 + d).prod()); yrs = len(d) / 365.0
    return tot ** (1.0 / yrs) - 1.0 if yrs > 0 and tot > 0 else float("nan")


def main() -> None:
    global WINDOW_HOURS
    parser = argparse.ArgumentParser(description="VWAP-fill execution realism replay")
    parser.add_argument("--window-hours", type=float, default=WINDOW_HOURS,
                        help="execution window length in hours (2.0 = tight window; "
                             "8.0 = the chunked-execution drift cited on the cost slide)")
    WINDOW_HOURS = parser.parse_args().window_hours
    log.info("execution window: %g hours", WINDOW_HOURS)
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
    log.info("Universe (%d)", len(DEFAULT_SYMBOLS))
    book_scores = _compute_books_parallel(fs)
    log.info("Running canonical $1MM pipeline...")
    res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores, **COMBINED_E2_BV26)

    daily = res.daily_returns.copy(); daily.index = pd.DatetimeIndex(pd.to_datetime(daily.index))
    W = res.daily_weights.copy(); W.index = pd.DatetimeIndex(pd.to_datetime(W.index))
    trading = list(res.trading_symbols)
    W = W.reindex(daily.index).fillna(0.0)[trading]

    simple_r = pd.DataFrame({s: np.expm1(fs.log_returns(s, 1)) for s in trading})
    simple_r.index = pd.DatetimeIndex(pd.to_datetime(simple_r.index))
    simple_r = simple_r.reindex(daily.index).fillna(0.0)

    # --- reproduction check ---
    mtm0 = (W.shift(1).fillna(0.0) * simple_r).sum(axis=1)
    residual = daily - mtm0
    corr = float(np.corrcoef(mtm0.values, daily.values)[0, 1])
    log.info("\n=== REPRODUCTION CHECK ===")
    log.info("corr(reconstructed MTM, pipeline daily) = %.5f (want > 0.98)", corr)
    log.info("baseline Sharpe  native[::7]=%.4f  W-SUN=%.4f", sh_native(daily), sh_wsun(daily))
    if not corr > 0.98:
        log.error("ABORT: reconstruction failed."); store.close(); sys.exit(1)

    # --- per-asset Delta-w at each rebalance (diff of held weights on rebal dates) ---
    rebal_dates = [pd.Timestamp(d).normalize() for d in res.rebal_dates]
    didx = daily.index
    turnover_ref = res.turnover_per_rebal.copy() if res.turnover_per_rebal is not None else None
    if turnover_ref is not None:
        turnover_ref.index = pd.DatetimeIndex(pd.to_datetime(turnover_ref.index)).normalize()

    drift_cost = pd.Series(0.0, index=didx)
    volbuf_cost = pd.Series(0.0, index=didx)
    dw_check, tv_check = [], []
    slippage_bps, buffer_bps, n_found, n_miss = [], [], 0, 0

    for D in rebal_dates:
        if D not in W.index:
            continue
        pos = didx.get_loc(D)
        if pos == 0:
            continue
        w_now = W.iloc[pos]
        w_prev = W.iloc[pos - 1]
        dw = (w_now - w_prev)
        book_day = didx[min(pos + 1, len(didx) - 1)]  # book cost the day AFTER rebal
        dsum = 0.0; vbuf = 0.0
        for sym in trading:
            d_i = float(dw.get(sym, 0.0))
            if abs(d_i) < 1e-9:
                continue
            fill = _window_fill(sym, D)
            if fill is None:
                n_miss += 1
                continue
            drift, sig = fill
            dsum += d_i * drift
            vbuf += abs(d_i) * KAPPA * sig
            slippage_bps.append(d_i * drift * 1e4 / abs(d_i))  # signed drift in bps
            buffer_bps.append(KAPPA * sig * 1e4)
            n_found += 1
        drift_cost.at[book_day] += dsum
        volbuf_cost.at[book_day] += vbuf
        dw_check.append(float(dw.abs().sum()))
        if turnover_ref is not None and D in turnover_ref.index:
            tv_check.append(float(turnover_ref.loc[D]))

    if tv_check:
        a, b = np.array(dw_check[:len(tv_check)]), np.array(tv_check)
        log.info("turnover cross-check: Sum|Dw| vs turnover_per_rebal  corr=%.4f  mean %.3f vs %.3f",
                 float(np.corrcoef(a, b)[0, 1]), a.mean(), b.mean())
    log.info("5m windows found=%d  missing=%d  (%.1f%% coverage)",
             n_found, n_miss, 100 * n_found / max(1, n_found + n_miss))
    log.info("realized VWAP slippage per fill: mean %.2f bps  median %.2f bps  (signed vs trade)",
             float(np.mean(slippage_bps)), float(np.median(slippage_bps)))
    log.info("vol buffer per fill (kappa*sigma_win): mean %.2f bps", float(np.mean(buffer_bps)))

    # --- scenarios ---
    d_vwap = daily - drift_cost
    d_vwap_buf = daily - drift_cost - volbuf_cost
    log.info("\n=== VWAP EXECUTION REALISM (%gh window, real 5m) ===", WINDOW_HOURS)
    log.info("%-34s  %10s  %10s  %8s", "fill assumption", "Sh[::7]", "Sh[W-SUN]", "CAGR")
    for label, s in [("close_t (baseline)", daily),
                     (f"{WINDOW_HOURS:g}h VWAP (measured)", d_vwap),
                     (f"{WINDOW_HOURS:g}h VWAP + {KAPPA:g}*sigma buffer", d_vwap_buf)]:
        log.info("%-34s  %10.4f  %10.4f  %7.2f%%", label, sh_native(s), sh_wsun(s), cagr(s) * 100)
    dv = sh_wsun(d_vwap) - sh_wsun(daily)
    db = sh_wsun(d_vwap_buf) - sh_wsun(daily)
    log.info("\ndSharpe (W-SUN): VWAP %+.4f   VWAP+buffer %+.4f", dv, db)
    log.info("Annual cost drag: VWAP %.0f bps/yr  buffer adds %.0f bps/yr",
             drift_cost.sum() / (len(daily) / 365.0) * 1e4,
             volbuf_cost.sum() / (len(daily) / 365.0) * 1e4)
    store.close()


if __name__ == "__main__":
    main()

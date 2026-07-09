"""Evaluation run: canonical headline pipeline on data extended to 2026-07-09.

Reuses dump_results.py machinery exactly (same config, same metrics_block that
produced is_backtest.json, same aligned W-SUN benchmark construction). Writes
NOTHING canonical — prints a side-by-side vs the pinned June-14 basis so we can
decide whether re-basing the deck is worth it.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/amv10802/Desktop/PRISM")
spec = importlib.util.spec_from_file_location(
    "dr", ROOT / "scripts/presentation/dump_results.py")
dr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dr)

END_NEW = "2026-07-09"


def main() -> None:
    store = dr.DataStore(dr.DB_PATH)
    fs = dr.FeatureStore(store=store, symbols=dr.DEFAULT_SYMBOLS,
                         start=dr.START, end=END_NEW)
    print(f"books + pipeline on {dr.START}..{END_NEW} ...")
    book_scores = dr._compute_books_parallel(fs)
    causal = dr.run_v4_pipeline(fs, dr.DEFAULT_SYMBOLS,
                                book_scores_override=book_scores,
                                **dr.COMBINED_E2_BV26)
    m_new = dr.metrics_block(causal.weekly_returns, causal.daily_returns)

    # aligned benchmarks, replicating dump_results lines 314-350
    btc_close = fs.close("BTC").dropna()
    btc_close.index = pd.to_datetime(btc_close.index)
    btc_wsun = np.log(btc_close).diff().resample("W-SUN").sum().dropna()
    strat_weeks = pd.to_datetime(causal.weekly_returns.index)
    btc_aligned = btc_wsun.loc[btc_wsun.index.isin(strat_weeks)]
    btc_daily_aligned = np.log(btc_close).diff().dropna().loc[
        strat_weeks.min() - pd.Timedelta(days=6): strat_weeks.max()]
    mb_btc = dr.metrics_block(btc_aligned, btc_daily_aligned)

    import yfinance as yf
    spy_px = yf.download("SPY", start=dr.START, end=END_NEW, progress=False,
                         auto_adjust=True)["Close"].squeeze()
    spy_px.index = pd.to_datetime(spy_px.index).normalize()
    spy_log = np.log(spy_px).diff().dropna()
    spy_wsun = spy_log.resample("W-SUN").sum().dropna()
    spy_aligned = spy_wsun.loc[spy_wsun.index.isin(strat_weeks)]
    spy_daily_aligned = spy_log.loc[
        strat_weeks.min() - pd.Timedelta(days=6): strat_weeks.max()]
    mb_spy = dr.metrics_block(spy_aligned, spy_daily_aligned)
    store.close()

    old = json.loads((ROOT / "docs/presentation/data/is_backtest.json").read_text())["metrics"]
    old_b = json.loads((ROOT / "docs/presentation/data/benchmarks.json").read_text())

    keys = ["sharpe_weekly_ann", "cagr", "max_drawdown", "n_weekly_obs",
            "period_start", "period_end", "realized_vol_ann", "calmar"]
    print("\n=== PRISM headline: pinned (Jun-14 basis) vs extended (Jul-09 basis) ===")
    for k in keys:
        print(f"  {k:20s} old={old.get(k)}   new={m_new.get(k)}")
    print("\n=== Benchmarks (aligned W-SUN, same weeks as strategy) ===")
    print(f"  BTC sharpe: old={old_b['btc_metrics_aligned']['sharpe_weekly_ann']:.4f}"
          f"   new={mb_btc['sharpe_weekly_ann']:.4f}")
    print(f"  SPY sharpe: old={old_b['spy_metrics_aligned']['sharpe_weekly_ann']:.4f}"
          f"   new={mb_spy['sharpe_weekly_ann']:.4f}")
    print("\n(nothing canonical written — evaluation only)")


if __name__ == "__main__":
    main()

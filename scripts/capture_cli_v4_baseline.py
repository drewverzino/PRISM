"""Capture cli.py._run_pipeline_v4 numbers on the IS window.

Temporary script for Phase 1 of the v5 pipeline refactor. Delete in Phase 5.

Loads the same FeatureStore window that evaluate_portfolio.py uses (first 80%
of the data range), then calls cli.py._run_pipeline_v4 directly. This captures
the "production pipeline" Sharpe/CAGR numbers the session 27 prompt cites
(Sharpe 0.45, CAGR 6.5%, PBO 0.125) without touching holdout data.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402


def main() -> None:
    store = DataStore(DB_PATH)
    try:
        ohlcv = store.query(
            "ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01"
        )
        all_dates = sorted(ohlcv.index.unique())
        is_cutoff_idx = int(len(all_dates) * 0.80)
        is_start = str(all_dates[0].date()) if hasattr(all_dates[0], "date") else str(all_dates[0])
        is_end = str(all_dates[is_cutoff_idx].date()) if hasattr(all_dates[is_cutoff_idx], "date") else str(all_dates[is_cutoff_idx])

        print(f"IS period: {is_start} to {is_end}")
        print(f"Total dates: {len(all_dates)}, IS cutoff idx: {is_cutoff_idx}")

        fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)
        symbols = list(DEFAULT_SYMBOLS)

        from src.cli import _run_pipeline_v4
        weekly_rets, _rule_states, _ = _run_pipeline_v4(fs, symbols)

    finally:
        store.close()

    rets_arr = np.asarray(weekly_rets.values, dtype=float)
    n_weeks = len(rets_arr)

    mean = float(np.mean(rets_arr))
    std = float(np.std(rets_arr))
    sharpe = mean / std * np.sqrt(52.0) if std > 1e-10 else 0.0

    n_years = n_weeks / 52.0 if n_weeks > 0 else 0.0
    cum = float(np.exp(np.sum(rets_arr)))
    cagr = cum ** (1.0 / n_years) - 1.0 if n_years > 0 and cum > 0 else 0.0

    cum_series = np.exp(np.cumsum(rets_arr))
    running_max = np.maximum.accumulate(cum_series)
    dd = cum_series / running_max - 1.0
    max_dd = float(np.min(dd)) if len(dd) > 0 else 0.0

    vol_ann = std * np.sqrt(52.0)

    print("\n=== cli.py._run_pipeline_v4 on IS window ===")
    print(f"n_weeks: {n_weeks}")
    print(f"sharpe: {sharpe:.6f}")
    print(f"cagr: {cagr:.6f}")
    print(f"max_dd: {max_dd:.6f}")
    print(f"realized_vol: {vol_ann:.6f}")
    print(f"mean_weekly_return: {mean:.6f}")
    print(f"std_weekly_return: {std:.6f}")
    print(f"first_rebal_date: {weekly_rets.index[0]}")
    print(f"last_rebal_date: {weekly_rets.index[-1]}")


if __name__ == "__main__":
    main()

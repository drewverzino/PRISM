"""Run the daily pooled feature harness on the real DB and print a markdown report.

Usage
-----
    uv run python scripts/run_daily_harness.py
    uv run python scripts/run_daily_harness.py --model gbt --n-folds 5
    uv run python scripts/run_daily_harness.py --start 2022-01-01 --end 2025-12-31

The headline metric is net Sharpe. A positive gross IC with a negative net Sharpe
means turnover × cost consumed the edge — the expected failure mode at the daily
horizon.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.signals.ml.daily_harness.runner import run_daily_harness  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(
        description="Daily pooled harness — net-of-cost evaluation across all daily recipes."
    )
    p.add_argument("--start", default="2020-09-01", help="Start date (YYYY-MM-DD)")
    p.add_argument("--end", default="2026-06-26", help="End date (YYYY-MM-DD)")
    p.add_argument(
        "--model",
        default="linear",
        choices=["linear", "gbt"],
        help="Model to use: linear (Ridge) or gbt (HistGradientBoosting)",
    )
    p.add_argument("--n-folds", type=int, default=5, help="Number of expanding walk-forward folds")
    p.add_argument(
        "--embargo-days",
        type=int,
        default=2,
        help="Embargo days between train tail and test start",
    )
    args = p.parse_args()

    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, args.start, args.end)
    res = run_daily_harness(
        fs,
        model=args.model,
        n_folds=args.n_folds,
        embargo_days=args.embargo_days,
    )

    lo, hi = res["net_ci"]
    print(f"""
## Daily pooled harness — {args.model} ({args.start} → {args.end})

| metric | value |
|---|---|
| observations | {res['n_obs']:,} |
| features | {res['n_features']} |
| mean rank-IC | {res['ic_mean']:.4f} |
| IC IR | {res['ic_ir']:.3f} |
| gross Sharpe | {res['gross_sharpe']:.3f} |
| **net Sharpe** | **{res['net_sharpe']:.3f}** |
| mean daily turnover | {res['mean_turnover']:.3f} |
| net Sharpe 95% CI | [{lo:.3f}, {hi:.3f}] |

> Net Sharpe is the headline. A positive gross IC with a negative net Sharpe means
> turnover × cost ate the edge — the expected failure mode at the daily horizon.
""")


if __name__ == "__main__":
    main()

"""Faithful net-of-cost matrix: {linear,gbt} x {demeaned,vol_scaled} ML forecasts
monetized through the real pipeline + idle cash, vs the production books baseline.

Usage:
    uv run python scripts/run_daily_harness_matrix.py --start 2020-09-01 --end 2026-06-26
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.signals.ml.daily_harness.dataset import build_pooled_dataset  # noqa: E402
from src.signals.ml.daily_harness.evaluate import oos_predictions  # noqa: E402
from src.signals.ml.daily_harness.pipeline_eval import (  # noqa: E402
    evaluate_books_baseline,
    evaluate_via_pipeline,
)
from src.signals.ml.feature_pool.library import build_daily_feature_library  # noqa: E402


def format_matrix_table(rows: list[dict]) -> str:
    head = (
        "| config | net Sharpe | net 95% CI | mean turnover | CAGR | MaxDD | n_days |\n"
        "|---|--:|--:|--:|--:|--:|--:|\n"
    )
    body = ""
    for r in rows:
        lo, hi = r["net_ci"]
        body += (
            f"| {r['label']} | {r['net_sharpe']:.3f} | [{lo:.2f}, {hi:.2f}] | "
            f"{r['mean_turnover']:.3f} | {r['cagr']:.2%} | {r['max_dd']:.2%} | {r['n_days']} |\n"
        )
    return head + body


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-09-01")
    p.add_argument("--end", default="2026-06-26")
    p.add_argument("--n-folds", type=int, default=5)
    args = p.parse_args()

    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, args.start, args.end)
    library = build_daily_feature_library(fs)
    returns_panel = fs.log_returns_panel(1)
    vol_panel = fs.parkinson_vol_panel(21)

    rows = []
    first_oos = None
    for target in ("demeaned", "vol_scaled"):
        vp = vol_panel if target == "vol_scaled" else None
        X, y = build_pooled_dataset(library, returns_panel, h=1, target=target, vol_panel=vp)
        for model in ("linear", "gbt"):
            pred = oos_predictions(X, y, model=model, n_folds=args.n_folds)
            if pred.empty:
                continue
            first_oos = pred.index.min() if first_oos is None else min(first_oos, pred.index.min())
            m = evaluate_via_pipeline(fs, DEFAULT_SYMBOLS, pred)
            m["label"] = f"{model} / {target}"
            rows.append(m)

    if first_oos is not None:
        books = evaluate_books_baseline(fs, DEFAULT_SYMBOLS, first_oos)
        books["label"] = "books (baseline)"
        rows = [books] + rows

    table = format_matrix_table(rows)
    print(f"\n## Faithful net-of-cost matrix ({args.start} -> {args.end})\n\n{table}")
    print("\n> All ML cells: OOS forecast -> z-score->tanh -> real pipeline (vol-target +"
          " correlation + caps + no-trade-band) + idle cash. Books over the same OOS window.")


if __name__ == "__main__":
    main()

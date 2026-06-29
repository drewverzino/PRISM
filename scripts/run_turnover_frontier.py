"""Turnover/net-Sharpe frontier for the lower-turnover ML experiment.

Phase A (first fix): combined 374-feature pool + slow/fast/combined ablation.
Phase B: EWMA smoothing sweep + longer-horizon target sweep on the combined baseline.
All on linear/vol_scaled through the real pipeline; vs books net (0.54) / zero-cost (1.06).

Usage:
    uv run python scripts/run_turnover_frontier.py --start 2020-09-01 --end 2026-06-26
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
from src.signals.ml.feature_pool.library import (  # noqa: E402
    build_daily_feature_library,
    build_feature_library,
)


def format_frontier_table(rows: list[dict]) -> str:
    head = (
        "| config | net Sharpe | net 95% CI | turnover | zero-cost | CAGR | MaxDD |\n"
        "|---|--:|--:|--:|--:|--:|--:|\n"
    )
    body = ""
    for r in rows:
        lo, hi = r["net_ci"]
        zc = r.get("zero_cost_sharpe")
        zc_s = f"{zc:.3f}" if zc is not None else "—"
        body += (
            f"| {r['label']} | {r['net_sharpe']:.3f} | [{lo:.2f}, {hi:.2f}] | "
            f"{r['mean_turnover']:.3f} | {zc_s} | {r['cagr']:.2%} | {r['max_dd']:.2%} |\n"
        )
    return head + body


def run_frontier(fs, symbols, configs: list[dict], n_folds: int = 5) -> list[dict]:
    """Each config: {label, lib in {combined,slow,fast}, h:int, smooth:int, ceiling:bool}."""
    slow = build_feature_library(fs)
    fast = build_daily_feature_library(fs)
    libs = {"combined": {**slow, **fast}, "slow": slow, "fast": fast}
    rp = fs.log_returns_panel(1)
    vp = fs.parkinson_vol_panel(21)
    zero = {s: 0.0 for s in symbols}

    pred_cache: dict = {}

    def get_pred(lib_key: str, h: int):
        key = (lib_key, h)
        if key not in pred_cache:
            X, y = build_pooled_dataset(libs[lib_key], rp, h=h, target="vol_scaled", vol_panel=vp)
            pred_cache[key] = oos_predictions(X, y, model="linear", n_folds=n_folds, embargo_days=max(2, h))
        return pred_cache[key]

    rows: list[dict] = []
    first_oos = None
    for c in configs:
        pred = get_pred(c["lib"], c["h"])
        if pred.empty:
            continue
        first_oos = pred.index.min() if first_oos is None else min(first_oos, pred.index.min())
        m = evaluate_via_pipeline(fs, symbols, pred, smooth_span=c["smooth"])
        row = {"label": c["label"], **m}
        if c.get("ceiling"):
            mz = evaluate_via_pipeline(fs, symbols, pred, smooth_span=c["smooth"], cost_bps_overrides=zero)
            row["zero_cost_sharpe"] = mz["net_sharpe"]
        rows.append(row)

    if first_oos is not None:
        bk = evaluate_books_baseline(fs, symbols, first_oos)
        bkz = evaluate_books_baseline(fs, symbols, first_oos, cost_bps_overrides=zero)
        rows = [{"label": "books (baseline)", **bk, "zero_cost_sharpe": bkz["net_sharpe"]}] + rows
    return rows


# Phase A (ablation) + Phase B (smoothing sweep, horizon sweep). best-of is chosen
# operationally after inspecting these (see the results task).
CONFIGS = [
    {"label": "combined h1 (first fix)", "lib": "combined", "h": 1, "smooth": 1, "ceiling": True},
    {"label": "slow-only h1",            "lib": "slow",     "h": 1, "smooth": 1},
    {"label": "fast-only h1",            "lib": "fast",     "h": 1, "smooth": 1},
    {"label": "combined h1 smooth3",     "lib": "combined", "h": 1, "smooth": 3},
    {"label": "combined h1 smooth5",     "lib": "combined", "h": 1, "smooth": 5},
    {"label": "combined h1 smooth10",    "lib": "combined", "h": 1, "smooth": 10},
    {"label": "combined h1 smooth21",    "lib": "combined", "h": 1, "smooth": 21},
    {"label": "combined h3",             "lib": "combined", "h": 3, "smooth": 1},
    {"label": "combined h5",             "lib": "combined", "h": 5, "smooth": 1},
    {"label": "combined h7",             "lib": "combined", "h": 7, "smooth": 1},
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-09-01")
    p.add_argument("--end", default="2026-06-26")
    p.add_argument("--n-folds", type=int, default=5)
    args = p.parse_args()
    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, args.start, args.end)
    rows = run_frontier(fs, DEFAULT_SYMBOLS, CONFIGS, n_folds=args.n_folds)
    print(f"\n## Turnover frontier ({args.start} -> {args.end})\n\n{format_frontier_table(rows)}")
    print("\n> linear/vol_scaled through the real pipeline. Win condition: net > books net (0.54).")


if __name__ == "__main__":
    main()

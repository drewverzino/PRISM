"""IC-filtered nested-WF validation: regime ML with per-fold ICIR feature filtering vs books,
at $25K (cvx + empirical). Reports the per-fold (K, span) choices — if the inner CV mostly
keeps K=None, the filter didn't help.

Usage: uv run python scripts/run_icir_filter_validation.py --start 2020-09-01 --end 2026-06-26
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
from src.signals.ml.daily_harness.nested_wf import nested_wf_oos  # noqa: E402
from src.signals.ml.daily_harness.pipeline_eval import (  # noqa: E402
    evaluate_books_baseline,
    evaluate_via_pipeline,
)
from src.signals.ml.daily_harness.regime_features import (  # noqa: E402
    augment_with_regime,
    regime_posterior_panel,
)
from src.signals.ml.feature_pool.library import build_combined_feature_library  # noqa: E402

EVAL_KW = dict(sizer="cvx", cost_model="empirical", cost_nav=25_000, participation_cap=0.10)
SPANS = [1, 5, 10, 21, 42]
K_GRID = (50, 150, None)


def format_filter_table(rows: list[dict]) -> str:
    head = (
        "| config | net Sharpe | net 95% CI | turnover | CAGR | MaxDD | per-fold (K,span) |\n"
        "|---|--:|--:|--:|--:|--:|---|\n"
    )
    body = ""
    for r in rows:
        lo, hi = r["net_ci"]
        body += (
            f"| {r['label']} | {r['net_sharpe']:.3f} | [{lo:.2f}, {hi:.2f}] | "
            f"{r['mean_turnover']:.3f} | {r['cagr']:.2%} | {r['max_dd']:.2%} | {r.get('choices', '—')} |\n"
        )
    return head + body


def run_filter_validation(fs, symbols, k_grid=K_GRID, n_outer: int = 5) -> list[dict]:
    base = build_combined_feature_library(fs)
    rp = fs.log_returns_panel(1)
    vp = fs.parkinson_vol_panel(21)
    post = regime_posterior_panel(fs, symbols)
    rows: list[dict] = []
    first_oos = None
    for model in ("linear", "gbt"):
        lib = augment_with_regime(base, post, symbols, interactions=(model == "linear"))
        X, y = build_pooled_dataset(lib, rp, h=1, target="vol_scaled", vol_panel=vp)
        oos, choices = nested_wf_oos(X, y, rp, model=model, spans=SPANS, n_outer=n_outer, k_grid=k_grid)
        if oos.empty:
            continue
        first_oos = oos.index.min() if first_oos is None else min(first_oos, oos.index.min())
        m = evaluate_via_pipeline(fs, symbols, oos, **EVAL_KW)
        m["label"] = f"{model} (regime, IC-filtered)"
        m["choices"] = str(choices)
        rows.append(m)
    if first_oos is not None:
        bk = evaluate_books_baseline(fs, symbols, first_oos, **EVAL_KW)
        bk["label"] = "books (cvx, empirical $25K)"
        rows = [bk] + rows
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-09-01")
    p.add_argument("--end", default="2026-06-26")
    p.add_argument("--n-outer", type=int, default=5)
    args = p.parse_args()
    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, args.start, args.end)
    rows = run_filter_validation(fs, DEFAULT_SYMBOLS, n_outer=args.n_outer)
    print(f"\n## IC-filtered validation @ $25K ({args.start} -> {args.end})\n\n{format_filter_table(rows)}")
    print("\n> Per-fold ICIR filter (K,span) selected by inner CV. If K=None dominates, filter didn't help.")


if __name__ == "__main__":
    main()

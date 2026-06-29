"""Nested-WF validation: regime-augmented ML (per-fold span selection) vs the books,
both through the cvx cost-aware sizer under the empirical cost model at $10MM.

Usage:
    uv run python scripts/run_nested_wf_validation.py --start 2020-09-01 --end 2026-06-26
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

# Identical pipeline config for ML and books (apples-to-apples).
EVAL_KW = dict(sizer="cvx", cost_model="empirical", cost_nav=1e7, participation_cap=0.10)
SPANS = [1, 5, 10, 21, 42]


def format_validation_table(rows: list[dict]) -> str:
    head = (
        "| config | net Sharpe | net 95% CI | turnover | CAGR | MaxDD | per-fold spans |\n"
        "|---|--:|--:|--:|--:|--:|---|\n"
    )
    body = ""
    for r in rows:
        lo, hi = r["net_ci"]
        body += (
            f"| {r['label']} | {r['net_sharpe']:.3f} | [{lo:.2f}, {hi:.2f}] | "
            f"{r['mean_turnover']:.3f} | {r['cagr']:.2%} | {r['max_dd']:.2%} | {r.get('spans', '—')} |\n"
        )
    return head + body


def run_validation(fs, symbols, models=("linear", "gbt"), n_outer: int = 5) -> list[dict]:
    base = build_combined_feature_library(fs)
    returns_panel = fs.log_returns_panel(1)
    vol_panel = fs.parkinson_vol_panel(21)
    posterior = regime_posterior_panel(fs, symbols)  # causal, cost-independent

    rows: list[dict] = []
    first_oos = None
    for model in models:
        lib = augment_with_regime(base, posterior, symbols, interactions=(model == "linear"))
        X, y = build_pooled_dataset(lib, returns_panel, h=1, target="vol_scaled", vol_panel=vol_panel)
        oos, spans = nested_wf_oos(X, y, returns_panel, model=model, spans=SPANS, n_outer=n_outer)
        if oos.empty:
            continue
        first_oos = oos.index.min() if first_oos is None else min(first_oos, oos.index.min())
        m = evaluate_via_pipeline(fs, symbols, oos, **EVAL_KW)  # smoothing already applied per fold
        m["label"] = f"{model} (regime, nested-WF)"
        m["spans"] = str([s for (_k, s) in spans])
        rows.append(m)

    if first_oos is not None:
        bk = evaluate_books_baseline(fs, symbols, first_oos, **EVAL_KW)
        bk["label"] = "books (cvx, empirical $10MM)"
        rows = [bk] + rows
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-09-01")
    p.add_argument("--end", default="2026-06-26")
    p.add_argument("--n-outer", type=int, default=5)
    args = p.parse_args()
    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, args.start, args.end)
    rows = run_validation(fs, DEFAULT_SYMBOLS, n_outer=args.n_outer)
    print(f"\n## Nested-WF validation ({args.start} -> {args.end})\n\n{format_validation_table(rows)}")
    print("\n> Regime-augmented, per-fold span selection, cvx sizer, empirical cost $10MM."
          " Verdict = fold-consistent net vs the books under the identical setup.")


if __name__ == "__main__":
    main()

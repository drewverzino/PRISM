"""Run a per-book ML Phase-1 nested walk-forward on real data.

Usage:
    uv run python scripts/run_book_ml_phase1.py <tf|ct|fc>

Honest framing (2026-06-27 cost-realism amendment): REPORTS the per-fold
distribution. Nothing is tuned to a number (CLAUDE.md Rule 6/9). Per fold:
net-of-cost OOS Sharpe, ML OOS IC vs the equal-weight de-contaminated baseline IC,
vs BTC buy-and-hold, plus the hindsight-advantaged current hand-built book IC.

Folds (walk_forward.DEFAULT_FOLDS) test 2022/2023/2024; the FeatureStore ends at
2024-12-31 — 2025 is the untouched holdout (Rule 7).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root on path

from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.signals.books.ct import CTBook  # noqa: E402
from src.signals.books.fc import FCBook  # noqa: E402
from src.signals.books.tf import TFBook  # noqa: E402
from src.validation.ic_diagnostics import cross_sectional_ic, forward_returns  # noqa: E402
from src.validation.nested_wf import run_nested_wf  # noqa: E402

# (book class, IC horizon) — horizons are canonical per src/signals/ic_estimator.py
BOOKS = {"tf": (TFBook, 5), "ct": (CTBook, 21), "fc": (FCBook, 7)}
DB = "data/prism.db"
SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
FS_START, FS_END = "2020-01-01", "2024-12-31"


def _norm_index(obj):
    """Normalize a date index to 'YYYY-MM-DD' strings (matches the harness grid)."""
    out = obj.copy()
    out.index = [str(d)[:10] for d in out.index]
    return out


def main() -> None:
    book = sys.argv[1].lower() if len(sys.argv) > 1 else "ct"
    if book not in BOOKS:
        raise SystemExit(f"unknown book {book!r}; choose from {sorted(BOOKS)}")
    cls, horizon = BOOKS[book]

    store = DataStore(DB)
    try:
        fs = FeatureStore(store, SYMBOLS, FS_START, FS_END)
        result = run_nested_wf(
            fs=fs, symbols=SYMBOLS, book_name=book,
            cost_model="empirical", cost_nav=10_000_000.0, participation_cap=0.10)

        # Hindsight-advantaged reference: the current hand-built book's OOS IC per
        # fold (optimistic — the book was selected on this data). Align indices
        # defensively (book output vs returns can differ on heterogeneous coverage).
        fwd = _norm_index(forward_returns(fs.log_returns_panel(horizon=1), horizon))
        cur = _norm_index(cls().compute(fs))
        for fr in result.fold_results:
            t0, t1 = fr["test_period"].split("..")
            idx = cur.index[(cur.index >= t0) & (cur.index <= t1)].intersection(fwd.index)
            ic = cross_sectional_ic(cur.loc[idx], fwd.loc[idx]) if len(idx) else []
            fr["current_book_ic_hindsight"] = float(ic.mean()) if len(ic) else float("nan")

        report = {
            "book": book,
            "framing": "measurement, not rescue; near-null is the expected outcome",
            "fs_window": f"{FS_START}..{FS_END}",
            "config": result.config,
            "n_folds_positive_net_of_cost": result.n_folds_positive,
            "mean_oos_sharpe_net": result.mean_oos_sharpe_net,
            "beats_baseline_folds": result.beats_baseline_folds,
            "n_ic_eligible_folds": result.n_ic_eligible_folds,
            "folds": result.fold_results,
        }
        out = Path(f"docs/presentation/2026-06-27-{book}-ml-phase1.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, default=float))
        print(json.dumps(report, indent=2, default=float))
        print(f"\n[written] {out}")
    finally:
        store.close()


if __name__ == "__main__":
    main()

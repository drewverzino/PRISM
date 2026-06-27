"""Run the CT per-book ML Phase-1 nested walk-forward on real data.

Honest framing (per the 2026-06-27 cost-realism amendment): this REPORTS the
per-fold distribution. It does NOT assert a target Sharpe and nothing here is
tuned to improve the numbers (CLAUDE.md Rule 6/9). It records, per fold:
net-of-cost OOS Sharpe, ML OOS IC vs the equal-weight de-contaminated baseline
IC, vs BTC buy-and-hold, plus the *hindsight-advantaged* current hand-built CT
book IC (reported for context, never a gate).

Holdout discipline (Rule 7): the FeatureStore ends at 2024-12-31 and the folds
(walk_forward.DEFAULT_FOLDS) test 2022/2023/2024 only. 2025 is the untouched
holdout and is never loaded here.

Floor decision (spec §8, net-of-cost): CT clears its floor iff
  - oos_ic_ml > oos_ic_baseline in >= ceil(0.75 * n_folds) folds, AND
  - net-of-cost OOS Sharpe positive in >= ceil(0.75 * n_folds) folds.
If it fails, CT ships the equal-weight de-contaminated book (never the
contaminated original), flagged for redesign.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root on path

from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.signals.books.ct import CTBook  # noqa: E402
from src.validation.ic_diagnostics import cross_sectional_ic, forward_returns  # noqa: E402
from src.validation.nested_wf import run_nested_wf  # noqa: E402

DB = "data/prism.db"
SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
# End at 2024-12-31: folds only test through 2024; 2025 is the holdout (Rule 7).
FS_START, FS_END = "2020-01-01", "2024-12-31"
OUT = Path("docs/presentation/2026-06-27-ct-ml-phase1.json")


def main() -> None:
    store = DataStore(DB)
    try:
        fs = FeatureStore(store, SYMBOLS, FS_START, FS_END)
        result = run_nested_wf(
            fs=fs, symbols=SYMBOLS, book_name="ct",
            cost_model="empirical", cost_nav=10_000_000.0, participation_cap=0.10)

        # Hindsight-advantaged reference: the current hand-built CT book's OOS IC
        # per fold (the book was selected on this data, so this number is optimistic).
        fwd = forward_returns(fs.log_returns_panel(horizon=1), 21)
        cur = CTBook().compute(fs)
        for fr in result.fold_results:
            te = fr["test_period"].split("..")
            idx = cur.index[(cur.index >= te[0]) & (cur.index <= te[1])]
            ic = cross_sectional_ic(cur.loc[idx], fwd.loc[idx])
            fr["current_book_ic_hindsight"] = float(ic.mean()) if len(ic) else float("nan")

        report = {
            "book": "ct",
            "framing": "measurement, not rescue; near-null is the expected outcome",
            "fs_window": f"{FS_START}..{FS_END}",
            "config": result.config,
            "n_folds_positive_net_of_cost": result.n_folds_positive,
            "mean_oos_sharpe_net": result.mean_oos_sharpe_net,
            "beats_baseline_folds": result.beats_baseline_folds,
            "n_ic_eligible_folds": result.n_ic_eligible_folds,
            "folds": result.fold_results,
        }
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(report, indent=2, default=float))
        print(json.dumps(report, indent=2, default=float))
        print(f"\n[written] {OUT}")
    finally:
        store.close()


if __name__ == "__main__":
    main()

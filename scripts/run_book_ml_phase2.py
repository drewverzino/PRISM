"""Phase-2 per-book ML on the ALLOCATED feature partition vs the Phase-1 null.

Honest framing (Rule 6/9): reports the per-fold distribution and the Phase-2-vs-Phase-1
net-of-cost OOS increment. Nothing is tuned; the partition is frozen on 2020-2021 feature
correlations only (no forward returns). 2025 stays the untouched holdout.

Usage: uv run python scripts/run_book_ml_phase2.py <tf|ct|fc>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.signals.ml.feature_pool import build_feature_library  # noqa: E402
from src.signals.ml.feature_pool.provider import allocated_panels  # noqa: E402
from src.signals.ml.feature_pool.registry import REGISTRY  # noqa: E402
from src.signals.ml.partition import (  # noqa: E402
    build_partition, feature_correlation, orthogonality_report)
from src.validation.nested_wf import run_nested_wf  # noqa: E402
from src.validation.walk_forward import DEFAULT_FOLDS  # noqa: E402

DB = "data/prism.db"
SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
FS_START, FS_END = "2020-01-01", "2026-06-30"

# Extended OOS folds (user-authorized 2026-06-27 — "include 2025/2026").
# WARNING: 2025 is the project's designated HOLDOUT (Rule 7). Running it here SPENDS it, so the
# 2025 fold is holdout-contaminated and is NOT a clean final OOS estimate. 2026 is a PARTIAL year
# (data ~through June) AND the live paper-trading period — treat as indicative only.
EXTENDED_FOLDS = list(DEFAULT_FOLDS) + [
    ("2020-01-01", "2024-12-31", "2025-01-01", "2025-12-31"),
    ("2020-01-01", "2025-12-31", "2026-01-01", "2026-06-30"),
]
_FOLD_NOTE = {
    "2025-01-01..2025-12-31": "HOLDOUT (Rule 7) — contaminated by this run; NOT a clean final OOS",
    "2026-01-01..2026-06-30": "PARTIAL year (~H1) + live paper-trading period; indicative only",
}
PHASE1 = {"tf": "docs/presentation/2026-06-27-tf-ml-phase1.json",
          "ct": "docs/presentation/2026-06-27-ct-ml-phase1.json",
          "fc": "docs/presentation/2026-06-27-fc-ml-phase1.json"}


def _provider_for(partition, book):
    # nested_wf calls panel_source(fold_fs); rebuild the library on the FOLD fs so panels are
    # truncated to the fold (causal), then take the book's allocated subset. Allocation is by
    # NAME (frozen on the full-window corr), so it is stable here.
    def provider(fold_fs):
        return allocated_panels(build_feature_library(fold_fs), partition, book)
    return provider


def main(book: str) -> None:
    fs = FeatureStore(DataStore(DB), SYMBOLS, FS_START, FS_END)

    full_lib = build_feature_library(fs)
    partition = build_partition(full_lib, REGISTRY, window=("2020-01-01", "2021-12-31"),
                                distance_threshold=0.5)
    ortho = orthogonality_report(
        partition, feature_correlation(full_lib, window=("2020-01-01", "2021-12-31")))

    result = run_nested_wf(fs, SYMBOLS, book, folds=EXTENDED_FOLDS,
                           panel_source=_provider_for(partition, book))
    for f in result.fold_results:
        note = _FOLD_NOTE.get(f.get("test_period"))
        if note:
            f["note"] = note

    phase1 = json.loads(Path(PHASE1[book]).read_text())
    p1_sharpe = phase1.get("mean_oos_sharpe_net", float("nan"))
    p1_beats = phase1.get("beats_baseline_folds", 0)
    out = {
        "book": book,
        "framing": "Phase-2 allocated-pool vs Phase-1 null; measurement, not rescue",
        "holdout_warning": ("Extended to 2025/2026 (user-authorized 2026-06-27). 2025 is the "
                            "Rule-7 HOLDOUT — this run SPENDS it; the 2025 fold is contaminated "
                            "and is NOT a clean final OOS estimate. 2026 is a partial year + the "
                            "live paper-trading period (indicative only). Phase-1 reference still "
                            "covers 2022-2024 only, so the increment for 2025/2026 has no Phase-1 "
                            "per-fold counterpart."),
        "n_allocated_features": len(partition.allocation[book]),
        "allocated_features": partition.allocation[book],
        "orthogonality": ortho,
        "phase2": {
            "n_folds_positive_net_of_cost": result.n_folds_positive,
            "mean_oos_sharpe_net": result.mean_oos_sharpe_net,
            "beats_baseline_folds": result.beats_baseline_folds,
            "n_ic_eligible_folds": result.n_ic_eligible_folds,
            "folds": result.fold_results,
        },
        "phase1_reference": {"mean_oos_sharpe_net": p1_sharpe, "beats_baseline_folds": p1_beats},
        "increment": {
            "d_mean_oos_sharpe_net": result.mean_oos_sharpe_net - p1_sharpe,
            "d_beats_baseline_folds": result.beats_baseline_folds - p1_beats,
        },
    }
    out_path = Path(f"docs/presentation/2026-06-27-{book}-ml-phase2.json")
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out["increment"], indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("tf", "ct", "fc"):
        raise SystemExit("usage: run_book_ml_phase2.py <tf|ct|fc>")
    main(sys.argv[1])

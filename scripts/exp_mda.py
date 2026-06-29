"""Overnight E5 — MDA signal-carrier diagnostic (AFML Ch. 8) on the best config.

Permutation importance (OOS rank-IC drop when each top-ICIR feature is shuffled in the
test block) over the regime-augmented, IC-filtered ridge. Answers *what carries the
signal* — which feature families the durable 0.642 sleeve actually relies on. Diagnostic
only (the per-fold ICIR top-K already selects; E2 showed a 2nd selector did not help).

Usage: uv run python scripts/exp_mda.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.signals.ml.daily_harness.dataset import build_pooled_dataset  # noqa: E402
from src.signals.ml.daily_harness.mda import permutation_importance_oos  # noqa: E402
from src.signals.ml.daily_harness.regime_features import augment_with_regime, regime_posterior_panel  # noqa: E402
from src.signals.ml.feature_pool.library import build_combined_feature_library  # noqa: E402

pd.set_option("display.max_rows", 60)


def _family(name: str) -> str:
    """Coarse family tag for aggregation."""
    if name in ("p_trending", "p_choppy", "p_stress"):
        return "regime_posterior"
    if "_x_p_" in name:  # feature × regime interaction
        return "regime_interaction"
    head = name.split("_")[0]
    return head


def main() -> None:
    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, "2020-09-01", "2026-06-26")
    rp = fs.log_returns_panel(1)
    vp = fs.parkinson_vol_panel(21)
    post = regime_posterior_panel(fs, DEFAULT_SYMBOLS)
    base = build_combined_feature_library(fs)
    lib = augment_with_regime(base, post, DEFAULT_SYMBOLS, interactions=True)
    X, y = build_pooled_dataset(lib, rp, h=1, target="vol_scaled", vol_panel=vp)

    imp = permutation_importance_oos(X, y, rp, model="linear", n_folds=5, embargo_days=2, k=50, h=1)

    print(f"\n## E5 MDA signal-carrier diagnostic (top-50 ICIR/fold, 5 folds, {X.shape[1]} features)\n")
    print("### Top 20 features by OOS rank-IC drop (mean over folds)\n")
    print(imp.head(20).round(5).to_string())
    print("\n### Bottom 10 (negative = shuffling helps -> noise/hurtful)\n")
    print(imp.tail(10).round(5).to_string())

    fam = imp.copy()
    fam["family"] = [_family(f) for f in fam.index]
    agg = fam.groupby("family")["importance"].agg(["sum", "mean", "count"]).sort_values("sum", ascending=False)
    print("\n### Aggregate importance by family (sum / mean / n selected)\n")
    print(agg.head(25).round(5).to_string())


if __name__ == "__main__":
    main()

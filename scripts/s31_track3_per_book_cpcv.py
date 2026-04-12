"""S31 Track 3 — Per-Book CPCV Rank Decomposition Diagnostic.

Identifies which book has the most unstable CPCV rank ordering by running
CPCV independently on each book's standalone portfolio.

3 experiments:
  1. TF-only:  book_scores_override={"tf": tf, "ct": zeros, "fc": zeros}
  2. CT-only:  book_scores_override={"tf": zeros, "ct": ct, "fc": zeros}
  3. FC-only:  book_scores_override={"tf": zeros, "ct": zeros, "fc": fc}

For each, reports:
  - 15 CPCV path Sharpes
  - PBO from those path Sharpes
  - Spearman rho between IS rank and OOS rank across the 8 CSCV submatrices
    (computed via the cpcv path_sharpes dict: IS = arithmetic mean of all k
    training folds in each split; OOS = the test Sharpe)

The book with the highest PBO and lowest Spearman rho is the rank destabilizer.

Usage:
    uv run python scripts/s31_track3_per_book_cpcv.py

Output:
    autoresearch/notes/session31_sweeps/track3_per_book_cpcv.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline  # noqa: E402
from src.validation.cpcv import run_cpcv  # noqa: E402
from src.validation.pbo import compute_pbo  # noqa: E402

IS_FRACTION = 0.80
PERIODS_PER_YEAR = 52.0
BASE_CUSUM = {"trending": 0.06, "choppy": 0.06, "stress": 0.08}


def _sharpe(r: np.ndarray) -> float:
    if len(r) < 2 or np.std(r) < 1e-10:
        return 0.0
    return float(np.mean(r) / np.std(r) * np.sqrt(PERIODS_PER_YEAR))


def setup_fs(store) -> tuple[FeatureStore, list[str], str, str]:
    ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
    all_dates = sorted(ohlcv.index.unique())
    is_cutoff_idx = int(len(all_dates) * IS_FRACTION)
    is_start = (
        str(all_dates[0].date()) if hasattr(all_dates[0], "date") else str(all_dates[0])
    )
    is_end = (
        str(all_dates[is_cutoff_idx].date())
        if hasattr(all_dates[is_cutoff_idx], "date") else str(all_dates[is_cutoff_idx])
    )
    return FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end), list(DEFAULT_SYMBOLS), is_start, is_end


def _compute_is_oos_rank_correlation(path_sharpes: dict) -> float:
    """Compute Spearman rho between IS average Sharpe and OOS Sharpe across CPCV paths.

    The CPCV path_sharpes dict maps path_id → {"is_sharpe": float, "oos_sharpe": float}.
    If the key structure differs (e.g., just a list), falls back to None.
    """
    try:
        if isinstance(path_sharpes, list):
            # path_sharpes is a list of Sharpe values (OOS only) — can't compute IS/OOS rho
            return float("nan")
        if isinstance(path_sharpes, dict):
            # Try to extract is_sharpe and oos_sharpe per path
            is_vals = []
            oos_vals = []
            for v in path_sharpes.values():
                if isinstance(v, dict) and "is_sharpe" in v and "oos_sharpe" in v:
                    is_vals.append(float(v["is_sharpe"]))
                    oos_vals.append(float(v["oos_sharpe"]))
            if len(is_vals) >= 4:
                rho, _ = spearmanr(is_vals, oos_vals)
                return float(rho)
        return float("nan")
    except Exception:
        return float("nan")


def _run_book_standalone(fs, symbols, book_name: str, book_score, zeros_tf, zeros_ct, zeros_fc):
    """Run CPCV on a single book's standalone portfolio."""
    override = {"tf": zeros_tf, "ct": zeros_ct, "fc": zeros_fc}
    override[book_name] = book_score

    result = run_v4_pipeline(
        fs, symbols,
        base_vol_target=0.26,
        regime_conditional_cusum=BASE_CUSUM,
        max_rebal_interval_days=14,
        enable_cusum_gating=True,
        enable_daily_mode=True,
        enable_risk_manager=False,
        book_scores_override=override,
    )
    wr = result.weekly_returns
    rets = wr.values.astype(float)
    is_sharpe = _sharpe(rets)

    cpcv = run_cpcv(wr, cost_per_period=0.0)
    cpcv_mean = float(cpcv["mean_sharpe"])
    cpcv_std = float(cpcv["std_sharpe"])
    cpcv_pct = float(cpcv["pass_rate"])
    n_pos = int(round(cpcv_pct * 15))

    pbo_r = compute_pbo(cpcv["path_sharpes"])
    pbo_val = float(pbo_r["pbo"])

    # IS/OOS rank correlation
    is_oos_rho = _compute_is_oos_rank_correlation(cpcv.get("path_sharpes", {}))

    # Path Sharpe distribution
    path_sharpes_list = cpcv.get("path_sharpes", [])
    if isinstance(path_sharpes_list, dict):
        oos_list = [float(v["oos_sharpe"]) for v in path_sharpes_list.values() if "oos_sharpe" in v]
    elif isinstance(path_sharpes_list, list):
        oos_list = [float(x) for x in path_sharpes_list]
    else:
        oos_list = []

    return {
        "book": book_name,
        "is_sharpe": round(is_sharpe, 6),
        "cpcv_mean": round(cpcv_mean, 6),
        "cpcv_std": round(cpcv_std, 6),
        "pct_positive": round(cpcv_pct, 4),
        "n_positive": n_pos,
        "pbo": round(pbo_val, 4),
        "is_oos_spearman_rho": round(is_oos_rho, 4) if not np.isnan(is_oos_rho) else None,
        "path_oos_sharpes": [round(x, 4) for x in oos_list],
        "n_rebals": len(result.rebal_dates),
    }


def main() -> int:
    output_dir = PROJECT_ROOT / "autoresearch" / "notes" / "session31_sweeps"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "track3_per_book_cpcv.json"

    print("=== S31 Track 3 — Per-Book CPCV Rank Decomposition ===")
    print(f"    {datetime.now(timezone.utc).isoformat()}")

    store = DataStore(DB_PATH)
    all_results: dict[str, dict] = {}
    is_start = is_end = ""

    try:
        fs, symbols, is_start, is_end = setup_fs(store)
        print(f"    IS period: {is_start} to {is_end}")

        # Compute book scores once
        from src.signals.books.tf import TFBook
        from src.signals.books.ct import CTBook
        from src.signals.books.fc import FCBook

        print("\n  Computing book scores...")
        tf = TFBook().compute(fs)
        ct = CTBook().compute(fs)
        fc = FCBook().compute(fs)

        zeros_tf = pd.DataFrame(0.0, index=tf.index, columns=tf.columns)
        zeros_ct = pd.DataFrame(0.0, index=ct.index, columns=ct.columns)
        zeros_fc = pd.DataFrame(0.0, index=fc.index, columns=fc.columns)

        for book_name, book_score in [("tf", tf), ("ct", ct), ("fc", fc)]:
            print(f"\n=== {book_name.upper()}-only standalone ===")
            t0 = time.time()
            r = _run_book_standalone(fs, symbols, book_name, book_score, zeros_tf, zeros_ct, zeros_fc)
            elapsed = time.time() - t0
            r["elapsed_sec"] = round(elapsed, 2)
            all_results[book_name] = r

            print(
                f"  IS Sharpe={r['is_sharpe']:.4f}  CPCV mean={r['cpcv_mean']:.4f}  "
                f"std={r['cpcv_std']:.4f}  PBO={r['pbo']:.4f}  "
                f"n_pos={r['n_positive']}/15"
            )
            if r["is_oos_spearman_rho"] is not None:
                print(f"  IS/OOS Spearman rho={r['is_oos_spearman_rho']:.4f}")
            else:
                print("  IS/OOS Spearman rho: N/A (CPCV path structure doesn't expose IS Sharpe)")

    finally:
        store.close()

    # Summary table
    print("\n" + "=" * 100)
    print("=== SUMMARY TABLE (Track 3 — Per-Book CPCV) ===")
    print("=" * 100)
    print(f"{'book':<8s} {'IS_Sh':>8s} {'CPCV':>8s} {'std':>7s} {'PBO':>7s} {'%pos':>6s} {'IS/OOS_rho':>12s}")
    print("-" * 100)
    for book, r in all_results.items():
        rho_str = f"{r['is_oos_spearman_rho']:.4f}" if r["is_oos_spearman_rho"] is not None else "N/A"
        pbo_flag = " <0.30!" if r["pbo"] < 0.30 else ""
        print(
            f"{book:<8s} "
            f"{r['is_sharpe']:>8.4f} "
            f"{r['cpcv_mean']:>8.4f} "
            f"{r['cpcv_std']:>7.4f} "
            f"{r['pbo']:>7.4f}{pbo_flag:<7s} "
            f"{r['n_positive']:>3d}/15  "
            f"{rho_str:>12s}"
        )

    # Identify rank destabilizer
    if all_results:
        worst_pbo_book = max(all_results, key=lambda b: all_results[b]["pbo"])
        print(f"\n  Book with HIGHEST PBO (most rank-unstable): {worst_pbo_book} "
              f"(PBO={all_results[worst_pbo_book]['pbo']:.4f})")
        rhos = {b: r["is_oos_spearman_rho"] for b, r in all_results.items()
                if r["is_oos_spearman_rho"] is not None}
        if rhos:
            worst_rho_book = min(rhos, key=lambda b: rhos[b])
            print(f"  Book with LOWEST IS/OOS rank correlation: {worst_rho_book} "
                  f"(rho={rhos[worst_rho_book]:.4f})")

    output = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "track": "S31 Track 3 — Per-Book CPCV Rank Decomposition",
        "is_period": {"start": is_start, "end": is_end},
        "symbols": list(DEFAULT_SYMBOLS),
        "results": all_results,
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nWrote: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

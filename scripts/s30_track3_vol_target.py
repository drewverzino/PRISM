"""S30 Track 3 — base_vol_target calibration sweep.

Sweeps base_vol_target over a fine grid at the new baseline to find a value
that hits the 15% annualized realized-vol target while keeping PBO in check.

Starting baseline from S30 plan: (cusum_threshold=0.06, max_rebal_interval_days=14).
This sweep runs with RM off (the S30 default until Track 2 validates RM-on).

Sweep grid: base_vol_target ∈ {0.26, 0.27, 0.28, 0.29, 0.30, 0.31, 0.32, 0.33}

Success criterion (both must hold):
1. Realized vol in [14.8%, 15.2%]
2. PBO ≤ 0.50 at (cusum=0.06, mi=14)

If no point in the grid satisfies both, escalate to Track 3b.

Usage:
    uv run python scripts/s30_track3_vol_target.py

Output:
    Side-by-side table to stdout
    JSON to autoresearch/notes/session30_sweeps/track3_vol_target.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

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

BASE_VOL_TARGETS = [0.26, 0.27, 0.28, 0.29, 0.30, 0.31, 0.32, 0.33]

BASELINE_CONFIG = dict(
    cusum_threshold=0.06,
    max_rebal_interval_days=14,
    enable_risk_manager=False,
    enable_cusum_gating=True,
    enable_daily_mode=True,
)

OUTPUT_PATH = (
    PROJECT_ROOT / "autoresearch" / "notes" / "session30_sweeps" / "track3_vol_target.json"
)


def _sharpe(r: np.ndarray) -> float:
    if len(r) < 2 or np.std(r) < 1e-10:
        return 0.0
    return float(np.mean(r) / np.std(r) * np.sqrt(PERIODS_PER_YEAR))


def _cagr(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    n_years = len(r) / PERIODS_PER_YEAR
    cum = float(np.exp(np.sum(r)))
    if cum <= 0 or n_years <= 0:
        return 0.0
    return float(cum ** (1.0 / n_years) - 1.0)


def _max_dd_weekly(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    cum = np.exp(np.cumsum(r))
    rm = np.maximum.accumulate(cum)
    return float(np.min(cum / rm - 1.0))


def setup_fs(store: DataStore) -> tuple[FeatureStore, list[str], str, str]:
    ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
    if ohlcv.empty:
        raise RuntimeError("No OHLCV data found.")
    all_dates = sorted(ohlcv.index.unique())
    is_cutoff_idx = int(len(all_dates) * IS_FRACTION)
    is_start = (
        str(all_dates[0].date()) if hasattr(all_dates[0], "date") else str(all_dates[0])
    )
    is_end = (
        str(all_dates[is_cutoff_idx].date())
        if hasattr(all_dates[is_cutoff_idx], "date") else str(all_dates[is_cutoff_idx])
    )
    fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)
    return fs, list(DEFAULT_SYMBOLS), is_start, is_end


def sweep_one(fs: FeatureStore, symbols: list[str], base_vol: float) -> dict:
    print(f"\n=== base_vol_target={base_vol:.3f} ===")
    t0 = time.time()

    result = run_v4_pipeline(fs, symbols, base_vol_target=base_vol, **BASELINE_CONFIG)
    wr = result.weekly_returns
    rets = wr.values.astype(float)

    is_sharpe = _sharpe(rets)
    is_cagr_v = _cagr(rets)
    is_max_dd = _max_dd_weekly(rets)
    is_vol = (
        float(np.std(rets) * np.sqrt(PERIODS_PER_YEAR))
        if len(rets) >= 2 else 0.0
    )

    cpcv = run_cpcv(wr, cost_per_period=0.0)
    cpcv_mean = float(cpcv["mean_sharpe"])
    cpcv_std = float(cpcv["std_sharpe"])
    pbo_result = compute_pbo(cpcv["path_sharpes"])
    pbo_val = float(pbo_result["pbo"])

    vol_in_window = 0.148 <= is_vol <= 0.152
    pbo_ok = pbo_val <= 0.50
    both_ok = vol_in_window and pbo_ok

    print(
        f"  Sharpe={is_sharpe:.4f}  CAGR={is_cagr_v:+.4f}  MaxDD={is_max_dd:+.4f}  "
        f"Vol={is_vol:.4f} [{('OK' if vol_in_window else 'out')}]  "
        f"PBO={pbo_val:.4f} [{('OK' if pbo_ok else 'fail')}]  "
        f"both={both_ok}"
    )

    elapsed = time.time() - t0
    return {
        "base_vol_target": base_vol,
        "is_sharpe": round(is_sharpe, 6),
        "is_cagr": round(is_cagr_v, 6),
        "is_max_dd": round(is_max_dd, 6),
        "is_realized_vol": round(is_vol, 6),
        "vol_in_window": vol_in_window,
        "cpcv_mean_sharpe": round(cpcv_mean, 6),
        "cpcv_std_sharpe": round(cpcv_std, 6),
        "pbo": round(pbo_val, 4),
        "pbo_passes_0.50": pbo_ok,
        "both_criteria_pass": both_ok,
        "elapsed_sec": round(elapsed, 2),
    }


def main() -> int:
    print("=== S30 Track 3 — base_vol_target calibration ===")
    print(f"    {datetime.now(timezone.utc).isoformat()}")
    print(f"    Baseline: {BASELINE_CONFIG}")
    print(f"    Sweep:    base_vol_target in {BASE_VOL_TARGETS}")

    store = DataStore(DB_PATH)
    try:
        fs, symbols, is_start, is_end = setup_fs(store)
        print(f"    IS period: {is_start} to {is_end}")

        results = []
        for bv in BASE_VOL_TARGETS:
            results.append(sweep_one(fs, symbols, bv))
    finally:
        store.close()

    # Summary table
    print("\n" + "=" * 110)
    print("=== SIDE-BY-SIDE (Track 3 — base_vol_target sweep) ===")
    print("=" * 110)

    print(f"{'base_vol':<12s} {'Sharpe':>10s} {'CAGR':>10s} {'MaxDD':>10s} {'Vol':>10s} {'PBO':>10s} {'CPCV':>10s} {'both_ok':>10s}")
    print("-" * 110)
    for r in results:
        print(
            f"{r['base_vol_target']:<12.3f} "
            f"{r['is_sharpe']:>10.4f} "
            f"{r['is_cagr']:>10.4f} "
            f"{r['is_max_dd']:>10.4f} "
            f"{r['is_realized_vol']:>10.4f} "
            f"{r['pbo']:>10.4f} "
            f"{r['cpcv_mean_sharpe']:>10.4f} "
            f"{str(r['both_criteria_pass']):>10s}"
        )

    # Winners
    winners = [r for r in results if r["both_criteria_pass"]]
    print(f"\n=== Decision ===")
    if winners:
        best = max(winners, key=lambda r: r["is_sharpe"])
        print(
            f"TRACK 3 SUCCESS: {len(winners)} config(s) pass both criteria. "
            f"Best: base_vol_target={best['base_vol_target']}, "
            f"Sharpe={best['is_sharpe']:.4f}, vol={best['is_realized_vol']:.4f}, "
            f"PBO={best['pbo']:.4f}"
        )
    else:
        print(
            "TRACK 3 INCONCLUSIVE: no base_vol_target in the grid satisfies both "
            "the vol [14.8%, 15.2%] AND PBO <= 0.50 criteria. Escalate to Track 3b "
            "(investigate why vol scaling is non-linear)."
        )

    # Bonus analysis: best Sharpe + PBO combo regardless of vol
    best_sharpe_row = max(results, key=lambda r: r["is_sharpe"])
    best_pbo_row = min(results, key=lambda r: r["pbo"])
    print(
        f"Best Sharpe (any vol): base_vol_target={best_sharpe_row['base_vol_target']:.3f} "
        f"Sharpe={best_sharpe_row['is_sharpe']:.4f} Vol={best_sharpe_row['is_realized_vol']:.4f} "
        f"PBO={best_sharpe_row['pbo']:.4f}"
    )
    print(
        f"Best PBO (any vol):    base_vol_target={best_pbo_row['base_vol_target']:.3f} "
        f"Sharpe={best_pbo_row['is_sharpe']:.4f} Vol={best_pbo_row['is_realized_vol']:.4f} "
        f"PBO={best_pbo_row['pbo']:.4f}"
    )

    # Write JSON
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "track": "S30 Track 3 — base_vol_target calibration",
        "is_period": {"start": is_start, "end": is_end},
        "baseline_config": BASELINE_CONFIG,
        "sweep": BASE_VOL_TARGETS,
        "results": results,
        "winners": [r["base_vol_target"] for r in winners],
    }
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nWrote: {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

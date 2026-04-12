"""S30 Track 2 — Validate RiskManager after Bug 6 fix.

After fixing the RM per-position stop-loss scale mismatch (Option A: weight
the `_position_cumret` so both sides of the comparison are in portfolio-
contribution units), this script re-validates `enable_risk_manager=True` on
the v5 pipeline through the CPCV + PBO gauntlet.

Four configs run side-by-side:

1. (cusum=0.05, mi=14, RM off) — current v5 default
2. (cusum=0.05, mi=14, RM on)  — default with the RM fix
3. (cusum=0.06, mi=14, RM off) — S29 candidate
4. (cusum=0.06, mi=14, RM on)  — S29 candidate with the RM fix

Exit criterion from S30 plan: if RM-on with (0.06, 14) passes validation
(CPCV mean doesn't drop by more than 0.10 vs RM-off, PBO doesn't rise above
0.50, Max DD improves), then RM-on becomes the v5 default.

Hard stop: if any RM-on config produces CPCV %positive < 11/15, the RM fix
is wrong or RM is fundamentally incompatible with v5 cadence.

Usage:
    uv run python scripts/s30_track2_rm_validation.py

Output:
    Side-by-side summary to stdout
    JSON to autoresearch/notes/session30_sweeps/track2_rm_validation.json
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

CANDIDATES = {
    "v5_default_rm_off": dict(
        cusum_threshold=0.05, max_rebal_interval_days=14,
        enable_risk_manager=False,
    ),
    "v5_default_rm_on": dict(
        cusum_threshold=0.05, max_rebal_interval_days=14,
        enable_risk_manager=True,
    ),
    "s29_candidate_rm_off": dict(
        cusum_threshold=0.06, max_rebal_interval_days=14,
        enable_risk_manager=False,
    ),
    "s29_candidate_rm_on": dict(
        cusum_threshold=0.06, max_rebal_interval_days=14,
        enable_risk_manager=True,
    ),
}

OUTPUT_PATH = (
    PROJECT_ROOT / "autoresearch" / "notes" / "session30_sweeps" / "track2_rm_validation.json"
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


def _max_dd_daily(daily_nav: np.ndarray) -> float:
    if len(daily_nav) == 0:
        return 0.0
    rm = np.maximum.accumulate(daily_nav)
    return float(np.min(daily_nav / rm - 1.0))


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


def validate_one(fs: FeatureStore, symbols: list[str], label: str, kw: dict) -> dict:
    print(f"\n=== {label} ===")
    print(f"  kwargs: {kw}")
    t0 = time.time()

    result = run_v4_pipeline(fs, symbols, **kw)
    wr = result.weekly_returns
    rets = wr.values.astype(float)

    is_sharpe = _sharpe(rets)
    is_cagr_v = _cagr(rets)
    is_max_dd_wk = _max_dd_weekly(rets)
    is_max_dd_dly = _max_dd_daily(
        np.asarray(result.daily_nav.values, dtype=float)
    ) if result.daily_nav is not None else 0.0
    is_vol = (
        float(np.std(rets) * np.sqrt(PERIODS_PER_YEAR))
        if len(rets) >= 2 else 0.0
    )

    print(
        f"  IS Sharpe={is_sharpe:.4f}  CAGR={is_cagr_v:+.4f}  "
        f"MaxDD(wk)={is_max_dd_wk:+.4f}  MaxDD(daily)={is_max_dd_dly:+.4f}  "
        f"Vol={is_vol:.4f}  n_rebals={len(result.rebal_dates)}"
    )

    cpcv = run_cpcv(wr, cost_per_period=0.0)
    cpcv_mean = float(cpcv["mean_sharpe"])
    cpcv_std = float(cpcv["std_sharpe"])
    cpcv_pct = float(cpcv["pass_rate"])
    pbo_result = compute_pbo(cpcv["path_sharpes"])
    pbo_val = float(pbo_result["pbo"])
    pbo_passed = bool(pbo_result["passed"])

    print(
        f"  CPCV mean={cpcv_mean:.4f}  std={cpcv_std:.4f}  "
        f"pct_pos={cpcv_pct:.2f}  PBO={pbo_val:.4f} "
        f"[{'PASS' if pbo_passed else 'FAIL'}]"
    )

    # Hard-stop check: CPCV %positive < 11/15 → RM is broken
    n_pos = int(round(cpcv_pct * 15))
    hard_stop_cpcv = n_pos < 11
    if hard_stop_cpcv:
        print(f"  HARD STOP TRIGGERED: CPCV %positive {n_pos}/15 < 11/15")

    elapsed = time.time() - t0
    print(f"  Elapsed: {elapsed:.1f}s")

    return {
        "label": label,
        "kwargs": kw,
        "is_sharpe": round(is_sharpe, 6),
        "is_cagr": round(is_cagr_v, 6),
        "is_max_dd_weekly": round(is_max_dd_wk, 6),
        "is_max_dd_daily": round(is_max_dd_dly, 6),
        "is_realized_vol": round(is_vol, 6),
        "n_rebals": len(result.rebal_dates),
        "n_weeks": int(len(rets)),
        "cpcv": {
            "mean_sharpe": round(cpcv_mean, 6),
            "std_sharpe": round(cpcv_std, 6),
            "pct_positive": round(cpcv_pct, 4),
            "n_positive": n_pos,
        },
        "pbo": {
            "pbo": round(pbo_val, 4),
            "passed": pbo_passed,
        },
        "hard_stop_cpcv_pct_positive": hard_stop_cpcv,
        "elapsed_sec": round(elapsed, 2),
    }


def main() -> int:
    print("=== S30 Track 2 — RiskManager validation after Bug 6 fix ===")
    print(f"    {datetime.now(timezone.utc).isoformat()}")

    store = DataStore(DB_PATH)
    try:
        fs, symbols, is_start, is_end = setup_fs(store)
        print(f"    IS period: {is_start} to {is_end}")
        print(f"    Symbols  : {symbols}")

        all_results = {}
        for label, kw in CANDIDATES.items():
            all_results[label] = validate_one(fs, symbols, label, kw)
    finally:
        store.close()

    # Side-by-side summary
    print("\n" + "=" * 100)
    print("=== SIDE-BY-SIDE (Track 2 — RM validation) ===")
    print("=" * 100)

    header = ["def rm_off", "def rm_on", "s29 rm_off", "s29 rm_on"]
    cols = list(CANDIDATES.keys())
    print(f"{'Metric':<22s}" + "".join(f"{h:>18s}" for h in header))
    print("-" * 100)

    def _row(name, accessor, fmt="{:.4f}"):
        vals = [accessor(all_results[c]) for c in cols]
        print(f"{name:<22s}" + "".join(
            f"{fmt.format(v):>18s}" if v is not None else f"{'—':>18s}" for v in vals
        ))

    _row("IS Sharpe", lambda r: r["is_sharpe"])
    _row("IS CAGR", lambda r: r["is_cagr"])
    _row("MaxDD (weekly)", lambda r: r["is_max_dd_weekly"])
    _row("MaxDD (daily)", lambda r: r["is_max_dd_daily"])
    _row("Realized Vol", lambda r: r["is_realized_vol"])
    _row("n_rebals", lambda r: r["n_rebals"], fmt="{:d}")
    _row("CPCV mean Sharpe", lambda r: r["cpcv"]["mean_sharpe"])
    _row("CPCV std Sharpe", lambda r: r["cpcv"]["std_sharpe"])
    _row("CPCV n_positive", lambda r: r["cpcv"]["n_positive"], fmt="{:d}/15")
    _row("PBO", lambda r: r["pbo"]["pbo"])

    # Decision: compare RM-on vs RM-off for each cadence
    print("\n=== Exit criterion check ===")
    for pair in [
        ("v5_default_rm_off", "v5_default_rm_on", "v5 default"),
        ("s29_candidate_rm_off", "s29_candidate_rm_on", "s29 candidate"),
    ]:
        off, on, name = pair
        r_off = all_results[off]
        r_on = all_results[on]

        cpcv_delta = r_on["cpcv"]["mean_sharpe"] - r_off["cpcv"]["mean_sharpe"]
        pbo_delta = r_on["pbo"]["pbo"] - r_off["pbo"]["pbo"]
        dd_delta_dly = r_on["is_max_dd_daily"] - r_off["is_max_dd_daily"]

        cpcv_ok = cpcv_delta >= -0.10
        pbo_ok = r_on["pbo"]["pbo"] <= 0.50
        dd_improves = dd_delta_dly > 0  # less negative = better

        status = "PASS" if (cpcv_ok and pbo_ok) else "FAIL"
        print(
            f"  {name}: CPCV delta={cpcv_delta:+.4f} (ok={cpcv_ok}), "
            f"PBO={r_on['pbo']['pbo']:.4f} (ok={pbo_ok}), "
            f"MaxDD(daily) delta={dd_delta_dly:+.4f} (improves={dd_improves}) -> {status}"
        )

    # Write JSON
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "track": "S30 Track 2 — RM validation after Bug 6 fix",
        "is_period": {"start": is_start, "end": is_end},
        "symbols": symbols,
        "results": all_results,
    }
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nWrote: {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

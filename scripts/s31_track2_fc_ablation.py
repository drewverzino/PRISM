"""S31 Track 2 — FC Book Ablation Diagnostic.

Tests whether the FC book (weakest IC=0.043, synthetic pre-2024 data) is the
root cause of the rank instability that produces PBO=0.375.

4 experiments:
  1. 2-book (TF+CT, FC zeroed) — RM off   → isolate FC's PBO impact
  2. 2-book (TF+CT, FC zeroed) — RM on    → FC-free + RM PBO
  3. 3-book (full, control)    — RM off   → baseline comparison
  4. 3-book (full, control)    — RM on    → baseline comparison

Decision matrix:
  Exp1 PBO < 0.30 AND Exp3 PBO >= 0.375 → FC is the rank destabilizer
  Exp1 PBO >= 0.375 AND Exp3 PBO >= 0.375 → FC is NOT the problem
  Both pass → coincidental, other factor changed

Usage:
    uv run python scripts/s31_track2_fc_ablation.py

Output:
    autoresearch/notes/session31_sweeps/track2_fc_ablation.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline  # noqa: E402
from src.regime.rule_based import _compute_adx  # noqa: E402
from src.validation.bootstrap_ci import sharpe_bootstrap_ci  # noqa: E402
from src.validation.cpcv import run_cpcv  # noqa: E402
from src.validation.dsr import deflated_sharpe_ratio  # noqa: E402
from src.validation.pbo import compute_pbo  # noqa: E402
from src.validation.regime_stability import regime_stability_test  # noqa: E402

IS_FRACTION = 0.80
PERIODS_PER_YEAR = 52.0
N_TRIALS_SENSITIVITY = [100, 120, 140, 200, 500]
N_TRIALS_PRIMARY = 140

BASE_CUSUM = {"trending": 0.06, "choppy": 0.06, "stress": 0.08}

# --- Metric helpers ----------------------------------------------------------

def _sharpe(r: np.ndarray) -> float:
    if len(r) < 2 or np.std(r) < 1e-10:
        return 0.0
    return float(np.mean(r) / np.std(r) * np.sqrt(PERIODS_PER_YEAR))

def _cagr(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    n_years = len(r) / PERIODS_PER_YEAR
    cum = float(np.exp(np.sum(r)))
    return float(cum ** (1.0 / n_years) - 1.0) if cum > 0 and n_years > 0 else 0.0

def _max_dd(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    cum = np.exp(np.cumsum(r))
    return float(np.min(cum / np.maximum.accumulate(cum) - 1.0))


# --- Setup -------------------------------------------------------------------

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


def _build_book_scores(fs, symbols: list[str]):
    """Compute all three book scores once and return them."""
    from src.signals.books.tf import TFBook
    from src.signals.books.ct import CTBook
    from src.signals.books.fc import FCBook

    print("  Computing TF book scores...")
    tf = TFBook().compute(fs)
    print("  Computing CT book scores...")
    ct = CTBook().compute(fs)
    print("  Computing FC book scores...")
    fc = FCBook().compute(fs)

    # Zeroed FC scores (same shape, all zeros)
    fc_zeroed = pd.DataFrame(0.0, index=fc.index, columns=fc.columns)

    return tf, ct, fc, fc_zeroed


# --- Validation --------------------------------------------------------------

def validate_one(fs, symbols, label, kw):
    print(f"\n=== {label} ===")
    t0 = time.time()

    result = run_v4_pipeline(fs, symbols, **kw)
    wr = result.weekly_returns
    rets = wr.values.astype(float)

    is_sharpe = _sharpe(rets)
    is_cagr_v = _cagr(rets)
    is_max_dd = _max_dd(rets)
    is_vol = float(np.std(rets) * np.sqrt(PERIODS_PER_YEAR)) if len(rets) >= 2 else 0.0
    print(
        f"  IS Sharpe={is_sharpe:.4f}  CAGR={is_cagr_v:+.4f}  "
        f"MaxDD={is_max_dd:+.4f}  Vol={is_vol:.4f}  n_rebals={len(result.rebal_dates)}"
    )

    # CPCV
    cpcv = run_cpcv(wr, cost_per_period=0.0)
    cpcv_mean = float(cpcv["mean_sharpe"])
    cpcv_std = float(cpcv["std_sharpe"])
    cpcv_pct = float(cpcv["pass_rate"])
    n_pos = int(round(cpcv_pct * 15))
    print(f"  CPCV mean={cpcv_mean:.4f}  std={cpcv_std:.4f}  pct_pos={cpcv_pct:.2f} ({n_pos}/15)")

    # PBO
    pbo_r = compute_pbo(cpcv["path_sharpes"])
    pbo_val = float(pbo_r["pbo"])
    pbo_passed = bool(pbo_r["passed"])
    print(f"  PBO={pbo_val:.4f} [{'PASS' if pbo_passed else 'FAIL'}]")

    # DSR sensitivity
    dsr_results = {}
    for nt in N_TRIALS_SENSITIVITY:
        dsr = deflated_sharpe_ratio(
            observed_sharpe=cpcv_mean,
            n_trials=nt,
            n_obs=len(rets),
            sharpe_std=cpcv_std,
        )
        dsr_results[nt] = {
            "expected_max_sharpe": float(dsr["expected_max_sharpe"]),
            "deflated_sharpe": float(dsr["deflated_sharpe"]),
            "p_value": float(dsr["p_value"]),
            "passed": bool(dsr["passed"]),
        }
        status = "PASS" if dsr["passed"] else "FAIL"
        print(
            f"  DSR n_trials={nt:4d}: E[max]={dsr['expected_max_sharpe']:.3f} "
            f"DSR={dsr['deflated_sharpe']:.3f} p={dsr['p_value']:.4f} [{status}]"
        )

    # Regime stability 2×2
    ohlcv = fs.ohlcv("BTC")
    adx = _compute_adx(ohlcv["high"], ohlcv["low"], ohlcv["close"])
    vol_30 = fs.parkinson_vol("BTC", 30)
    wr_idx_dt = pd.DatetimeIndex(pd.to_datetime(wr.index)).tz_localize(None).normalize()
    wr_clean = pd.Series(wr.values, index=wr_idx_dt, name=wr.name)
    vol_idx_dt = pd.DatetimeIndex(pd.to_datetime(vol_30.index)).tz_localize(None).normalize()
    vol_clean = pd.Series(vol_30.values, index=vol_idx_dt)
    vol_clean = vol_clean[~vol_clean.index.duplicated(keep="last")].sort_index()
    adx_idx_dt = pd.DatetimeIndex(pd.to_datetime(adx.index)).tz_localize(None).normalize()
    adx_clean = pd.Series(adx.values, index=adx_idx_dt)
    adx_clean = adx_clean[~adx_clean.index.duplicated(keep="last")].sort_index()
    regime_r = regime_stability_test(
        wr_clean,
        vol_clean.reindex(wr_clean.index, method="ffill"),
        adx_clean.reindex(wr_clean.index, method="ffill"),
    )
    regime_passed = bool(regime_r["passed"])
    print(
        f"  Regime grid: {regime_r['positive_cells']}/{regime_r['eligible_cells']} eligible "
        f"[{'PASS' if regime_passed else 'FAIL'}]"
    )

    # Bootstrap CI
    boot = sharpe_bootstrap_ci(wr, n_reps=10000, block_length=6)
    boot_ci = (float(boot["ci_lower"]), float(boot["ci_upper"]))
    boot_passed = bool(boot["passed"])
    print(
        f"  Bootstrap CI [{boot_ci[0]:.4f}, {boot_ci[1]:.4f}] "
        f"[{'PASS' if boot_passed else 'FAIL'}]"
    )

    primary_dsr_passed = bool(dsr_results[N_TRIALS_PRIMARY]["passed"])
    all_gates = pbo_passed and primary_dsr_passed and regime_passed and boot_passed
    print(f"  ALL PRIMARY GATES: {'PASS' if all_gates else 'FAIL'}")

    elapsed = time.time() - t0
    return {
        "label": label,
        "is_sharpe": round(is_sharpe, 6),
        "is_cagr": round(is_cagr_v, 6),
        "is_max_dd": round(is_max_dd, 6),
        "is_realized_vol": round(is_vol, 6),
        "n_rebals": len(result.rebal_dates),
        "n_weeks": int(len(rets)),
        "cpcv": {
            "mean_sharpe": round(cpcv_mean, 6),
            "std_sharpe": round(cpcv_std, 6),
            "pct_positive": round(cpcv_pct, 4),
            "n_positive": n_pos,
        },
        "pbo": {"pbo": round(pbo_val, 4), "passed": pbo_passed},
        "dsr_sensitivity": {
            str(nt): {k: round(v, 6) if isinstance(v, (int, float)) else v for k, v in d.items()}
            for nt, d in dsr_results.items()
        },
        "regime_grid": {
            "positive_cells": int(regime_r["positive_cells"]),
            "eligible_cells": int(regime_r["eligible_cells"]),
            "passed": regime_passed,
        },
        "bootstrap_ci": {
            "ci_lower": round(boot_ci[0], 6),
            "ci_upper": round(boot_ci[1], 6),
            "passed": boot_passed,
        },
        "all_primary_gates_passed": all_gates,
        "elapsed_sec": round(elapsed, 2),
    }


# --- Decision logic ----------------------------------------------------------

def interpret_decision(results: dict) -> str:
    """Interpret Track 2 decision matrix from plan."""
    exp1 = results.get("exp1_2book_rm_off", {})
    exp3 = results.get("exp3_3book_control_rm_off", {})
    if not exp1 or not exp3:
        return "INCOMPLETE — not all required experiments finished"

    pbo1 = exp1["pbo"]["pbo"]
    pbo3 = exp3["pbo"]["pbo"]

    if pbo1 < 0.30 and pbo3 >= 0.375:
        return (
            f"VERDICT: FC IS the rank destabilizer. "
            f"2-book PBO={pbo1:.4f} < 0.30; 3-book PBO={pbo3:.4f} >= 0.375. "
            "Recommendation: drop FC from production portfolio, redesign in S32+."
        )
    elif pbo1 >= 0.375 and pbo3 >= 0.375:
        return (
            f"VERDICT: FC is NOT the problem. "
            f"Both 2-book PBO={pbo1:.4f} and 3-book PBO={pbo3:.4f} fail. "
            "Rank instability is in TF/CT interaction."
        )
    elif pbo1 < 0.30 and pbo3 < 0.30:
        return (
            f"VERDICT: Both pass. "
            f"2-book PBO={pbo1:.4f}, 3-book PBO={pbo3:.4f}. "
            "FC removal is coincidental — check other changing factors."
        )
    else:
        return (
            f"VERDICT: Ambiguous. "
            f"2-book PBO={pbo1:.4f}, 3-book PBO={pbo3:.4f}. "
            "Inspect per-experiment CPCV path details."
        )


# --- Main --------------------------------------------------------------------

def main() -> int:
    output_dir = PROJECT_ROOT / "autoresearch" / "notes" / "session31_sweeps"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "track2_fc_ablation.json"

    print("=== S31 Track 2 — FC Book Ablation Diagnostic ===")
    print(f"    {datetime.now(timezone.utc).isoformat()}")

    store = DataStore(DB_PATH)
    all_results: dict[str, dict] = {}
    is_start = is_end = ""

    try:
        fs, symbols, is_start, is_end = setup_fs(store)
        print(f"    IS period: {is_start} to {is_end}")

        # Compute book scores once (expensive — reuse across all 4 experiments)
        print("\n  Pre-computing book scores (used across all 4 experiments)...")
        tf, ct, fc, fc_zeroed = _build_book_scores(fs, symbols)

        common_kwargs = dict(
            base_vol_target=0.26,
            regime_conditional_cusum=BASE_CUSUM,
            max_rebal_interval_days=14,
            enable_cusum_gating=True,
            enable_daily_mode=True,
        )

        experiments = {
            "exp1_2book_rm_off": dict(
                **common_kwargs,
                enable_risk_manager=False,
                book_scores_override={"tf": tf, "ct": ct, "fc": fc_zeroed},
            ),
            "exp2_2book_rm_on": dict(
                **common_kwargs,
                enable_risk_manager=True,
                book_scores_override={"tf": tf, "ct": ct, "fc": fc_zeroed},
            ),
            "exp3_3book_control_rm_off": dict(
                **common_kwargs,
                enable_risk_manager=False,
                book_scores_override={"tf": tf, "ct": ct, "fc": fc},
            ),
            "exp4_3book_control_rm_on": dict(
                **common_kwargs,
                enable_risk_manager=True,
                book_scores_override={"tf": tf, "ct": ct, "fc": fc},
            ),
        }

        for label, kw in experiments.items():
            all_results[label] = validate_one(fs, symbols, label, kw)

    finally:
        store.close()

    # Summary table
    print("\n" + "=" * 120)
    print("=== SUMMARY TABLE (Track 2 — FC Ablation) ===")
    print("=" * 120)
    print(f"{'label':<35s} {'IS_Sh':>8s} {'CPCV':>8s} {'std':>7s} {'PBO':>7s} {'DSR140':>10s} {'%pos':>6s} {'GATES':>6s}")
    print("-" * 120)
    for label, r in all_results.items():
        dsr_p = r["dsr_sensitivity"].get(str(N_TRIALS_PRIMARY), {}).get("p_value", float("nan"))
        n_pos = r["cpcv"]["n_positive"]
        gate_char = "PASS" if r["all_primary_gates_passed"] else "FAIL"
        pbo_flag = " <0.30!" if r["pbo"]["pbo"] < 0.30 else ""
        print(
            f"{label:<35s} "
            f"{r['is_sharpe']:>8.4f} "
            f"{r['cpcv']['mean_sharpe']:>8.4f} "
            f"{r['cpcv']['std_sharpe']:>7.4f} "
            f"{r['pbo']['pbo']:>7.4f}{pbo_flag:<7s} "
            f"{dsr_p:>10.4f} "
            f"{n_pos:>3d}/15  "
            f"{gate_char:>6s}"
        )

    decision = interpret_decision(all_results)
    print(f"\n{decision}")

    output = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "track": "S31 Track 2 — FC Ablation",
        "is_period": {"start": is_start, "end": is_end},
        "symbols": list(DEFAULT_SYMBOLS),
        "n_trials_primary": N_TRIALS_PRIMARY,
        "results": all_results,
        "decision": decision,
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nWrote: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

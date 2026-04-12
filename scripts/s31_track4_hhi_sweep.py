"""S31 Track 4 — HHI Concentration Penalty Sweep.

Tests whether an HHI-based portfolio concentration penalty can improve PBO by
reducing gross leverage proportionally on high-concentration days (where IS bets
are most concentrated) without harming OOS performance.

HHI penalty mechanism:
  - Applies AFTER per-asset cap, BEFORE gross leverage cap in compute_target_weights
  - Scales all weights by (1 - hhi_penalty_weight * excess_hhi / max_excess)
  - Clamped to [0.5, 1.0] to prevent overcorrection
  - excess_hhi = max(0, HHI - 1/N); max_excess = 1 - 1/N

4 experiments (RM off, combined_e2_bv26 base):
  hhi_penalty_weight ∈ {0.0, 0.1, 0.2, 0.3}

  0.0 → baseline (bit-exact with combined_e2_bv26)
  0.1 → mild penalty
  0.2 → moderate penalty
  0.3 → aggressive penalty

S31 Track 4 hard stop: IS Sharpe < 1.20 → penalty too aggressive.

Usage:
    uv run python scripts/s31_track4_hhi_sweep.py

Output:
    autoresearch/notes/session31_sweeps/track4_hhi_sweep.json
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
N_TRIALS_PRIMARY = 140  # S31 primary (120 + ~20 new)

# Combined_e2_bv26 baseline + RM OFF (Track 4 uses RM off to isolate HHI effect)
BASE_KWARGS = dict(
    base_vol_target=0.26,
    regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    max_rebal_interval_days=14,
    enable_cusum_gating=True,
    enable_daily_mode=True,
    enable_risk_manager=False,
)

HHI_VALUES = [0.0, 0.1, 0.2, 0.3]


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


# --- Per-experiment validation -----------------------------------------------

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

    # Hard stop check from plan
    if is_sharpe < 1.20:
        print(f"  [HARD STOP] IS Sharpe {is_sharpe:.4f} < 1.20 — penalty too aggressive")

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
        "hhi_penalty_weight": kw.get("hhi_penalty_weight", 0.0),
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
        "hard_stop_sharpe": is_sharpe < 1.20,
        "elapsed_sec": round(elapsed, 2),
    }


# --- Main --------------------------------------------------------------------

def main() -> int:
    output_dir = PROJECT_ROOT / "autoresearch" / "notes" / "session31_sweeps"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "track4_hhi_sweep.json"

    print("=== S31 Track 4 — HHI Concentration Penalty Sweep ===")
    print(f"    {datetime.now(timezone.utc).isoformat()}")
    print(f"    DSR primary trial count: {N_TRIALS_PRIMARY}")
    print(f"    HHI sweep values: {HHI_VALUES}")

    candidates = {
        f"hhi_{v:.1f}": {**BASE_KWARGS, "hhi_penalty_weight": v}
        for v in HHI_VALUES
    }

    store = DataStore(DB_PATH)
    all_results: dict[str, dict] = {}
    is_start = is_end = ""

    try:
        fs, symbols, is_start, is_end = setup_fs(store)
        print(f"    IS period: {is_start} to {is_end}")
        print(f"    Symbols  : {symbols}\n")

        for label, kw in candidates.items():
            all_results[label] = validate_one(fs, symbols, label, kw)

            # Check hard stop
            r = all_results[label]
            if r["hard_stop_sharpe"]:
                print(f"\n[HARD STOP] IS Sharpe={r['is_sharpe']:.4f} < 1.20 — Track 4 too aggressive")
                break

    finally:
        store.close()

    # Summary table
    print("\n" + "=" * 130)
    print("=== SUMMARY TABLE (Track 4 — HHI Penalty Sweep) ===")
    print("=" * 130)
    print(f"{'label':<15s} {'HHI_w':>6s} {'IS_Sh':>8s} {'CPCV':>8s} {'std':>7s} {'PBO':>7s} {'DSR140_p':>10s} {'Boot_lo':>9s} {'%pos':>6s} {'GATES':>6s}")
    print("-" * 130)
    for label, r in all_results.items():
        dsr_p = r["dsr_sensitivity"].get(str(N_TRIALS_PRIMARY), {}).get("p_value", float("nan"))
        boot_lo = r["bootstrap_ci"]["ci_lower"]
        gate_char = "PASS" if r["all_primary_gates_passed"] else "FAIL"
        n_pos = r["cpcv"]["n_positive"]
        pbo_flag = " <0.30!" if r["pbo"]["pbo"] < 0.30 else ""
        hhi_w = r["hhi_penalty_weight"]
        print(
            f"{label:<15s} {hhi_w:>6.1f} "
            f"{r['is_sharpe']:>8.4f} "
            f"{r['cpcv']['mean_sharpe']:>8.4f} "
            f"{r['cpcv']['std_sharpe']:>7.4f} "
            f"{r['pbo']['pbo']:>7.4f}{pbo_flag:<6s} "
            f"{dsr_p:>10.4f} "
            f"{boot_lo:>9.4f} "
            f"{n_pos:>3d}/15  "
            f"{gate_char:>6s}"
        )

    # Identify monotonic trend: does PBO decrease as penalty increases?
    pbos = [(r["hhi_penalty_weight"], r["pbo"]["pbo"]) for r in all_results.values()]
    pbos.sort(key=lambda x: x[0])
    pbo_trend = [p for _, p in pbos]
    is_monotone = all(pbo_trend[i] >= pbo_trend[i+1] for i in range(len(pbo_trend)-1))
    print(f"\n  PBO trend ({[f'{v:.1f}' for v, _ in pbos]}): {[f'{p:.4f}' for p in pbo_trend]}")
    print(f"  Monotonically non-increasing: {is_monotone}")

    winners = [l for l, r in all_results.items() if r["all_primary_gates_passed"]]
    if winners:
        print(f"\n  WINNERS (all gates passed): {winners}")
        for w in winners:
            r = all_results[w]
            print(
                f"    {w}: HHI_w={r['hhi_penalty_weight']:.1f}  Sharpe={r['is_sharpe']:.4f}  "
                f"CPCV={r['cpcv']['mean_sharpe']:.4f}  PBO={r['pbo']['pbo']:.4f}"
            )
    else:
        print("\n  No config passes all gates.")
        best_pbo = min(all_results, key=lambda l: all_results[l]["pbo"]["pbo"])
        best_sharpe = max(all_results, key=lambda l: all_results[l]["cpcv"]["mean_sharpe"])
        print(f"  Closest to PBO gate: {best_pbo} (PBO={all_results[best_pbo]['pbo']['pbo']:.4f})")
        print(f"  Best CPCV mean: {best_sharpe} ({all_results[best_sharpe]['cpcv']['mean_sharpe']:.4f})")

    output = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "track": "S31 Track 4 — HHI Concentration Penalty Sweep",
        "is_period": {"start": is_start, "end": is_end},
        "symbols": list(DEFAULT_SYMBOLS),
        "n_trials_primary": N_TRIALS_PRIMARY,
        "n_trials_sensitivity_band": N_TRIALS_SENSITIVITY,
        "hhi_values_tested": HHI_VALUES,
        "results": all_results,
        "winners": winners,
        "pbo_trend_monotone": is_monotone,
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nWrote: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

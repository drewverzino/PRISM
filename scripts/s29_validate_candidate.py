"""S29 post-session validation — runs the full validation gauntlet on the
recommended v5 default candidate `(cusum_threshold=0.06, max_rebal_interval_days=14)`,
with the pre-v5 default `(0.05, 14)` run side-by-side for comparison.

Gates run (mirrors `uv run python -m src validate full`, but parameterized):
1. CPCV (N=6, k=2): 15 OOS paths
2. PBO: via CSCV (S=8)
3. DSR: at n_trials ∈ {50, 100, 200, 500} — sensitivity band given uncertainty
   in the historical cumulative trial count
4. Regime stability 2×2 grid
5. Bootstrap CI on Sharpe (stationary bootstrap, 10k reps, block=6)

Skipped from `validate full`:
- Book Diagnostics: signal-layer gate, unchanged by portfolio-layer parameter
  sweeps, and already passes at the v5 baseline
- Benchmark comparison: diagnostic only, not a pass/fail gate

This script does NOT touch the holdout. IS window only (first 80% of BTC
ohlcv_spot dates, 2020-01-01 → 2025-01-04, matching `evaluate_portfolio.py`).

Usage:
    uv run python scripts/s29_validate_candidate.py

Output:
    Prints a side-by-side table to stdout
    Writes JSON result to autoresearch/notes/session29_sweeps/validation_candidate.json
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

# Constants (mirror evaluate_portfolio.py)
IS_FRACTION = 0.80
PERIODS_PER_YEAR = 52.0

# Sensitivity band for DSR trial count.
# Historical reconstruction: post-S25 cumulative = 26, S27 +10, S29 +33.
# S26 and S28 unknown → band {50, 100, 200, 500}.
N_TRIALS_SENSITIVITY = [50, 100, 200, 500]
N_TRIALS_PRIMARY = 100

# Candidate configurations to validate
CANDIDATES = {
    "v5_default_0.05_14": dict(cusum_threshold=0.05, max_rebal_interval_days=14),
    "s29_candidate_0.06_14": dict(cusum_threshold=0.06, max_rebal_interval_days=14),
}

OUTPUT_PATH = (
    PROJECT_ROOT / "autoresearch" / "notes" / "session29_sweeps" / "validation_candidate.json"
)


def _annualized_sharpe(r: np.ndarray) -> float:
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


def _max_drawdown(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    cum = np.exp(np.cumsum(r))
    rm = np.maximum.accumulate(cum)
    return float(np.min(cum / rm - 1.0))


def setup_feature_store(store: DataStore) -> tuple[FeatureStore, list[str], str, str]:
    ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
    if ohlcv.empty:
        raise RuntimeError("No OHLCV data found in database.")
    all_dates = sorted(ohlcv.index.unique())
    is_cutoff_idx = int(len(all_dates) * IS_FRACTION)
    is_start = str(all_dates[0].date()) if hasattr(all_dates[0], "date") else str(all_dates[0])
    is_end = (
        str(all_dates[is_cutoff_idx].date())
        if hasattr(all_dates[is_cutoff_idx], "date")
        else str(all_dates[is_cutoff_idx])
    )
    fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)
    symbols = list(DEFAULT_SYMBOLS)
    return fs, symbols, is_start, is_end


def validate_candidate(
    fs: FeatureStore,
    symbols: list[str],
    label: str,
    pipeline_kwargs: dict,
) -> dict:
    """Run all validation gates on one candidate config."""
    print(f"\n=== Validating {label} ===")
    print(f"  kwargs: {pipeline_kwargs}")

    t0 = time.time()

    # Step 1: Run the pipeline
    result = run_v4_pipeline(fs, symbols, **pipeline_kwargs)
    wr = result.weekly_returns
    rets = wr.values.astype(float)

    # Step 2: Basic IS metrics
    is_sharpe = _annualized_sharpe(rets)
    is_cagr = _cagr(rets)
    is_max_dd = _max_drawdown(rets)
    is_vol = float(np.std(rets) * np.sqrt(PERIODS_PER_YEAR)) if len(rets) >= 2 else 0.0

    print(f"  IS Sharpe : {is_sharpe:.4f}")
    print(f"  IS CAGR   : {is_cagr:+.4f}")
    print(f"  IS MaxDD  : {is_max_dd:+.4f}")
    print(f"  Vol (ann) : {is_vol:.4f}")
    print(f"  n_rebals  : {len(result.rebal_dates)}")
    print(f"  n_weeks   : {len(rets)}")

    # Step 3: CPCV
    print("  Running CPCV (N=6, k=2)...")
    cpcv = run_cpcv(wr, cost_per_period=0.0)
    cpcv_mean = float(cpcv["mean_sharpe"])
    cpcv_std = float(cpcv["std_sharpe"])
    cpcv_pct_positive = float(cpcv["pass_rate"])
    print(f"    CPCV mean Sharpe  : {cpcv_mean:.4f}")
    print(f"    CPCV std Sharpe   : {cpcv_std:.4f}")
    print(f"    CPCV %positive    : {cpcv_pct_positive:.4f} ({int(cpcv_pct_positive*15)}/15)")

    # Step 4: PBO
    print("  Running PBO (S=8)...")
    pbo_result = compute_pbo(cpcv["path_sharpes"])
    pbo_val = float(pbo_result["pbo"])
    pbo_passed = bool(pbo_result["passed"])
    print(f"    PBO             : {pbo_val:.4f}")
    print(f"    PBO gate (<0.30): {'PASS' if pbo_passed else 'FAIL'}")

    # Step 5: DSR sensitivity band
    print("  Running DSR at multiple trial counts...")
    dsr_results: dict[int, dict] = {}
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
            f"    n_trials={nt:4d}  E[max]={dsr['expected_max_sharpe']:.3f}  "
            f"DSR={dsr['deflated_sharpe']:.3f}  p={dsr['p_value']:.4f}  [{status}]"
        )

    # Step 6: Regime stability 2×2 grid
    print("  Running regime stability 2x2 grid...")
    ohlcv = fs.ohlcv("BTC")
    adx = _compute_adx(ohlcv["high"], ohlcv["low"], ohlcv["close"])
    vol_30 = fs.parkinson_vol("BTC", 30)

    # Normalize indexes defensively — weekly-mode pipeline can produce a
    # non-Datetime index because it inherits from `net_forecast.index[100:]`
    # without an explicit DatetimeIndex conversion. The reindex(method="ffill")
    # call inside regime_stability_test then fails with a Timestamp vs str
    # comparison error. Daily-mode doesn't hit this because it explicitly
    # converts at the end of the loop (pipeline_v4.py line 817).
    wr_idx_dt = pd.DatetimeIndex(pd.to_datetime(wr.index)).tz_localize(None).normalize()
    wr_clean = pd.Series(wr.values, index=wr_idx_dt, name=wr.name)
    vol_idx_dt = pd.DatetimeIndex(pd.to_datetime(vol_30.index)).tz_localize(None).normalize()
    vol_clean = pd.Series(vol_30.values, index=vol_idx_dt)
    vol_clean = vol_clean[~vol_clean.index.duplicated(keep="last")].sort_index()
    adx_idx_dt = pd.DatetimeIndex(pd.to_datetime(adx.index)).tz_localize(None).normalize()
    adx_clean = pd.Series(adx.values, index=adx_idx_dt)
    adx_clean = adx_clean[~adx_clean.index.duplicated(keep="last")].sort_index()

    regime_result = regime_stability_test(
        wr_clean,
        vol_clean.reindex(wr_clean.index, method="ffill"),
        adx_clean.reindex(wr_clean.index, method="ffill"),
    )
    print(f"    Positive cells : {regime_result['positive_cells']}/{regime_result['eligible_cells']}")
    for cell_name, cell_data in regime_result["cells"].items():
        if cell_data.get("skipped"):
            print(f"    {cell_name:<22s}: SKIPPED (n={cell_data['n_obs']})")
        else:
            mark = "+" if cell_data["passed"] else "-"
            print(
                f"    {cell_name:<22s}: Sharpe={cell_data['sharpe']:+.3f} "
                f"n={cell_data['n_obs']} [{mark}]"
            )
    regime_passed = bool(regime_result["passed"])
    print(f"    Regime grid gate (>=3/4): {'PASS' if regime_passed else 'FAIL'}")

    # Step 7: Bootstrap CI on Sharpe (stationary bootstrap, 10k reps, block=6)
    print("  Running stationary bootstrap CI (n_reps=10000, block=6)...")
    boot = sharpe_bootstrap_ci(wr, n_reps=10000, block_length=6)
    boot_ci = (float(boot["ci_lower"]), float(boot["ci_upper"]))
    boot_passed = bool(boot["passed"])
    print(f"    Point Sharpe: {boot['point_sharpe']:.4f}")
    print(f"    95% CI      : [{boot_ci[0]:.4f}, {boot_ci[1]:.4f}]")
    print(f"    Bootstrap gate (CI > 0): {'PASS' if boot_passed else 'FAIL'}")

    elapsed = time.time() - t0
    print(f"  Total validation time: {elapsed:.1f}s")

    # Step 8: Aggregate gate status
    gates_passed = {
        "pbo": pbo_passed,
        f"dsr_n_trials_{N_TRIALS_PRIMARY}": bool(dsr_results[N_TRIALS_PRIMARY]["passed"]),
        "regime_grid": regime_passed,
        "bootstrap_ci": boot_passed,
    }
    all_gates_passed = all(gates_passed.values())
    print(f"\n  All primary gates: {'PASS' if all_gates_passed else 'FAIL'}")
    for k, v in gates_passed.items():
        print(f"    {k:<28s}: {'PASS' if v else 'FAIL'}")

    return {
        "label": label,
        "kwargs": pipeline_kwargs,
        "is_sharpe": round(is_sharpe, 6),
        "is_cagr": round(is_cagr, 6),
        "is_max_dd": round(is_max_dd, 6),
        "is_realized_vol": round(is_vol, 6),
        "n_rebals": len(result.rebal_dates),
        "n_weeks": int(len(rets)),
        "cpcv": {
            "mean_sharpe": round(cpcv_mean, 6),
            "std_sharpe": round(cpcv_std, 6),
            "pct_positive": round(cpcv_pct_positive, 4),
            "n_positive": int(round(cpcv_pct_positive * 15)),
            "n_paths": 15,
        },
        "pbo": {
            "pbo": round(pbo_val, 4),
            "passed": pbo_passed,
        },
        "dsr_sensitivity": {
            str(nt): {k: round(v, 6) if isinstance(v, (int, float)) else v for k, v in d.items()}
            for nt, d in dsr_results.items()
        },
        "regime_grid": {
            "positive_cells": int(regime_result["positive_cells"]),
            "eligible_cells": int(regime_result["eligible_cells"]),
            "passed": regime_passed,
            "cells": {
                name: {
                    "sharpe": (round(cd["sharpe"], 4) if cd.get("sharpe") is not None else None),
                    "n_obs": int(cd["n_obs"]),
                    "skipped": bool(cd.get("skipped", False)),
                }
                for name, cd in regime_result["cells"].items()
            },
        },
        "bootstrap_ci": {
            "point_sharpe": round(float(boot["point_sharpe"]), 6),
            "ci_lower": round(boot_ci[0], 6),
            "ci_upper": round(boot_ci[1], 6),
            "passed": boot_passed,
        },
        "all_primary_gates_passed": all_gates_passed,
        "gates": gates_passed,
        "elapsed_sec": round(elapsed, 2),
    }


def main() -> int:
    print(f"=== S29 Validation: candidate (0.06, 14) vs v5 default (0.05, 14) ===")
    print(f"    {datetime.now(timezone.utc).isoformat()}")
    print(f"    DSR trial count sensitivity band: {N_TRIALS_SENSITIVITY}")
    print(f"    Historical reconstruction: post-S25=26, S27+10, S29+33 (primary: 100)")

    store = DataStore(DB_PATH)
    try:
        fs, symbols, is_start, is_end = setup_feature_store(store)
        print(f"    IS period: {is_start} to {is_end}")
        print(f"    Symbols  : {symbols}")

        all_results = {}
        for label, kwargs in CANDIDATES.items():
            all_results[label] = validate_candidate(fs, symbols, label, kwargs)
    finally:
        store.close()

    # Side-by-side summary
    print("\n" + "=" * 78)
    print("=== SIDE-BY-SIDE SUMMARY ===")
    print("=" * 78)

    default = all_results["v5_default_0.05_14"]
    candidate = all_results["s29_candidate_0.06_14"]

    print(
        f"{'Metric':<32s} {'v5 default (0.05,14)':>22s} {'candidate (0.06,14)':>22s} {'delta':>10s}"
    )
    print("-" * 92)

    def _row(name, d_val, c_val, fmt="{:.4f}", delta_pp=False):
        d_str = fmt.format(d_val) if d_val is not None else "—"
        c_str = fmt.format(c_val) if c_val is not None else "—"
        if d_val is not None and c_val is not None:
            delta = c_val - d_val
            delta_str = f"{delta:+.4f}" if not delta_pp else f"{delta*100:+.2f}pp"
        else:
            delta_str = "—"
        print(f"{name:<32s} {d_str:>22s} {c_str:>22s} {delta_str:>10s}")

    _row("IS Sharpe", default["is_sharpe"], candidate["is_sharpe"])
    _row("IS CAGR", default["is_cagr"], candidate["is_cagr"], delta_pp=True)
    _row("IS Max DD", default["is_max_dd"], candidate["is_max_dd"], delta_pp=True)
    _row("IS Realized Vol", default["is_realized_vol"], candidate["is_realized_vol"])
    _row("CPCV mean Sharpe", default["cpcv"]["mean_sharpe"], candidate["cpcv"]["mean_sharpe"])
    _row("CPCV std Sharpe", default["cpcv"]["std_sharpe"], candidate["cpcv"]["std_sharpe"])
    _row("CPCV n_positive", default["cpcv"]["n_positive"], candidate["cpcv"]["n_positive"], fmt="{:d}/15")
    _row("PBO", default["pbo"]["pbo"], candidate["pbo"]["pbo"])

    # DSR sensitivity
    for nt in N_TRIALS_SENSITIVITY:
        d_dsr = default["dsr_sensitivity"][str(nt)]
        c_dsr = candidate["dsr_sensitivity"][str(nt)]
        _row(
            f"DSR (n_trials={nt})",
            d_dsr["deflated_sharpe"],
            c_dsr["deflated_sharpe"],
        )
        _row(
            f"DSR p-value (n={nt})",
            d_dsr["p_value"],
            c_dsr["p_value"],
        )

    # Regime grid
    d_rg = default["regime_grid"]
    c_rg = candidate["regime_grid"]
    _row(
        "Regime grid positive cells",
        d_rg["positive_cells"],
        c_rg["positive_cells"],
        fmt="{:d}/4",
    )

    # Bootstrap CI
    _row("Bootstrap point Sharpe", default["bootstrap_ci"]["point_sharpe"], candidate["bootstrap_ci"]["point_sharpe"])
    _row("Bootstrap CI lower", default["bootstrap_ci"]["ci_lower"], candidate["bootstrap_ci"]["ci_lower"])
    _row("Bootstrap CI upper", default["bootstrap_ci"]["ci_upper"], candidate["bootstrap_ci"]["ci_upper"])
    _row("n_rebals", default["n_rebals"], candidate["n_rebals"], fmt="{:d}")

    print("-" * 92)
    print(f"{'All primary gates':<32s} {str(default['all_primary_gates_passed']):>22s} {str(candidate['all_primary_gates_passed']):>22s}")

    # Write JSON
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output_dict = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "is_period": {"start": is_start, "end": is_end},
        "symbols": symbols,
        "n_trials_sensitivity_band": N_TRIALS_SENSITIVITY,
        "n_trials_primary": N_TRIALS_PRIMARY,
        "n_trials_reconstruction_note": (
            "Post-S25 cumulative = 26 (from session_25.md frontmatter). "
            "S26 unknown (~5-10). S27 +10 (from morning_report_s27.md). "
            "S28 unknown. S29 +33 (this session's sweeps). "
            "Primary estimate 100, sensitivity band {50, 100, 200, 500}."
        ),
        "results": all_results,
    }
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(output_dict, f, indent=2)
    print(f"\nWrote: {OUTPUT_PATH}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

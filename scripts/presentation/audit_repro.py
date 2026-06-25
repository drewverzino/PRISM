#!/usr/bin/env python
"""Audit reproduction: recompute every headline PRISM number from source.

Purpose: verify that documented claims (IS Sharpe, +38% lookahead inflation,
CPCV % positive, PBO, bootstrap CI, DSR, WFCV) are reproduced by the CURRENT
code on the CURRENT (Mac re-collected) data. Writes ONLY to /tmp — does NOT
touch docs/presentation/data/*.json (the deck's canonical inputs).

Every block is wrapped so one failure does not lose the others. Prints a
DOCUMENTED-vs-REPRODUCED comparison at the end.
"""

from __future__ import annotations

import json
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS, PHASE1_SYMBOLS  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel  # noqa: E402
from src.portfolio.combiner import compute_book_ic_weights  # noqa: E402
from src.validation.cpcv import run_cpcv, _annualized_sharpe  # noqa: E402
from src.validation.pbo import compute_pbo  # noqa: E402
from src.validation.bootstrap_ci import sharpe_bootstrap_ci  # noqa: E402
from src.validation.dsr import deflated_sharpe_ratio  # noqa: E402
from src.validation.walk_forward import (  # noqa: E402
    run_walk_forward_cv, _annualized_cagr, _max_drawdown,
)
from src.validation.benchmarks import compute_strategy_metrics  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("audit_repro")

START = "2019-11-01"
END = "2026-06-13"
COMBINED_E2_BV26 = {
    "base_vol_target": 0.26,
    "regime_conditional_cusum": {"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    "max_rebal_interval_days": 14,
    "enable_cusum_gating": True,
    "enable_daily_mode": True,
    "enable_risk_manager": False,
}
WFCV_FOLDS_18 = [
    ("2020-01-01", "2021-12-31", "2022-01-01", "2022-12-31"),
    ("2020-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
    ("2020-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
    ("2020-01-01", "2024-12-31", "2025-01-01", "2025-12-31"),
]
WFCV_FOLDS_10 = WFCV_FOLDS_18[:3]

OUT = Path("/tmp/audit_repro.json")
results: dict = {"config": "combined_e2_bv26", "period": [START, END]}


def safe(label, fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        log.error("BLOCK FAILED [%s]: %s", label, e)
        traceback.print_exc()
        results.setdefault("errors", {})[label] = str(e)
        return None


def main() -> None:
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
    log.info("Universe (%d): %s", len(DEFAULT_SYMBOLS), DEFAULT_SYMBOLS)
    book_scores = _compute_books_parallel(fs)

    # ---- 1. Causal IS run -------------------------------------------------
    causal = safe("causal_run", lambda: run_v4_pipeline(
        fs, DEFAULT_SYMBOLS, book_scores_override=book_scores, **COMBINED_E2_BV26))
    if causal is None:
        OUT.write_text(json.dumps(results, indent=2, default=str)); return

    weekly = causal.weekly_returns.dropna()
    daily = causal.daily_returns if causal.daily_returns is not None else weekly
    weekly_simple = np.exp(weekly) - 1

    arith_sharpe = float(_annualized_sharpe(weekly.values))
    geo = compute_strategy_metrics(weekly_simple, rf_annual=0.05)
    results["is_run"] = {
        "arith_sharpe_rf0_sqrt52": arith_sharpe,
        "geo_sharpe_rf5pct (benchmarks 'Sharpe Ratio')": float(geo.get("Sharpe Ratio", float("nan"))),
        "cagr": float(_annualized_cagr(weekly)),
        "geo_cagr": float(geo.get("CAGR", float("nan"))),
        "max_dd_daily": float(_max_drawdown(daily)),
        "calmar": float(geo.get("Calmar Ratio", float("nan"))),
        "n_weekly_obs": int(len(weekly)),
        "trading_symbols": getattr(causal, "trading_symbols", None),
        "n_rebalances": len(causal.rebal_dates),
    }
    log.info("IS: arith_sharpe=%.4f geo_sharpe=%.4f cagr=%.4f maxdd=%.4f n=%d",
             arith_sharpe, geo.get("Sharpe Ratio", float('nan')),
             _annualized_cagr(weekly), _max_drawdown(daily), len(weekly))

    # ---- 2. Leak ablation (static full-period IC) -------------------------
    def _leak():
        returns_panel = pd.DataFrame({s: fs.log_returns(s, 1) for s in DEFAULT_SYMBOLS})
        static_ic = compute_book_ic_weights(book_scores, returns_panel, ic_horizon=7, min_obs=30)
        leaked = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores,
                                 ic_weights_override=static_ic, **COMBINED_E2_BV26)
        lw = leaked.weekly_returns.dropna()
        leaked_sharpe = float(_annualized_sharpe(lw.values))
        infl = (leaked_sharpe / arith_sharpe - 1.0) if arith_sharpe else None
        return {"causal_sharpe": arith_sharpe, "leaked_sharpe": leaked_sharpe,
                "inflation_pct": (infl * 100 if infl is not None else None)}
    results["leak_ablation"] = safe("leak_ablation", _leak)
    if results.get("leak_ablation"):
        log.info("LEAK: causal=%.4f leaked=%.4f inflation=%.1f%%",
                 results["leak_ablation"]["causal_sharpe"],
                 results["leak_ablation"]["leaked_sharpe"],
                 results["leak_ablation"]["inflation_pct"] or 0.0)

    # ---- 3. CPCV + PBO + bootstrap ---------------------------------------
    def _gates():
        cpcv = run_cpcv(weekly, cost_per_period=0.0)
        pbo = compute_pbo(cpcv["path_sharpes"])
        boot = sharpe_bootstrap_ci(weekly, n_reps=10_000, block_length=6)
        return {
            "cpcv_positive": f"{cpcv['positive_paths']}/{cpcv['total_paths']}",
            "cpcv_mean_sharpe": float(cpcv["mean_sharpe"]),
            "cpcv_passed": bool(cpcv["passed"]),
            "pbo": float(pbo["pbo"]), "pbo_passed": bool(pbo["passed"]),
            "bootstrap_ci": [float(boot["ci_lower"]), float(boot["ci_upper"])],
        }
    results["gates"] = safe("gates", _gates)
    if results.get("gates"):
        g = results["gates"]
        log.info("CPCV %s mean=%.3f | PBO=%.3f (%s) | CI=%s",
                 g["cpcv_positive"], g["cpcv_mean_sharpe"], g["pbo"],
                 "PASS" if g["pbo_passed"] else "FAIL", g["bootstrap_ci"])

    # ---- 4. DSR (multiple trial counts + both Sharpe formulas) -----------
    def _dsr():
        skew = float(stats.skew(weekly.values))
        kurt = float(stats.kurtosis(weekly.values, fisher=False))  # raw kurtosis
        n_obs = len(weekly)
        out = {}
        for sr_label, sr in (("arith", arith_sharpe), ("geo", float(geo.get("Sharpe Ratio", float("nan"))))):
            for n_trials in (1, 147, 184, 200):
                d = deflated_sharpe_ratio(sr, n_trials=n_trials, n_obs=n_obs,
                                          sharpe_std=1.0, skewness=skew, kurtosis=kurt)
                out[f"{sr_label}_sr_ntrials{n_trials}"] = {
                    "deflated_sharpe": round(d["deflated_sharpe"], 4),
                    "p_value": round(d["p_value"], 5), "passed": bool(d["passed"]),
                    "E_max_sharpe": round(d["expected_max_sharpe"], 4),
                }
        out["_inputs"] = {"skew": skew, "raw_kurtosis": kurt, "n_obs": n_obs}
        return out
    results["dsr"] = safe("dsr", _dsr)

    OUT.write_text(json.dumps(results, indent=2, default=str))
    log.info("Partial results written to %s", OUT)

    store.close()

    # ---- 5. WFCV (slow; subprocess per fold; SPY needs network) ----------
    def _wfcv(symbols, folds, tag):
        wf = run_walk_forward_cv(str(DB_PATH), symbols, folds=folds,
                                 base_kwargs=COMBINED_E2_BV26, parallel=True)
        return {
            "folds": [{"test": [f.test_start, f.test_end], "oos_sharpe": round(f.oos_sharpe, 4),
                       "oos_cagr": round(f.oos_cagr, 4), "n_obs": len(f.oos_return_series),
                       "beats_btc": bool(f.oos_sharpe > f.btc_bh_sharpe)} for f in wf.fold_results],
            "mean_fold_sharpe": round(wf.mean_fold_sharpe, 4),
            "min_fold_sharpe": round(wf.min_fold_sharpe, 4),
            "pct_folds_positive": round(wf.pct_folds_positive, 3),
            "aggregate_sharpe": round(wf.aggregate_sharpe, 4),
        }
    results["wfcv_18"] = safe("wfcv_18", lambda: _wfcv(DEFAULT_SYMBOLS, WFCV_FOLDS_18, "18"))
    results["wfcv_10"] = safe("wfcv_10", lambda: _wfcv(PHASE1_SYMBOLS, WFCV_FOLDS_10, "10"))

    OUT.write_text(json.dumps(results, indent=2, default=str))

    # ---- summary ----------------------------------------------------------
    print("\n" + "=" * 70)
    print("AUDIT REPRODUCTION — DOCUMENTED vs REPRODUCED (current Mac data)")
    print("=" * 70)
    print(json.dumps(results, indent=2, default=str))
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()

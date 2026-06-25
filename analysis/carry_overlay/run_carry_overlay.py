# analysis/carry_overlay/run_carry_overlay.py
"""Carry-sleeve overlay experiment driver.

Phase 0 (kill-gate): build the FC-book carry sleeve, measure standalone Sharpe,
correlation to PRISM-core, and per-year Sharpe. KILL if the sleeve is too weak or
too correlated to add orthogonal return. Phase 1 (before/after gates) is Task 3.

Run: uv run python analysis/carry_overlay/run_carry_overlay.py --phase 0
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
from scipy import stats

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel
from src.portfolio.costs import DEFAULT_COST_BPS, _FALLBACK_COST
from src.macro.carry_sleeve import build_carry_sleeve_returns, build_xs_funding_carry_returns
from src.macro.combiner import combine_crypto_tilt
from src.validation.cpcv import run_cpcv
from src.validation.pbo import compute_pbo
from src.validation.bootstrap_ci import sharpe_bootstrap_ci
from src.validation.dsr import deflated_sharpe_ratio

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("carry_overlay")

START, END = "2019-11-01", "2026-06-13"
COMBINED_E2_BV26 = {
    "base_vol_target": 0.26,
    "regime_conditional_cusum": {"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    "max_rebal_interval_days": 14,
    "enable_cusum_gating": True,
    "enable_daily_mode": True,
    "enable_risk_manager": False,
}
# Kill-gate thresholds (spec Phase 0 — FIXED).
KILL_SHARPE = 0.20
KILL_CORR = 0.50
SLEEVE_KIND = "fc"
CRYPTO_RISK_FRAC = 0.70  # spec — FIXED, not swept


def _ann_sharpe_weekly(simple_ret: pd.Series) -> float:
    r = simple_ret.dropna()
    if len(r) < 10 or r.std() == 0:
        return float("nan")
    return float(r.mean() / r.std() * np.sqrt(52.0))


def build_core_and_sleeve():
    """Return (core_weekly_simple, sleeve_weekly_simple) aligned on weekly index."""
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
    book_scores = _compute_books_parallel(fs)
    res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores,
                          **COMBINED_E2_BV26)
    # Resample daily log-returns to W-FRI so the core index aligns with the
    # carry sleeve's Friday anchor (build_carry_sleeve_returns uses rule="W-FRI").
    # Using res.weekly_returns directly gives Sunday bucket-start dates that
    # never intersect with the sleeve's Friday index.
    daily = res.daily_returns.dropna()
    daily.index = pd.to_datetime(daily.index)
    core_log_wfri = daily.resample("W-FRI").sum()
    core = (np.exp(core_log_wfri) - 1.0).rename("core")  # log -> simple

    price_panel = fs.price_panel()
    price_panel.index = pd.to_datetime(price_panel.index)
    cost_map = {s: DEFAULT_COST_BPS.get(s, _FALLBACK_COST) for s in DEFAULT_SYMBOLS}
    if SLEEVE_KIND == "xs":
        funding_panel = pd.DataFrame({s: fs.funding_rate(s) for s in DEFAULT_SYMBOLS})
        funding_panel.index = pd.to_datetime(funding_panel.index)
        sleeve = build_xs_funding_carry_returns(funding_panel, price_panel, cost_map).dropna()
    else:
        fc_scores = book_scores["fc"]
        fc_scores.index = pd.to_datetime(fc_scores.index)
        sleeve = build_carry_sleeve_returns(fc_scores, price_panel, cost_map).dropna()
    sleeve.index = pd.to_datetime(sleeve.index)
    store.close()
    return core, sleeve


def phase0():
    core, sleeve = build_core_and_sleeve()
    common = core.index.intersection(sleeve.index)
    core_c, sleeve_c = core.loc[common], sleeve.loc[common]

    sleeve_sharpe = _ann_sharpe_weekly(sleeve_c)
    corr = float(core_c.corr(sleeve_c))
    per_year = {}
    for y in (2022, 2023, 2024, 2025):
        s = sleeve_c[sleeve_c.index.year == y]
        per_year[str(y)] = round(_ann_sharpe_weekly(s), 3)
    neg_2024_2025 = (per_year.get("2024", 0) < 0) and (per_year.get("2025", 0) < 0)

    killed = (sleeve_sharpe <= KILL_SHARPE) or (abs(corr) > KILL_CORR) or neg_2024_2025
    out = {
        "sleeve_kind": SLEEVE_KIND,
        "sleeve_standalone_sharpe": round(sleeve_sharpe, 4),
        "corr_to_core": round(corr, 4),
        "sleeve_per_year_sharpe": per_year,
        "core_standalone_sharpe": round(_ann_sharpe_weekly(core_c), 4),
        "n_weeks": int(len(common)),
        "thresholds": {"kill_sharpe": KILL_SHARPE, "kill_corr": KILL_CORR},
        "decision": "KILL" if killed else "PROCEED",
    }
    Path(f"/tmp/carry_phase0_{SLEEVE_KIND}.json").write_text(json.dumps(out, indent=2))
    print("\n=== CARRY SLEEVE — PHASE 0 KILL-GATE ===")
    print(json.dumps(out, indent=2))
    print(f"\nDECISION: {out['decision']}  "
          f"(sleeve Sharpe {sleeve_sharpe:.2f}, corr {corr:.2f}, "
          f"2024/2025 {per_year.get('2024')}/{per_year.get('2025')})")
    return out


def _gate_block(weekly_simple: pd.Series) -> dict:
    """CPCV + PBO + bootstrap + DSR on a weekly SIMPLE return series."""
    w = weekly_simple.dropna()
    cpcv = run_cpcv(w, cost_per_period=0.0)
    pbo = compute_pbo(cpcv["path_sharpes"])
    boot = sharpe_bootstrap_ci(w, n_reps=10_000, block_length=6)
    sr = float(w.mean() / w.std() * np.sqrt(52.0))
    skew = float(stats.skew(w.values))
    kurt = float(stats.kurtosis(w.values, fisher=False))
    dsr = deflated_sharpe_ratio(sr, n_trials=147, n_obs=len(w),
                                sharpe_std=float(np.std(cpcv["path_sharpes"])),
                                skewness=skew, kurtosis=kurt)
    return {
        "sharpe": round(sr, 4),
        "cpcv_positive": f"{cpcv['positive_paths']}/{cpcv['total_paths']}",
        "cpcv_mean_sharpe": round(float(cpcv["mean_sharpe"]), 4),
        "pbo": round(float(pbo["pbo"]), 4),
        "bootstrap_ci_lower": round(float(boot["ci_lower"]), 4),
        "dsr_p": round(float(dsr["p_value"]), 5),
    }


def phase1():
    """Full-period before/after gates: PRISM-core alone vs PRISM + carry sleeve."""
    core, sleeve = build_core_and_sleeve()
    common = core.index.intersection(sleeve.index)
    core_c, sleeve_c = core.loc[common], sleeve.loc[common]
    target_vol = float(core_c.std())
    combined = combine_crypto_tilt(
        core_c, {"carry": sleeve_c}, target_weekly_vol=target_vol,
        crypto_risk_frac=CRYPTO_RISK_FRAC,
    ).dropna()

    before = _gate_block(core_c)
    after = _gate_block(combined)
    numeric = ("sharpe", "cpcv_mean_sharpe", "pbo", "bootstrap_ci_lower", "dsr_p")
    deltas = {k: round(after[k] - before[k], 4) for k in numeric}

    out = {
        "sleeve_kind": SLEEVE_KIND,
        "crypto_risk_frac": CRYPTO_RISK_FRAC,
        "n_weeks": int(len(common)),
        "before_core": before,
        "after_combined": after,
        "deltas_after_minus_before": deltas,
    }
    Path(f"/tmp/carry_phase1_{SLEEVE_KIND}.json").write_text(json.dumps(out, indent=2))
    print("\n=== CARRY SLEEVE — BEFORE/AFTER FULL-PERIOD GATES ===")
    print(json.dumps(out, indent=2))
    print(f"\nDELTAS (after - before): bootstrap_lower {deltas['bootstrap_ci_lower']:+.4f}, "
          f"sharpe {deltas['sharpe']:+.4f}, dsr_p {deltas['dsr_p']:+.5f}, "
          f"cpcv_mean {deltas['cpcv_mean_sharpe']:+.4f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=0)
    ap.add_argument("--sleeve", choices=["fc", "xs"], default="fc")
    args = ap.parse_args()
    global SLEEVE_KIND
    SLEEVE_KIND = args.sleeve
    if args.phase == 0:
        phase0()
    elif args.phase == 1:
        phase1()
    else:
        raise SystemExit(f"unknown phase {args.phase}")


if __name__ == "__main__":
    main()

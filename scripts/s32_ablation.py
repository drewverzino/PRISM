#!/usr/bin/env python
"""S32 Ablation: test IC shrinkage and macro signals independently.

Runs 4 configurations:
  A: baseline (no shrinkage, no macro) — shrinkage=0.0, macro weights=0.0
  B: shrinkage only — shrinkage=0.20, macro weights=0.0
  C: macro only — shrinkage=0.0, macro weights=0.05
  D: combined — shrinkage=0.20, macro weights=0.05 (current default)
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.validation.cpcv import run_cpcv
from src.validation.pbo import compute_pbo

def run_config(label, shrinkage, macro_weight):
    """Run IS pipeline + CPCV + PBO for one config."""
    store = DataStore(DB_PATH)
    ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
    all_dates = sorted(ohlcv.index.unique())
    is_cutoff = int(len(all_dates) * 0.80)
    is_start = str(all_dates[0])
    is_end = str(all_dates[is_cutoff])

    # Temporarily patch TF prior weights if macro_weight == 0
    import src.signals.books.tf as tf_mod
    orig_cg = tf_mod.TF_PRIOR_WEIGHTS.get("copper_gold", 0.05)
    orig_cs = tf_mod.TF_PRIOR_WEIGHTS.get("credit_spread", 0.05)
    tf_mod.TF_PRIOR_WEIGHTS["copper_gold"] = macro_weight
    tf_mod.TF_PRIOR_WEIGHTS["credit_spread"] = macro_weight

    try:
        fs = FeatureStore(store, DEFAULT_SYMBOLS, start=is_start, end=is_end)
        result = run_v4_pipeline(
            fs, DEFAULT_SYMBOLS,
            base_vol_target=0.26,
            regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08},
            max_rebal_interval_days=14,
            enable_cusum_gating=True,
            enable_daily_mode=True,
            enable_risk_manager=False,
            ic_shrinkage_lambda=shrinkage,
        )
        weekly = result.weekly_returns
        sharpe = float(weekly.mean() / weekly.std() * np.sqrt(52)) if weekly.std() > 1e-10 else 0.0
        cagr = float(np.exp(weekly.mean() * 52) - 1)
        max_dd = float((weekly.cumsum() - weekly.cumsum().cummax()).min())

        cpcv_result = run_cpcv(weekly)
        pbo_result = compute_pbo(weekly)
        pbo_val = pbo_result["pbo"] if isinstance(pbo_result, dict) else float(pbo_result)

        print(f"\n{'='*60}")
        print(f"  Config {label}: shrinkage={shrinkage}, macro_weight={macro_weight}")
        print(f"{'='*60}")
        print(f"  IS Sharpe:        {sharpe:.4f}")
        print(f"  IS CAGR:          {cagr:.4f}")
        print(f"  IS Max DD:        {max_dd:.4f}")
        print(f"  CPCV mean:        {cpcv_result['mean_sharpe']:.4f}")
        print(f"  CPCV % positive:  {cpcv_result['pass_rate']:.2%}")
        print(f"  PBO:              {pbo_val:.4f}")
        print(f"  N weeks:          {len(weekly)}")
        return {
            "label": label, "sharpe": sharpe, "cagr": cagr, "max_dd": max_dd,
            "cpcv_mean": cpcv_result["mean_sharpe"],
            "cpcv_pct_pos": cpcv_result["pass_rate"],
            "pbo": pbo_val,
        }
    finally:
        tf_mod.TF_PRIOR_WEIGHTS["copper_gold"] = orig_cg
        tf_mod.TF_PRIOR_WEIGHTS["credit_spread"] = orig_cs
        store.close()


if __name__ == "__main__":
    results = []
    results.append(run_config("A_baseline",      shrinkage=0.0,  macro_weight=0.0))
    results.append(run_config("B_shrinkage_only", shrinkage=0.20, macro_weight=0.0))
    results.append(run_config("C_macro_only",     shrinkage=0.0,  macro_weight=0.05))
    results.append(run_config("D_combined",       shrinkage=0.20, macro_weight=0.05))

    # Also test lower shrinkage
    results.append(run_config("E_low_shrinkage",  shrinkage=0.05, macro_weight=0.0))
    results.append(run_config("F_low_shrink_macro", shrinkage=0.05, macro_weight=0.05))

    print(f"\n{'='*80}")
    print(f"  ABLATION SUMMARY")
    print(f"{'='*80}")
    print(f"  {'Config':<22} {'Sharpe':>8} {'CPCV':>8} {'PBO':>8} {'CPCV%+':>8}")
    print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for r in results:
        print(f"  {r['label']:<22} {r['sharpe']:>8.4f} {r['cpcv_mean']:>8.4f} {r['pbo']:>8.4f} {r['cpcv_pct_pos']:>8.2%}")

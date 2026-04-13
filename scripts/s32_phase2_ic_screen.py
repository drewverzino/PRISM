#!/usr/bin/env python
"""S32: Per-asset IC screening for Phase 2 universe expansion.

For each Phase 2 candidate, adds it to the Phase 1 universe (11 assets total)
and measures per-book IC. Assets that contribute positive IC in at least one
book are candidates for selective inclusion.

Also tests the "best N" expansion: add Phase 2 assets in order of total IC
contribution and find the optimal expansion size.
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import logging
import numpy as np
import pandas as pd
from src.config import DB_PATH, PHASE1_SYMBOLS
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.signals.books.tf import TFBook
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
from src.validation.book_diagnostics import per_book_ic_coverage
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.validation.cpcv import run_cpcv
from src.validation.pbo import compute_pbo

logging.basicConfig(level=logging.WARNING, format="%(message)s")
log = logging.getLogger("s32_screen")
log.setLevel(logging.INFO)

PHASE2_CANDIDATES = [
    "ATOM", "FIL", "NEAR", "TRX", "UNI",
    "OP", "APT", "ARB", "SUI", "BCH",
    "AAVE", "ETC", "INJ", "RUNE", "ICP",
]


def compute_per_asset_ic(symbols: list[str], start: str, end: str) -> dict:
    """Compute per-book per-asset IC for a given universe."""
    store = DataStore(DB_PATH)
    fs = FeatureStore(store, symbols, start=start, end=end)

    book_scores = {
        "tf": TFBook().compute(fs),
        "ct": CTBook().compute(fs),
        "fc": FCBook().compute(fs),
    }
    returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})

    ic_result = per_book_ic_coverage(
        book_scores, returns_panel,
        ic_horizon=7, min_obs=30,
    )
    store.close()

    per_asset = {}
    for book_name, bres in ic_result["book_results"].items():
        for asset, ic in bres["per_asset_ic"].items():
            if asset not in per_asset:
                per_asset[asset] = {}
            per_asset[asset][book_name] = float(ic) if ic is not None and not np.isnan(ic) else 0.0

    return per_asset


def run_pipeline_eval(symbols: list[str], start: str, end: str) -> dict:
    """Run pipeline + CPCV + PBO for a given universe."""
    store = DataStore(DB_PATH)
    fs = FeatureStore(store, symbols, start=start, end=end)
    result = run_v4_pipeline(
        fs, symbols,
        base_vol_target=0.26,
        regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08},
        max_rebal_interval_days=14,
        enable_cusum_gating=True,
        enable_daily_mode=True,
        enable_risk_manager=False,
    )
    store.close()

    weekly = result.weekly_returns
    sharpe = float(weekly.mean() / weekly.std() * np.sqrt(52)) if weekly.std() > 1e-10 else 0.0
    cpcv_result = run_cpcv(weekly)
    pbo_result = compute_pbo(weekly)
    pbo_val = pbo_result["pbo"] if isinstance(pbo_result, dict) else float(pbo_result)

    return {
        "sharpe": sharpe,
        "cpcv_mean": cpcv_result["mean_sharpe"],
        "cpcv_pct_pos": cpcv_result["pass_rate"],
        "pbo": pbo_val,
        "n_assets": len(symbols),
        "n_weeks": len(weekly),
    }


def main():
    # Determine IS period
    store = DataStore(DB_PATH)
    ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
    all_dates = sorted(ohlcv.index.unique())
    is_cutoff = int(len(all_dates) * 0.80)
    is_start = str(all_dates[0])
    is_end = str(all_dates[is_cutoff])
    store.close()

    log.info("=" * 70)
    log.info("Phase 2 Per-Asset IC Screening")
    log.info("IS period: %s to %s", is_start, is_end)
    log.info("=" * 70)

    # Step 1: Compute IC for all 25 assets together
    all_symbols = PHASE1_SYMBOLS + PHASE2_CANDIDATES
    log.info("\nComputing per-asset IC for all 25 assets...")
    all_ic = compute_per_asset_ic(all_symbols, is_start, is_end)

    log.info("\n%-8s %8s %8s %8s %8s", "Asset", "TF IC", "CT IC", "FC IC", "Total")
    log.info("%-8s %8s %8s %8s %8s", "-----", "------", "------", "------", "------")

    asset_scores = []
    for sym in PHASE2_CANDIDATES:
        ic = all_ic.get(sym, {})
        tf = ic.get("tf", 0.0)
        ct = ic.get("ct", 0.0)
        fc = ic.get("fc", 0.0)
        total = max(0, tf) + max(0, ct) + max(0, fc)  # sum of positive ICs
        asset_scores.append((sym, tf, ct, fc, total))
        log.info("%-8s %+8.4f %+8.4f %+8.4f %8.4f", sym, tf, ct, fc, total)

    # Also show Phase 1 assets for comparison
    log.info("\n--- Phase 1 assets (reference) ---")
    for sym in PHASE1_SYMBOLS:
        ic = all_ic.get(sym, {})
        tf = ic.get("tf", 0.0)
        ct = ic.get("ct", 0.0)
        fc = ic.get("fc", 0.0)
        total = max(0, tf) + max(0, ct) + max(0, fc)
        log.info("%-8s %+8.4f %+8.4f %+8.4f %8.4f", sym, tf, ct, fc, total)

    # Step 2: Rank Phase 2 assets by total positive IC
    asset_scores.sort(key=lambda x: x[4], reverse=True)

    log.info("\n" + "=" * 70)
    log.info("Phase 2 candidates ranked by total positive IC:")
    log.info("=" * 70)
    for i, (sym, tf, ct, fc, total) in enumerate(asset_scores):
        flag = "INCLUDE" if total > 0.02 else "EXCLUDE"
        log.info("  %2d. %-6s  total=%6.4f  (tf=%+.4f ct=%+.4f fc=%+.4f)  %s",
                 i + 1, sym, total, tf, ct, fc, flag)

    # Step 3: Progressive expansion test
    # Add Phase 2 assets one at a time in IC-ranked order, run pipeline
    log.info("\n" + "=" * 70)
    log.info("Progressive expansion test (adding assets in IC-ranked order)")
    log.info("=" * 70)

    # Baseline: Phase 1 only
    log.info("\nRunning Phase 1 baseline (10 assets)...")
    baseline = run_pipeline_eval(PHASE1_SYMBOLS, is_start, is_end)
    log.info("  Baseline: Sharpe=%.4f, CPCV=%.4f, PBO=%.4f",
             baseline["sharpe"], baseline["cpcv_mean"], baseline["pbo"])

    results = [{"n_added": 0, "added": "", "symbols": PHASE1_SYMBOLS, **baseline}]

    # Add assets progressively
    for n_add in [3, 5, 8, 10, 15]:
        if n_add > len(asset_scores):
            break
        added = [s[0] for s in asset_scores[:n_add]]
        test_symbols = PHASE1_SYMBOLS + added
        log.info("\nAdding top %d: %s (%d total assets)...", n_add, added, len(test_symbols))

        try:
            res = run_pipeline_eval(test_symbols, is_start, is_end)
            log.info("  Sharpe=%.4f, CPCV=%.4f, PBO=%.4f, CPCV%%+=%.0f%%",
                     res["sharpe"], res["cpcv_mean"], res["pbo"], res["cpcv_pct_pos"] * 100)
            results.append({"n_added": n_add, "added": ",".join(added), **res})
        except Exception as e:
            log.error("  FAILED: %s", e)

    # Summary table
    log.info("\n" + "=" * 70)
    log.info("PROGRESSIVE EXPANSION SUMMARY")
    log.info("=" * 70)
    log.info("  %-6s %-8s %-8s %-8s %-8s %-8s",
             "N_add", "N_total", "Sharpe", "CPCV", "PBO", "CPCV%+")
    log.info("  %-6s %-8s %-8s %-8s %-8s %-8s",
             "-----", "-------", "------", "------", "------", "------")
    for r in results:
        log.info("  %-6d %-8d %-8.4f %-8.4f %-8.4f %-8.2f%%",
                 r["n_added"], r["n_assets"], r["sharpe"], r["cpcv_mean"],
                 r["pbo"], r["cpcv_pct_pos"] * 100)


if __name__ == "__main__":
    main()

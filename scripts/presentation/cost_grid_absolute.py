#!/usr/bin/env python
"""Absolute round-trip cost sensitivity grid (5 bps -> 50 bps, flat across all assets).

This complements f08/cost_sensitivity.json (a 0/1/2/3x MULTIPLIER sweep on the
tiered per-asset table) by producing the ABSOLUTE flat-bps grid an interviewer
typically asks for: "start at 5 bps and move up to confirm cost sensitivity."

Each grid point overrides EVERY traded asset's round-trip cost to the same flat
value via `cost_bps_overrides`, holding the v5 default config (combined_e2_bv26)
fixed. Book scores are computed once and reused across grid points.

Provenance caveat (see MEMORY): runs on current Mac-re-collected data, which has
gaps vs the lost canonical Windows dataset. Read the SLOPE and BREAKEVEN, not the
absolute level — the 1x-equivalent (~20bps) point here will not equal the
documented canonical 1.24.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel  # noqa: E402
from src.validation.walk_forward import (  # noqa: E402
    _annualized_sharpe,
    _annualized_cagr,
    _max_drawdown,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("cost_grid")

START = "2019-11-01"
END = "2026-06-13"

COMBINED_E2_BV26 = {
    "base_vol_target": 0.26,
    "regime_conditional_cusum": {"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    "max_rebal_interval_days": 14,
    "enable_cusum_gating": True,
    "enable_daily_mode": True,
    "enable_risk_manager": False,
    "cost_drift_correction": True,  # WS-A 2026-06: buy-and-hold convention (deck headline)
    "enable_fitted_authority": True, "authority_shrinkage": 0.85,  # WS-B: regularized fitted regime authority (deployed)
}

GRID_BPS = [0, 5, 10, 15, 20, 25, 30, 40, 50]


def main() -> None:
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
    log.info("Universe (%d): %s", len(DEFAULT_SYMBOLS), DEFAULT_SYMBOLS)

    log.info("Computing book scores once (reused across all grid points)...")
    book_scores = _compute_books_parallel(fs)

    rows = []
    for bps in GRID_BPS:
        flat = {s: bps / 10_000.0 for s in DEFAULT_SYMBOLS}  # bps -> decimal
        res = run_v4_pipeline(
            fs, DEFAULT_SYMBOLS,
            book_scores_override=book_scores,
            cost_bps_overrides=flat,
            **COMBINED_E2_BV26,
        )
        weekly = res.weekly_returns.dropna()
        daily = res.daily_returns if getattr(res, "daily_returns", None) is not None else weekly
        sharpe = float(_annualized_sharpe(weekly))
        cagr = float(_annualized_cagr(weekly))
        maxdd = float(_max_drawdown(daily if len(daily) else weekly))
        rows.append({"bps": bps, "sharpe": sharpe, "cagr": cagr, "max_dd": maxdd,
                     "n_weekly_obs": int(len(weekly))})
        log.info("flat %2d bps  ->  Sharpe %.3f | CAGR %5.1f%% | MaxDD %5.1f%%",
                 bps, sharpe, 100 * cagr, 100 * maxdd)

    # Linear slope of Sharpe vs bps (per +10bps) and breakeven (Sharpe -> 0)
    xs = np.array([r["bps"] for r in rows], float)
    ys = np.array([r["sharpe"] for r in rows], float)
    slope, intercept = np.polyfit(xs, ys, 1)  # sharpe ≈ slope*bps + intercept
    breakeven = float(-intercept / slope) if slope != 0 else float("nan")

    print("\n=== Absolute round-trip cost sensitivity (flat across all 18 assets) ===")
    print(f"{'bps':>5} | {'Sharpe':>7} | {'CAGR':>7} | {'MaxDD':>7}")
    print("-" * 36)
    for r in rows:
        print(f"{r['bps']:>5} | {r['sharpe']:>7.3f} | {r['cagr']*100:>6.1f}% | {r['max_dd']*100:>6.1f}%")
    print("-" * 36)
    print(f"slope: {slope*10:+.3f} Sharpe per +10bps   |   breakeven (Sharpe=0): ~{breakeven:.0f} bps")

    out = ROOT / "docs" / "presentation" / "data" / "cost_grid_absolute.json"
    out.write_text(json.dumps({
        "config": "combined_e2_bv26 (causal IC, S32 default)",
        "symbols": DEFAULT_SYMBOLS,
        "grid": rows,
        "slope_sharpe_per_10bps": float(slope * 10),
        "breakeven_bps": breakeven,
        "note": "Flat round-trip cost applied uniformly to all assets via cost_bps_overrides. "
                "Run on Mac re-collected data; read slope/breakeven, not absolute level.",
        "period": [START, END],
    }, indent=2))
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()

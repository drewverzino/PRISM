#!/usr/bin/env python
"""Derive the turnover battery for the deck's f25_turnover figure.

Reruns the SAME causal pipeline as ``dump_results.py`` (``combined_e2_bv26``,
18-asset ``DEFAULT_SYMBOLS``, 2019-11-01..2026-06-13), extracts daily target
weights, and computes per-rebalance + rolling annualized turnover.

Writes ONLY ``docs/presentation/data/turnover.json``. ``is_backtest.json`` is
left untouched on purpose: it carries the deck's frozen headline numbers and the
pipeline is not bit-deterministic (HMM random restarts), so re-dumping it could
silently drift the slides. This script prints a determinism check instead —
reproduced annual turnover vs the ``annual_turnover`` already stored in
``is_backtest.json`` (≈31.76). A close match confirms consistency with the deck;
a divergence is itself worth knowing before the interview.

Turnover convention (single source of truth — the pipeline's turnover_per_rebal,
which all readers now consume, == the transaction-cost Δw basis):
    two-way turnover = Σ_assets |w_t − w_{t-1}| at each executed rebalance
    one-way turnover = two-way / 2
    annualized       = Σ traded / years,  years = n_daily / 365
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("gen_turnover")

OUT = ROOT / "docs" / "presentation" / "data"
START = "2019-11-01"
END = "2026-06-13"

# Identical to dump_results.COMBINED_E2_BV26 — keep in lockstep.
COMBINED_E2_BV26: dict = {
    "base_vol_target": 0.26,
    "regime_conditional_cusum": {"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    "max_rebal_interval_days": 14,
    "enable_cusum_gating": True,
    "enable_daily_mode": True,
    "enable_risk_manager": False,
    "cost_drift_correction": True,  # WS-A 2026-06: buy-and-hold convention (deck headline)
    "enable_fitted_authority": True, "authority_shrinkage": 0.85,  # WS-B: regularized fitted regime authority (deployed)
}

REGIME_NAMES = {0: "trending", 1: "choppy", 2: "stress"}
REDFLAG_TWO_WAY = 5.0  # CLAUDE.md humility checklist: >500%/yr is a turnover red flag


def series_to_dict(s: pd.Series) -> dict[str, float]:
    return {str(pd.Timestamp(k).date()): float(v) for k, v in s.dropna().items()}


def main() -> None:
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
    log.info("Universe (%d): %s", len(DEFAULT_SYMBOLS), DEFAULT_SYMBOLS)

    log.info("Computing book scores...")
    book_scores = _compute_books_parallel(fs)
    log.info("Running causal pipeline (combined_e2_bv26)...")
    causal = run_v4_pipeline(fs, DEFAULT_SYMBOLS,
                             book_scores_override=book_scores,
                             **COMBINED_E2_BV26)
    assert causal.daily_weights is not None, "pipeline returned no daily_weights"

    # --- per-rebalance two-way turnover (authoritative pipeline emission) ---
    # turnover_per_rebal == Σ|Δw| at each executed rebalance == the exact basis
    # the transaction-cost charge integrates (no re-derivation from daily_weights,
    # no one-day drift lag).
    assert causal.turnover_per_rebal is not None, "pipeline returned no turnover_per_rebal"
    traded = causal.turnover_per_rebal.copy()
    traded.index = pd.to_datetime(traded.index).normalize()
    assert len(traded) > 0, "no rebalances in turnover_per_rebal"

    years = max(len(causal.daily_weights) / 365.0, 1e-9)
    annual_two_way = float(traded.sum() / years)
    annual_one_way = annual_two_way / 2.0
    implied_hold_days = float(365.0 / annual_one_way) if annual_one_way > 1e-9 else float("inf")

    # --- trailing-365d annualized two-way turnover (smooth line) ---
    # Σ of per-rebalance traded over a trailing year == annualized turnover as of
    # that date. Drop the first incomplete year so the line is not a ramp artifact.
    roll = traded.sort_index().rolling("365D").sum()
    roll = roll[roll.index >= traded.index.min() + pd.Timedelta(days=365)]

    # --- turnover by dominant (rule-based) regime ---
    dom = causal.rule_states.copy()
    dom.index = pd.to_datetime(dom.index).normalize()
    dom = dom.reindex(dom.index.union(traded.index)).ffill()
    dom_at_rebal = dom.reindex(traded.index)
    by_regime: dict[str, dict] = {}
    for code, name in REGIME_NAMES.items():
        mask = (dom_at_rebal == code).fillna(False)
        sub = traded[mask.to_numpy()]
        by_regime[name] = {
            "mean_two_way_per_rebal": float(sub.mean()) if len(sub) else 0.0,
            "n_rebal": int(len(sub)),
        }

    # --- determinism check vs the frozen deck value (never overwrite it) ---
    stored = None
    isb = OUT / "is_backtest.json"
    if isb.exists():
        stored = json.loads(isb.read_text()).get("annual_turnover")
    pct_diff = (abs(annual_two_way - stored) / stored) if stored else None

    payload = {
        "config": "combined_e2_bv26 (causal IC) — turnover re-derived; is_backtest.json untouched",
        "convention": "two-way = Σ|Δw| per rebalance; one-way = two-way/2; annualized over n_daily/365 years",
        "traded_two_way": series_to_dict(traded),
        "rolling_annual_two_way": series_to_dict(roll),
        "annual_two_way": annual_two_way,
        "annual_one_way": annual_one_way,
        "implied_hold_days_one_way": implied_hold_days,
        "n_rebalances": int(len(traded)),
        "by_regime": by_regime,
        "period_start": str(traded.index.min().date()),
        "period_end": str(traded.index.max().date()),
        "redflag_two_way": REDFLAG_TWO_WAY,
        "determinism_check": {
            "reproduced_annual_two_way": annual_two_way,
            "stored_in_is_backtest": stored,
            "abs_pct_diff": pct_diff,
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "turnover.json").write_text(json.dumps(payload))

    log.info("annual turnover: two-way %.2fx  one-way %.2fx  implied hold %.0fd (one-way)",
             annual_two_way, annual_one_way, implied_hold_days)
    log.info("determinism: reproduced %.4f vs stored %s (%.2f%% diff)",
             annual_two_way, stored, (pct_diff * 100 if pct_diff is not None else float("nan")))
    print("saved:", OUT / "turnover.json")


if __name__ == "__main__":
    main()

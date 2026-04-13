#!/usr/bin/env python
"""S32: Walk-Forward Cross-Validation on combined_e2_bv26.

Runs 3-fold expanding-window WFCV:
  Fold 1: train 2020-01 – 2021-12, test 2022
  Fold 2: train 2020-01 – 2022-12, test 2023
  Fold 3: train 2020-01 – 2023-12, test 2024

Uses the same pipeline config as the S31 baseline (combined_e2_bv26).
Results saved to autoresearch/notes/session32_results/.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

# Ensure project root is on path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.validation.walk_forward import (
    DEFAULT_FOLDS,
    run_walk_forward_cv,
    format_wfcv_report,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("s32")

# ---------------------------------------------------------------------------
# combined_e2_bv26 kwargs (S31 baseline)
# ---------------------------------------------------------------------------

COMBINED_E2_BV26_KWARGS: dict = {
    "base_vol_target": 0.26,
    "regime_conditional_cusum": {"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    "max_rebal_interval_days": 14,
    "enable_cusum_gating": True,
    "enable_daily_mode": True,
    "enable_risk_manager": False,
}

RESULTS_DIR = ROOT / "autoresearch" / "notes" / "session32_results"


def _serialize_fold(fold) -> dict:
    """Convert a WalkForwardFold to a JSON-serializable dict."""
    return {
        "fold_id": fold.fold_id,
        "train_start": fold.train_start,
        "train_end": fold.train_end,
        "test_start": fold.test_start,
        "test_end": fold.test_end,
        # Core metrics
        "oos_sharpe": round(fold.oos_sharpe, 6),
        "oos_cagr": round(fold.oos_cagr, 6),
        "oos_max_dd": round(fold.oos_max_dd, 6),
        "oos_realized_vol": round(fold.oos_realized_vol, 6),
        "oos_hit_rate": round(fold.oos_hit_rate, 6),
        "n_rebalances": fold.n_rebalances,
        "n_weekly_obs": len(fold.oos_return_series),
        # Active management stats
        "oos_sortino": round(fold.oos_sortino, 6),
        "oos_calmar": round(fold.oos_calmar, 6),
        "oos_omega": round(fold.oos_omega, 6),
        "oos_skewness": round(fold.oos_skewness, 6),
        "oos_kurtosis": round(fold.oos_kurtosis, 6),
        "oos_tail_ratio": round(fold.oos_tail_ratio, 6),
        "oos_gain_to_pain": round(fold.oos_gain_to_pain, 6),
        "oos_var_95": round(fold.oos_var_95, 6),
        "oos_cvar_95": round(fold.oos_cvar_95, 6),
        "oos_ulcer_index": round(fold.oos_ulcer_index, 6),
        "oos_max_dd_duration_wks": fold.oos_max_dd_duration_wks,
        "oos_avg_weekly_return": round(fold.oos_avg_weekly_return, 6),
        "oos_downside_vol": round(fold.oos_downside_vol, 6),
        # BTC benchmark
        "btc_bh_sharpe": round(fold.btc_bh_sharpe, 6),
        "btc_bh_cagr": round(fold.btc_bh_cagr, 6),
        "btc_bh_max_dd": round(fold.btc_bh_max_dd, 6),
        "btc_active_metrics": {
            k: round(v, 6) if isinstance(v, float) else v
            for k, v in fold.btc_active_metrics.items()
        },
        # SPY benchmark
        "spy_bh_sharpe": round(fold.spy_bh_sharpe, 6),
        "spy_bh_cagr": round(fold.spy_bh_cagr, 6),
        "spy_bh_max_dd": round(fold.spy_bh_max_dd, 6),
        "spy_active_metrics": {
            k: round(v, 6) if isinstance(v, float) else v
            for k, v in fold.spy_active_metrics.items()
        },
    }


def main() -> None:
    log.info("=" * 70)
    log.info("S32: Walk-Forward Cross-Validation")
    log.info("Config: combined_e2_bv26")
    log.info("Symbols: %s", DEFAULT_SYMBOLS)
    log.info("Folds: %d expanding-window folds", len(DEFAULT_FOLDS))
    log.info("=" * 70)

    # Use folds appropriate for current universe size.
    # Phase 2 assets (BCH, UNI, NEAR, etc.) listed in 2022+ so folds must
    # start late enough for funding/OI data to be available.
    if len(DEFAULT_SYMBOLS) > 10:
        # 18-asset universe: start from 2022 (Phase 2 data begins ~2022-01)
        folds = [
            ("2020-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
            ("2020-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
        ]
        log.info("Using 2-fold WFCV (Phase 2 data starts 2022)")
    else:
        folds = DEFAULT_FOLDS

    result = run_walk_forward_cv(
        db_path=str(DB_PATH),
        symbols=DEFAULT_SYMBOLS,
        folds=folds,
        base_kwargs=COMBINED_E2_BV26_KWARGS,
    )

    # Print report
    report = format_wfcv_report(result)
    print(report)

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # JSON results
    json_out = {
        "experiment": "s32_walk_forward_cv",
        "config": "combined_e2_bv26",
        "symbols": DEFAULT_SYMBOLS,
        "kwargs": COMBINED_E2_BV26_KWARGS,
        "folds": [_serialize_fold(f) for f in result.fold_results],
        "aggregate": {
            "sharpe": round(result.aggregate_sharpe, 6),
            "sortino": round(result.aggregate_sortino, 6),
            "calmar": round(result.aggregate_calmar, 6),
            "omega": round(result.aggregate_omega, 6),
            "cagr": round(result.aggregate_cagr, 6),
            "max_dd": round(result.aggregate_max_dd, 6),
            "mean_fold_sharpe": round(result.mean_fold_sharpe, 6),
            "min_fold_sharpe": round(result.min_fold_sharpe, 6),
            "pct_folds_positive": round(result.pct_folds_positive, 4),
            "total_oos_obs": len(result.aggregate_return_series),
        },
        "benchmark_comparison": [
            {k: (round(v, 6) if isinstance(v, float) else v) for k, v in b.items()}
            for b in result.benchmark_comparison
        ],
        "pass_fail": {
            "all_folds_positive": result.pct_folds_positive == 1.0,
            "mean_sharpe_above_050": result.mean_fold_sharpe > 0.50,
            "beats_btc_majority": sum(
                1 for b in result.benchmark_comparison if b.get("strategy_beats_btc")
            ) >= 2,
            "beats_spy_majority": sum(
                1 for b in result.benchmark_comparison if b.get("strategy_beats_spy")
            ) >= 2,
        },
        "leakage_fix": "Per-fold refitting: IC weights and blended posterior "
                       "computed on train data only (no test-period leakage).",
    }

    json_path = RESULTS_DIR / "walk_forward_results.json"
    with open(json_path, "w") as f:
        json.dump(json_out, f, indent=2, default=str)
    log.info("Results saved to %s", json_path)

    # Text report
    report_path = RESULTS_DIR / "walk_forward_report.txt"
    with open(report_path, "w") as f:
        f.write(report)
    log.info("Report saved to %s", report_path)


if __name__ == "__main__":
    main()

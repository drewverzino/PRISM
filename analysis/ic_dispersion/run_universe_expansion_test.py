#!/usr/bin/env python
"""Causal universe-expansion test: 18-asset baseline vs 18+7 expanded.

Adds 7 a-priori-selected (by liquidity/history, NOT by IC) established alts — ATOM, TRX, XLM,
ETC, HBAR, ALGO, XTZ — and re-runs the full v4 pipeline + gates on both universes, identical
config, simple returns. The causal IC curation decides which of the 25 actually trade (no
end-of-sample-IC cherry-pick). Reports the gate comparison + which new alts the curation kept.
Writes docs/research/universe_expansion_report.md.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as sps  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel  # noqa: E402
from src.validation.cpcv import run_cpcv, _annualized_sharpe  # noqa: E402
from src.validation.pbo import compute_pbo  # noqa: E402
from src.validation.bootstrap_ci import sharpe_bootstrap_ci  # noqa: E402
from src.validation.dsr import deflated_sharpe_ratio  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("universe_expansion")

START, END = "2019-11-01", "2026-06-13"
NEW = ["ATOM", "TRX", "XLM", "ETC", "HBAR", "ALGO", "XTZ"]
COMBINED_E2_BV26 = dict(
    base_vol_target=0.26,
    regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    max_rebal_interval_days=14, enable_cusum_gating=True,
    enable_daily_mode=True, enable_risk_manager=False,
)
REPORT = ROOT / "docs" / "research" / "universe_expansion_report.md"
OUT = ROOT / "analysis" / "ic_dispersion" / "universe_expansion_stats.json"


def _gate_panel(weekly_log: pd.Series) -> dict:
    w = (np.exp(weekly_log.dropna()) - 1.0)   # simple weekly returns
    sr = float(_annualized_sharpe(w.values))
    cpcv = run_cpcv(w, cost_per_period=0.0)
    pbo = compute_pbo(cpcv["path_sharpes"])
    boot = sharpe_bootstrap_ci(w, n_reps=10_000, block_length=6)
    dsr = deflated_sharpe_ratio(sr, n_trials=200, n_obs=len(w),
                                sharpe_std=float(cpcv["std_sharpe"]),
                                skewness=float(sps.skew(w.values)),
                                kurtosis=float(sps.kurtosis(w.values, fisher=False)))
    return {"sharpe": sr, "cpcv_mean": float(cpcv["mean_sharpe"]), "cpcv_std": float(cpcv["std_sharpe"]),
            "cpcv_pos": f"{cpcv['positive_paths']}/{cpcv['total_paths']}", "pbo": float(pbo["pbo"]),
            "boot_lower": float(boot["ci_lower"]), "boot_upper": float(boot["ci_upper"]),
            "dsr_p": float(dsr["p_value"]), "dsr_pass": bool(dsr["passed"])}


def _run(store: DataStore, symbols: list[str], label: str) -> dict:
    log.info("[%s] %d assets: building features + pipeline...", label, len(symbols))
    fs = FeatureStore(store=store, symbols=symbols, start=START, end=END)
    book_scores = _compute_books_parallel(fs)
    res = run_v4_pipeline(fs, symbols, book_scores_override=book_scores, **COMBINED_E2_BV26)
    gates = _gate_panel(res.weekly_returns)
    return {"n_universe": len(symbols), "n_traded": len(res.trading_symbols),
            "trading_symbols": list(res.trading_symbols), "gates": gates}


def main() -> None:
    store = DataStore(DB_PATH)
    base = _run(store, DEFAULT_SYMBOLS, "18-baseline")
    expanded = _run(store, DEFAULT_SYMBOLS + NEW, "25-expanded")
    store.close()

    kept_new = [s for s in NEW if s in expanded["trading_symbols"]]
    stats = {"new_candidates": NEW, "new_kept_by_causal_curation": kept_new,
             "baseline": base, "expanded": expanded}
    OUT.write_text(json.dumps(stats, indent=2, default=str))

    b, e = base["gates"], expanded["gates"]
    L = ["# PRISM — Universe Expansion Causal Test (18 vs 18+7)\n"]
    L.append(f"Added a-priori (by liquidity/history, NOT IC): {', '.join(NEW)}. Simple returns, identical "
             "config, causal IC curation decides which trade.\n")
    L.append(f"> **Causal curation kept {len(kept_new)}/7 of the new alts: "
             f"{', '.join(kept_new) if kept_new else 'NONE'}.** "
             f"Baseline traded {base['n_traded']}/{base['n_universe']}; expanded traded "
             f"{expanded['n_traded']}/{expanded['n_universe']}.\n")
    L.append("\n## Gate comparison\n")
    L.append("| gate | 18-asset | 18+7 | target |")
    L.append("|---|---|---|---|")
    L.append(f"| Realized Sharpe (wk) | {b['sharpe']:.3f} | {e['sharpe']:.3f} | — |")
    L.append(f"| CPCV mean Sharpe | {b['cpcv_mean']:.3f} | {e['cpcv_mean']:.3f} | — |")
    L.append(f"| CPCV path-Sharpe std | {b['cpcv_std']:.3f} | {e['cpcv_std']:.3f} | lower better |")
    L.append(f"| CPCV % positive | {b['cpcv_pos']} | {e['cpcv_pos']} | 15/15 |")
    L.append(f"| PBO | {b['pbo']:.3f} | {e['pbo']:.3f} | < 0.30 |")
    L.append(f"| Bootstrap CI lower | {b['boot_lower']:.3f} | {e['boot_lower']:.3f} | > 0.40 |")
    L.append(f"| DSR p-value | {b['dsr_p']:.3f} | {e['dsr_p']:.3f} | < 0.05 |")
    L.append("\n## Interpretation\n")
    L.append("_Filled by the researcher: did breadth help or dilute? Which new alts survived the causal "
             "IC screen, and did the gates move?_\n")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L))
    log.info("Report -> %s", REPORT)
    log.info("BASELINE 18: Sharpe %.3f, boot_lower %.3f, dsr_p %.3f | EXPANDED 25(traded %d): "
             "Sharpe %.3f, boot_lower %.3f, dsr_p %.3f | kept new: %s",
             b["sharpe"], b["boot_lower"], b["dsr_p"], expanded["n_traded"],
             e["sharpe"], e["boot_lower"], e["dsr_p"], kept_new)


if __name__ == "__main__":
    main()

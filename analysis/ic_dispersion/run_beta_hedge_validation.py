#!/usr/bin/env python
"""Pass-3 driver: causal market-beta hedge -> re-run the failing gates.

Hedges the realized daily strategy returns with a CAUSAL rolling beta, aggregates to weekly, and
compares CPCV / PBO / bootstrap-lower / DSR and per-regime Sharpe for unhedged vs hedged. Simple
returns throughout. Writes docs/research/ic_dispersion_pass3_report.md + beta_hedge_stats.json.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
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
from src.validation import beta_hedge as bh  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("beta_hedge")

START, END = "2019-11-01", "2026-06-13"
COMBINED_E2_BV26 = dict(
    base_vol_target=0.26,
    regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    max_rebal_interval_days=14, enable_cusum_gating=True,
    enable_daily_mode=True, enable_risk_manager=False,
)
OUTDIR = ROOT / "analysis" / "ic_dispersion"
FIGDIR = OUTDIR / "figures"
REPORT = ROOT / "docs" / "research" / "ic_dispersion_pass3_report.md"
N_TRIALS = 200  # documented DSR trial-count ceiling (CLAUDE.md)


def _weekly_simple(daily_simple: pd.Series) -> pd.Series:
    """Compound daily simple returns to weekly (W-FRI)."""
    return ((1.0 + daily_simple).resample("W-FRI").prod() - 1.0).dropna()


def _gate_panel(weekly: pd.Series) -> dict:
    w = weekly.dropna()
    sr = float(_annualized_sharpe(w.values))
    cpcv = run_cpcv(w, cost_per_period=0.0)
    pbo = compute_pbo(cpcv["path_sharpes"])
    boot = sharpe_bootstrap_ci(w, n_reps=10_000, block_length=6)
    dsr = deflated_sharpe_ratio(sr, n_trials=N_TRIALS, n_obs=len(w),
                                sharpe_std=float(cpcv["std_sharpe"]),
                                skewness=float(sps.skew(w.values)),
                                kurtosis=float(sps.kurtosis(w.values, fisher=False)))
    return {"sharpe": sr, "cpcv_mean": float(cpcv["mean_sharpe"]), "cpcv_std": float(cpcv["std_sharpe"]),
            "cpcv_pos": f"{cpcv['positive_paths']}/{cpcv['total_paths']}", "pbo": float(pbo["pbo"]),
            "boot_lower": float(boot["ci_lower"]), "boot_upper": float(boot["ci_upper"]),
            "dsr_p": float(dsr["p_value"]), "dsr_pass": bool(dsr["passed"]),
            "dsr_emax": float(dsr["expected_max_sharpe"])}


def _regime_sharpe(daily: pd.Series, rule_states: pd.Series, ppy: float = 365.0) -> dict:
    st = rule_states.copy()
    st.index = pd.to_datetime(st.index)
    st = st.reindex(daily.index).ffill()
    out = {}
    for c, name in {0: "trending", 1: "choppy", 2: "stress"}.items():
        seg = daily[st == c].dropna()
        sd = seg.std(ddof=1)
        out[name] = float(seg.mean() / sd * np.sqrt(ppy)) if sd > 1e-12 else float("nan")
    return out


def main() -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
    log.info("Computing book scores...")
    book_scores_raw = _compute_books_parallel(fs)
    log.info("Running v4 pipeline...")
    res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores_raw, **COMBINED_E2_BV26)

    log_panel = pd.DataFrame({s: fs.log_returns(s, 1) for s in DEFAULT_SYMBOLS})
    log_panel.index = pd.to_datetime(log_panel.index)
    simple_panel = np.exp(log_panel) - 1.0
    market = simple_panel.mean(axis=1).rename("MKT")          # EW market, daily simple
    rule_states = res.rule_states.copy()
    rule_states.index = pd.to_datetime(rule_states.index)

    _daily_log = (res.daily_returns if res.daily_returns is not None else res.weekly_returns).copy()
    _daily_log.index = pd.to_datetime(_daily_log.index)
    daily_unhedged = np.exp(_daily_log) - 1.0                 # simple daily strategy returns

    log.info("Computing causal beta...")
    beta = bh.causal_beta(daily_unhedged, market, window=90, min_obs=60, lag=1)
    daily_hedged = bh.apply_beta_hedge(daily_unhedged, market, beta)

    weekly_unhedged = _weekly_simple(daily_unhedged)
    weekly_hedged = _weekly_simple(daily_hedged)

    log.info("Computing gate panel for unhedged...")
    unhedged_gates = _gate_panel(weekly_unhedged)
    log.info("Unhedged: sharpe=%.3f cpcv_mean=%.3f cpcv_std=%.3f boot_lower=%.3f dsr_p=%.3f",
             unhedged_gates["sharpe"], unhedged_gates["cpcv_mean"], unhedged_gates["cpcv_std"],
             unhedged_gates["boot_lower"], unhedged_gates["dsr_p"])

    log.info("Computing gate panel for hedged...")
    hedged_gates = _gate_panel(weekly_hedged)
    log.info("Hedged: sharpe=%.3f cpcv_mean=%.3f cpcv_std=%.3f boot_lower=%.3f dsr_p=%.3f",
             hedged_gates["sharpe"], hedged_gates["cpcv_mean"], hedged_gates["cpcv_std"],
             hedged_gates["boot_lower"], hedged_gates["dsr_p"])

    stats = {
        "config": "combined_e2_bv26", "return_convention": "simple", "n_assets": len(DEFAULT_SYMBOLS),
        "beta": {"mean": float(beta.dropna().mean()), "std": float(beta.dropna().std()),
                 "min": float(beta.dropna().min()), "max": float(beta.dropna().max())},
        "unhedged": {"gates": unhedged_gates,
                     "regime_sharpe": _regime_sharpe(daily_unhedged, rule_states)},
        "hedged": {"gates": hedged_gates,
                   "regime_sharpe": _regime_sharpe(daily_hedged, rule_states)},
    }
    (OUTDIR / "beta_hedge_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    log.info("Wrote beta_hedge_stats.json")
    _figure(beta, rule_states)
    _report(stats)
    store.close()
    log.info("Report -> %s", REPORT)


def _figure(beta: pd.Series, rule_states: pd.Series) -> None:
    b = beta.dropna()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(b.index, b.values, lw=0.8, color="#1A56DB")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title("Causal rolling market beta (90d, lagged)")
    ax.set_ylabel("beta to MKT")
    fig.tight_layout()
    fig.savefig(FIGDIR / "causal_beta.png", dpi=120)
    plt.close(fig)
    log.info("Wrote figures/causal_beta.png")


def _report(stats: dict) -> None:
    u, h = stats["unhedged"], stats["hedged"]
    L = ["# PRISM — Causal Beta-Hedge Validation (Pass 3)\n"]
    L.append(f"Config `{stats['config']}`, {stats['n_assets']} assets, SIMPLE returns. Causal rolling "
             "market beta (90d window, 1-period lag).\n")
    L.append(f"> Causal β: mean {stats['beta']['mean']:.3f}, range [{stats['beta']['min']:.2f}, "
             f"{stats['beta']['max']:.2f}]. The hedge uses only past data; this is the tradeable test of the "
             "Pass-2 idealization. **Hedge trading cost is not modeled** (a short-market crypto hedge largely "
             "self-funds via received funding); full cost modeling is follow-up.\n")

    L.append("\n## Gate comparison — unhedged vs causally hedged\n")
    L.append("| gate | unhedged | hedged | target |")
    L.append("|---|---|---|---|")
    L.append(f"| Realized Sharpe (wk) | {u['gates']['sharpe']:.3f} | {h['gates']['sharpe']:.3f} | — |")
    L.append(f"| CPCV mean Sharpe | {u['gates']['cpcv_mean']:.3f} | {h['gates']['cpcv_mean']:.3f} | — |")
    L.append(f"| **CPCV path-Sharpe std** | {u['gates']['cpcv_std']:.3f} | {h['gates']['cpcv_std']:.3f} | lower is better |")
    L.append(f"| CPCV % positive | {u['gates']['cpcv_pos']} | {h['gates']['cpcv_pos']} | 15/15 |")
    L.append(f"| PBO | {u['gates']['pbo']:.3f} | {h['gates']['pbo']:.3f} | < 0.30 |")
    L.append(f"| **Bootstrap CI lower** | {u['gates']['boot_lower']:.3f} | {h['gates']['boot_lower']:.3f} | > 0.40 |")
    L.append(f"| **DSR p-value** | {u['gates']['dsr_p']:.3f} | {h['gates']['dsr_p']:.3f} | < 0.05 |")

    L.append("\n## Per-regime Sharpe (daily) — does the hedge remove the stress drag?\n")
    L.append("| regime | unhedged | hedged |")
    L.append("|---|---|---|")
    for r in ("trending", "choppy", "stress"):
        L.append(f"| {r} | {u['regime_sharpe'][r]:.2f} | {h['regime_sharpe'][r]:.2f} |")

    L.append("\n![causal beta](../../analysis/ic_dispersion/figures/causal_beta.png)")
    L.append("\n## Interpretation\n")
    L.append("_Filled by the researcher: did the causal hedge move bootstrap-lower / DSR (via a lower CPCV "
             "path-Sharpe std)? How much of the Pass-2 idealized benefit survived causality?_\n")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L))
    log.info("Wrote %s", REPORT)


if __name__ == "__main__":
    main()

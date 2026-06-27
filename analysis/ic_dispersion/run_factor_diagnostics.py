#!/usr/bin/env python
"""Pass-2 driver: factor/idiosyncratic decomposition of PRISM.

Runs the v5 backtest once, builds the crypto factor model, attributes strategy returns to the
market factor overall and PER REGIME (the decisive conditional-beta test), and recomputes the
books' cross-sectional IC on idiosyncratic (market-residualized) returns. Writes
docs/research/ic_dispersion_pass2_report.md + analysis/ic_dispersion/{factor_stats.json,figures}.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel  # noqa: E402
from src.validation.cpcv import _annualized_sharpe  # noqa: E402
from src.validation import factor_model as fmod  # noqa: E402
from src.validation import ic_diagnostics as icd  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("factor_diag")

START, END = "2019-11-01", "2026-06-13"
COMBINED_E2_BV26 = dict(
    base_vol_target=0.26,
    regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    max_rebal_interval_days=14, enable_cusum_gating=True,
    enable_daily_mode=True, enable_risk_manager=False,
    cost_drift_correction=True,  # WS-A 2026-06: buy-and-hold convention (deck headline)
    enable_fitted_authority=True, authority_shrinkage=0.85,  # WS-B: regularized fitted regime authority (deployed)
)
OUTDIR = ROOT / "analysis" / "ic_dispersion"
FIGDIR = OUTDIR / "figures"
REPORT = ROOT / "docs" / "research" / "ic_dispersion_pass2_report.md"


def _norm(df):
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    return df


def main() -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
    book_scores_raw = _compute_books_parallel(fs)
    res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores_raw, **COMBINED_E2_BV26)

    # Pipeline accrues LOG returns; convert to SIMPLE (exp(log)-1) for all factor/level metrics
    # (deck arithmetic convention). Cross-sectional IC is rank-invariant to this choice.
    log_panel = pd.DataFrame({s: fs.log_returns(s, 1) for s in DEFAULT_SYMBOLS})
    log_panel.index = pd.to_datetime(log_panel.index)
    returns_panel = np.exp(log_panel) - 1.0
    book_scores = {b: _norm(s) for b, s in res.book_scores.items()}
    rule_states = res.rule_states.copy(); rule_states.index = pd.to_datetime(rule_states.index)
    _daily_log = (res.daily_returns if res.daily_returns is not None else res.weekly_returns).copy()
    _daily_log.index = pd.to_datetime(_daily_log.index)
    daily_returns = np.exp(_daily_log) - 1.0

    stats: dict = {"config": "combined_e2_bv26", "period": [START, END],
                   "return_convention": "simple (exp(log)-1); IC rank-invariant",
                   "n_assets": len(DEFAULT_SYMBOLS)}

    # --- factor model (PCA, descriptive structure) ---
    log.info("building PCA factor model...")
    fm = fmod.build_factor_model(returns_panel, n_factors=3)
    stats["pca"] = {
        "window": list(fm.window),
        "explained_variance_ratio": [float(x) for x in fm.explained_variance_ratio],
        "pc1_loadings": {a: float(v) for a, v in fm.loadings["PC1"].items()},
        "pc1_all_positive": bool((fm.loadings["PC1"] > 0).all()),
    }

    # --- market factor (EW, full period) + overall attribution ---
    market = fmod.market_factor(returns_panel)
    stats["overall_attribution"] = fmod.factor_attribution(daily_returns, market)

    # --- DECISIVE: per-regime market-beta attribution ---
    log.info("per-regime market-beta attribution...")
    stats["by_regime"] = fmod.attribution_by_regime(daily_returns, market, rule_states)

    # --- idiosyncratic IC: book cross-sectional IC on market-residualized returns ---
    # IC is rank-based: use the LOG panel so forward_returns' sum == cumulative log return (correct),
    # matching Pass 1. (Summing simple daily returns would be the wrong cumulative measure.)
    log.info("idiosyncratic cross-sectional IC (log panel; cumulative-correct)...")
    log_market = fmod.market_factor(log_panel)
    resid_log = fmod.residualize_panel(log_panel, log_market.to_frame())
    idio_ic = {}
    for book, scores in book_scores.items():
        h = icd.BOOK_HORIZONS[book]
        raw = icd.cross_sectional_ic(scores, icd.forward_returns(log_panel, h))
        ido = icd.cross_sectional_ic(scores, icd.forward_returns(resid_log, h))
        idio_ic[book] = {"raw_mean_ic": float(raw.mean()), "idio_mean_ic": float(ido.mean()),
                         "delta": float(ido.mean() - raw.mean())}
    stats["idiosyncratic_ic"] = idio_ic

    (OUTDIR / "factor_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    _figures(stats)
    _report(stats)
    store.close()
    log.info("Report -> %s", REPORT)


def _figures(stats: dict) -> None:
    br = stats["by_regime"]
    regimes = ["trending", "choppy", "stress"]
    betas = [br[r].get("betas", {}).get("MKT", float("nan")) for r in regimes]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(regimes, betas, color=["#2c7", "#79c", "#c55"])
    ax.axhline(0, color="k", lw=0.8); ax.set_title("Strategy market-beta by regime"); ax.set_ylabel("beta to MKT")
    fig.tight_layout(); fig.savefig(FIGDIR / "beta_by_regime.png", dpi=120); plt.close(fig)


def _report(stats: dict) -> None:
    L = ["# PRISM — Factor / Idiosyncratic Decomposition (Pass 2)\n"]
    L.append(f"Config `{stats['config']}`, window {stats['period'][0]}..{stats['period'][1]}, "
             f"{stats.get('n_assets', 18)} assets, SIMPLE returns.\n")
    L.append("> DESCRIPTIVE / in-sample. Return-level metrics use simple returns (exp(log)-1); "
             "cross-sectional IC is rank-invariant. The PCA model uses the common-history window "
             f"{stats['pca']['window']}; the market-beta attribution uses the full-period "
             "equal-weight market factor.\n")

    p = stats["pca"]
    L.append("\n## 1. PCA factor structure\n")
    L.append(f"- explained variance ratio: {[round(x, 3) for x in p['explained_variance_ratio']]}")
    L.append(f"- PC1 loadings all positive (market factor): {p['pc1_all_positive']}")

    o = stats["overall_attribution"]
    L.append("\n## 2. Overall market attribution\n")
    if "error" not in o:
        L.append(f"- market beta {o['betas']['MKT']:.3f} (NW t {o['beta_tstats_nw']['MKT']:.2f}), "
                 f"factor R^2 {o['factor_r2']:.3f}")
        L.append(f"- total Sharpe {o['total_sharpe']:.2f} vs idiosyncratic Sharpe {o['idio_sharpe']:.2f}")

    L.append("\n## 3. Market-beta by regime (the decisive test)\n")
    L.append("| regime | market beta | NW t | factor R^2 | total Sharpe | idio Sharpe | n |")
    L.append("|---|---|---|---|---|---|---|")
    for r, a in stats["by_regime"].items():
        if "error" in a:
            L.append(f"| {r} | n/a | n/a | n/a | n/a | n/a | {a.get('n', 0)} |"); continue
        L.append(f"| {r} | {a['betas']['MKT']:.3f} | {a['beta_tstats_nw']['MKT']:.2f} | "
                 f"{a['factor_r2']:.3f} | {a['total_sharpe']:.2f} | {a['idio_sharpe']:.2f} | {a['n']} |")

    L.append("\n## 4. Idiosyncratic cross-sectional IC (market stripped)\n")
    L.append("| book | raw mean IC | idiosyncratic mean IC | delta |")
    L.append("|---|---|---|---|")
    for b, d in stats["idiosyncratic_ic"].items():
        L.append(f"| {b} | {d['raw_mean_ic']:.4f} | {d['idio_mean_ic']:.4f} | {d['delta']:+.4f} |")

    L.append("\n![beta by regime](../../analysis/ic_dispersion/figures/beta_by_regime.png)")
    L.append("\n## Interpretation\n")
    L.append("_Filled by the researcher: is the stress loss a conditional market beta (→ factor-"
             "neutralize in stress), or idiosyncratic (→ different lever)? Does stripping the market "
             "change the books' cross-sectional IC?_\n")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L))


if __name__ == "__main__":
    main()

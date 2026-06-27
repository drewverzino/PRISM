#!/usr/bin/env python
"""Driver: run the v5 default backtest once and emit the IC/ICIR + dispersion report.

Non-invasive: reads PipelineResult, computes the Pass-1 battery, writes
docs/research/ic_dispersion_report.md + analysis/ic_dispersion/{stats.json,figures/*.png}.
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
from src.validation import ic_diagnostics as icd  # noqa: E402
from src.validation import dispersion as disp  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("ic_dispersion")

START, END = "2019-11-01", "2026-06-13"
COMBINED_E2_BV26 = dict(
    base_vol_target=0.26,
    regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    max_rebal_interval_days=14, enable_cusum_gating=True,
    enable_daily_mode=True, enable_risk_manager=False,
)
OUTDIR = ROOT / "analysis" / "ic_dispersion"
FIGDIR = OUTDIR / "figures"
REPORT = ROOT / "docs" / "research" / "ic_dispersion_report.md"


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

    book_scores = {b: _norm(s) for b, s in res.book_scores.items()}
    returns_panel = pd.DataFrame({s: fs.log_returns(s, 1) for s in DEFAULT_SYMBOLS})
    returns_panel.index = pd.to_datetime(returns_panel.index)
    rule_states = res.rule_states.copy(); rule_states.index = pd.to_datetime(rule_states.index)
    net_forecast = _norm(res.net_forecast)
    daily_weights = _norm(res.daily_weights) if res.daily_weights is not None else pd.DataFrame()
    # The pipeline accrues LOG returns. Convert to SIMPLE returns (exp(log)-1) for all return-LEVEL
    # metrics (Sharpe, PnL, MCTR, OLS battery), matching the deck's arithmetic convention and Alexei's
    # roi = P_t/P_{t-1} - 1. IC/ICIR is rank-invariant (exp is monotonic) and stays on the log panel.
    simple_panel = np.exp(returns_panel) - 1.0
    _daily_log = (res.daily_returns if res.daily_returns is not None else res.weekly_returns).copy()
    _daily_log.index = pd.to_datetime(_daily_log.index)
    daily_returns = np.exp(_daily_log) - 1.0
    weekly = np.exp(res.weekly_returns.dropna()) - 1.0

    stats: dict = {"config": "combined_e2_bv26", "period": [START, END],
                   "return_convention": "simple (exp(log)-1) for level metrics; IC rank-invariant",
                   "trading_symbols": list(res.trading_symbols), "n_assets": len(res.trading_symbols),
                   "realized_arith_sharpe": float(_annualized_sharpe(weekly.values))}

    log.info("signal-level IC battery (log panel; rank-invariant to return convention)...")
    battery = icd.book_ic_battery(book_scores, returns_panel, rule_states)
    stats["book_ic"] = {b: {"icir": v["icir"],
                            "by_regime": v["by_regime"].to_dict(orient="index"),
                            "by_year": v["by_year"].to_dict(orient="index"),
                            "decay": {int(k): float(x) for k, x in v["decay"].items()},
                            "per_asset": v["per_asset"].to_dict(orient="index")}
                        for b, v in battery.items()}

    combined_ic = float(np.nanmean([battery[b]["icir"]["mean_ic"] for b in battery]))
    stats["transfer_coefficient"] = disp.transfer_coefficient(
        ic=combined_ic, n_assets=len(res.trading_symbols), rebalances_per_year=52.0,
        realized_ir=stats["realized_arith_sharpe"])

    if not daily_weights.empty:
        last_w = daily_weights.iloc[-1].dropna()
        assets = [a for a in last_w.index if a in simple_panel.columns]
        if len(assets) >= 2:
            cov = disp._ledoit_wolf_cov(simple_panel, assets, lookback=63)
            stats["mctr_latest"] = disp.risk_contributions(last_w[assets], cov).to_dict(orient="index")

    log.info("path-Sharpe regime decomposition...")
    stats["path_sharpe_regime"] = disp.path_sharpe_regime_decomp(weekly, rule_states)
    log.info("PnL decomposition...")
    stats["pnl"] = disp.pnl_decomposition(daily_returns, res.turnover_per_rebal, rule_states)
    log.info("forecast->return OLS battery...")
    stats["forecast_regression"] = disp.forecast_return_regression(net_forecast, simple_panel, horizon=7)

    (OUTDIR / "stats.json").write_text(json.dumps(stats, indent=2, default=str))
    _render_figures(battery, stats)
    _write_report(stats)
    store.close()
    log.info("Report -> %s", REPORT)


def _render_figures(battery: dict, stats: dict) -> None:
    # per-book ICIR (annualized) bar
    fig, ax = plt.subplots(figsize=(6, 3.5))
    books = list(battery)
    ax.bar(books, [battery[b]["icir"]["icir_ann"] for b in books])
    ax.set_title("Per-book ICIR (annualized)"); ax.set_ylabel("ICIR")
    fig.tight_layout(); fig.savefig(FIGDIR / "icir_per_book.png", dpi=120); plt.close(fig)

    # IC-by-regime heatmap (mean IC)
    regimes = ["trending", "choppy", "stress"]
    M = np.array([[battery[b]["by_regime"].loc[r, "mean_ic"] if r in battery[b]["by_regime"].index
                   else np.nan for r in regimes] for b in books], dtype=float)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    im = ax.imshow(M, aspect="auto", cmap="RdBu", vmin=-0.15, vmax=0.15)
    ax.set_xticks(range(len(regimes)), regimes); ax.set_yticks(range(len(books)), books)
    ax.set_title("Mean IC by book x regime"); fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(FIGDIR / "ic_by_regime.png", dpi=120); plt.close(fig)

    # path-Sharpe vs stress share scatter
    psr = stats.get("path_sharpe_regime", {})
    if "regime_shares" in psr:
        shares = np.array(psr["regime_shares"]); ps = np.array(psr["path_sharpes"])
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.scatter(shares[:, 2], ps)
        ax.set_xlabel("stress share of path"); ax.set_ylabel("path Sharpe")
        ax.set_title(f"CPCV path Sharpe vs stress share (R2={psr.get('r2', float('nan')):.2f})")
        fig.tight_layout(); fig.savefig(FIGDIR / "path_sharpe_vs_regime.png", dpi=120); plt.close(fig)


def _write_report(stats: dict) -> None:
    L = []
    L.append("# PRISM — IC / ICIR + Dispersion Report (Pass 1)\n")
    L.append(f"Config `{stats['config']}`, window {stats['period'][0]}..{stats['period'][1]}, "
             f"{stats.get('n_assets', len(stats['trading_symbols']))} traded assets; realized arith Sharpe "
             f"{stats['realized_arith_sharpe']:.3f}.\n")
    L.append(f"> Return convention: {stats.get('return_convention', 'simple')}. "
             "All return-level metrics (Sharpe, PnL, MCTR, OLS battery, path-Sharpe) use SIMPLE returns; "
             "IC/ICIR is rank-invariant. Universe: all 18 assets.\n")
    L.append("> All statistics are DESCRIPTIVE. Any selection/pruning decision they motivate "
             "must be re-validated causally before it affects trading.\n")

    L.append("\n## 1. Per-book ICIR (consistency)\n")
    L.append("| book | mean IC | std IC | ICIR(ann) | NW t | hit rate | n |")
    L.append("|---|---|---|---|---|---|---|")
    for b, v in stats["book_ic"].items():
        s = v["icir"]
        L.append(f"| {b} | {s['mean_ic']:.4f} | {s['std_ic']:.4f} | {s['icir_ann']:.3f} | "
                 f"{s['nw_tstat']:.2f} | {s['hit_rate']:.2f} | {s['n']} |")

    L.append("\n## 2. IC by regime (dispersion localizer)\n")
    for b, v in stats["book_ic"].items():
        L.append(f"\n**{b}**\n")
        L.append("| regime | mean IC | ICIR | NW t | n |")
        L.append("|---|---|---|---|---|")
        for r, row in v["by_regime"].items():
            L.append(f"| {r} | {row['mean_ic']:.4f} | {row['icir']:.3f} | "
                     f"{row['nw_tstat']:.2f} | {int(row['n']) if row['n']==row['n'] else 0} |")

    L.append("\n## 3. IC by year\n")
    for b, v in stats["book_ic"].items():
        L.append(f"\n**{b}**: " + ", ".join(
            f"{yr}={row['mean_ic']:.3f}" for yr, row in v["by_year"].items()))

    L.append("\n\n## 4. Path-Sharpe variance vs regime composition\n")
    psr = stats["path_sharpe_regime"]
    L.append(f"- path-Sharpe mean {psr.get('mean_path_sharpe', float('nan')):.3f}, "
             f"std {psr.get('std_path_sharpe', float('nan')):.3f} over {psr.get('n_paths', 0)} paths")
    L.append(f"- regime-mix R^2 = {psr.get('r2', float('nan')):.3f} "
             f"(trending coef {psr.get('coef_trending_share', float('nan')):.2f}, "
             f"stress coef {psr.get('coef_stress_share', float('nan')):.2f})")

    L.append("\n## 5. Transfer coefficient (signal vs construction)\n")
    tc = stats["transfer_coefficient"]
    L.append(f"combined IC {tc['ic']:.4f}, realized IR {tc['realized_ir']:.3f}\n")
    L.append("| avg corr | breadth | theoretical IR | transfer coef |")
    L.append("|---|---|---|---|")
    for k, row in tc["by_corr"].items():
        L.append(f"| {k} | {row['breadth']:.0f} | {row['ir_theoretical']:.3f} | {row['transfer_coef']:.3f} |")

    L.append("\n## 6. OLS forecast->return battery (Alexei)\n")
    fr = stats["forecast_regression"]
    if "error" not in fr:
        L.append(f"- R^2 {fr['r2']:.4f}, beta {fr['beta']:.4f} (NW t {fr['t_beta_nw']:.2f}), n {fr['n']}")
        L.append(f"- rolling-beta std {fr['rolling_beta_std']:.4f} (coefficient stability)")
        L.append(f"- Jarque-Bera p {fr['jarque_bera_p']:.3g} (normality); "
                 f"Breusch-Pagan p {fr['breusch_pagan_p']:.3g} (homoscedasticity); "
                 f"Ljung-Box p {fr['ljung_box_p']:.3g}, Durbin-Watson {fr['durbin_watson']:.2f} (serial corr)")

    L.append("\n## 7. PnL decomposition\n")
    p = stats["pnl"]
    L.append(f"- win rate {p['win_rate']:.3f}, avg win {p['avg_win']:.4f}, avg loss {p['avg_loss']:.4f}, "
             f"profit factor {p['profit_factor']:.2f}")
    L.append(f"- annualized turnover {p['annualized_turnover']:.2f}, implied hold {p['implied_hold_days']:.0f}d")
    L.append("- per regime: " + ", ".join(
        f"{r}: Sharpe {d['ann_sharpe']:.2f} (n={d['n']})" for r, d in p["per_regime"].items()))

    L.append("\n## Figures\n")
    L.append("![ICIR](../../analysis/ic_dispersion/figures/icir_per_book.png)")
    L.append("![IC by regime](../../analysis/ic_dispersion/figures/ic_by_regime.png)")
    L.append("![Path Sharpe vs regime](../../analysis/ic_dispersion/figures/path_sharpe_vs_regime.png)")

    L.append("\n## Implied next intervention\n")
    L.append("_To be filled by the researcher after reading the tables above: name the single "
             "most promising, causally-testable lever (or state honestly that none is clean)._\n")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Reproduce PRISM final-config results and dump chart-ready series.

Outputs (docs/presentation/data/):
  is_backtest.json      — causal IS run: metrics + daily NAV/returns/posterior/weights
  leak_ablation.json    — causal vs static full-period IC (the S32 leak) Sharpe pair
  validation_gates.json — CPCV paths, PBO, bootstrap CI on the causal weekly returns
  wfcv_18asset.json     — walk-forward CV, 18 assets, folds testing 2022..2025
  wfcv_10asset.json     — walk-forward CV, 10 assets, folds testing 2022..2024 (S32 repro)
  benchmarks.json       — BTC buy-and-hold daily NAV over the IS period

Config: combined_e2_bv26 (v5 default — see CLAUDE.md / morning_report_s30).
Every number in the deck must trace back to a file written by this script.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS, PHASE1_SYMBOLS  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel  # noqa: E402
from src.portfolio.combiner import compute_book_ic_weights  # noqa: E402
from src.validation.cpcv import run_cpcv  # noqa: E402
from src.validation.pbo import compute_pbo  # noqa: E402
from src.validation.bootstrap_ci import sharpe_bootstrap_ci  # noqa: E402
from src.validation.walk_forward import (  # noqa: E402
    run_walk_forward_cv,
    format_wfcv_report,
    _annualized_sharpe,
    _annualized_cagr,
    _max_drawdown,
)
from src.validation.benchmarks import compute_active_metrics  # noqa: E402

# REPORTING CONVENTION (2026-06-25): every Sharpe / return statistic in the deck is
# reported on ARITHMETIC (simple) returns — mean/std·√52 on exp(r_log)-1 — per Alexei's
# buy-side ROI preference. CAGR stays geometric (exp(Σ log / yrs)-1); max drawdown is
# reported in price space (exp(log-DD)-1). Switching from log: PRISM Sharpe 0.85→0.95,
# BTC 0.56→0.86 (the lift ≈ ½·annualized-vol, so the higher-vol BTC rises more).

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("dump_results")

OUT = ROOT / "docs" / "presentation" / "data"
OUT.mkdir(parents=True, exist_ok=True)

START = "2019-11-01"
END = "2026-06-26"  # $1MM refresh 2026-06-28: match the cost-revalidation window (n=332, last W-FRI 2026-06-14)

# $1MM REALISTIC-SPEC HEADLINE CONFIG (2026-06-28 refresh).
# Books (TF/CT/FC) + Carver inverse-vol sizer + advanced EMPIRICAL size-aware transaction
# cost model @ $1MM NAV + regime-conditional CUSUM cadence + no-trade band. Idle-cash yield
# is a separate reporting overlay applied downstream (NOT in this P&L). All remaining keys
# equal the run_v4_pipeline defaults (verified), so this reproduces the verified production
# headline: strategy Sharpe 0.743 / total-economic 0.95, CAGR 19.2%, MaxDD -23.6%, n=332.
# NOTE: enable_fitted_authority + cost_drift_correction (the prior "deployed" WS-A/WS-B
# toggles) are DROPPED — at $1MM the fitted/ICIR "regime optimization" arm LOSES OOS
# (IS 0.60, WFCV -0.22); the locked first-principles routing wins. See the regime-opt ablation.
COMBINED_E2_BV26: dict = {
    "base_vol_target": 0.26,
    "regime_conditional_cusum": {"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    "max_rebal_interval_days": 14,
    "enable_cusum_gating": True,
    "enable_daily_mode": True,
    "enable_risk_manager": False,
    "cost_model": "empirical", "cost_nav": 1_000_000, "participation_cap": 0.10,
}

WFCV_FOLDS_18 = [
    ("2020-01-01", "2021-12-31", "2022-01-01", "2022-12-31"),
    ("2020-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
    ("2020-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
    ("2020-01-01", "2024-12-31", "2025-01-01", "2025-12-31"),
    # partial-year fold (user-approved 2026-06-12): ~23 weekly OOS obs — label as
    # PARTIAL wherever displayed; never average into full-year fold stats unlabeled
    ("2020-01-01", "2025-12-31", "2026-01-01", END),
]
WFCV_FOLDS_10 = WFCV_FOLDS_18[:3]


def series_to_dict(s: pd.Series) -> dict[str, float]:
    return {str(pd.Timestamp(k).date()): float(v) for k, v in s.dropna().items()}


def to_simple(weekly_log: pd.Series) -> pd.Series:
    """Log → arithmetic (simple) returns: exp(r)-1. See the convention note at the top."""
    return np.expm1(weekly_log.dropna())


def metrics_block(weekly: pd.Series, daily: pd.Series | None) -> dict:
    """Metrics on the deck's arithmetic convention.

    `weekly`/`daily` are LOG returns (pipeline-native). Sharpe and realized vol are
    computed on simple returns; CAGR stays geometric (needs the log series); max
    drawdown is reported in price space (exp of the log-cumsum drawdown).
    """
    weekly = weekly.dropna()
    weekly_s = to_simple(weekly)
    out = {
        "sharpe_weekly_ann": float(_annualized_sharpe(weekly_s)),   # arithmetic
        "cagr": float(_annualized_cagr(weekly)),                    # geometric (log input)
        "realized_vol_ann": float(weekly_s.std() * np.sqrt(52)),    # arithmetic vol
        "n_weekly_obs": int(len(weekly)),
        "period_start": str(pd.Timestamp(weekly.index.min()).date()),
        "period_end": str(pd.Timestamp(weekly.index.max()).date()),
    }
    dd_src = daily if daily is not None and len(daily) else weekly
    out["max_drawdown"] = float(np.expm1(_max_drawdown(dd_src)))     # price-space
    if out["max_drawdown"] != 0:
        out["calmar"] = float(out["cagr"] / abs(out["max_drawdown"]))
    return out


def serialize_fold(f, btc_wk_s: pd.Series | None = None,
                   spy_wk_s: pd.Series | None = None) -> dict:
    """Serialize a fold on the arithmetic convention.

    Strategy fold Sharpe is recomputed on simple returns from the OOS series; the
    benchmark fold Sharpes and CAPM active metrics (Jensen alpha, beta, capture) are
    recomputed on simple by running compute_active_metrics against the simple
    benchmark weekly series (btc_wk_s/spy_wk_s, both W-SUN simple) sliced to the
    fold's test window. Falls back to the stored log values if a benchmark slice is
    too short. No production code is changed.
    """
    oos_log = f.oos_return_series.dropna()
    oos_s = to_simple(oos_log)
    dd_price = float(np.expm1(_max_drawdown(oos_log)))
    d = {
        "fold_id": f.fold_id,
        "train": [f.train_start, f.train_end],
        "test": [f.test_start, f.test_end],
        "oos_sharpe": float(_annualized_sharpe(oos_s)),       # arithmetic
        "oos_cagr": f.oos_cagr,                               # geometric (unchanged)
        "oos_max_dd": dd_price,                               # price-space
        "oos_sortino": f.oos_sortino,
        "oos_calmar": float(f.oos_cagr / abs(dd_price)) if dd_price else f.oos_calmar,
        "oos_hit_rate": f.oos_hit_rate,
        "n_weekly_obs": int(len(oos_log)),
        "btc_bh_cagr": f.btc_bh_cagr,
        "spy_bh_cagr": f.spy_bh_cagr,
        "oos_weekly_returns": series_to_dict(f.oos_return_series),
    }
    bt = (btc_wk_s.loc[f.test_start:f.test_end].dropna()
          if btc_wk_s is not None else pd.Series(dtype=float))
    sp = (spy_wk_s.loc[f.test_start:f.test_end].dropna()
          if spy_wk_s is not None else pd.Series(dtype=float))
    d["btc_bh_sharpe"] = float(_annualized_sharpe(bt)) if len(bt) > 2 else f.btc_bh_sharpe
    d["spy_bh_sharpe"] = float(_annualized_sharpe(sp)) if len(sp) > 2 else f.spy_bh_sharpe
    d["btc_active_metrics"] = (compute_active_metrics(oos_s, bt, "BTC")
                               if len(bt) > 4 else f.btc_active_metrics)
    d["spy_active_metrics"] = (compute_active_metrics(oos_s, sp, "SPY")
                               if len(sp) > 4 else f.spy_active_metrics)
    return d


def _agg_simple(wf) -> dict:
    """Aggregate WFCV stats on the arithmetic convention (recomputed from fold series)."""
    fold_s = [_annualized_sharpe(to_simple(f.oos_return_series.dropna()))
              for f in wf.fold_results]
    concat_log = pd.concat([f.oos_return_series.dropna() for f in wf.fold_results])
    return {
        "sharpe": float(_annualized_sharpe(to_simple(concat_log))),
        "cagr": wf.aggregate_cagr,
        "max_dd": float(np.expm1(_max_drawdown(concat_log))),
        "mean_fold_sharpe": float(np.mean(fold_s)),
        "min_fold_sharpe": float(np.min(fold_s)),
        "pct_folds_positive": float(np.mean([s > 0 for s in fold_s])),
    }


def main() -> None:
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
    log.info("Universe (%d): %s", len(DEFAULT_SYMBOLS), DEFAULT_SYMBOLS)

    # ---- book scores computed once, reused by causal + leaked runs --------
    log.info("Computing book scores once (shared by causal/leaked runs)...")
    book_scores = _compute_books_parallel(fs)

    # ---- 1. Causal IS run (final config) ----------------------------------
    log.info("IS run 1/2: causal expanding-window IC (final config)...")
    causal = run_v4_pipeline(fs, DEFAULT_SYMBOLS,
                             book_scores_override=book_scores,
                             **COMBINED_E2_BV26)
    is_metrics = metrics_block(causal.weekly_returns, causal.daily_returns)
    is_payload = {
        "config": "combined_e2_bv26 (causal IC, S32 default)",
        "symbols": DEFAULT_SYMBOLS,
        "trading_symbols": causal.trading_symbols,
        "metrics": is_metrics,
        "n_rebalances": len(causal.rebal_dates),
        "daily_nav": series_to_dict(causal.daily_nav),
        "daily_returns": series_to_dict(causal.daily_returns),
        "weekly_returns": series_to_dict(causal.weekly_returns),
        "dominant_regime": series_to_dict(causal.rule_states.astype(float)),
        "blended_posterior": {c: series_to_dict(causal.blended_posterior[c])
                              for c in causal.blended_posterior.columns},
        "rebal_dates": [str(pd.Timestamp(d).date()) for d in causal.rebal_dates],
    }
    if causal.daily_weights is not None:
        gross = causal.daily_weights.abs().sum(axis=1)
        net = causal.daily_weights.sum(axis=1)
        is_payload["gross_leverage"] = series_to_dict(gross)
        is_payload["net_exposure"] = series_to_dict(net)
        # turnover: authoritative pipeline emission (turnover_per_rebal == the
        # transaction-cost Δw basis; daily MTM drift is never a trade)
        assert causal.turnover_per_rebal is not None, "pipeline returned no turnover_per_rebal"
        traded = causal.turnover_per_rebal.copy()
        traded.index = pd.to_datetime(traded.index).normalize()
        assert len(traded) > 0, "no rebalances in turnover_per_rebal"
        years = max(len(causal.daily_weights) / 365.0, 1e-9)
        is_payload["annual_turnover"] = float(traded.sum() / years)
    (OUT / "is_backtest.json").write_text(json.dumps(is_payload))
    log.info("IS causal: %s", is_metrics)

    # ---- 2. Leaked IS run (static full-period IC — the S32 bug) ----------
    log.info("IS run 2/2: static full-period IC (reproduces the leak)...")
    returns_panel = pd.DataFrame({s: fs.log_returns(s, 1) for s in DEFAULT_SYMBOLS})
    static_ic = compute_book_ic_weights(book_scores, returns_panel,
                                        ic_horizon=7, min_obs=30)
    leaked = run_v4_pipeline(fs, DEFAULT_SYMBOLS,
                             book_scores_override=book_scores,
                             ic_weights_override=static_ic,
                             **COMBINED_E2_BV26)
    leak_metrics = metrics_block(leaked.weekly_returns, leaked.daily_returns)
    leak_payload = {
        "causal": is_metrics,
        "leaked": leak_metrics,
        "sharpe_inflation_pct": (
            (leak_metrics["sharpe_weekly_ann"] / is_metrics["sharpe_weekly_ann"]) - 1.0
            if is_metrics["sharpe_weekly_ann"] else None),
        "note": ("'leaked' uses compute_book_ic_weights over the full sample — "
                 "the pre-S32 default that knew at t=0 which books would work. "
                 "'causal' is the S32 fix: expanding-window IC, monthly refit."),
    }
    (OUT / "leak_ablation.json").write_text(json.dumps(leak_payload, indent=2))
    log.info("Leak ablation: causal=%.4f leaked=%.4f",
             is_metrics["sharpe_weekly_ann"], leak_metrics["sharpe_weekly_ann"])

    # ---- 3. Validation gates on causal weekly returns ---------------------
    log.info("CPCV (N=6, k=2)...")
    causal_weekly_simple = to_simple(causal.weekly_returns)  # arithmetic convention
    cpcv = run_cpcv(causal_weekly_simple, cost_per_period=0.0)
    pbo = compute_pbo(cpcv["path_sharpes"])
    log.info("Bootstrap CI (10k reps, block=6)...")
    boot = sharpe_bootstrap_ci(causal_weekly_simple, n_reps=10_000, block_length=6)
    gates = {
        "cpcv": {k: (list(map(float, v)) if isinstance(v, (list, np.ndarray)) else
                     (float(v) if isinstance(v, (int, float, np.floating)) else v))
                 for k, v in cpcv.items()},
        "pbo": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                for k, v in pbo.items()},
        "bootstrap": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                      for k, v in boot.items()},
    }
    (OUT / "validation_gates.json").write_text(json.dumps(gates, indent=2, default=str))
    log.info("CPCV mean=%.3f pos=%s/%s  PBO=%.3f  CI=[%.3f, %.3f]",
             cpcv["mean_sharpe"], cpcv["positive_paths"], cpcv["total_paths"],
             pbo["pbo"], boot["ci_lower"], boot["ci_upper"])

    # ---- 3b. Cost vs CAPACITY: net Sharpe as a function of AUM --------------
    # The empirical model's market impact scales with order size (Q = cost_nav*|Δw|),
    # so net performance DECREASES with AUM. We sweep cost_nav across scales + a
    # frictionless (gross) reference. This replaces the old flat-bps multiplier sweep
    # (orthogonal to the empirical model). The $1MM cell IS the headline (== is_metrics).
    # Wrapped: a sweep failure must NOT block the downstream benchmarks + WFCV.
    try:
        _base_kw = {k: v for k, v in COMBINED_E2_BV26.items()
                    if k not in ("cost_model", "cost_nav", "participation_cap")}
        capacity_sweep: dict = {}
        log.info("Capacity sweep: gross (frictionless)...")
        res_g = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores,
                                cost_model="flat",
                                cost_bps_overrides={s: 0.0 for s in DEFAULT_SYMBOLS},
                                **_base_kw)
        capacity_sweep["gross"] = metrics_block(res_g.weekly_returns, res_g.daily_returns)
        for nav in (100_000, 1_000_000, 10_000_000):
            if nav == 1_000_000:
                capacity_sweep["1000000"] = is_metrics  # headline cell, already computed
                continue
            log.info("Capacity sweep: empirical @ $%d...", nav)
            res_n = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores,
                                    cost_model="empirical", cost_nav=nav,
                                    participation_cap=0.10, **_base_kw)
            capacity_sweep[str(nav)] = metrics_block(res_n.weekly_returns, res_n.daily_returns)
        (OUT / "cost_sensitivity.json").write_text(json.dumps({
            "x_axis": "aum_cost_nav",
            "sweep": capacity_sweep,
            "headline_nav": 1_000_000,
            "note": "net Sharpe/CAGR vs AUM under the empirical size-aware cost model "
                    "(impact ~ sqrt(cost_nav*|Δw|/ADV)); 'gross' = frictionless reference; "
                    "idle-cash carry excluded (reporting overlay).",
        }, indent=2))
        log.info("Capacity sweep: %s",
                 {k: round(v["sharpe_weekly_ann"], 3) for k, v in capacity_sweep.items()})
    except Exception as e:  # noqa: BLE001 — non-fatal; protect downstream benchmarks + WFCV
        log.exception("Capacity sweep FAILED (non-fatal, continuing): %s", e)

    # ---- 4. BTC benchmark over the same period -----------------------------
    btc_close = fs.close("BTC").dropna()
    btc_close.index = pd.to_datetime(btc_close.index)
    btc_nav = btc_close / btc_close.iloc[0]
    btc_weekly = np.log(btc_close).diff().resample("W-FRI").sum().dropna()
    # Aligned block (added 2026-06-12 audit): same anchor (W-SUN) and same weeks
    # as the strategy's weekly_returns, so the deck can quote one exact
    # same-window benchmark instead of a full-history figure on a different anchor.
    btc_wsun = np.log(btc_close).diff().resample("W-SUN").sum().dropna()
    strat_weeks = pd.to_datetime(causal.weekly_returns.index)
    btc_aligned = btc_wsun.loc[btc_wsun.index.isin(strat_weeks)]
    btc_daily_aligned = np.log(btc_close).diff().dropna().loc[
        strat_weeks.min() - pd.Timedelta(days=6): strat_weeks.max()]
    # SPY benchmark (yfinance) — same aligned window/method as BTC, for the deck's
    # "vs SPY buy-and-hold" comparison alongside BTC (added 2026-06-25).
    spy_px = pd.Series(dtype=float)
    try:
        import yfinance as yf
        spy_px = yf.download("SPY", start=START, end=END, progress=False,
                             auto_adjust=True)["Close"].squeeze()
        spy_px.index = pd.to_datetime(spy_px.index).normalize()
    except Exception as exc:  # noqa: BLE001
        log.warning("SPY fetch failed (%s); SPY benchmark omitted", exc)

    bench_payload = {
        "btc_nav": series_to_dict(btc_nav),
        "btc_metrics": metrics_block(btc_weekly, np.log(btc_close).diff().dropna()),
        "btc_metrics_aligned": metrics_block(btc_aligned, btc_daily_aligned),
    }
    if len(spy_px):
        spy_log = np.log(spy_px).diff().dropna()
        spy_wsun = spy_log.resample("W-SUN").sum().dropna()
        spy_aligned = spy_wsun.loc[spy_wsun.index.isin(strat_weeks)]
        spy_daily_aligned = spy_log.loc[
            strat_weeks.min() - pd.Timedelta(days=6): strat_weeks.max()]
        bench_payload["spy_nav"] = series_to_dict(spy_px / spy_px.iloc[0])
        bench_payload["spy_metrics_aligned"] = metrics_block(spy_aligned, spy_daily_aligned)
    (OUT / "benchmarks.json").write_text(json.dumps(bench_payload))

    # W-FRI simple benchmark weekly returns for the arithmetic WFCV fold recompute.
    # NOTE: the WFCV OOS return series are anchored on FRIDAY (W-FRI), unlike the main
    # pipeline's W-SUN weekly_returns — so benchmarks here MUST be W-FRI to align with
    # the strategy fold series for the CAPM active metrics (Jensen alpha, beta, capture).
    btc_weekly_simple = to_simple(
        np.log(btc_close).diff().resample("W-FRI").sum().dropna()).rename("btc")
    spy_weekly_simple = (to_simple(
        np.log(spy_px / spy_px.shift(1)).dropna().resample("W-FRI").sum().dropna()
    ).rename("spy") if len(spy_px) else pd.Series(dtype=float))

    store.close()

    # ---- 5. WFCV — 18 assets, 4 folds (2022..2025) -------------------------
    log.info("WFCV 18-asset, 4 folds...")
    wf18 = run_walk_forward_cv(str(DB_PATH), DEFAULT_SYMBOLS,
                               folds=WFCV_FOLDS_18, base_kwargs=COMBINED_E2_BV26,
                               parallel=True)
    (OUT / "wfcv_18asset.json").write_text(json.dumps({
        "symbols": DEFAULT_SYMBOLS,
        "folds": [serialize_fold(f, btc_weekly_simple, spy_weekly_simple)
                  for f in wf18.fold_results],
        "aggregate": _agg_simple(wf18),
        "benchmark_comparison": wf18.benchmark_comparison,
    }, default=str))
    print(format_wfcv_report(wf18))

    # ---- 6. WFCV — 10 assets, 3 folds (S32 documented repro) ---------------
    log.info("WFCV 10-asset, 3 folds (S32 repro)...")
    wf10 = run_walk_forward_cv(str(DB_PATH), PHASE1_SYMBOLS,
                               folds=WFCV_FOLDS_10, base_kwargs=COMBINED_E2_BV26,
                               parallel=True)
    (OUT / "wfcv_10asset.json").write_text(json.dumps({
        "symbols": PHASE1_SYMBOLS,
        "folds": [serialize_fold(f, btc_weekly_simple, spy_weekly_simple)
                  for f in wf10.fold_results],
        "aggregate": _agg_simple(wf10),
        "benchmark_comparison": wf10.benchmark_comparison,
    }, default=str))
    print(format_wfcv_report(wf10))

    log.info("All outputs written to %s", OUT)


if __name__ == "__main__":
    main()

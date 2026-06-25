#!/usr/bin/env python
"""Hard-statistics suite for the PRISM deck — the numbers quant researchers screen for.

Computes, on the re-collected dataset (2019-11-01 .. 2026-01-01, 18 assets):

  1. Signal-level IC: per-book cross-sectional Spearman IC vs forward returns
     at horizons {1,5,7,14,21,28}d — mean IC, ICIR, plain & Newey-West t-stats,
     %positive; per-asset time-series IC at each book's primary horizon;
     rolling 63d IC series for plotting.
  2. Forecast monotonicity: per-date quintiles of the combined net forecast vs
     forward 7d returns; Q5-Q1 spread with NW t-stat.
  3. Portfolio-level: CAPM (OLS, HAC/Newey-West) vs BTC and SPY — alpha (ann),
     t(alpha), beta, R²; Sharpe with NW t-stat; PSR (Bailey & López de Prado);
     DSR sensitivity replication (sharpe_std ∈ {0.3,0.5,1.0}, n_trials=200);
     distribution stats (skew, excess kurtosis, JB), VaR/CVaR, hit rate.

Output: docs/presentation/data/stats_suite.json + printable report.
All of this is RE-RUN 2026-06 provenance (re-collected data) — labeled as such.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel  # noqa: E402
from src.validation.dsr import deflated_sharpe_ratio  # noqa: E402
from src.validation.walk_forward import _fetch_spy_weekly_returns  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("dump_stats")

OUT = ROOT / "docs" / "presentation" / "data"
START, END = "2019-11-01", "2026-06-13"  # extended 2026-06-12: deck refresh (was 2026-01-01)
HORIZONS = [1, 5, 7, 14, 21, 28]
PRIMARY_HORIZON = {"tf": 14, "ct": 21, "fc": 7}  # canonical Tier-1 horizons (S17: TF 5d->14d)
N_TRIALS_DOCUMENTED = 200  # documented trial-count ceiling check (CLAUDE.md)

COMBINED_E2_BV26 = dict(
    base_vol_target=0.26,
    regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    max_rebal_interval_days=14, enable_cusum_gating=True,
    enable_daily_mode=True, enable_risk_manager=False,
)


def forward_returns(returns_panel: pd.DataFrame, h: int) -> pd.DataFrame:
    """Forward h-day log return measured from t (uses t+1..t+h) — no overlap with signal at t."""
    return returns_panel.rolling(h).sum().shift(-h)


def nw_tstat(series: np.ndarray, lags: int) -> float:
    """Newey-West t-stat of the mean of a (possibly autocorrelated) series."""
    series = series[~np.isnan(series)]
    if len(series) < 10:
        return float("nan")
    X = np.ones((len(series), 1))
    res = sm.OLS(series, X).fit(cov_type="HAC", cov_kwds={"maxlags": max(lags, 1)})
    return float(res.tvalues[0])


def cross_sectional_ic(scores: pd.DataFrame, fwd: pd.DataFrame, min_assets: int = 6) -> pd.Series:
    """Per-date Spearman IC across assets."""
    common_idx = scores.index.intersection(fwd.index)
    common_cols = scores.columns.intersection(fwd.columns)
    s, f = scores.loc[common_idx, common_cols], fwd.loc[common_idx, common_cols]
    out = {}
    for dt in common_idx:
        a, b = s.loc[dt].values.astype(float), f.loc[dt].values.astype(float)
        mask = ~(np.isnan(a) | np.isnan(b))
        if mask.sum() >= min_assets and np.std(a[mask]) > 1e-12 and np.std(b[mask]) > 1e-12:
            out[dt] = sps.spearmanr(a[mask], b[mask]).statistic
    return pd.Series(out).sort_index()


def capm_hac(strategy_weekly: pd.Series, bench_weekly: pd.Series, rf_annual: float = 0.05,
             lags: int = 4) -> dict:
    """CAPM regression with Newey-West errors. Returns alpha (ann), t(alpha), beta, t(beta), R²."""
    rf_w = (1 + rf_annual) ** (1 / 52) - 1
    df = pd.DataFrame({"r": strategy_weekly, "b": bench_weekly}).dropna()
    if len(df) < 20:
        return {}
    y = df["r"].values - rf_w
    x = sm.add_constant(df["b"].values - rf_w)
    res = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {
        "alpha_ann": float(res.params[0] * 52),
        "t_alpha_nw": float(res.tvalues[0]),
        "p_alpha_nw": float(res.pvalues[0]),
        "beta": float(res.params[1]),
        "t_beta_nw": float(res.tvalues[1]),
        "r2": float(res.rsquared),
        "n_obs": int(res.nobs),
    }


def psr(weekly: pd.Series, sr_benchmark_ann: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio (Bailey & López de Prado 2012)."""
    r = weekly.dropna().values
    n = len(r)
    sr = r.mean() / r.std(ddof=1)                  # per-period SR
    sr_star = sr_benchmark_ann / np.sqrt(52)
    g3 = sps.skew(r)
    g4 = sps.kurtosis(r, fisher=False)             # raw kurtosis (normal=3)
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr**2, 1e-12))
    z = (sr - sr_star) * np.sqrt(n - 1) / denom
    return float(sps.norm.cdf(z))


def main() -> None:
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)

    log.info("Computing book scores...")
    book_scores = _compute_books_parallel(fs)
    returns_panel = pd.DataFrame({s: fs.log_returns(s, 1) for s in DEFAULT_SYMBOLS})
    returns_panel.index = pd.to_datetime(returns_panel.index)

    suite: dict = {"_provenance": "RE-RUN 2026-06 on re-collected data (see NUMBERS_PROVENANCE.md); "
                                  f"window {START}..{END}, 18 assets, causal book scores"}

    # ---- 1. IC analysis -----------------------------------------------------
    log.info("IC analysis across horizons...")
    ic_block: dict = {}
    rolling_ic: dict = {}
    for book, scores in book_scores.items():
        scores = scores.copy()
        scores.index = pd.to_datetime(scores.index)
        ic_block[book] = {}
        for h in HORIZONS:
            ic = cross_sectional_ic(scores, forward_returns(returns_panel, h))
            if len(ic) < 50:
                continue
            ic_block[book][f"h{h}"] = {
                "mean_ic": float(ic.mean()),
                "std_ic": float(ic.std()),
                "icir_daily": float(ic.mean() / ic.std()),
                "icir_ann": float(ic.mean() / ic.std() * np.sqrt(365)),
                "t_stat": float(ic.mean() / ic.std() * np.sqrt(len(ic))),
                "t_stat_nw": nw_tstat(ic.values, lags=h),
                "pct_positive": float((ic > 0).mean()),
                "n_days": int(len(ic)),
            }
        h0 = PRIMARY_HORIZON[book]
        ic_primary = cross_sectional_ic(scores, forward_returns(returns_panel, h0))
        rolling_ic[book] = {str(k.date()): float(v)
                            for k, v in ic_primary.rolling(63).mean().dropna().items()}
    suite["cross_sectional_ic"] = ic_block
    suite["rolling_ic_63d"] = rolling_ic

    # per-asset time-series IC at the primary horizon
    log.info("Per-asset time-series IC...")
    per_asset: dict = {}
    for book, scores in book_scores.items():
        scores = scores.copy()
        scores.index = pd.to_datetime(scores.index)
        h0 = PRIMARY_HORIZON[book]
        fwd = forward_returns(returns_panel, h0)
        per_asset[book] = {}
        for sym in DEFAULT_SYMBOLS:
            if sym not in scores.columns or sym not in fwd.columns:
                continue
            df = pd.DataFrame({"s": scores[sym], "f": fwd[sym]}).dropna()
            if len(df) < 200 or df["s"].std() < 1e-12:
                continue
            rho = sps.spearmanr(df["s"], df["f"]).statistic
            per_asset[book][sym] = {"ic": float(rho), "n": int(len(df))}
    suite["per_asset_ic"] = per_asset

    # canonical Tier-1 method (autoresearch/evaluate.py::_compute_book_ic):
    # per-symbol TIME-SERIES Spearman IC on pct_change forward returns, averaged.
    log.info("Canonical Tier-1 time-series IC...")
    close_panel = pd.DataFrame({s2: fs.close(s2) for s2 in DEFAULT_SYMBOLS})
    close_panel.index = pd.to_datetime(close_panel.index)
    DOCUMENTED_TIER1 = {"tf": 0.052031, "ct": 0.099035, "fc": 0.043200}  # v5_baselines.md (S23 state)
    tier1 = {}
    for book, scores in book_scores.items():
        scores2 = scores.copy()
        scores2.index = pd.to_datetime(scores2.index)
        h0 = PRIMARY_HORIZON[book]
        fwd_ret = close_panel.pct_change(h0).shift(-h0)
        ics = []
        for sym in scores2.columns:
            if sym not in fwd_ret.columns:
                continue
            sig = scores2[sym].dropna()
            fwd = fwd_ret[sym].reindex(sig.index).dropna()
            common = sig.index.intersection(fwd.index)
            if len(common) < 30 or sig.loc[common].std() < 1e-12:
                continue
            rho = sps.spearmanr(sig.loc[common], fwd.loc[common]).statistic
            if not np.isnan(rho):
                ics.append(float(rho))
        tier1[book] = {
            "mean_ts_ic": float(np.mean(ics)) if ics else 0.0,
            "n_assets": len(ics),
            "t_stat_cross_asset": float(np.mean(ics) / np.std(ics, ddof=1) * np.sqrt(len(ics))) if len(ics) > 2 else float("nan"),
            "documented_s23": DOCUMENTED_TIER1[book],
            "horizon": h0,
        }
    suite["tier1_ts_ic"] = tier1

    # ---- 2. Net-forecast quintile monotonicity ------------------------------
    log.info("Running pipeline for net forecast + weekly returns...")
    res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores,
                          **COMBINED_E2_BV26)
    nf = res.net_forecast.copy()
    nf.index = pd.to_datetime(nf.index)
    # arithmetic convention: quintile means use SIMPLE forward returns (exp(Σlog)-1)
    fwd7 = np.expm1(forward_returns(returns_panel, 7))
    common = nf.index.intersection(fwd7.index)
    qrets: dict[int, list] = {q: [] for q in range(1, 6)}
    spread_series = {}
    for dt in common:
        a, b = nf.loc[dt], fwd7.loc[dt]
        df = pd.DataFrame({"s": a, "f": b}).dropna()
        df = df[df["s"].abs() > 1e-12]
        if len(df) < 10:
            continue
        try:
            df["q"] = pd.qcut(df["s"].rank(method="first"), 5, labels=False) + 1
        except ValueError:
            continue
        m = df.groupby("q")["f"].mean()
        for q in range(1, 6):
            if q in m.index:
                qrets[q].append(m[q])
        if 1 in m.index and 5 in m.index:
            spread_series[dt] = m[5] - m[1]
    spread = pd.Series(spread_series).sort_index()
    suite["monotonicity"] = {
        "mean_fwd7_by_quintile": {f"Q{q}": float(np.mean(v)) for q, v in qrets.items() if v},
        # Median over dates: robust to the fat right tail of crypto weekly returns, which
        # makes the arithmetic per-quintile mean noisy. The median is the honest "typical
        # outcome by forecast rank" and is the cleaner monotonicity diagnostic.
        "median_fwd7_by_quintile": {f"Q{q}": float(np.median(v)) for q, v in qrets.items() if v},
        "q5_minus_q1_mean": float(spread.mean()),
        "q5_minus_q1_t_nw": nw_tstat(spread.values, lags=7),
        "n_days": int(len(spread)),
        "note": "per-date quintiles of combined net forecast vs forward 7d SIMPLE return",
    }

    # ---- 3. Portfolio-level statistics --------------------------------------
    log.info("Portfolio-level statistics...")
    weekly_log = res.weekly_returns.dropna()
    weekly_log.index = pd.to_datetime(weekly_log.index)
    # arithmetic convention: every portfolio statistic below is on SIMPLE weekly
    # returns (exp(r_log)-1); benchmarks converted to simple on the same W-SUN grid.
    weekly = np.expm1(weekly_log)
    btc_weekly = np.expm1(returns_panel["BTC"].resample("W-SUN").sum().reindex(weekly_log.index))
    spy_daily_w = _fetch_spy_weekly_returns(str(weekly.index.min().date()),
                                            str(weekly.index.max().date()))
    spy_weekly = (np.expm1(spy_daily_w.resample("W-SUN").sum().reindex(weekly_log.index))
                  if not spy_daily_w.empty else spy_daily_w)

    r = weekly.values
    sr_ann = float(r.mean() / r.std(ddof=1) * np.sqrt(52))
    skew, exkurt = float(sps.skew(r)), float(sps.kurtosis(r))
    jb_stat, jb_p = sps.jarque_bera(r)
    port = {
        "n_weekly_obs": int(len(r)),
        "sharpe_ann": sr_ann,
        "mean_weekly_t_nw": nw_tstat(r, lags=4),
        "psr_vs_zero": psr(weekly, 0.0),
        "psr_vs_one": psr(weekly, 1.0),
        "skewness": skew,
        "excess_kurtosis": exkurt,
        "jarque_bera_p": float(jb_p),
        "hit_rate": float((r > 0).mean()),
        "var_95_weekly": float(np.percentile(r, 5)),
        "cvar_95_weekly": float(r[r <= np.percentile(r, 5)].mean()),
        "capm_vs_btc": capm_hac(weekly, btc_weekly),
        "capm_vs_spy": capm_hac(weekly, spy_weekly),
    }
    # DSR sensitivity replication (wiki statistical_rigor methodology, causal pipeline)
    port["dsr_sensitivity"] = {
        f"sharpe_std_{s}": deflated_sharpe_ratio(
            observed_sharpe=sr_ann, n_trials=N_TRIALS_DOCUMENTED, n_obs=len(r),
            sharpe_std=s, skewness=skew, kurtosis=exkurt + 3.0)
        for s in (0.3, 0.5, 1.0)
    }
    suite["portfolio"] = port

    (OUT / "stats_suite.json").write_text(json.dumps(suite, indent=2, default=str))
    store.close()

    # ---- printable summary ---------------------------------------------------
    print("\n=== IC SUMMARY (cross-sectional, NW t-stats) ===")
    for book, hs in ic_block.items():
        h0 = PRIMARY_HORIZON[book]
        k = f"h{h0}"
        if k in hs:
            d = hs[k]
            print(f"{book.upper():3s} @{h0:2d}d: IC={d['mean_ic']:+.4f}  ICIR(d)={d['icir_daily']:+.3f}  "
                  f"t={d['t_stat']:+.2f}  t_NW={d['t_stat_nw']:+.2f}  pos={d['pct_positive']:.1%}  n={d['n_days']}")
    m = suite["monotonicity"]
    print("\n=== TIER-1 TIME-SERIES IC (canonical method) vs documented ===")
    for book, d in suite["tier1_ts_ic"].items():
        print(f"{book.upper():3s} @{d['horizon']:2d}d: TS-IC={d['mean_ts_ic']:+.4f}  "
              f"(documented S23: {d['documented_s23']:+.4f})  cross-asset t={d['t_stat_cross_asset']:+.2f}  n_assets={d['n_assets']}")
    print("\n=== MONOTONICITY (fwd 7d by net-forecast quintile) ===")
    print("  ", {k: f"{v:+.4%}" for k, v in m["mean_fwd7_by_quintile"].items()})
    print(f"  Q5-Q1 = {m['q5_minus_q1_mean']:+.4%}/7d   t_NW = {m['q5_minus_q1_t_nw']:+.2f}   n={m['n_days']}")
    print("\n=== PORTFOLIO ===")
    print(f"  Sharpe {port['sharpe_ann']:.3f}  t_NW(mean) {port['mean_weekly_t_nw']:+.2f}  "
          f"PSR>0 {port['psr_vs_zero']:.4f}  PSR>1.0 {port['psr_vs_one']:.4f}")
    print(f"  skew {port['skewness']:+.3f}  exkurt {port['excess_kurtosis']:+.2f}  JB p {port['jarque_bera_p']:.2e}  "
          f"hit {port['hit_rate']:.1%}")
    for b in ("capm_vs_btc", "capm_vs_spy"):
        c = port[b]
        if c:
            print(f"  {b}: alpha {c['alpha_ann']:+.2%}/yr  t(a)_NW {c['t_alpha_nw']:+.2f}  "
                  f"beta {c['beta']:+.3f}  R2 {c['r2']:.4f}  n {c['n_obs']}")
    for k, d in port["dsr_sensitivity"].items():
        print(f"  DSR {k}: p={d['p_value']:.4f}  {'PASS' if d['passed'] else 'FAIL'}")


if __name__ == "__main__":
    main()

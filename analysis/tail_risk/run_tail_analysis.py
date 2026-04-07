#!/usr/bin/env python3
"""
PRISM Tail Risk Analysis -- Comprehensive stress testing under extreme conditions.

Analyses
--------
1. CVaR / Expected Shortfall (95%, 99%) -- historical + parametric
2. EVT / GPD fit to left tail -- extreme drawdown probability estimates
3. Correlation stress testing -- high-corr vs low-corr periods
4. Worst-case weekly return decomposition -- by book, regime, exposure
5. Left tail ratio -- strategy vs BTC benchmark
6. Drawdown conditional analysis -- top-3 drawdown episodes
7. Stress scenario replay -- Luna May 2022, FTX Nov 2022

Output
------
analysis/tail_risk/charts/01_return_distribution.png
analysis/tail_risk/charts/02_evt_gpd_fit.png
analysis/tail_risk/charts/03_correlation_stress.png
analysis/tail_risk/charts/04_worst_weeks.png
analysis/tail_risk/charts/05_left_tail_comparison.png
analysis/tail_risk/charts/06_drawdown_episodes.png
analysis/tail_risk/charts/07_stress_replay.png
analysis/tail_risk/tail_risk_summary.txt
"""

from __future__ import annotations

import sys
import os
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

# -- Path setup ---------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns
from scipy import stats
from scipy.stats import genpareto, norm

CHART_DIR = SCRIPT_DIR / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)

# -- Plot style ----------------------------------------------------------------
plt.rcParams.update({
    "figure.dpi": 150,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
    "axes.facecolor": "#FAFAFA",
    "figure.facecolor": "white",
    "grid.alpha": 0.4,
})
REGIME_NAMES = {0: "Trending", 1: "Choppy", 2: "Stress"}
REGIME_COLORS = {0: "#2E7D32", 1: "#E65100", 2: "#B71C1C"}
BOOK_COLORS = {"tfl": "#1565C0", "tfs": "#AD1457", "ctl": "#00695C", "cts": "#E64A19"}
C_PRISM = "#1565C0"
C_BTC = "#FF6F00"
C_LOSS = "#C62828"
C_GAIN = "#2E7D32"
C_NEUTRAL = "#78909C"
SUMMARY_LINES: list[str] = []


def _log(msg: str) -> None:
    print(msg)
    SUMMARY_LINES.append(msg)


# -- Section 1: Detailed Backtest ---------------------------------------------

def run_detailed_backtest(nav: float = 20_000) -> dict[str, Any]:
    """Run full PRISM pipeline; return rich per-week data for tail risk analysis."""
    from src.data.store import DataStore
    from src.data.features import FeatureStore
    from src.signals.books.tfl import TFLBook
    from src.signals.books.tfs import TFSBook
    from src.signals.books.ctl import CTLBook
    from src.signals.books.cts import CTSBook
    from src.regime.rule_based import RuleBasedClassifier
    from src.regime.hmm import RegimeHMM, build_hmm_features
    from src.regime.blender import RegimeBlender
    from src.portfolio.combiner import compute_net_forecast
    from src.portfolio.conviction import compute_conviction
    from src.portfolio.constructor import compute_target_weights, apply_granularity_filter
    from src.portfolio.risk import RiskManager
    from src.portfolio.costs import DEFAULT_COST_BPS, compute_tiered_cost, compute_funding_carry
    from src.portfolio.cusum import symmetric_cusum_filter
    from src.config import DB_PATH, DEFAULT_SYMBOLS

    symbols = DEFAULT_SYMBOLS
    print(f"[backtest] DataStore at {DB_PATH}")
    store = DataStore(str(DB_PATH))
    fs = FeatureStore(store, symbols, "2022-01-01", "2025-12-31")

    print("[backtest] Computing book scores (TFL / TFS / CTL / CTS)...")
    book_scores = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }

    print("[backtest] CUSUM filter...")
    cusum_events = symmetric_cusum_filter(fs.log_returns("BTC", 1).dropna(), threshold=0.05)

    print("[backtest] Regime pipeline...")
    rule_states = RuleBasedClassifier().compute(fs)
    hmm_features = build_hmm_features(fs)
    _, hmm_post = RegimeHMM(n_restarts=5).fit_predict(hmm_features)
    regime_weights = RegimeBlender().blend(rule_states, hmm_post.reindex(rule_states.index))

    net_forecast = compute_net_forecast(book_scores, regime_weights, cusum_events=cusum_events)
    conviction = compute_conviction(net_forecast, regime_weights, fs)

    returns_panel = pd.DataFrame({s: fs.log_returns(s, 1) for s in symbols})
    funding_panel = pd.DataFrame({s: fs.funding_rate(s) * 3 * 365 for s in symbols})

    dates = net_forecast.index[100:]
    rebal_dates = dates[::7]

    rm = RiskManager(nav)
    current_nav = float(nav)
    equity = [current_nav]
    prev_weights: pd.Series | None = None
    records: list[dict] = []

    print(f"[backtest] Running {len(rebal_dates)-1} weekly periods...")
    for i, dt in enumerate(rebal_dates[:-1]):
        next_dt = rebal_dates[i + 1]

        forecasts_t = net_forecast.loc[dt]
        conviction_t = conviction.loc[dt]
        vol_t = pd.Series({
            sym: (fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
                  if dt in fs.parkinson_vol(sym, 21).index else 0.5)
            for sym in symbols
        })
        exposure = (
            regime_weights.loc[dt, "exposure_scalar"]
            if dt in regime_weights.index else 0.7
        )

        # Rolling 30-day avg pairwise correlation
        dt_idx = returns_panel.index.searchsorted(dt)
        avg_corr = 0.5
        if dt_idx >= 30:
            tail = returns_panel.iloc[dt_idx - 30:dt_idx].dropna(axis=1, how="all").dropna()
            if tail.shape[1] >= 2:
                cm = tail.corr().values.copy()
                np.fill_diagonal(cm, 0)
                nn = cm.shape[0]
                avg_corr = float(cm.sum() / (nn * (nn - 1))) if nn > 1 else 0.5

        weights = compute_target_weights(
            forecasts_t, conviction_t, vol_t,
            nav=current_nav, exposure_scalar=exposure, avg_correlation=avg_corr,
        )
        weights = apply_granularity_filter(weights, current_nav)
        weights = rm.apply(weights, current_nav)

        period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        period_rets = returns_panel.loc[period_mask]

        if period_rets.empty:
            equity.append(current_nav)
            records.append(_empty_record(dt, exposure, avg_corr, rule_states))
            continue

        period_total = period_rets.sum()
        port_ret = float(sum(weights.get(s, 0) * period_total.get(s, 0) for s in symbols))

        txn_cost = compute_tiered_cost(weights, prev_weights, DEFAULT_COST_BPS)
        fund_idx = max(funding_panel.index.searchsorted(dt, side="right") - 1, 0)
        fund_rates = funding_panel.iloc[fund_idx]
        funding_pnl = compute_funding_carry(weights, fund_rates)

        net_ret = port_ret - txn_cost + funding_pnl
        current_nav = current_nav * (1 + net_ret)
        prev_weights = weights.copy()
        equity.append(current_nav)

        # Regime label at this date
        regime_int = _get_regime(dt, rule_states)

        # Book-level approximate attribution:
        #   sum_assets  regime_weight[book] x book_signal[asset] x asset_return
        book_attr: dict[str, float] = {}
        for bk, bdf in book_scores.items():
            rw = (regime_weights.loc[dt, bk]
                  if (dt in regime_weights.index and bk in regime_weights.columns) else 0.0)
            if dt in bdf.index:
                bsig = bdf.loc[dt]
                contrib = float(sum(float(rw) * float(bsig.get(s, 0)) * float(period_total.get(s, 0))
                                    for s in symbols))
            else:
                contrib = 0.0
            book_attr[bk] = contrib

        asset_contribs = {s: float(weights.get(s, 0)) * float(period_total.get(s, 0))
                          for s in symbols}

        records.append({
            "date": dt,
            "strat_ret": net_ret,
            "gross_leverage": float(weights.abs().sum()),
            "net_exposure": float(weights.sum()),
            "exposure_scalar": float(exposure),
            "avg_corr": avg_corr,
            "regime": regime_int,
            "book_attr": book_attr,
            "asset_contribs": asset_contribs,
            "asset_period_rets": {s: float(period_total.get(s, np.nan)) for s in symbols},
            "weights": {s: float(weights.get(s, 0)) for s in symbols},
        })

    equity_s = pd.Series(equity, index=rebal_dates[: len(equity)])

    # BTC weekly benchmark: price at each rebalance date
    btc_close = fs.close("BTC").reindex(rebal_dates, method="ffill")
    btc_weekly = btc_close.pct_change().dropna()

    store.close()
    print(f"[backtest] Done: {len(records)} weekly periods, "
          f"equity ${equity_s.iloc[-1]:,.0f}")
    return {
        "records": records,
        "equity": equity_s,
        "rebal_dates": rebal_dates,
        "btc_weekly": btc_weekly,
        "symbols": symbols,
        "regime_weights": regime_weights,
        "book_scores": book_scores,
    }


def _empty_record(dt, exposure, avg_corr, rule_states) -> dict:
    return {
        "date": dt, "strat_ret": 0.0, "gross_leverage": 0.0,
        "net_exposure": 0.0, "exposure_scalar": float(exposure),
        "avg_corr": avg_corr, "regime": _get_regime(dt, rule_states),
        "book_attr": {"tfl": 0, "tfs": 0, "ctl": 0, "cts": 0},
        "asset_contribs": {}, "asset_period_rets": {}, "weights": {},
    }


def _get_regime(dt, rule_states) -> int:
    try:
        val = rule_states.loc[dt]
        if pd.isna(val):
            return 1  # default choppy
        return int(val)
    except Exception:
        return 1


def _build_df(bt: dict) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Convert records list to tidy DataFrame + aligned DatetimeIndex series.

    Also normalises all date indexes in `bt` in-place so downstream analyses
    can rely on DatetimeIndex throughout.
    """
    # Normalise the shared bt data structures to DatetimeIndex once
    bt["equity"].index = pd.to_datetime(bt["equity"].index)
    bt["btc_weekly"].index = pd.to_datetime(bt["btc_weekly"].index)
    for r in bt["records"]:
        r["date"] = pd.Timestamp(r["date"])

    recs = bt["records"]
    df = pd.DataFrame({
        "date": [r["date"] for r in recs],
        "strat_ret": [r["strat_ret"] for r in recs],
        "gross_lev": [r["gross_leverage"] for r in recs],
        "net_exp": [r["net_exposure"] for r in recs],
        "exp_scalar": [r["exposure_scalar"] for r in recs],
        "avg_corr": [r["avg_corr"] for r in recs],
        "regime": [r["regime"] for r in recs],
        **{f"book_{bk}": [r["book_attr"].get(bk, 0) for r in recs]
           for bk in ["tfl", "tfs", "ctl", "cts"]},
        **{f"asset_{s}": [r["asset_contribs"].get(s, 0) for r in recs]
           for s in bt["symbols"]},
    })
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")

    strat = df["strat_ret"].dropna()

    # Ensure btc_weekly also has DatetimeIndex
    btc_w = bt["btc_weekly"].copy()
    btc_w.index = pd.to_datetime(btc_w.index)

    btc_aligned = btc_w.reindex(strat.index).dropna()
    common = strat.index.intersection(btc_aligned.index)
    return df, strat.loc[common], btc_aligned.loc[common]


# -- Analysis 1: CVaR / Expected Shortfall ------------------------------------

def analysis_1_cvar(strat: pd.Series, btc: pd.Series) -> dict:
    _log("\n" + "=" * 70)
    _log("ANALYSIS 1 -- CVaR / Expected Shortfall")
    _log("=" * 70)

    def compute_metrics(rets: pd.Series, label: str) -> dict:
        mu = float(rets.mean())
        sigma = float(rets.std())
        for alpha in (0.95, 0.99):
            # Historical
            thresh = float(np.percentile(rets, (1 - alpha) * 100))
            es_hist = float(rets[rets <= thresh].mean())
            # Parametric (normal)
            z = norm.ppf(1 - alpha)
            var_param = mu + sigma * z
            es_param = mu - sigma * norm.pdf(z) / (1 - alpha)
            _log(f"  {label}  alpha={alpha:.0%}: "
                 f"VaR(hist)={thresh:.2%}  ES(hist)={es_hist:.2%}  "
                 f"VaR(norm)={var_param:.2%}  ES(norm)={es_param:.2%}")
        kurt = float(stats.kurtosis(rets, fisher=True))
        skew = float(stats.skew(rets))
        _log(f"  {label}  mu={mu:.4%}/wk  sigma={sigma:.4%}/wk  "
             f"skew={skew:.3f}  excess_kurt={kurt:.2f}")
        return {
            "var95": float(np.percentile(rets, 5)),
            "var99": float(np.percentile(rets, 1)),
            "es95": float(rets[rets <= np.percentile(rets, 5)].mean()),
            "es99": float(rets[rets <= np.percentile(rets, 1)].mean()),
            "var95_norm": float(mu + sigma * norm.ppf(0.05)),
            "var99_norm": float(mu + sigma * norm.ppf(0.01)),
            "es95_norm": float(mu - sigma * norm.pdf(norm.ppf(0.05)) / 0.05),
            "es99_norm": float(mu - sigma * norm.pdf(norm.ppf(0.01)) / 0.01),
            "skew": skew, "kurt": kurt, "mu": mu, "sigma": sigma,
        }

    s_m = compute_metrics(strat, "PRISM")
    b_m = compute_metrics(btc,   "BTC  ")

    _log(f"\n  Tail ratio (PRISM ES95 / BTC ES95): {s_m['es95'] / b_m['es95']:.3f}")
    _log(f"  Tail ratio (PRISM ES99 / BTC ES99): {s_m['es99'] / b_m['es99']:.3f}")
    _log("  (< 1 = strategy truncates left tail relative to BTC)")

    # -- Chart -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    bins = 40

    for ax, rets, m, label, color in [
        (axes[0], strat, s_m, "PRISM Strategy", C_PRISM),
        (axes[1], btc,   b_m, "BTC Buy-and-Hold", C_BTC),
    ]:
        ax.hist(rets, bins=bins, color=color, alpha=0.6, edgecolor="white",
                linewidth=0.5, density=True, label=label)
        ax.axvline(m["var95"], color=C_LOSS, lw=1.5, ls="--",
                   label=f"VaR 95%: {m['var95']:.2%}")
        ax.axvline(m["var99"], color=C_LOSS, lw=2.0, ls="-",
                   label=f"VaR 99%: {m['var99']:.2%}")
        ax.axvline(m["es95"], color="#880E4F", lw=1.5, ls=":",
                   label=f"ES 95%: {m['es95']:.2%}")
        ax.axvline(m["es99"], color="#880E4F", lw=2.0, ls="-.",
                   label=f"ES 99%: {m['es99']:.2%}")
        # Overlay normal fit
        x = np.linspace(rets.min() * 1.3, rets.max() * 1.3, 300)
        ax.plot(x, norm.pdf(x, m["mu"], m["sigma"]), "k--", lw=1.2, alpha=0.6,
                label=f"Normal fit")
        ax.set_title(label)
        ax.set_xlabel("Weekly Return")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        stats_txt = (f"n={len(rets)}  skew={m['skew']:.2f}\n"
                     f"ex.kurt={m['kurt']:.2f}  sigma={m['sigma']:.2%}/wk")
        ax.text(0.98, 0.97, stats_txt, transform=ax.transAxes,
                ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    fig.suptitle("Return Distribution: PRISM vs BTC  (Weekly, 2022-2025)", fontsize=14, y=1.01)
    plt.tight_layout()
    path = CHART_DIR / "01_return_distribution.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    _log(f"\n  -> {path}")
    return {"prism": s_m, "btc": b_m}


# -- Analysis 2: Extreme Value Theory / GPD -----------------------------------

def analysis_2_evt(strat: pd.Series, btc: pd.Series) -> dict:
    _log("\n" + "=" * 70)
    _log("ANALYSIS 2 -- Extreme Value Theory (Peaks-Over-Threshold / GPD)")
    _log("=" * 70)

    def fit_gpd(rets: pd.Series, label: str, thresh_pct: float = 0.15) -> dict | None:
        losses = -rets  # positive = loss
        u = float(np.percentile(losses, (1 - thresh_pct) * 100))
        exceed = losses[losses > u] - u
        n_total = len(losses)
        n_exceed = len(exceed)
        _log(f"\n  {label}: threshold u={u:.4%}, exceedances={n_exceed}/{n_total} "
             f"({n_exceed/n_total:.1%})")

        if n_exceed < 15:
            _log(f"  WARNING: Only {n_exceed} exceedances -- GPD fit unreliable. Skipping.")
            return None

        try:
            xi, loc, sigma = genpareto.fit(exceed.values, floc=0)
        except Exception as e:
            _log(f"  GPD fit failed: {e}")
            return None

        _log(f"  GPD fit: xi={xi:.4f} (shape), sigma={sigma:.4f} (scale)")
        _log(f"  xi>0 = heavy (Pareto) tail; xi<0 = bounded; xi=0 = Exponential")
        if xi > 0:
            _log(f"  -> HEAVY tail. Tail index alpha=1/xi={1/xi:.2f}")
        elif xi < 0:
            _log(f"  -> BOUNDED tail -- upper bound at u - sigma/xi = {u - sigma/xi:.4%}")

        # Goodness of fit: KS test
        ks_stat, ks_p = stats.kstest(exceed.values,
                                      lambda x: genpareto.cdf(x, xi, loc=0, scale=sigma))
        _log(f"  KS test: stat={ks_stat:.4f}, p={ks_p:.4f} "
             f"({'PASS' if ks_p > 0.05 else 'FAIL'} at 5%)")

        # Tail probabilities for extreme weekly losses
        results = {}
        for x_pct in [0.05, 0.08, 0.10, 0.15, 0.20, 0.30]:
            if x_pct <= u:
                # Within threshold: use empirical
                p_week = float((losses >= x_pct).mean())
            else:
                # Beyond threshold: GPD extrapolation
                excess = x_pct - u
                if xi == 0:
                    p_exceed_given = float(np.exp(-excess / sigma))
                else:
                    base = 1 + xi * excess / sigma
                    p_exceed_given = float(base ** (-1 / xi)) if base > 0 else 0.0
                p_week = (n_exceed / n_total) * p_exceed_given

            p_annual = 1 - (1 - p_week) ** 52
            results[x_pct] = {"p_week": p_week, "p_annual": p_annual}
            _log(f"  P(weekly loss > {x_pct:.0%}) = {p_week:.6f}  "
                 f"-> P(at least once in 52 weeks) = {p_annual:.4%}")

        # Compare to normal assumption
        _log(f"\n  Normal-assumption comparison:")
        mu_l, sigma_l = losses.mean(), losses.std()
        for x_pct in [0.10, 0.20, 0.30]:
            p_norm = 1 - norm.cdf(x_pct, mu_l, sigma_l)
            p_gpd = results.get(x_pct, {}).get("p_week", np.nan)
            ratio = p_gpd / p_norm if p_norm > 0 and not np.isnan(p_gpd) else np.nan
            _log(f"  P(loss > {x_pct:.0%}): GPD={p_gpd:.2e}  "
                 f"Normal={p_norm:.2e}  ratio={ratio:.1f}x")

        return {
            "xi": xi, "sigma": sigma, "u": u,
            "n_exceed": n_exceed, "n_total": n_total,
            "ks_stat": ks_stat, "ks_p": ks_p,
            "tail_probs": results,
            "exceed": exceed,
        }

    s_res = fit_gpd(strat, "PRISM", thresh_pct=0.15)
    b_res = fit_gpd(btc,   "BTC",   thresh_pct=0.15)

    # -- Chart -----------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for col, (rets, res, label, color) in enumerate([
        (strat, s_res, "PRISM", C_PRISM),
        (btc,   b_res, "BTC",   C_BTC),
    ]):
        losses = -rets

        # Top: Mean Excess Function (indicates GPD threshold choice)
        ax0 = axes[0, col]
        thresholds = np.linspace(losses.quantile(0.50), losses.quantile(0.95), 50)
        me_vals = [losses[losses > t].mean() - t for t in thresholds]
        ax0.plot(thresholds * 100, me_vals, color=color, lw=2)
        ax0.set_title(f"{label} -- Mean Excess Function")
        ax0.set_xlabel("Threshold u (%)")
        ax0.set_ylabel("Mean Excess E[L-u | L>u]")
        ax0.axvline(res["u"] * 100 if res else losses.quantile(0.85) * 100,
                    color=C_LOSS, ls="--", lw=1.5, label="Selected threshold")
        ax0.legend()

        # Bottom: Empirical vs GPD tail fit
        ax1 = axes[1, col]
        if res is not None:
            exceed = res["exceed"].sort_values()
            n = len(exceed)
            empirical_p = np.arange(1, n + 1) / n
            fitted_p = genpareto.cdf(exceed.values, res["xi"], loc=0, scale=res["sigma"])

            ax1.plot(exceed.values * 100, 1 - empirical_p, "o",
                     color=color, ms=4, alpha=0.6, label="Empirical exceedances")
            x_range = np.linspace(0, float(exceed.max()) * 1.5, 200)
            fitted_sf = genpareto.sf(x_range, res["xi"], loc=0, scale=res["sigma"])
            ax1.plot(x_range * 100, fitted_sf * (res["n_exceed"] / res["n_total"]),
                     color=C_LOSS, lw=2, label=f"GPD (xi={res['xi']:.3f}, sigma={res['sigma']:.4f})")
            ax1.set_yscale("log")
            ax1.set_title(f"{label} -- GPD Tail Fit (log scale)")
            ax1.set_xlabel("Weekly Loss above threshold (%)")
            ax1.set_ylabel("Exceedance Probability")
            ax1.legend()
            ki = f"KS p={res['ks_p']:.3f}"
            ax1.text(0.98, 0.97, ki, transform=ax1.transAxes,
                     ha="right", va="top", fontsize=8,
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        else:
            ax1.text(0.5, 0.5, "Insufficient tail data\nfor GPD fit",
                     ha="center", va="center", transform=ax1.transAxes, fontsize=12)
            ax1.set_title(f"{label} -- GPD (insufficient data)")

    fig.suptitle("Extreme Value Analysis: GPD Tail Fit  (Weekly Returns 2022-2025)",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    path = CHART_DIR / "02_evt_gpd_fit.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    _log(f"\n  -> {path}")
    return {"prism": s_res, "btc": b_res}


# -- Analysis 3: Correlation Stress -------------------------------------------

def analysis_3_correlation(bt: dict, df: pd.DataFrame, strat: pd.Series) -> dict:
    _log("\n" + "=" * 70)
    _log("ANALYSIS 3 -- Correlation Stress Testing")
    _log("=" * 70)

    from src.data.store import DataStore
    from src.data.features import FeatureStore
    from src.config import DB_PATH, DEFAULT_SYMBOLS

    store = DataStore(str(DB_PATH))
    fs = FeatureStore(store, DEFAULT_SYMBOLS, "2022-01-01", "2025-12-31")
    daily_rets = pd.DataFrame({s: fs.log_returns(s, 1) for s in DEFAULT_SYMBOLS}).dropna()
    store.close()

    # Rolling 21-day avg pairwise correlation (daily)
    def rolling_avg_corr(panel: pd.DataFrame, window: int = 21) -> pd.Series:
        result = []
        idx = []
        for i in range(window, len(panel)):
            sub = panel.iloc[i - window:i].dropna(axis=1, how="all").dropna()
            if sub.shape[1] < 2:
                result.append(np.nan)
            else:
                cm = sub.corr().values.copy()
                np.fill_diagonal(cm, 0)
                nn = cm.shape[0]
                result.append(float(cm.sum() / (nn * (nn - 1))))
            idx.append(panel.index[i])
        return pd.Series(result, index=idx, name="avg_pairwise_corr")

    roll_corr = rolling_avg_corr(daily_rets, 21)
    roll_corr.index = pd.to_datetime(roll_corr.index)

    # Map to weekly rebalance dates
    weekly_corr = roll_corr.reindex(strat.index, method="ffill").dropna()
    common_idx = strat.index.intersection(weekly_corr.index)
    strat_c = strat.loc[common_idx]
    weekly_corr_c = weekly_corr.loc[common_idx]

    corr_p75 = float(weekly_corr_c.quantile(0.75))
    corr_p25 = float(weekly_corr_c.quantile(0.25))
    _log(f"  Avg pairwise correlation: "
         f"25th pct={corr_p25:.3f}  75th pct={corr_p75:.3f}")
    _log(f"  High-corr threshold (>75th pct): {corr_p75:.3f}")

    high_mask = weekly_corr_c >= corr_p75
    low_mask  = weekly_corr_c <= corr_p25

    hi_rets = strat_c[high_mask]
    lo_rets = strat_c[low_mask]
    mid_rets = strat_c[~high_mask & ~low_mask]

    for label, r in [("High-corr (top quartile)", hi_rets),
                     ("Mid-corr (middle 50%)", mid_rets),
                     ("Low-corr (bottom quartile)", lo_rets)]:
        sr = r.mean() / (r.std() + 1e-10) * np.sqrt(52)
        _log(f"  {label}: n={len(r):3d}  "
             f"mean_ret={r.mean():.4%}/wk  Sharpe={sr:.2f}  "
             f"worst={r.min():.2%}  best={r.max():.2%}")

    # t-test: high vs low corr
    if len(hi_rets) >= 5 and len(lo_rets) >= 5:
        t_stat, t_p = stats.ttest_ind(hi_rets, lo_rets)
        _log(f"\n  t-test (high vs low corr returns): t={t_stat:.3f}, p={t_p:.4f} "
             f"({'significant' if t_p < 0.10 else 'not significant'} at 10%)")

    _log(f"\n  INTERPRETATION: In high-corr regimes, the long-short structure's diversification "
         f"benefit collapses. The question is whether signal alpha or market beta dominates.")

    # -- Chart -----------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))

    # Panel 1: Rolling correlation over time
    ax = axes[0]
    ax.plot(roll_corr.index, roll_corr.values, color=C_NEUTRAL, lw=1.2, alpha=0.8)
    ax.axhline(corr_p75, color=C_LOSS, ls="--", lw=1.2, label=f"75th pct ({corr_p75:.2f})")
    ax.axhline(corr_p25, color=C_GAIN, ls="--", lw=1.2, label=f"25th pct ({corr_p25:.2f})")
    ax.fill_between(roll_corr.index, roll_corr.values, corr_p75,
                    where=roll_corr.values >= corr_p75, color=C_LOSS, alpha=0.25,
                    label="High-corr stress")
    ax.set_title("Rolling 21-Day Avg Pairwise Correlation (BTC/ETH/SOL/AVAX/LINK)")
    ax.set_ylabel("Avg Pairwise Correlation")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1)

    # Panel 2: Strategy weekly returns coloured by correlation regime
    ax = axes[1]
    for _, row in pd.DataFrame({"ret": strat_c, "corr": weekly_corr_c}).iterrows():
        col = C_LOSS if row["corr"] >= corr_p75 else (C_GAIN if row["corr"] <= corr_p25 else C_NEUTRAL)
        ax.bar(row.name, row["ret"], color=col, alpha=0.7, width=5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("Weekly Strategy Returns by Correlation Regime")
    ax.set_ylabel("Weekly Return")
    legend_patches = [
        mpatches.Patch(color=C_LOSS,    label=f"High-corr >={corr_p75:.2f}"),
        mpatches.Patch(color=C_NEUTRAL, label="Mid-corr"),
        mpatches.Patch(color=C_GAIN,    label=f"Low-corr <={corr_p25:.2f}"),
    ]
    ax.legend(handles=legend_patches, fontsize=8)

    # Panel 3: Box plots by regime
    ax = axes[2]
    plot_data = [lo_rets.values * 100, mid_rets.values * 100, hi_rets.values * 100]
    bplot = ax.boxplot(plot_data, patch_artist=True, widths=0.5,
                       medianprops=dict(color="white", lw=2))
    colors_box = [C_GAIN, C_NEUTRAL, C_LOSS]
    for patch, c in zip(bplot["boxes"], colors_box):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    ax.set_xticklabels([
        f"Low-corr\n(n={len(lo_rets)})", f"Mid-corr\n(n={len(mid_rets)})",
        f"High-corr\n(n={len(hi_rets)})"
    ])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("Strategy Return Distribution by Correlation Regime")
    ax.set_ylabel("Weekly Return (%)")

    fig.suptitle("Correlation Stress Analysis -- Do Returns Degrade in High-Corr Markets?",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    path = CHART_DIR / "03_correlation_stress.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    _log(f"\n  -> {path}")
    return {
        "corr_p75": corr_p75, "corr_p25": corr_p25,
        "hi_sharpe": float(hi_rets.mean() / (hi_rets.std() + 1e-10) * np.sqrt(52)),
        "lo_sharpe": float(lo_rets.mean() / (lo_rets.std() + 1e-10) * np.sqrt(52)),
        "hi_mean": float(hi_rets.mean()), "lo_mean": float(lo_rets.mean()),
    }


# -- Analysis 4: Worst-Case Weekly Returns ------------------------------------

def analysis_4_worst_weeks(bt: dict, df: pd.DataFrame, strat: pd.Series, btc: pd.Series,
                           top_n: int = 5) -> list[dict]:
    _log("\n" + "=" * 70)
    _log("ANALYSIS 4 -- Worst-Case Weekly Return Decomposition")
    _log("=" * 70)

    worst_idx = strat.nsmallest(top_n).index
    worst_rows = []
    for rank, dt in enumerate(worst_idx, 1):
        rec = next((r for r in bt["records"] if r["date"] == dt), None)
        if rec is None:
            continue
        regime_str = REGIME_NAMES.get(rec["regime"], "Unknown")
        btc_ret = btc.get(dt, np.nan)
        contribs = rec["asset_contribs"]
        book_attr = rec["book_attr"]

        _log(f"\n  Rank {rank}: {dt}  strategy={rec['strat_ret']:+.2%}  "
             f"BTC={btc_ret:+.2%}  regime={regime_str}")
        _log(f"    Gross lev={rec['gross_leverage']:.3f}x  "
             f"Net exp={rec['net_exposure']:+.3f}  "
             f"Exposure scalar={rec['exposure_scalar']:.2f}")

        # Book attribution
        total_book = sum(abs(v) for v in book_attr.values())
        _log("    Book attribution (approximate sumsum regime_w x book_signal x asset_ret):")
        for bk, val in sorted(book_attr.items(), key=lambda x: x[1]):
            pct = val / (total_book + 1e-10) * 100
            _log(f"      {bk.upper()}: {val:+.4f}  ({pct:+.1f}% of |total book drag|)")

        # Per-asset
        _log("    Per-asset P&L contribution (weight x period_return):")
        for sym, contrib in sorted(contribs.items(), key=lambda x: x[1]):
            asset_ret = rec["asset_period_rets"].get(sym, np.nan)
            w = rec["weights"].get(sym, 0.0)
            _log(f"      {sym}: contrib={contrib:+.4f}  "
                 f"ret={asset_ret:+.4%}  weight={w:+.3f}")

        worst_rows.append({
            "rank": rank, "date": dt,
            "strat_ret": rec["strat_ret"], "btc_ret": btc_ret,
            "regime": regime_str,
            "gross_lev": rec["gross_leverage"],
            "net_exp": rec["net_exposure"],
            "exp_scalar": rec["exposure_scalar"],
            "book_attr": book_attr,
            "asset_contribs": contribs,
        })

    # -- Chart -----------------------------------------------------------------
    fig, axes = plt.subplots(top_n, 2, figsize=(14, 3.5 * top_n))

    for row_ax, wr in zip(range(top_n), worst_rows):
        dt = wr["date"]
        regime_str = wr["regime"]
        regime_color = REGIME_COLORS.get(
            next((k for k, v in REGIME_NAMES.items() if v == regime_str), 1), C_NEUTRAL)

        # Left: Asset contribution bar chart
        ax_l = axes[row_ax, 0]
        assets = list(wr["asset_contribs"].keys())
        vals_a = [wr["asset_contribs"].get(a, 0) * 100 for a in assets]
        cols_a = [C_LOSS if v < 0 else C_GAIN for v in vals_a]
        ax_l.barh(assets, vals_a, color=cols_a, alpha=0.8)
        ax_l.axvline(0, color="black", lw=0.8)
        ax_l.set_title(f"#{wr['rank']}: {dt}  strat={wr['strat_ret']:+.2%}  "
                       f"BTC={wr['btc_ret']:+.2%}  [{regime_str}]",
                       fontsize=10, color=regime_color)
        ax_l.set_xlabel("Contribution (%)")
        ax_l.set_ylabel("Asset")

        # Right: Book attribution
        ax_r = axes[row_ax, 1]
        books = ["tfl", "tfs", "ctl", "cts"]
        vals_b = [wr["book_attr"].get(b, 0) * 100 for b in books]
        cols_b = [BOOK_COLORS[b] for b in books]
        bars = ax_r.bar(books, vals_b, color=cols_b, alpha=0.8)
        ax_r.axhline(0, color="black", lw=0.8)
        ax_r.set_title(f"Book attribution  gross={wr['gross_lev']:.2f}x  "
                       f"net={wr['net_exp']:+.3f}  exp={wr['exp_scalar']:.2f}",
                       fontsize=10)
        ax_r.set_ylabel("Approx P&L (%)")
        for b, v in zip(bars, vals_b):
            ax_r.text(b.get_x() + b.get_width() / 2, v + (0.001 if v >= 0 else -0.001),
                      f"{v:+.3f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)

    fig.suptitle(f"Worst {top_n} Weekly Returns -- Decomposition by Asset & Book",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    path = CHART_DIR / "04_worst_weeks.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    _log(f"\n  -> {path}")
    return worst_rows


# -- Analysis 5: Left Tail Ratio -----------------------------------------------

def analysis_5_left_tail(strat: pd.Series, btc: pd.Series) -> dict:
    _log("\n" + "=" * 70)
    _log("ANALYSIS 5 -- Left Tail Ratio: PRISM vs BTC")
    _log("=" * 70)

    quantiles = np.arange(0.01, 0.16, 0.01)
    ratios = []
    _log(f"  {'Quantile':>10} {'PRISM':>10} {'BTC':>10} {'Ratio':>8}")
    for q in quantiles:
        ps = float(np.percentile(strat, q * 100))
        pb = float(np.percentile(btc,   q * 100))
        ratio = ps / pb if pb != 0 else np.nan
        ratios.append(ratio)
        _log(f"  {q:>10.0%} {ps:>10.3%} {pb:>10.3%} {ratio:>8.3f}")

    _log("\n  Ratio interpretation: < 1.0 = PRISM has smaller left-tail losses than BTC")
    _log("  (protective truncation of downside); > 1.0 = strategy amplifies tail losses")

    # -- Chart -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Empirical CDF comparison (left tails)
    ax0 = axes[0]
    bins = np.linspace(min(strat.min(), btc.min()) * 1.3, 0.05, 200)
    strat_cdf = np.array([(strat <= b).mean() for b in bins])
    btc_cdf   = np.array([(btc <= b).mean() for b in bins])
    ax0.plot(bins * 100, strat_cdf, color=C_PRISM, lw=2, label="PRISM")
    ax0.plot(bins * 100, btc_cdf,   color=C_BTC,   lw=2, label="BTC")
    ax0.fill_betweenx(strat_cdf, bins * 100, btc_cdf * 0 + bins * 100,
                      where=strat_cdf < btc_cdf, color=C_GAIN, alpha=0.2,
                      label="PRISM tail advantage")
    ax0.fill_betweenx(strat_cdf, bins * 100, btc_cdf * 0 + bins * 100,
                      where=strat_cdf > btc_cdf, color=C_LOSS, alpha=0.2,
                      label="PRISM tail disadvantage")
    ax0.set_xlim(bins[0] * 100, 0)
    ax0.set_ylim(0, 0.20)
    ax0.set_title("Left-Tail CDF: PRISM vs BTC")
    ax0.set_xlabel("Weekly Return (%)")
    ax0.set_ylabel("Cumulative Probability")
    ax0.legend()

    # Left tail ratio across quantiles
    ax1 = axes[1]
    q_pct = quantiles * 100
    ax1.plot(q_pct, ratios, "o-", color=C_PRISM, lw=2, ms=6)
    ax1.axhline(1.0, color="black", lw=1.2, ls="--", label="Ratio = 1.0 (parity)")
    ax1.fill_between(q_pct, ratios, 1.0,
                     where=np.array(ratios) < 1.0, color=C_GAIN, alpha=0.3,
                     label="PRISM tail truncation")
    ax1.fill_between(q_pct, ratios, 1.0,
                     where=np.array(ratios) > 1.0, color=C_LOSS, alpha=0.3,
                     label="PRISM tail amplification")
    ax1.set_title("Left Tail Ratio: VaR(PRISM) / VaR(BTC)")
    ax1.set_xlabel("Quantile (%)")
    ax1.set_ylabel("Ratio")
    ax1.legend()

    fig.suptitle("Left Tail Comparison -- Does PRISM Truncate Downside vs BTC?",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    path = CHART_DIR / "05_left_tail_comparison.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    _log(f"\n  -> {path}")

    avg_ratio_5pct = float(np.nanmean(ratios[:5]))
    _log(f"\n  Average left tail ratio (1st-5th pct): {avg_ratio_5pct:.3f}")
    return {"ratios": dict(zip(quantiles, ratios)), "avg_ratio_5pct": avg_ratio_5pct}


# -- Analysis 6: Drawdown Conditional Analysis ---------------------------------

def analysis_6_drawdown(bt: dict, df: pd.DataFrame, strat: pd.Series, btc: pd.Series,
                        top_n: int = 3) -> list[dict]:
    _log("\n" + "=" * 70)
    _log("ANALYSIS 6 -- Drawdown Conditional Analysis (Top-3 Episodes)")
    _log("=" * 70)

    equity = bt["equity"]
    dd_series = (equity / equity.cummax()) - 1

    def find_drawdown_episodes(dd: pd.Series, n: int = 3) -> list[dict]:
        equity_s = bt["equity"]
        episodes = []
        mask = np.ones(len(dd), dtype=bool)

        for _ in range(n):
            dd_masked = dd.copy()
            dd_masked[~mask] = 0
            if dd_masked.min() > -0.005:
                break
            trough_dt = dd_masked.idxmin()
            trough_val = float(dd_masked[trough_dt])

            # Peak: last all-time high before trough
            before_trough = equity_s[:trough_dt]
            peak_dt = before_trough.idxmax()

            # Recovery: first date after trough where equity >= 98% of peak value
            peak_val = float(equity_s[peak_dt])
            after_trough = equity_s[trough_dt:]
            recovery_candidates = after_trough[after_trough >= peak_val * 0.98]
            recovery_dt = recovery_candidates.index[0] if len(recovery_candidates) > 0 else equity_s.index[-1]

            episodes.append({
                "peak_dt": peak_dt,
                "trough_dt": trough_dt,
                "recovery_dt": recovery_dt,
                "drawdown": trough_val,
                "duration_peak_to_trough": (trough_dt - peak_dt).days,
                "duration_recovery": (recovery_dt - trough_dt).days,
            })
            # Mask out this episode
            peak_pos = dd.index.get_loc(peak_dt)
            recov_pos = min(dd.index.get_loc(recovery_dt) + 1, len(dd))
            mask[peak_pos:recov_pos] = False

        return sorted(episodes, key=lambda x: x["drawdown"])

    episodes = find_drawdown_episodes(dd_series, top_n)

    for i, ep in enumerate(episodes, 1):
        peak_dt, trough_dt, recovery_dt = ep["peak_dt"], ep["trough_dt"], ep["recovery_dt"]
        ep_strat = strat.loc[peak_dt:recovery_dt] if peak_dt in strat.index else strat.loc[strat.index >= peak_dt].iloc[:20]
        ep_btc = btc.loc[peak_dt:recovery_dt] if peak_dt in btc.index else pd.Series(dtype=float)

        _log(f"\n  Episode {i}: Peak={peak_dt}  Trough={trough_dt}  Recovery={recovery_dt}")
        _log(f"    Max drawdown: {ep['drawdown']:.2%}")
        _log(f"    Duration peak->trough: {ep['duration_peak_to_trough']} days  "
             f"trough->recovery: {ep['duration_recovery']} days")

        # BTC concurrent drawdown
        btc_equity = (1 + btc).cumprod()
        btc_ep = btc_equity.loc[peak_dt:trough_dt] if peak_dt in btc_equity.index else btc_equity.iloc[:1]
        if len(btc_ep) >= 2:
            btc_dd = float((btc_ep.iloc[-1] / btc_ep.iloc[0]) - 1)
            _log(f"    BTC concurrent return (peak->trough): {btc_dd:+.2%}")
        else:
            btc_dd = np.nan
            _log(f"    BTC concurrent return: N/A (dates not aligned)")

        # Regime breakdown during episode
        if peak_dt in df.index and trough_dt in df.index:
            ep_df = df.loc[peak_dt:trough_dt]
            regime_counts = ep_df["regime"].value_counts()
            total_ep_weeks = len(ep_df)
            _log(f"    Regime breakdown ({total_ep_weeks} weeks):")
            for reg_int, cnt in regime_counts.items():
                _log(f"      {REGIME_NAMES.get(reg_int, str(reg_int))}: "
                     f"{cnt} weeks ({cnt/total_ep_weeks:.0%})")

            # Book attribution during episode
            avg_book_drag = {bk: float(ep_df[f"book_{bk}"].mean())
                             for bk in ["tfl", "tfs", "ctl", "cts"]}
            worst_book = min(avg_book_drag, key=avg_book_drag.get)
            _log(f"    Avg weekly book attribution:")
            for bk, v in sorted(avg_book_drag.items(), key=lambda x: x[1]):
                _log(f"      {bk.upper()}: {v:+.5f}/wk")

            # Per-asset contribution
            asset_cols = [c for c in ep_df.columns if c.startswith("asset_")]
            avg_asset = {c.replace("asset_", ""): float(ep_df[c].mean()) for c in asset_cols}
            worst_asset = min(avg_asset, key=avg_asset.get)
            _log(f"    Worst contributor: {worst_asset} ({avg_asset[worst_asset]:+.5f}/wk avg)")

        ep["btc_dd"] = btc_dd

    # -- Chart -----------------------------------------------------------------
    fig, axes = plt.subplots(top_n + 1, 1, figsize=(14, 4 * (top_n + 1)))

    # Top panel: full underwater curve
    ax_full = axes[0]
    ax_full.fill_between(dd_series.index, dd_series.values * 100, 0,
                         color=C_LOSS, alpha=0.5, label="PRISM drawdown")
    # Overlay BTC drawdown
    btc_equity_full = (1 + btc).cumprod()
    btc_dd_full = (btc_equity_full / btc_equity_full.cummax() - 1)
    btc_dd_aligned = btc_dd_full.reindex(dd_series.index, method="ffill")
    ax_full.plot(dd_series.index, btc_dd_aligned * 100, color=C_BTC,
                 lw=1.5, alpha=0.7, label="BTC drawdown")
    ax_full.axhline(0, color="black", lw=0.8)
    # Shade each episode
    ep_colors = ["#E53935", "#8E24AA", "#1976D2"]
    for ep, ec in zip(episodes, ep_colors):
        ax_full.axvspan(ep["peak_dt"], ep["recovery_dt"], color=ec, alpha=0.12)
    ax_full.set_title("Full Drawdown History: PRISM vs BTC")
    ax_full.set_ylabel("Drawdown (%)")
    ax_full.legend()

    # Per-episode panels
    for ax_ep, ep, ec, ep_num in zip(axes[1:], episodes, ep_colors, range(1, top_n + 1)):
        p_dt, t_dt, r_dt = ep["peak_dt"], ep["trough_dt"], ep["recovery_dt"]
        margin_days = pd.Timedelta(days=14)
        plot_start = max(p_dt - margin_days, equity.index[0])
        plot_end   = min(r_dt + margin_days, equity.index[-1])

        ep_equity = equity.loc[plot_start:plot_end]
        ep_equity_norm = ep_equity / float(equity.loc[p_dt])
        ep_btc = btc_equity_full.reindex(ep_equity.index, method="ffill")
        ep_btc_norm = ep_btc / float(ep_btc.iloc[0]) if len(ep_btc) > 0 else pd.Series(dtype=float)

        ax_ep.plot(ep_equity_norm.index, ep_equity_norm.values, color=C_PRISM, lw=2, label="PRISM")
        if len(ep_btc_norm) > 0:
            ax_ep.plot(ep_btc_norm.index, ep_btc_norm.values, color=C_BTC, lw=1.5,
                       alpha=0.8, label="BTC")
        ax_ep.axvline(p_dt, color=ec, ls="--", lw=1.5, label=f"Peak")
        ax_ep.axvline(t_dt, color=C_LOSS, ls="-", lw=2, label=f"Trough {ep['drawdown']:.1%}")
        ax_ep.axhline(1.0, color="black", lw=0.8, ls="--")

        # Regime background shading
        if p_dt in df.index and t_dt in df.index:
            ep_reg = df.loc[plot_start:plot_end, "regime"].reindex(ep_equity.index, method="ffill")
            for dt_r, reg_int in ep_reg.items():
                rc = REGIME_COLORS.get(reg_int, C_NEUTRAL)
                idx_r = ep_equity.index.get_loc(dt_r)
                ax_ep.axvspan(dt_r, ep_equity.index[min(idx_r + 6, len(ep_equity.index) - 1)],
                              color=rc, alpha=0.06)

        ax_ep.set_title(f"Episode {ep_num}: {p_dt} -> {t_dt} ({ep['drawdown']:.1%} DD)  "
                        f"Duration: {ep['duration_peak_to_trough']}d to trough",
                        fontsize=10)
        ax_ep.set_ylabel("Indexed (peak=1.0)")
        ax_ep.legend(fontsize=8)

    fig.suptitle("Drawdown Episodes -- Conditional Analysis", fontsize=13, y=1.01)
    plt.tight_layout()
    path = CHART_DIR / "06_drawdown_episodes.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    _log(f"\n  -> {path}")
    return episodes


# -- Analysis 7: Stress Scenario Replay ---------------------------------------

def analysis_7_stress_replay(bt: dict, df: pd.DataFrame, strat: pd.Series, btc: pd.Series) -> dict:
    _log("\n" + "=" * 70)
    _log("ANALYSIS 7 -- Stress Scenario Replay")
    _log("=" * 70)

    EVENTS = {
        "Luna Crash": {
            "start": pd.Timestamp("2022-04-22"),
            "end":   pd.Timestamp("2022-06-03"),
            "description": "UST depegged May 9; LUNA from ~$80-><$0.01 in 72h",
        },
        "FTX Collapse": {
            "start": pd.Timestamp("2022-10-28"),
            "end":   pd.Timestamp("2022-12-02"),
            "description": "CoinDesk FTT report Nov 2; FTX halted Nov 8; Ch.11 Nov 11",
        },
        "2022 Q1 Bear": {
            "start": pd.Timestamp("2022-01-01"),
            "end":   pd.Timestamp("2022-04-08"),
            "description": "Broad crypto winter onset; BTC -46% in Q1 2022",
        },
        "2023 Recovery": {
            "start": pd.Timestamp("2023-01-06"),
            "end":   pd.Timestamp("2023-04-14"),
            "description": "Post-FTX recovery; BTC +75% Jan-Apr 2023 (positive control)",
        },
        "2024 Q1 Breakout": {
            "start": pd.Timestamp("2024-01-12"),
            "end":   pd.Timestamp("2024-04-05"),
            "description": "Bitcoin ETF approval Jan 11; BTC +85% to ATH (positive control)",
        },
    }

    all_results = {}
    for event_name, ev in EVENTS.items():
        ev_start, ev_end = ev["start"], ev["end"]
        ev_strat = strat.loc[(strat.index >= ev_start) & (strat.index <= ev_end)]
        ev_btc   = btc.loc[(btc.index >= ev_start) & (btc.index <= ev_end)]

        if len(ev_strat) < 2:
            _log(f"\n  {event_name}: NO DATA in date range {str(ev_start)[:10]} -> {str(ev_end)[:10]}")
            continue

        cum_strat = float((1 + ev_strat).prod() - 1)
        cum_btc   = float((1 + ev_btc).prod() - 1) if len(ev_btc) > 0 else np.nan
        worst_wk  = float(ev_strat.min())
        best_wk   = float(ev_strat.max())
        n_weeks   = len(ev_strat)
        n_down    = int((ev_strat < 0).sum())

        _log(f"\n  -- {event_name} --")
        _log(f"  {ev['description']}")
        _log(f"  Period: {str(ev_start)[:10]} -> {str(ev_end)[:10]}  ({n_weeks} weeks)")
        _log(f"  Strategy cumulative: {cum_strat:+.2%}  |  "
             f"BTC cumulative: {cum_btc:+.2%}")
        _log(f"  Worst week: {worst_wk:+.2%}  Best week: {best_wk:+.2%}  "
             f"Down weeks: {n_down}/{n_weeks}")

        # Regime breakdown
        if any(d in df.index for d in ev_strat.index):
            ev_df = df.loc[df.index.intersection(ev_strat.index)]
            if len(ev_df) > 0:
                regime_counts = ev_df["regime"].value_counts()
                _log("  Regime mix:")
                for reg_int, cnt in regime_counts.items():
                    _log(f"    {REGIME_NAMES.get(reg_int, str(reg_int))}: "
                         f"{cnt}/{n_weeks} weeks ({cnt/n_weeks:.0%})")
                avg_gross = float(ev_df["gross_lev"].mean())
                _log(f"  Avg gross leverage: {avg_gross:.3f}x")

        # Week-by-week
        _log("  Week-by-week:")
        _log(f"  {'Date':>12}  {'Strat':>8}  {'BTC':>8}  {'Regime':>10}  "
             f"{'Gross':>6}  {'Net':>7}")
        for dt in ev_strat.index:
            sr = float(ev_strat.loc[dt])
            br = float(btc.loc[dt]) if dt in btc.index else np.nan
            if dt in df.index:
                row = df.loc[dt]
                rg = REGIME_NAMES.get(int(row["regime"]), "?")
                gl = float(row["gross_lev"])
                ne = float(row["net_exp"])
            else:
                rg, gl, ne = "?", np.nan, np.nan
            br_str = f"{br:+.2%}" if not np.isnan(br) else "  N/A "
            gl_str = f"{gl:.3f}" if not np.isnan(gl) else " N/A"
            ne_str = f"{ne:+.3f}" if not np.isnan(ne) else "  N/A"
            _log(f"  {str(dt)[:10]:>12}  {sr:+.3%}  {br_str:>8}  "
                 f"{rg:>10}  {gl_str:>6}  {ne_str:>7}")

        all_results[event_name] = {
            "cum_strat": cum_strat, "cum_btc": cum_btc,
            "worst_week": worst_wk, "best_week": best_wk,
            "n_weeks": n_weeks, "n_down": n_down,
        }

    # -- Chart -----------------------------------------------------------------
    events_with_data = [(nm, ev, all_results[nm])
                        for nm, ev in EVENTS.items() if nm in all_results]
    n_events = len(events_with_data)
    if n_events == 0:
        _log("  No event data available for chart.")
        return all_results

    fig, axes = plt.subplots(n_events, 2, figsize=(16, 4 * n_events))
    if n_events == 1:
        axes = axes.reshape(1, -1)

    event_palette = ["#B71C1C", "#6A1B9A", "#1A237E", "#1B5E20", "#E65100"]

    for row_i, (ev_name, ev, ev_res) in enumerate(events_with_data):
        ev_start, ev_end = ev["start"], ev["end"]
        color = event_palette[row_i % len(event_palette)]
        margin = pd.Timedelta(days=14)
        plot_start = max(ev_start - margin, strat.index[0])
        plot_end   = min(ev_end + margin, strat.index[-1])

        # Panel: cumulative returns during event
        ax_l = axes[row_i, 0]
        ev_s = strat.loc[(strat.index >= plot_start) & (strat.index <= plot_end)]
        ev_b = btc.loc[(btc.index >= plot_start) & (btc.index <= plot_end)]
        strat_cum = (1 + ev_s).cumprod()
        btc_cum   = (1 + ev_b).cumprod()
        strat_norm = strat_cum / strat_cum.iloc[0]
        btc_norm   = btc_cum   / btc_cum.iloc[0] if len(btc_cum) > 0 else pd.Series(dtype=float)

        ax_l.plot(strat_norm.index, strat_norm.values, color=C_PRISM, lw=2, label="PRISM")
        if len(btc_norm) > 0:
            ax_l.plot(btc_norm.index, btc_norm.values, color=C_BTC, lw=1.5, alpha=0.8,
                      label="BTC")
        ax_l.axvspan(ev_start, ev_end, color=color, alpha=0.12, label="Event window")
        ax_l.axhline(1.0, color="black", lw=0.8, ls="--")
        ax_l.set_title(f"{ev_name}\n{str(ev_start)[:10]} -> {str(ev_end)[:10]}", fontsize=10)
        ax_l.set_ylabel("Indexed Return")
        ax_l.legend(fontsize=8)

        # Panel: weekly bars
        ax_r = axes[row_i, 1]
        ev_s_core = strat.loc[(strat.index >= ev_start) & (strat.index <= ev_end)]
        ev_b_core = btc.loc[(btc.index >= ev_start) & (btc.index <= ev_end)]
        w = 3
        x = np.arange(len(ev_s_core))
        bars_s = ax_r.bar(x - 0.22, ev_s_core.values * 100, width=0.38,
                          color=[C_GAIN if v >= 0 else C_LOSS for v in ev_s_core.values],
                          alpha=0.85, label="PRISM")
        if len(ev_b_core) > 0:
            ev_b_al = ev_b_core.reindex(ev_s_core.index)
            bars_b = ax_r.bar(x + 0.22, ev_b_al.values * 100, width=0.38,
                              color=C_BTC, alpha=0.55, label="BTC")
        ax_r.axhline(0, color="black", lw=0.8)
        ax_r.set_xticks(x)
        ax_r.set_xticklabels([str(d)[:10] for d in ev_s_core.index],
                             rotation=45, ha="right", fontsize=7)
        ax_r.set_title(f"Cum: PRISM {ev_res['cum_strat']:+.1%} | "
                       f"BTC {ev_res['cum_btc']:+.1%}" if not np.isnan(ev_res['cum_btc'])
                       else f"Cum: PRISM {ev_res['cum_strat']:+.1%}", fontsize=10)
        ax_r.set_ylabel("Weekly Return (%)")
        ax_r.legend(fontsize=8)

    fig.suptitle("Stress Scenario Replay -- Week-by-Week Strategy Behavior",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    path = CHART_DIR / "07_stress_replay.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    _log(f"\n  -> {path}")
    return all_results


# -- Summary Save -------------------------------------------------------------

def save_summary() -> None:
    summary_path = SCRIPT_DIR / "tail_risk_summary.txt"
    with open(summary_path, "w") as f:
        f.write("\n".join(SUMMARY_LINES))
    print(f"\n[summary] Written to {summary_path}")


# -- Main ---------------------------------------------------------------------

def main() -> None:
    print("=" * 70)
    print("PRISM TAIL RISK ANALYSIS")
    print("=" * 70)

    bt = run_detailed_backtest(nav=20_000)
    df, strat, btc = _build_df(bt)

    # Headline backtest stats
    equity = bt["equity"]
    total_ret  = float(equity.iloc[-1] / equity.iloc[0] - 1)
    n_weeks    = len(strat)
    years      = n_weeks * 7 / 365
    cagr       = float((1 + total_ret) ** (1 / max(years, 0.01)) - 1)
    max_dd     = float((equity / equity.cummax() - 1).min())
    ann_sharpe = float(strat.mean() / (strat.std() + 1e-10) * np.sqrt(52))

    _log("\n" + "=" * 70)
    _log("BACKTEST BASELINE (IN-SAMPLE -- do not trade on this)")
    _log("=" * 70)
    _log(f"  Period:     {str(strat.index[0])[:10]} -> {str(strat.index[-1])[:10]}")
    _log(f"  Weeks:      {n_weeks}")
    _log(f"  CAGR:       {cagr:+.2%}")
    _log(f"  Max DD:     {max_dd:.2%}")
    _log(f"  Ann Sharpe: {ann_sharpe:.3f}")
    _log(f"  Strat vol:  {strat.std() * np.sqrt(52):.2%}")
    _log(f"  BTC vol:    {btc.std() * np.sqrt(52):.2%}")

    m1  = analysis_1_cvar(strat, btc)
    m2  = analysis_2_evt(strat, btc)
    m3  = analysis_3_correlation(bt, df, strat)
    m4  = analysis_4_worst_weeks(bt, df, strat, btc)
    m5  = analysis_5_left_tail(strat, btc)
    m6  = analysis_6_drawdown(bt, df, strat, btc)
    m7  = analysis_7_stress_replay(bt, df, strat, btc)

    _log("\n" + "=" * 70)
    _log("FILES GENERATED")
    _log("=" * 70)
    for f in sorted(CHART_DIR.glob("*.png")):
        _log(f"  {f}")
    _log(f"  {SCRIPT_DIR / 'tail_risk_summary.txt'}")

    save_summary()
    print("\n[DONE]")

    # Wiki ingest
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
        from src.wiki.ingest import ingest
        ingest(source="analysis", module="tail_risk")
    except Exception as _e:
        print(f"[wiki] ingest skipped: {_e}", file=sys.stderr)


if __name__ == "__main__":
    main()

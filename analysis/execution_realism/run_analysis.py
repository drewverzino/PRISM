# analysis/execution_realism/run_analysis.py
"""Execution realism validation: slippage, delay, capacity, funding stress, regime CPCV.

Run:
    uv run python analysis/execution_realism/run_analysis.py

Writes all results to analysis/execution_realism/ (CSV + PNG).
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from src.config import DEFAULT_SYMBOLS
from src.data.store import DataStore
from src.portfolio.costs import DEFAULT_COST_BPS
from src.validation.cpcv import run_cpcv
from analysis.execution_realism.pipeline_base import run_pipeline_with_history, _DEFAULT_DB

OUT = Path(__file__).parent
_DB = _DEFAULT_DB
OUT.mkdir(exist_ok=True)

# -- Impact coefficients per asset (permanent parameters -- not optimized) ------
IMPACT_COEFF = {"BTC": 0.1, "ETH": 0.1, "SOL": 0.3, "AVAX": 0.5, "LINK": 0.5}
AUM_LEVELS   = [20_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]

REGIME_TRENDING = 0
REGIME_CHOPPY   = 1
REGIME_STRESS   = 2

STRESS_SCENARIOS = [
    # (ann_rate_pct, duration_weeks, label)
    ( 50,  4, "+50% ann, 4w"),
    ( 50,  8, "+50% ann, 8w"),
    (100,  4, "+100% ann, 4w"),
    (100,  8, "+100% ann, 8w"),
    (200,  4, "+200% ann, 4w"),
    (200,  8, "+200% ann, 8w"),
    (-50,  4, "-50% ann, 4w"),
    (-50,  8, "-50% ann, 8w"),
]


# -- Utilities -----------------------------------------------------------------

def _sharpe(s: pd.Series) -> float:
    if len(s) < 2 or s.std() < 1e-10:
        return 0.0
    return float(s.mean() / s.std() * np.sqrt(52))

def _cagr(s: pd.Series) -> float:
    if len(s) == 0:
        return 0.0
    return float((1 + s).prod() ** (52 / len(s)) - 1)

def _maxdd(s: pd.Series) -> float:
    curve = (1 + s).cumprod()
    return float((curve / curve.cummax() - 1).min())

def _metrics(s: pd.Series) -> dict:
    return {"sharpe": _sharpe(s), "cagr": _cagr(s), "max_dd": _maxdd(s), "n": len(s)}


# -- ADV loader ----------------------------------------------------------------

def load_adv(symbols: list[str], window: int = 90) -> dict[str, float]:
    """Average daily USD volume per asset from ohlcv_spot (90-day rolling mean)."""
    store = DataStore(str(_DB))
    adv: dict[str, float] = {}
    for sym in symbols:
        df = store.query("ohlcv_spot", symbol=sym)
        if df.empty or "volume" not in df.columns or "close" not in df.columns:
            adv[sym] = 1e9  # $1B fallback
            continue
        vol_usd = df["volume"] * df["close"]
        avg = vol_usd.rolling(window, min_periods=window // 2).mean().dropna()
        adv[sym] = float(avg.mean()) if len(avg) > 0 else 1e9
    store.close()
    return adv


# -- Analysis 1: Volume-dependent slippage / AUM sweep ------------------------

def market_impact_cost(
    delta_weight: float,
    asset: str,
    nav: float,
    adv: dict[str, float],
) -> float:
    """Total cost (fraction of NAV) for one weight-change trade.

    Formula: cost_frac = |Dw| x (base_bps + impact x sqrt(trade_usd / adv))
    where base_bps = DEFAULT_COST_BPS[asset], impact = IMPACT_COEFF[asset].
    """
    base = DEFAULT_COST_BPS.get(asset, 0.0020)
    impact = IMPACT_COEFF.get(asset, 0.3)
    trade_usd = abs(delta_weight) * nav
    adv_usd = adv.get(asset, 1e9)
    slippage_rate = base + impact * (trade_usd / adv_usd) ** 0.5
    return abs(delta_weight) * slippage_rate


def run_aum_sweep(pipeline: dict, adv: dict[str, float]) -> pd.DataFrame:
    """Backtest at each AUM level using volume-dependent slippage.

    Uses pre-computed weights_hist so signals/regime are not re-run.
    At higher NAV: same weight fractions -> larger USD trades -> more slippage.
    """
    weights_hist = pipeline["weights_hist"]
    symbols = pipeline["symbols"]
    rows = []

    for aum in AUM_LEVELS:
        weekly_rets: list[float] = []
        for rec in weights_hist:
            gross = rec["port_ret_gross"]
            funding_pnl = rec["funding_pnl"]

            total_cost = 0.0
            for sym in symbols:
                dw = rec["weights"].get(sym, 0.0) - rec["prev_weights"].get(sym, 0.0)
                total_cost += market_impact_cost(dw, sym, aum, adv)

            weekly_rets.append(gross - total_cost + funding_pnl)

        s = pd.Series(weekly_rets)
        m = _metrics(s)
        m["aum"] = aum
        rows.append(m)

    return pd.DataFrame(rows).set_index("aum")


def report_aum_sweep(df: pd.DataFrame) -> None:
    print("\n=== Analysis 1: AUM Sweep (Volume-Dependent Slippage) ===")
    print(df[["sharpe", "cagr", "max_dd"]].to_string(
        formatters={"sharpe": "{:.3f}".format, "cagr": "{:.1%}".format,
                    "max_dd": "{:.1%}".format}
    ))
    below_1 = df[df["sharpe"] < 1.0]
    if below_1.empty:
        print(f"\n  Sharpe stays above 1.0 through ${AUM_LEVELS[-1]:,.0f} AUM -- capacity not binding in this range")
    else:
        ceiling = below_1.index[0]
        print(f"\n  Sharpe drops below 1.0 at AUM = ${ceiling:,.0f}")

    df[["sharpe", "cagr", "max_dd"]].to_csv(OUT / "aum_sweep.csv")

    fig, ax = plt.subplots(figsize=(9, 4))
    labels = [f"${x/1e3:.0f}K" if x < 1e6 else "$1M" for x in df.index]
    ax.plot(labels, df["sharpe"], marker="o", linewidth=2)
    ax.axhline(1.0, color="red", linestyle="--", linewidth=0.8, label="Sharpe=1.0")
    ax.set_title("Annualized Sharpe vs AUM (Volume-Dependent Slippage)")
    ax.set_xlabel("AUM"); ax.set_ylabel("Annualized Sharpe")
    ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "aum_sweep.png", dpi=150)
    plt.close(fig)
    print("  -> Saved aum_sweep.csv, aum_sweep.png")


# -- Analysis 2: Rebalance delay sensitivity -----------------------------------

def run_delay_sensitivity(pipeline: dict) -> pd.DataFrame:
    """Re-run portfolio loop with rebalance shifted by 0/1/2/3 days.

    Signals and regime states are pre-computed; only the execution date shifts.
    """
    from src.portfolio.constructor import compute_target_weights, apply_granularity_filter
    from src.portfolio.costs import compute_tiered_cost, compute_funding_carry

    net_forecast   = pipeline["net_forecast"]
    conviction     = pipeline["conviction"]
    regime_weights = pipeline["regime_weights"]
    returns_panel  = pipeline["returns_panel"]
    funding_panel  = pipeline["funding_panel"]
    symbols        = pipeline["symbols"]
    fs             = pipeline["fs"]
    base_rebal     = pipeline["rebal_dates"]

    # Normalise all time-indexed DataFrames to DatetimeIndex so Timestamp comparisons work
    net_forecast   = net_forecast.copy();   net_forecast.index   = pd.DatetimeIndex(net_forecast.index)
    conviction     = conviction.copy();     conviction.index     = pd.DatetimeIndex(conviction.index)
    regime_weights = regime_weights.copy(); regime_weights.index = pd.DatetimeIndex(regime_weights.index)
    returns_panel  = returns_panel.copy();  returns_panel.index  = pd.DatetimeIndex(returns_panel.index)
    funding_panel  = funding_panel.copy();  funding_panel.index  = pd.DatetimeIndex(funding_panel.index)

    rows = []

    # Normalise returns_panel index to DatetimeIndex for Timedelta arithmetic
    rp_idx = pd.DatetimeIndex(returns_panel.index)

    for delay in [0, 1, 2, 3]:
        shifted: list = []
        for d in base_rebal:
            d_ts = pd.Timestamp(d)
            target = d_ts + pd.Timedelta(days=delay)
            idx = rp_idx.searchsorted(target)
            idx = min(idx, len(rp_idx) - 1)
            shifted.append(rp_idx[idx])
        rebal_dates = pd.DatetimeIndex(shifted)

        prev_weights: pd.Series | None = None
        weekly_rets: list[float] = []

        for i, dt in enumerate(rebal_dates[:-1]):
            next_dt = rebal_dates[i + 1]

            fc_idx = min(net_forecast.index.searchsorted(dt), len(net_forecast.index) - 1)
            fc_dt  = net_forecast.index[fc_idx]

            forecasts_t  = net_forecast.loc[fc_dt]
            conviction_t = conviction.loc[fc_dt]
            vol_t = pd.Series({
                sym: (fs.parkinson_vol(sym, 21).reindex([fc_dt]).iloc[0]
                      if fc_dt in fs.parkinson_vol(sym, 21).index else 0.5)
                for sym in symbols
            })
            exposure = regime_weights.loc[fc_dt, "exposure_scalar"] if fc_dt in regime_weights.index else 0.7

            dt_idx = returns_panel.index.searchsorted(dt)
            avg_corr = 0.5
            if dt_idx >= 30:
                tail = returns_panel.iloc[dt_idx - 30:dt_idx].dropna(axis=1, how="all").dropna()
                if tail.shape[1] >= 2:
                    cm = tail.corr().values.copy()
                    np.fill_diagonal(cm, 0)
                    nn = cm.shape[0]
                    avg_corr = cm.sum() / (nn * (nn - 1)) if nn > 1 else 0.5

            weights = compute_target_weights(
                forecasts_t, conviction_t, vol_t, nav=20_000,
                exposure_scalar=exposure, avg_correlation=avg_corr,
            )
            weights = apply_granularity_filter(weights, 20_000)

            period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
            period_rets = returns_panel.loc[period_mask]
            if period_rets.empty:
                weekly_rets.append(0.0)
                prev_weights = weights.copy()
                continue

            period_total = period_rets.sum()
            port_ret = sum(weights.get(sym, 0) * period_total.get(sym, 0) for sym in symbols)
            txn_cost = compute_tiered_cost(weights, prev_weights, DEFAULT_COST_BPS)
            fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
            fund_rates = (funding_panel.iloc[fund_idx] if fund_idx >= 0
                          else pd.Series(0.0, index=symbols))
            funding_pnl = compute_funding_carry(weights, fund_rates)
            weekly_rets.append(port_ret - txn_cost + funding_pnl)
            prev_weights = weights.copy()

        s = pd.Series(weekly_rets)
        m = _metrics(s)
        m["delay_days"] = delay
        rows.append(m)

    return pd.DataFrame(rows).set_index("delay_days")


def report_delay_sensitivity(df: pd.DataFrame) -> None:
    print("\n=== Analysis 2: Rebalance Delay Sensitivity ===")
    print(df[["sharpe", "cagr", "max_dd"]].to_string(
        formatters={"sharpe": "{:.3f}".format, "cagr": "{:.1%}".format,
                    "max_dd": "{:.1%}".format}
    ))
    base_sharpe = df.loc[0, "sharpe"]
    for delay in [1, 2, 3]:
        delta = df.loc[delay, "sharpe"] - base_sharpe
        print(f"  Delay +{delay}d -> DSharpe = {delta:+.3f}")
    df[["sharpe", "cagr", "max_dd"]].to_csv(OUT / "delay_sensitivity.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, col, label in zip(axes, ["sharpe", "cagr", "max_dd"],
                               ["Annualized Sharpe", "CAGR", "Max Drawdown"]):
        ax.bar(df.index.astype(str), df[col])
        ax.set_title(label); ax.set_xlabel("Delay (days)")
    fig.suptitle("Rebalance Delay Sensitivity", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "delay_sensitivity.png", dpi=150)
    plt.close(fig)
    print("  -> Saved delay_sensitivity.csv, delay_sensitivity.png")


# -- Analysis 3: Capacity analysis ---------------------------------------------

def run_capacity_analysis(pipeline: dict, adv: dict[str, float]) -> dict:
    """Compute fraction of ADV each rebalance trade represents at $20K NAV.

    Capacity ceiling = NAV at which peak trade > 1% of ADV for any asset.
    """
    weights_hist = pipeline["weights_hist"]
    symbols      = pipeline["symbols"]
    NAV = 20_000.0

    rows = []
    for rec in weights_hist:
        for sym in symbols:
            dw = abs(rec["weights"].get(sym, 0.0) - rec["prev_weights"].get(sym, 0.0))
            trade_usd = dw * NAV
            adv_usd   = adv.get(sym, 1e9)
            pct_adv   = trade_usd / adv_usd if adv_usd > 0 else 0.0
            rows.append({"date": rec["date"], "symbol": sym,
                         "trade_usd": trade_usd, "pct_adv": pct_adv})

    df = pd.DataFrame(rows)
    per_asset = df.groupby("symbol")["pct_adv"].agg(
        mean_pct_adv="mean",
        max_pct_adv="max",
        p95_pct_adv=lambda x: x.quantile(0.95),
    )

    ceilings: dict[str, float] = {}
    for sym in symbols:
        if sym in per_asset.index:
            peak = per_asset.loc[sym, "max_pct_adv"]
        else:
            peak = 0.0
        ceilings[sym] = (NAV * 0.01 / peak) if peak > 0 else float("inf")

    binding_asset   = min(ceilings, key=lambda k: ceilings[k])
    binding_ceiling = ceilings[binding_asset]

    return {
        "per_asset": per_asset,
        "ceilings": ceilings,
        "binding_asset":   binding_asset,
        "binding_ceiling": binding_ceiling,
        "raw_df": df,
    }


def report_capacity(result: dict, adv: dict[str, float]) -> None:
    print("\n=== Analysis 3: Market Impact / Capacity ===")
    print("\n  ADV (90-day avg daily USD volume):")
    for sym, v in adv.items():
        print(f"    {sym:5s}: ${v:>18,.0f}")

    print("\n  % of ADV per rebalance trade (at $20K NAV):")
    print(result["per_asset"].to_string(
        formatters={c: "{:.6%}".format for c in result["per_asset"].columns}
    ))

    print("\n  Capacity ceilings (NAV at which peak trade = 1% of ADV):")
    for sym, v in result["ceilings"].items():
        cap_str = f"${v:,.0f}" if v < 1e15 else "unlimited"
        print(f"    {sym:5s}: {cap_str}")
    print(f"\n  Binding constraint: {result['binding_asset']} at ${result['binding_ceiling']:,.0f}")

    result["per_asset"].to_csv(OUT / "capacity_per_asset.csv")
    pd.DataFrame([{"symbol": k, "capacity_usd": v}
                  for k, v in result["ceilings"].items()]).to_csv(
        OUT / "capacity_ceilings.csv", index=False
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    syms = list(result["ceilings"].keys())
    caps = [min(result["ceilings"][s], 5e6) for s in syms]
    ax.bar(syms, [c / 1e3 for c in caps])
    ax.set_title("Practical Capacity Ceiling by Asset (1% ADV limit, capped at $5M display)")
    ax.set_ylabel("Capacity ($K NAV)"); ax.set_xlabel("Asset")
    fig.tight_layout()
    fig.savefig(OUT / "capacity_ceilings.png", dpi=150)
    plt.close(fig)
    print("  -> Saved capacity_per_asset.csv, capacity_ceilings.csv, capacity_ceilings.png")


# -- Analysis 4: Funding rate stress test --------------------------------------

def run_funding_stress(pipeline: dict) -> dict:
    """Simulate sustained extreme funding environments.

    For each scenario, replaces the last `duration_weeks` periods' funding P&L
    with a stressed annualized rate applied to held short weights.
    """
    weekly_rets_base = pipeline["weekly_rets"]
    weights_hist     = pipeline["weights_hist"]
    symbols          = pipeline["symbols"]

    actual_funding = pd.Series(
        [rec.get("funding_pnl", 0.0) for rec in weights_hist],
        index=weekly_rets_base.index,
    )
    base_sharpe = _sharpe(weekly_rets_base)

    scenario_rows = []

    for ann_rate_pct, duration_weeks, label in STRESS_SCENARIOS:
        ann_rate = ann_rate_pct / 100.0
        stressed = weekly_rets_base.copy()

        n = min(duration_weeks, len(weights_hist))
        for j in range(-n, 0):
            rec = weights_hist[j]
            idx_label = stressed.index[len(stressed) + j]

            # Funding P&L for short positions at stressed rate
            stressed_pnl = sum(
                abs(rec["weights"].get(sym, 0.0)) * ann_rate / 52
                for sym in symbols
                if rec["weights"].get(sym, 0.0) < 0
            )

            actual_pnl = rec.get("funding_pnl", 0.0)
            delta = stressed_pnl - actual_pnl
            stressed.loc[idx_label] += delta

        stressed_sharpe = _sharpe(stressed)
        stressed_cagr   = _cagr(stressed)
        period_drag     = float((stressed - weekly_rets_base).sum())

        scenario_rows.append({
            "scenario":        label,
            "ann_rate_pct":    ann_rate_pct,
            "duration_weeks":  duration_weeks,
            "stressed_sharpe": stressed_sharpe,
            "delta_sharpe":    stressed_sharpe - base_sharpe,
            "stressed_cagr":   stressed_cagr,
            "period_impact":   period_drag,
        })

    return {
        "actual_funding_total": float(actual_funding.sum()),
        "actual_funding_ann":   float(actual_funding.mean() * 52),
        "base_sharpe":          base_sharpe,
        "scenarios":            pd.DataFrame(scenario_rows).set_index("scenario"),
    }


def report_funding_stress(result: dict) -> None:
    print("\n=== Analysis 4: Funding Rate Stress Test ===")
    print(f"  Actual funding P&L (total IS period):  {result['actual_funding_total']:+.4f}")
    print(f"  Annualised funding contribution:        {result['actual_funding_ann']*100:+.3f}% of NAV/yr")
    print(f"  Base Sharpe:                            {result['base_sharpe']:.3f}")
    print()
    cols = ["stressed_sharpe", "delta_sharpe", "stressed_cagr", "period_impact"]
    print(result["scenarios"][cols].to_string(
        formatters={
            "stressed_sharpe": "{:.3f}".format,
            "delta_sharpe":    "{:+.3f}".format,
            "stressed_cagr":   "{:.1%}".format,
            "period_impact":   "{:+.4f}".format,
        }
    ))
    result["scenarios"].to_csv(OUT / "funding_stress.csv")

    fig, ax = plt.subplots(figsize=(11, 4))
    scen = result["scenarios"]
    colors = ["steelblue" if d >= 0 else "crimson" for d in scen["delta_sharpe"]]
    ax.bar(range(len(scen)), scen["delta_sharpe"], color=colors)
    ax.set_xticks(range(len(scen)))
    ax.set_xticklabels(scen.index, rotation=30, ha="right", fontsize=8)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title("DSharpe from Stressed Funding Rate (vs IS baseline)")
    ax.set_ylabel("DSharpe")
    fig.tight_layout()
    fig.savefig(OUT / "funding_stress.png", dpi=150)
    plt.close(fig)
    print("  -> Saved funding_stress.csv, funding_stress.png")


# -- Analysis 5: Regime-conditional CPCV --------------------------------------

def run_regime_cpcv(pipeline: dict) -> dict:
    """Run CPCV independently on Trending-only and Choppy-only return subsets."""
    weekly_rets  = pipeline["weekly_rets"]
    rule_states  = pipeline["rule_states"]

    # Map each rebalance date to its nearest prior regime state
    regime_at_rebal: list[int] = []
    for dt in weekly_rets.index:
        if dt in rule_states.index:
            regime_at_rebal.append(int(rule_states.loc[dt]))
        else:
            idx = rule_states.index.searchsorted(dt, side="right") - 1
            regime_at_rebal.append(int(rule_states.iloc[idx]) if idx >= 0 else REGIME_CHOPPY)

    regime_series = pd.Series(regime_at_rebal, index=weekly_rets.index)

    results: dict[str, dict] = {}

    for state_id, state_name in [
        (REGIME_TRENDING, "Trending"),
        (REGIME_CHOPPY,   "Choppy"),
        (REGIME_STRESS,   "Stress"),
    ]:
        mask   = regime_series == state_id
        subset = weekly_rets[mask]
        n      = len(subset)

        if n < 18:   # minimum for 6-group split: n_groups x k_test x ~min_obs
            results[state_name] = {
                "n_obs": n, "skipped": True,
                "reason": f"n={n} < 18 -- too sparse for CPCV",
                "point_sharpe": _sharpe(subset) if n >= 2 else float("nan"),
            }
            continue

        if n < 60:
            results[state_name] = {
                "n_obs": n, "skipped": True,
                "reason": f"n={n} < 60 -- insufficient for reliable CPCV; point Sharpe only",
                "point_sharpe": _sharpe(subset),
            }
            continue

        cpcv = run_cpcv(subset, n_groups=6, k_test=2, purge=1, embargo=2, cost_per_period=0.0)
        results[state_name] = {
            "n_obs":          n,
            "skipped":        False,
            "positive_paths": cpcv["positive_paths"],
            "total_paths":    cpcv["total_paths"],
            "pass_rate":      cpcv["pass_rate"],
            "passed":         cpcv["passed"],
            "mean_sharpe":    cpcv["mean_sharpe"],
            "std_sharpe":     cpcv["std_sharpe"],
            "path_sharpes":   cpcv["path_sharpes"],
            "point_sharpe":   _sharpe(subset),
        }

    return results


def report_regime_cpcv(results: dict) -> None:
    print("\n=== Analysis 5: Regime-Conditional CPCV ===")
    rows = []
    for state, r in results.items():
        if r.get("skipped"):
            ps = r.get("point_sharpe", float("nan"))
            ps_str = f"  point Sharpe={ps:.3f}" if not np.isnan(ps) else ""
            print(f"  {state:10s}: SKIPPED -- {r['reason']}{ps_str}")
            rows.append({"regime": state, "n_obs": r["n_obs"],
                         "mean_cpcv_sharpe": float("nan"),
                         "pass_rate": float("nan"), "passed": float("nan"),
                         "point_sharpe": r.get("point_sharpe", float("nan"))})
        else:
            status = "PASS" if r["passed"] else "FAIL"
            print(f"  {state:10s}  n={r['n_obs']:3d}  "
                  f"{r['positive_paths']}/{r['total_paths']} paths positive "
                  f"({r['pass_rate']:.0%})  mean CPCV Sharpe={r['mean_sharpe']:.3f}  "
                  f"point Sharpe={r['point_sharpe']:.3f}  [{status}]")
            rows.append({"regime": state, "n_obs": r["n_obs"],
                         "mean_cpcv_sharpe": r["mean_sharpe"],
                         "pass_rate": r["pass_rate"], "passed": r["passed"],
                         "point_sharpe": r["point_sharpe"]})

    pd.DataFrame(rows).set_index("regime").to_csv(OUT / "regime_cpcv.csv")

    runnable = {k: v for k, v in results.items()
                if not v.get("skipped") and "path_sharpes" in v}
    if runnable:
        ncols = len(runnable)
        fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4), squeeze=False)
        for ax, (state, r) in zip(axes[0], runnable.items()):
            colors = ["steelblue" if s > 0 else "crimson" for s in r["path_sharpes"]]
            ax.bar(range(len(r["path_sharpes"])), r["path_sharpes"], color=colors)
            ax.axhline(0, color="black", linewidth=0.5)
            ax.set_title(f"{state} CPCV (n={r['n_obs']})")
            ax.set_xlabel("Path index"); ax.set_ylabel("OOS Sharpe")
        fig.tight_layout()
        fig.savefig(OUT / "regime_cpcv.png", dpi=150)
        plt.close(fig)
    print("  -> Saved regime_cpcv.csv" + (", regime_cpcv.png" if runnable else ""))


# -- Summary --------------------------------------------------------------------

def write_summary(
    pipeline: dict,
    aum_df: pd.DataFrame,
    delay_df: pd.DataFrame,
    capacity: dict,
    funding: dict,
    regime_cpcv: dict,
) -> None:
    base_sharpe = _sharpe(pipeline["weekly_rets"])
    base_cagr   = _cagr(pipeline["weekly_rets"])
    base_dd     = _maxdd(pipeline["weekly_rets"])

    lines = [
        "PRISM Execution Realism Validation",
        "=" * 60,
        f"Base ($20K NAV, flat cost): Sharpe {base_sharpe:.3f}  CAGR {base_cagr:.1%}  MaxDD {base_dd:.1%}",
        "",
        "1. AUM Sweep (volume-dependent slippage)",
        "-" * 40,
    ]
    for aum, row in aum_df.iterrows():
        lines.append(f"  ${aum:>10,.0f}:  Sharpe {row['sharpe']:.3f}  CAGR {row['cagr']:.1%}  MaxDD {row['max_dd']:.1%}")
    below_1 = aum_df[aum_df["sharpe"] < 1.0]
    ceiling_str = (f"~${below_1.index[0]:,.0f}" if not below_1.empty
                   else f">= ${AUM_LEVELS[-1]:,.0f}")
    lines.append(f"  -> Sharpe < 1.0 threshold: AUM = {ceiling_str}")

    lines += ["", "2. Rebalance Delay Sensitivity", "-" * 40]
    for delay, row in delay_df.iterrows():
        delta = row["sharpe"] - delay_df.loc[0, "sharpe"]
        lines.append(f"  +{delay}d:  Sharpe {row['sharpe']:.3f}  DSharpe {delta:+.3f}  CAGR {row['cagr']:.1%}  MaxDD {row['max_dd']:.1%}")

    lines += ["", "3. Capacity Analysis (1% ADV ceiling)", "-" * 40]
    for sym, v in capacity["ceilings"].items():
        lines.append(f"  {sym:5s}: ${v:,.0f}")
    lines.append(f"  -> Binding: {capacity['binding_asset']} at ${capacity['binding_ceiling']:,.0f}")

    lines += ["", "4. Funding Rate Stress", "-" * 40,
              f"  Actual funding contribution: {funding['actual_funding_ann']*100:+.3f}% NAV/yr"]
    for scen, row in funding["scenarios"].iterrows():
        lines.append(f"  {scen:25s}:  DSharpe {row['delta_sharpe']:+.3f}  "
                     f"stressed Sharpe {row['stressed_sharpe']:.3f}")

    lines += ["", "5. Regime-Conditional CPCV", "-" * 40]
    for state, r in regime_cpcv.items():
        if r.get("skipped"):
            ps = r.get("point_sharpe", float("nan"))
            lines.append(f"  {state:10s}: SKIPPED ({r['reason']})  "
                         + (f"point Sharpe={ps:.3f}" if not np.isnan(ps) else ""))
        else:
            status = "PASS" if r["passed"] else "FAIL"
            lines.append(f"  {state:10s}: {r['pass_rate']:.0%} paths positive  "
                         f"mean CPCV Sharpe {r['mean_sharpe']:.3f}  [{status}]")

    text = "\n".join(lines)
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(text)
    (OUT / "summary.txt").write_text(text)
    print(f"\n  -> Saved summary.txt")


# -- Entry point ---------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("PRISM Execution Realism Validation")
    print("=" * 60)

    print("\nStep 1/6: Running full pipeline (signals -> regime -> portfolio)...")
    pipeline = run_pipeline_with_history()
    n_weeks = len(pipeline["weekly_rets"])
    base_s = _sharpe(pipeline["weekly_rets"])
    print(f"  Pipeline complete: {n_weeks} weekly observations, base Sharpe = {base_s:.3f}")

    print("\nStep 2/6: Loading ADV from prism.db...")
    adv = load_adv(pipeline["symbols"])
    for sym, v in adv.items():
        print(f"  {sym:5s} ADV: ${v:,.0f}")

    print("\nStep 3/6: AUM sweep (6 levels, volume-dependent slippage)...")
    aum_df = run_aum_sweep(pipeline, adv)
    report_aum_sweep(aum_df)

    print("\nStep 4/6: Rebalance delay sensitivity (0/1/2/3 days)...")
    delay_df = run_delay_sensitivity(pipeline)
    report_delay_sensitivity(delay_df)

    print("\nStep 5/6: Capacity analysis...")
    capacity = run_capacity_analysis(pipeline, adv)
    report_capacity(capacity, adv)

    print("\nStep 6a/6: Funding rate stress test (8 scenarios)...")
    funding = run_funding_stress(pipeline)
    report_funding_stress(funding)

    print("\nStep 6b/6: Regime-conditional CPCV...")
    regime_cpcv = run_regime_cpcv(pipeline)
    report_regime_cpcv(regime_cpcv)

    write_summary(pipeline, aum_df, delay_df, capacity, funding, regime_cpcv)

    print(f"\nAll outputs saved to: {OUT}")


if __name__ == "__main__":
    main()

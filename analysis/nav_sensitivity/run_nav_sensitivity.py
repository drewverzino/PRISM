"""
PRISM NAV Sensitivity Analysis
===============================
Runs the full production pipeline once (signals + regime + conviction),
then sweeps 5 starting NAV levels through the rebalance loop to isolate
the granularity filter's impact on portfolio quality.

Granularity filter: apply_granularity_filter(weights, nav, min_position_usd=50)
  $1,000  NAV -> need |weight| >= 5.0%  to survive
  $2,500  NAV -> need |weight| >= 2.0%
  $5,000  NAV -> need |weight| >= 1.0%
  $10,000 NAV -> need |weight| >= 0.5%
  $20,000 NAV -> need |weight| >= 0.25%

Also computes BTC and SPY buy-and-hold benchmarks over the same period.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
import os; os.chdir(PROJECT_ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mtick
from datetime import date

# ── PRISM imports ─────────────────────────────────────────────────────────────
from src.config import DEFAULT_SYMBOLS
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

# ── Locate database ───────────────────────────────────────────────────────────
_MAIN = Path(__file__).resolve().parents[5]
DB_PATH = _MAIN / "data" / "prism.db"
if not DB_PATH.exists():
    DB_PATH = _MAIN / "prism.db"
if not DB_PATH.exists():
    raise FileNotFoundError(f"prism.db not found under {_MAIN}")

OUTPUT_DIR  = Path(__file__).parent
START_DATE  = "2022-01-01"
END_DATE    = date.today().isoformat()
SYMBOLS     = list(DEFAULT_SYMBOLS)
NAV_LEVELS  = [1_000, 2_500, 5_000, 10_000, 20_000]

PRISM_BLUE  = "#1B6CA8"
BTC_ORANGE  = "#F7931A"
SPY_GREEN   = "#27AE60"
DD_RED      = "#C0392B"
NAV_PALETTE = ["#E74C3C", "#E67E22", "#F1C40F", "#2ECC71", "#1B6CA8"]


# ── Metric helpers ────────────────────────────────────────────────────────────

def ann_sharpe(r, ppy=52):
    if len(r) < 2: return 0.0
    return float(np.mean(r) / (np.std(r, ddof=1) + 1e-12) * ppy**0.5)

def ann_sortino(r, ppy=52):
    if len(r) < 2: return 0.0
    down = r[r < 0]
    if len(down) == 0: return float("inf")
    return float(np.mean(r) / (np.std(down, ddof=1) + 1e-12) * ppy**0.5)

def max_dd(eq):
    hwm = np.maximum.accumulate(eq)
    return float(((eq - hwm) / hwm).min())

def cagr_fn(eq, n, ppy=52):
    return float((eq[-1] / eq[0]) ** (ppy / max(n, 1)) - 1)

def calmar_fn(c, d):
    return float(c / abs(d)) if abs(d) > 1e-9 else float("inf")


# ── Stage 1: Run pipeline once (NAV-independent) ──────────────────────────────

def build_pipeline_state() -> dict:
    """Compute all NAV-independent pipeline state: signals, regime, forecasts."""
    print("Opening DataStore...")
    store = DataStore(DB_PATH)
    fs = FeatureStore(store, SYMBOLS, START_DATE, END_DATE)

    print("Computing book signals (TFL/TFS/CTL/CTS)...")
    book_scores = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }

    print("Computing CUSUM filter...")
    btc_rets = fs.log_returns("BTC", horizon=1).dropna()
    cusum_events = symmetric_cusum_filter(btc_rets, threshold=0.05)

    print("Computing regime states (rule-based + HMM)...")
    rule_states = RuleBasedClassifier().compute(fs)
    features = build_hmm_features(fs)
    _, hmm_post = RegimeHMM(n_restarts=5).fit_predict(features)
    regime_weights = RegimeBlender().blend(
        rule_states, hmm_post.reindex(rule_states.index)
    )

    print("Computing net forecast + conviction...")
    net_forecast = compute_net_forecast(
        book_scores, regime_weights, cusum_events=cusum_events
    )
    conviction = compute_conviction(net_forecast, regime_weights, fs)

    # Normalize all indexes to DatetimeIndex so Timestamp lookups work
    net_forecast.index   = pd.to_datetime(net_forecast.index)
    conviction.index     = pd.to_datetime(conviction.index)
    regime_weights.index = pd.to_datetime(regime_weights.index)

    # Panels used in the rebalance loop
    returns_panel = pd.DataFrame(
        {sym: fs.log_returns(sym, 1) for sym in SYMBOLS}
    )
    returns_panel.index = pd.to_datetime(returns_panel.index)
    funding_panel = pd.DataFrame(
        {sym: fs.funding_rate(sym) * 3 * 365 for sym in SYMBOLS}
    )
    funding_panel.index = pd.to_datetime(funding_panel.index)

    # Parkinson vol — precompute per symbol to avoid repeated calls in loop
    print("Precomputing Parkinson vol...")
    parkinson_vol = {}
    for sym in SYMBOLS:
        pv = fs.parkinson_vol(sym, 21)
        pv.index = pd.to_datetime(pv.index)
        parkinson_vol[sym] = pv

    # BTC spot for B&H
    btc_spot = fs.log_returns("BTC", horizon=1)
    btc_spot.index = pd.to_datetime(btc_spot.index)

    store.close()

    # Rebalance schedule
    dates = net_forecast.index[100:]
    rebal_dates = pd.DatetimeIndex(pd.to_datetime(dates[::7]))

    print(f"Pipeline state ready. Rebalance dates: "
          f"{rebal_dates[0].date()} -> {rebal_dates[-1].date()} "
          f"({len(rebal_dates)} periods)")

    return dict(
        net_forecast=net_forecast,
        conviction=conviction,
        regime_weights=regime_weights,
        returns_panel=returns_panel,
        funding_panel=funding_panel,
        parkinson_vol=parkinson_vol,
        btc_spot=btc_spot,
        rebal_dates=rebal_dates,
    )


# ── Stage 2: Rebalance loop for one NAV level ─────────────────────────────────

def run_nav_level(state: dict, starting_nav: float) -> dict:
    """Run the weekly rebalance loop for a single starting NAV."""
    net_forecast  = state["net_forecast"]
    conviction    = state["conviction"]
    regime_weights = state["regime_weights"]
    returns_panel = state["returns_panel"]
    funding_panel = state["funding_panel"]
    parkinson_vol = state["parkinson_vol"]
    rebal_dates   = state["rebal_dates"]

    rm = RiskManager(starting_nav)
    current_nav = starting_nav
    navs = [starting_nav]
    weekly_rets = []
    active_positions = []
    prev_weights = None

    for i, dt in enumerate(rebal_dates[:-1]):
        next_dt = rebal_dates[i + 1]

        forecasts_t = net_forecast.loc[dt]
        conviction_t = conviction.loc[dt]

        vol_t = pd.Series({
            sym: parkinson_vol[sym].reindex([dt]).iloc[0]
            if dt in parkinson_vol[sym].index else 0.5
            for sym in SYMBOLS
        })
        exposure = (
            regime_weights.loc[dt, "exposure_scalar"]
            if dt in regime_weights.index else 0.7
        )

        # Rolling avg pairwise correlation
        dt_idx = returns_panel.index.searchsorted(dt)
        if dt_idx >= 30:
            tail = returns_panel.iloc[dt_idx-30:dt_idx].dropna(axis=1, how="all").dropna()
            if tail.shape[1] >= 2:
                cm = tail.corr().values.copy()
                np.fill_diagonal(cm, 0)
                nn = cm.shape[0]
                avg_corr = cm.sum() / (nn * (nn - 1)) if nn > 1 else 0.5
            else:
                avg_corr = 0.5
        else:
            avg_corr = 0.5

        # NAV-dependent sizing and filtering
        weights = compute_target_weights(
            forecasts_t, conviction_t, vol_t,
            nav=current_nav,
            exposure_scalar=exposure,
            avg_correlation=avg_corr,
        )
        weights = apply_granularity_filter(weights, current_nav)  # key NAV-sensitive step
        weights = rm.apply(weights, current_nav)

        active_positions.append(int((weights.abs() > 1e-6).sum()))

        # Forward returns
        period_mask = (
            (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        )
        period_rets = returns_panel.loc[period_mask]
        if period_rets.empty:
            navs.append(current_nav)
            weekly_rets.append(0.0)
            continue

        period_total = period_rets.sum()
        port_ret = sum(
            weights.get(sym, 0) * period_total.get(sym, 0) for sym in SYMBOLS
        )
        txn_cost = compute_tiered_cost(weights, prev_weights, DEFAULT_COST_BPS)

        fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
        fund_rates = (
            funding_panel.iloc[fund_idx]
            if fund_idx >= 0
            else pd.Series(0.0, index=SYMBOLS)
        )
        funding_pnl = compute_funding_carry(weights, fund_rates)

        net_ret = port_ret - txn_cost + funding_pnl
        current_nav = current_nav * (1 + net_ret)
        prev_weights = weights.copy()

        navs.append(current_nav)
        weekly_rets.append(net_ret)

    equity = pd.Series(navs, index=rebal_dates[:len(navs)])
    rets   = pd.Series(weekly_rets, index=rebal_dates[:len(weekly_rets)])
    acts   = pd.Series(active_positions, index=rebal_dates[:len(active_positions)])

    r = rets.values
    eq = equity.values
    n  = len(r)

    sharpe  = ann_sharpe(r)
    sortino = ann_sortino(r)
    mdd     = max_dd(eq)
    cagr    = cagr_fn(eq, n)
    cal     = calmar_fn(cagr, mdd)
    tot_ret = eq[-1] / eq[0] - 1
    vol     = float(np.std(r, ddof=1) * 52**0.5)

    return dict(
        equity=equity,
        returns=rets,
        active_positions=acts,
        starting_nav=starting_nav,
        ending_nav=float(equity.iloc[-1]),
        total_return=tot_ret,
        cagr=cagr,
        sharpe=sharpe,
        sortino=sortino,
        calmar=cal,
        max_dd=mdd,
        vol=vol,
        avg_active=float(acts.mean()),
        median_active=float(acts.median()),
        pct_zero_weeks=float((acts == 0).mean()),
    )


# ── Benchmarks ────────────────────────────────────────────────────────────────

def btc_bnh(btc_log_rets: pd.Series, rebal_dates: pd.DatetimeIndex,
            nav0: float) -> dict:
    idx = pd.to_datetime(btc_log_rets.index)
    btc = btc_log_rets.copy(); btc.index = idx
    navs = [nav0]
    for i, dt in enumerate(rebal_dates[:-1]):
        nxt = rebal_dates[i + 1]
        mask = (btc.index > dt) & (btc.index <= nxt)
        navs.append(navs[-1] * np.exp(float(btc.loc[mask].sum())))
    eq = pd.Series(navs, index=rebal_dates[:len(navs)])
    wr = eq.pct_change().dropna().values
    r  = wr; n = len(r)
    cagr = cagr_fn(eq.values, n)
    mdd  = max_dd(eq.values)
    return dict(equity=eq, sharpe=ann_sharpe(r), cagr=cagr,
                max_dd=mdd, calmar=calmar_fn(cagr, mdd),
                total_return=float(eq.iloc[-1]/nav0 - 1),
                vol=float(np.std(r, ddof=1)*52**0.5),
                sortino=ann_sortino(r))


def spy_bnh(rebal_dates: pd.DatetimeIndex, nav0: float) -> dict | None:
    try:
        import yfinance as yf
        start = rebal_dates[0].strftime("%Y-%m-%d")
        end   = (rebal_dates[-1] + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        spy = yf.download("SPY", start=start, end=end,
                          progress=False, auto_adjust=True)
        if spy.empty:
            return None
        close = spy["Close"].squeeze()
        close.index = pd.to_datetime(close.index)
        navs = [nav0]
        for i, dt in enumerate(rebal_dates[:-1]):
            nxt = rebal_dates[i + 1]
            # Price at start and end of period
            sub = close.loc[(close.index > dt) & (close.index <= nxt)]
            if sub.empty:
                navs.append(navs[-1])
                continue
            p0_sub = close.loc[close.index <= dt]
            p0 = float(p0_sub.iloc[-1]) if not p0_sub.empty else float(sub.iloc[0])
            p1 = float(sub.iloc[-1])
            navs.append(navs[-1] * (p1 / p0))
        eq = pd.Series(navs, index=rebal_dates[:len(navs)])
        wr = eq.pct_change().dropna().values
        r  = wr; n = len(r)
        c  = cagr_fn(eq.values, n)
        d  = max_dd(eq.values)
        return dict(equity=eq, sharpe=ann_sharpe(r), cagr=c,
                    max_dd=d, calmar=calmar_fn(c, d),
                    total_return=float(eq.iloc[-1]/nav0 - 1),
                    vol=float(np.std(r, ddof=1)*52**0.5),
                    sortino=ann_sortino(r))
    except Exception as e:
        print(f"  SPY fetch failed: {e}")
        return None


# ── Reporting ─────────────────────────────────────────────────────────────────

def print_report(results: list[dict], btc: dict, spy: dict | None,
                 rebal_dates: pd.DatetimeIndex) -> None:
    S = "=" * 90
    print(f"\n{S}")
    print("  PRISM NAV SENSITIVITY ANALYSIS")
    print(f"  Period: {rebal_dates[0].date()} -> {rebal_dates[-1].date()} "
          f"({len(rebal_dates)-1} weeks)")
    print(f"  Granularity filter: $50 minimum position notional (fixed)")
    print(S)

    # Implied minimum weight per NAV
    print("\n  GRANULARITY FILTER IMPACT (min weight to survive = $50 / NAV):")
    print(f"  {'NAV':>10}  {'Min weight':>12}  {'Positions likely killed'}")
    print(f"  {'-'*10}  {'-'*12}  {'-'*25}")
    for nav in NAV_LEVELS:
        min_w = 50 / nav
        note = ""
        if min_w >= 0.05: note = "  << SEVERE — most positions zeroed"
        elif min_w >= 0.02: note = "  << SIGNIFICANT — moderate sparsity"
        elif min_w >= 0.01: note = "  << MILD — some positions trimmed"
        else: note = "  OK"
        print(f"  ${nav:>9,.0f}  {min_w:>11.1%}  {note}")

    # Main comparison table
    print(f"\n{S}")
    print("  COMPARISON TABLE")
    print(S)
    hdr = (f"  {'Account':>12}  {'Total Ret':>10}  {'CAGR':>8}  {'Sharpe':>7}  "
           f"{'Sortino':>8}  {'MaxDD':>8}  {'Calmar':>8}  {'AvgPos':>7}  {'%ZeroWks':>9}")
    print(hdr)
    print("  " + "-" * 86)

    for res in results:
        nav_label = f"PRISM ${res['starting_nav']:,.0f}"
        zero_flag = "  *" if res["pct_zero_weeks"] > 0.10 else ""
        print(
            f"  {nav_label:>12}  "
            f"{res['total_return']:>+10.1%}  "
            f"{res['cagr']:>+8.1%}  "
            f"{res['sharpe']:>7.2f}  "
            f"{res['sortino']:>8.2f}  "
            f"{res['max_dd']:>8.1%}  "
            f"{res['calmar']:>8.2f}  "
            f"{res['avg_active']:>7.1f}  "
            f"{res['pct_zero_weeks']:>9.1%}{zero_flag}"
        )

    # Divider before benchmarks
    print("  " + "- " * 43)

    # BTC benchmark (normalize to $20K for consistent comparison)
    print(
        f"  {'BTC B&H':>12}  "
        f"{btc['total_return']:>+10.1%}  "
        f"{btc['cagr']:>+8.1%}  "
        f"{btc['sharpe']:>7.2f}  "
        f"{btc['sortino']:>8.2f}  "
        f"{btc['max_dd']:>8.1%}  "
        f"{btc['calmar']:>8.2f}  "
        f"{'N/A':>7}  {'N/A':>9}"
    )
    if spy:
        print(
            f"  {'SPY B&H':>12}  "
            f"{spy['total_return']:>+10.1%}  "
            f"{spy['cagr']:>+8.1%}  "
            f"{spy['sharpe']:>7.2f}  "
            f"{spy['sortino']:>8.2f}  "
            f"{spy['max_dd']:>8.1%}  "
            f"{spy['calmar']:>8.2f}  "
            f"{'N/A':>7}  {'N/A':>9}"
        )

    print("\n  * = >10% of weeks had zero active positions\n")

    # Position count detail
    print(f"{S}")
    print("  ACTIVE POSITION DETAIL")
    print(S)
    print(f"  {'NAV':>12}  {'Mean':>6}  {'Median':>7}  {'%0 pos':>7}  "
          f"{'Min weight req':>16}")
    print("  " + "-" * 60)
    for res in results:
        min_w = 50 / res["starting_nav"]
        print(
            f"  ${res['starting_nav']:>10,.0f}  "
            f"{res['avg_active']:>6.2f}  "
            f"{res['median_active']:>7.0f}  "
            f"{res['pct_zero_weeks']:>7.1%}  "
            f"{min_w:>16.2%}"
        )

    # Verdict
    print(f"\n{S}")
    print("  MINIMUM VIABLE ACCOUNT SIZE VERDICT")
    print(S)
    sharpes = [(r["starting_nav"], r["sharpe"]) for r in results]
    # Find the inflection: where does Sharpe drop below 80% of $20K Sharpe?
    baseline_sharpe = sharpes[-1][1]  # $20K is the baseline
    threshold = baseline_sharpe * 0.80
    mvs = None
    for nav, sh in sharpes:
        if sh >= threshold:
            mvs = nav
            break
    if mvs:
        print(f"\n  Baseline Sharpe ($20K NAV): {baseline_sharpe:.2f}")
        print(f"  80% threshold:              {threshold:.2f}")
        print(f"  Minimum viable account:     ${mvs:,.0f}  "
              f"(first NAV where Sharpe >= {threshold:.2f})")
    else:
        print("  No NAV level achieves 80% of baseline Sharpe.")

    # Flag zero-position weeks
    worst = max(results, key=lambda r: r["pct_zero_weeks"])
    if worst["pct_zero_weeks"] > 0.05:
        print(f"\n  WARNING: ${worst['starting_nav']:,.0f} NAV has "
              f"{worst['pct_zero_weeks']:.1%} of weeks with ZERO active positions.")
        print("  This means the account is entirely in cash for those weeks —")
        print("  returns in those weeks are exactly 0% regardless of market moves.")


# ── Charting ──────────────────────────────────────────────────────────────────

def make_chart(results: list[dict], btc: dict, spy: dict | None,
               rebal_dates: pd.DatetimeIndex) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "#FAFAFA",
        "axes.grid": True, "grid.alpha": 0.3,
    })

    fig = plt.figure(figsize=(18, 20))
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.32,
                            height_ratios=[2.2, 1.4, 1.4])

    # ── 1. Equity curves (top, full width) ───────────────────────────────────
    ax = fig.add_subplot(gs[0, :])

    # Normalize all to $1 starting for clean comparison
    for res, col, lw in zip(results, NAV_PALETTE, [1.0, 1.2, 1.4, 1.6, 2.2]):
        eq_norm = res["equity"] / res["starting_nav"]
        label = f"PRISM ${res['starting_nav']:,.0f}"
        ax.plot(eq_norm.index, eq_norm.values, color=col, lw=lw, label=label)

    btc_norm = btc["equity"] / btc["equity"].iloc[0]
    ax.plot(btc_norm.index, btc_norm.values, color=BTC_ORANGE, lw=1.4,
            ls="--", alpha=0.7, label="BTC B&H")
    if spy:
        spy_norm = spy["equity"] / spy["equity"].iloc[0]
        ax.plot(spy_norm.index, spy_norm.values, color=SPY_GREEN, lw=1.4,
                ls=":", alpha=0.7, label="SPY B&H")

    for yr in range(rebal_dates[0].year + 1, rebal_dates[-1].year + 1):
        ax.axvline(pd.Timestamp(f"{yr}-01-01"), color="#aaa", lw=0.6, ls="--")

    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:.1f}x"))
    ax.set_title("Normalized Equity Curves by Starting NAV (1.0 = starting capital)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Multiple of Starting Capital")
    ax.legend(loc="upper left", fontsize=9, ncol=3, framealpha=0.85)

    # ── 2. Sharpe by NAV (lower-left) ─────────────────────────────────────────
    ax_sh = fig.add_subplot(gs[1, 0])
    navs_k = [f"${r['starting_nav']/1000:.0f}K" for r in results]
    sharpes = [r["sharpe"] for r in results]
    bars = ax_sh.bar(navs_k, sharpes, color=NAV_PALETTE, alpha=0.85, edgecolor="white")
    for b, v in zip(bars, sharpes):
        ax_sh.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01,
                   f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    # Benchmark lines
    ax_sh.axhline(btc["sharpe"], color=BTC_ORANGE, lw=1.5, ls="--",
                  alpha=0.7, label=f"BTC B&H ({btc['sharpe']:.2f})")
    if spy:
        ax_sh.axhline(spy["sharpe"], color=SPY_GREEN, lw=1.5, ls=":",
                      alpha=0.7, label=f"SPY B&H ({spy['sharpe']:.2f})")
    ax_sh.axhline(0, color="black", lw=0.8)
    ax_sh.legend(fontsize=8)
    ax_sh.set_title("Sharpe Ratio by Starting NAV", fontsize=11, fontweight="bold")
    ax_sh.set_ylabel("Ann. Sharpe")

    # ── 3. Avg active positions by NAV (lower-right) ───────────────────────────
    ax_pos = fig.add_subplot(gs[1, 1])
    avg_pos = [r["avg_active"] for r in results]
    bars2 = ax_pos.bar(navs_k, avg_pos, color=NAV_PALETTE, alpha=0.85, edgecolor="white")
    for b, v in zip(bars2, avg_pos):
        ax_pos.text(b.get_x() + b.get_width()/2, b.get_height() + 0.05,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax_pos.axhline(len(SYMBOLS), color="#999", lw=1, ls="--",
                   label=f"Max possible ({len(SYMBOLS)})")
    ax_pos.set_ylim(0, len(SYMBOLS) + 0.8)
    ax_pos.set_yticks(range(len(SYMBOLS) + 1))
    ax_pos.legend(fontsize=8)
    ax_pos.set_title("Avg Active Positions / Week by Starting NAV",
                     fontsize=11, fontweight="bold")
    ax_pos.set_ylabel("# Positions")

    # ── 4. CAGR comparison bar (bottom-left) ───────────────────────────────────
    ax_cagr = fig.add_subplot(gs[2, 0])
    cagrs  = [r["cagr"] for r in results]
    labels = navs_k + ["BTC"] + (["SPY"] if spy else [])
    values = cagrs + [btc["cagr"]] + ([spy["cagr"]] if spy else [])
    colors = NAV_PALETTE + [BTC_ORANGE] + ([SPY_GREEN] if spy else [])
    bars3  = ax_cagr.bar(labels, values, color=colors, alpha=0.85, edgecolor="white")
    for b, v in zip(bars3, values):
        ax_cagr.text(b.get_x() + b.get_width()/2,
                     b.get_height() + (0.003 if v >= 0 else -0.008),
                     f"{v:+.1%}", ha="center",
                     va="bottom" if v >= 0 else "top",
                     fontsize=8.5, fontweight="bold")
    ax_cagr.axhline(0, color="black", lw=0.8)
    ax_cagr.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    ax_cagr.set_title("CAGR Comparison", fontsize=11, fontweight="bold")

    # ── 5. MaxDD comparison bar (bottom-right) ─────────────────────────────────
    ax_dd = fig.add_subplot(gs[2, 1])
    mdds   = [r["max_dd"] for r in results]
    ddvals = mdds + [btc["max_dd"]] + ([spy["max_dd"]] if spy else [])
    ddcols = NAV_PALETTE + [BTC_ORANGE] + ([SPY_GREEN] if spy else [])
    bars4  = ax_dd.bar(labels, ddvals, color=ddcols, alpha=0.85, edgecolor="white")
    for b, v in zip(bars4, ddvals):
        ax_dd.text(b.get_x() + b.get_width()/2, v - 0.003,
                   f"{v:.1%}", ha="center", va="top", fontsize=8.5, fontweight="bold",
                   color="white")
    ax_dd.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    ax_dd.set_title("Max Drawdown Comparison", fontsize=11, fontweight="bold")
    ax_dd.set_ylabel("Max DD (%)")

    fig.suptitle(
        "PRISM NAV Sensitivity — Impact of Granularity Filter ($50 min position)",
        fontsize=15, fontweight="bold", y=0.99,
    )

    out = OUTPUT_DIR / "nav_sensitivity.png"
    plt.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nChart -> {out}")


# ── CSV export ────────────────────────────────────────────────────────────────

def save_csv(results: list[dict], btc: dict, spy: dict | None) -> None:
    rows = []
    for res in results:
        rows.append({
            "account": f"PRISM_${int(res['starting_nav'])}",
            "starting_nav": res["starting_nav"],
            "ending_nav": res["ending_nav"],
            "total_return": res["total_return"],
            "cagr": res["cagr"],
            "sharpe": res["sharpe"],
            "sortino": res["sortino"],
            "calmar": res["calmar"],
            "max_dd": res["max_dd"],
            "vol": res["vol"],
            "avg_active_positions": res["avg_active"],
            "median_active_positions": res["median_active"],
            "pct_zero_weeks": res["pct_zero_weeks"],
        })
    for label, bm in [("BTC_BnH", btc), ("SPY_BnH", spy or {})]:
        if not bm: continue
        rows.append({
            "account": label,
            "starting_nav": None,
            "ending_nav": None,
            "total_return": bm.get("total_return"),
            "cagr": bm.get("cagr"),
            "sharpe": bm.get("sharpe"),
            "sortino": bm.get("sortino"),
            "calmar": bm.get("calmar"),
            "max_dd": bm.get("max_dd"),
            "vol": bm.get("vol"),
            "avg_active_positions": None,
            "median_active_positions": None,
            "pct_zero_weeks": None,
        })
    df = pd.DataFrame(rows)
    out = OUTPUT_DIR / "nav_sensitivity_results.csv"
    df.to_csv(out, index=False)
    print(f"CSV  -> {out}")

    # Also save per-NAV equity curves
    eq_out = OUTPUT_DIR / "nav_sensitivity_equity_curves.csv"
    eq_frames = {}
    for res in results:
        eq_frames[f"prism_{int(res['starting_nav'])}"] = (
            res["equity"] / res["starting_nav"]
        )
    eq_frames["btc_bnh_norm"] = btc["equity"] / btc["equity"].iloc[0]
    if spy:
        eq_frames["spy_bnh_norm"] = spy["equity"] / spy["equity"].iloc[0]
    pd.DataFrame(eq_frames).to_csv(eq_out)
    print(f"Equity curves -> {eq_out}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  PRISM NAV Sensitivity Analysis")
    print("  Granularity filter: $50 min position (fixed)")
    print("=" * 65)

    # Stage 1: pipeline once
    state = build_pipeline_state()
    rebal_dates = state["rebal_dates"]

    # Stage 2: sweep NAV levels
    results = []
    for nav in NAV_LEVELS:
        print(f"\nRunning NAV = ${nav:,.0f}  "
              f"(min weight to survive filter = {50/nav:.1%})...")
        res = run_nav_level(state, float(nav))
        results.append(res)
        print(f"  Sharpe {res['sharpe']:.2f}  CAGR {res['cagr']:+.1%}  "
              f"MaxDD {res['max_dd']:.1%}  AvgPos {res['avg_active']:.1f}  "
              f"ZeroWks {res['pct_zero_weeks']:.1%}")

    # Benchmarks
    print("\nBuilding BTC buy-and-hold benchmark...")
    btc = btc_bnh(state["btc_spot"], rebal_dates, 20_000.0)

    print("Fetching SPY buy-and-hold benchmark...")
    spy = spy_bnh(rebal_dates, 20_000.0)
    if spy:
        print(f"  SPY: Sharpe {spy['sharpe']:.2f}  CAGR {spy['cagr']:+.1%}  "
              f"MaxDD {spy['max_dd']:.1%}")
    else:
        print("  SPY data unavailable — skipping.")

    # Report
    print_report(results, btc, spy, rebal_dates)
    make_chart(results, btc, spy, rebal_dates)
    save_csv(results, btc, spy)

    print("\n" + "=" * 65 + "\n  DONE\n" + "=" * 65)


if __name__ == "__main__":
    main()

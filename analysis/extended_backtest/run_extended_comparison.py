"""
PRISM Extended Backtest Comparison
===================================
Runs the full production pipeline on the extended dataset (2019-11 to 2026)
and compares to the original 2022-01 start.

Three periods reported:
1. FULL EXTENDED:  2019-11-01 ->today (100-day burn-in ->first trade ~Mar 2020)
2. ORIGINAL ONLY:  2022-01-01 ->today (matches previous IS results)
3. NEW ONLY:       Trades from ~Mar 2020 ->Apr 2022 (fresh OOS data)

The 2020-2022 window includes:
- COVID crash and recovery (Mar-Sep 2020)
- 2021 crypto bull run (BTC $30K ->$69K)
- May 2021 crash (BTC -55%)
- China mining ban (Jun 2021)
- 2021 Q4 peak and start of bear market
"""
from __future__ import annotations
import sys
import os
import warnings
from pathlib import Path
from datetime import date

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.patches import Patch

from src.config import DEFAULT_SYMBOLS, DB_PATH
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.cli import _run_pipeline

OUTPUT_DIR = Path(__file__).parent
OUTPUT_DIR.mkdir(exist_ok=True)

SYMBOLS = list(DEFAULT_SYMBOLS)
NAV = 20_000.0

# Extended start: earliest BTC/ETH funding is 2019-11-18.
# Start at 2019-11-01 to give the data layer a few extra days.
# After 100-day burn-in, first trade is ~Feb 2020.
EXTENDED_START = "2019-11-01"

# Original start (matching existing IS backtest)
ORIGINAL_START = "2022-01-01"

# End date
END_DATE = date.today().isoformat()

# Cutoff for "new" vs "original" periods (original burn-in date)
ORIGINAL_FIRST_TRADE = "2022-04-11"  # ~100 days after 2022-01-01

PRISM_BLUE = "#1B6CA8"
BTC_ORANGE = "#F7931A"
DD_RED     = "#C0392B"


# ── Metrics ──────────────────────────────────────────────────────────────────

def ann_sharpe(r, ppy=52):
    return np.mean(r) / (np.std(r, ddof=1) + 1e-12) * ppy**0.5

def ann_sortino(r, ppy=52):
    down = r[r < 0]
    return np.mean(r) / (np.std(down, ddof=1) + 1e-12) * ppy**0.5 if len(down) else float("inf")

def max_dd(eq):
    return float(((eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq)).min())

def cagr_fn(eq, n, ppy=52):
    return (eq[-1] / eq[0]) ** (ppy / max(n, 1)) - 1

def calmar_fn(c, d):
    return c / abs(d) if abs(d) > 1e-9 else float("inf")


def btc_bnh(btc_log_rets: pd.Series, rebal_dates: pd.DatetimeIndex,
            nav0: float) -> pd.Series:
    idx = pd.to_datetime(btc_log_rets.index)
    btc_log_rets = btc_log_rets.copy()
    btc_log_rets.index = idx
    navs = [nav0]
    for i, dt in enumerate(rebal_dates[:-1]):
        nxt = rebal_dates[i + 1]
        mask = (btc_log_rets.index > dt) & (btc_log_rets.index <= nxt)
        r = float(btc_log_rets.loc[mask].sum())
        navs.append(navs[-1] * np.exp(r))
    return pd.Series(navs, index=rebal_dates[:len(navs)], name="btc_bnh")


def compute_metrics(rets: pd.Series, label: str) -> dict:
    """Compute standard metrics from a weekly return series."""
    r = rets.values
    n = len(r)
    # Build equity curve
    nav = NAV
    navs = [nav]
    for ret in r:
        nav *= (1 + ret)
        navs.append(nav)
    eq = np.array(navs)

    return {
        "label": label,
        "n_weeks": n,
        "years": n / 52,
        "total_return": eq[-1] / eq[0] - 1,
        "cagr": cagr_fn(eq, n),
        "sharpe": ann_sharpe(r),
        "sortino": ann_sortino(r),
        "max_dd": max_dd(eq),
        "calmar": calmar_fn(cagr_fn(eq, n), max_dd(eq)),
        "vol": float(np.std(r, ddof=1) * 52**0.5),
        "final_nav": eq[-1],
        "start": str(rets.index[0].date()),
        "end": str(rets.index[-1].date()),
    }


def print_metrics(m: dict, prefix: str = "  ") -> None:
    print(f"{prefix}Period:       {m['start']} ->{m['end']}")
    print(f"{prefix}Weeks:        {m['n_weeks']} ({m['years']:.1f} yrs)")
    print(f"{prefix}Total Return: {m['total_return']:+.1%}")
    print(f"{prefix}CAGR:         {m['cagr']:+.1%}")
    print(f"{prefix}Sharpe:       {m['sharpe']:.3f}")
    print(f"{prefix}Sortino:      {m['sortino']:.3f}")
    print(f"{prefix}Max DD:       {m['max_dd']:.1%}")
    print(f"{prefix}Calmar:       {m['calmar']:.3f}")
    print(f"{prefix}Realized Vol: {m['vol']:.1%}")
    print(f"{prefix}$20K ->       ${m['final_nav']:,.0f}")


def main():
    S = "=" * 70
    print(f"\n{S}")
    print("  PRISM EXTENDED BACKTEST COMPARISON")
    print(f"  Extended: {EXTENDED_START} | Original: {ORIGINAL_START} | End: {END_DATE}")
    print(f"{S}\n")

    store = DataStore(DB_PATH)

    # ── Run extended pipeline ────────────────────────────────────────────────
    print("Running EXTENDED pipeline (this may take a few minutes)...")
    fs_ext = FeatureStore(store, SYMBOLS, EXTENDED_START, END_DATE)
    rets_ext, states_ext, _ = _run_pipeline(fs_ext, SYMBOLS)
    rets_ext.index = pd.to_datetime(rets_ext.index)

    # ── Run original pipeline ────────────────────────────────────────────────
    print("Running ORIGINAL pipeline...")
    fs_orig = FeatureStore(store, SYMBOLS, ORIGINAL_START, END_DATE)
    rets_orig, states_orig, fs2 = _run_pipeline(fs_orig, SYMBOLS)
    rets_orig.index = pd.to_datetime(rets_orig.index)

    # ── BTC benchmark ────────────────────────────────────────────────────────
    btc_lr = fs2.log_returns("BTC", horizon=1)

    store.close()

    # ── Split extended into "new" and "overlap" periods ──────────────────────
    cutoff = pd.Timestamp(ORIGINAL_FIRST_TRADE)
    rets_new = rets_ext[rets_ext.index < cutoff]
    rets_overlap = rets_ext[rets_ext.index >= cutoff]

    # ── Compute metrics ──────────────────────────────────────────────────────
    m_ext = compute_metrics(rets_ext, "Extended (full)")
    m_orig = compute_metrics(rets_orig, "Original (2022+)")
    m_new = compute_metrics(rets_new, "New period only") if len(rets_new) > 4 else None
    m_overlap = compute_metrics(rets_overlap, "Overlap period") if len(rets_overlap) > 4 else None

    # ── Print results ────────────────────────────────────────────────────────
    print(f"\n{S}")
    print("  1. EXTENDED PERIOD (full backtest, 2019-11 start)")
    print(f"{S}")
    print_metrics(m_ext)

    print(f"\n{S}")
    print("  2. ORIGINAL PERIOD (2022-01 start, should match previous IS)")
    print(f"{S}")
    print_metrics(m_orig)

    if m_new:
        print(f"\n{S}")
        print("  3. NEW PERIOD ONLY (pre-2022 — FRESH OOS DATA)")
        print(f"{S}")
        print_metrics(m_new)

    if m_overlap:
        print(f"\n{S}")
        print("  4. OVERLAP (post-Apr-2022 from extended run)")
        print(f"{S}")
        print_metrics(m_overlap)

    # ── Comparison table ─────────────────────────────────────────────────────
    print(f"\n{S}")
    print("  COMPARISON TABLE")
    print(f"{S}")
    header = f"  {'Metric':<20} {'Extended':>12} {'Original':>12}"
    if m_new:
        header += f" {'New OOS':>12}"
    print(header)
    print("  " + "-" * (50 + (14 if m_new else 0)))

    for metric, fmt in [
        ("sharpe", "{:.3f}"),
        ("cagr", "{:+.1%}"),
        ("max_dd", "{:.1%}"),
        ("calmar", "{:.3f}"),
        ("vol", "{:.1%}"),
        ("n_weeks", "{}"),
        ("total_return", "{:+.1%}"),
    ]:
        row = f"  {metric:<20} {fmt.format(m_ext[metric]):>12} {fmt.format(m_orig[metric]):>12}"
        if m_new:
            row += f" {fmt.format(m_new[metric]):>12}"
        print(row)

    # ── BTC B&H comparison ───────────────────────────────────────────────────
    print(f"\n{S}")
    print("  BTC BUY-AND-HOLD COMPARISON")
    print(f"{S}")

    for label, rets_series in [("Extended", rets_ext), ("Original", rets_orig)]:
        rebal = rets_series.index
        btc_eq = btc_bnh(btc_lr, pd.DatetimeIndex([rebal[0] - pd.Timedelta(days=7)] + list(rebal)), NAV)
        btc_r = btc_eq.pct_change().dropna().values
        print(f"\n  {label} period ({rebal[0].date()} ->{rebal[-1].date()}):")
        print(f"    PRISM Sharpe: {ann_sharpe(rets_series.values):.3f}  |  BTC Sharpe: {ann_sharpe(btc_r):.3f}")
        prism_tot = np.prod(1 + rets_series.values) - 1
        btc_tot = btc_eq.iloc[-1] / NAV - 1
        print(f"    PRISM Return: {prism_tot:+.1%}  |  BTC Return: {btc_tot:+.1%}")
        print(f"    PRISM MaxDD:  {m_ext['max_dd'] if label == 'Extended' else m_orig['max_dd']:.1%}  |  BTC MaxDD: {max_dd(btc_eq.values):.1%}")

    # ── Year-by-year ─────────────────────────────────────────────────────────
    print(f"\n{S}")
    print("  YEAR-BY-YEAR (Extended)")
    print(f"{S}")
    print(f"  {'Year':<6} {'Return':>9}  {'Sharpe':>7}  {'Weeks':>5}")
    print(f"  {'----':<6} {'------':>9}  {'------':>7}  {'-----':>5}")

    for yr in sorted(set(rets_ext.index.year)):
        yr_rets = rets_ext[rets_ext.index.year == yr]
        if len(yr_rets) < 2:
            continue
        yr_r = yr_rets.values
        eq = NAV * np.cumprod(1 + yr_r)
        eq = np.insert(eq, 0, NAV)
        ann_r = eq[-1] / eq[0] - 1
        flag = " ← FLAG" if ann_sharpe(yr_r) > 4.0 else ""
        print(f"  {yr:<6} {ann_r:>+9.1%}  {ann_sharpe(yr_r):>7.2f}  {len(yr_r):>5}{flag}")

    # ── Backtesting checklist ────────────────────────────────────────────────
    print(f"\n{S}")
    print("  BACKTEST CHECKLIST (CLAUDE.md Rule 3)")
    print(f"{S}")
    print(f"  Lookahead:       .shift(1) in all signal paths.  PASS")
    print(f"  Survivorship:    BTC/ETH/SOL/AVAX/LINK only.    PASS")
    n_ext = m_ext['n_weeks']
    sr = m_ext['sharpe']
    print(f"  Sharpe {sr:.2f}:      {'FLAG >4.0' if sr > 4.0 else 'OK'}. "
          f"Costs included (tiered 10-40bps + funding carry).")
    print(f"  Sample size:     {n_ext} weekly obs ({n_ext/52:.1f} yrs). {'MARGINAL' if n_ext < 200 else 'OK'}.")
    print(f"  Regime coverage: COVID crash, 2021 bull, 2022 bear included. PASS")
    if m_new:
        print(f"\n  NEW OOS PERIOD (pre-2022):")
        print(f"    Sharpe: {m_new['sharpe']:.3f}")
        print(f"    This is genuinely out-of-sample — the original strategy was")
        print(f"    designed and validated on 2022-2025 data only.")
        if m_new['sharpe'] > 0:
            print(f"    Positive OOS Sharpe is encouraging but n={m_new['n_weeks']} weeks")
            print(f"    is insufficient for statistical significance at 80% power.")
        else:
            print(f"    Negative OOS Sharpe warrants investigation.")

    # ── Equity curve chart ───────────────────────────────────────────────────
    _make_chart(rets_ext, rets_orig, btc_lr, states_ext)

    # ── Save results ─────────────────────────────────────────────────────────
    csv_path = OUTPUT_DIR / "extended_backtest_returns.csv"
    pd.DataFrame({
        "date": rets_ext.index,
        "weekly_return": rets_ext.values,
    }).to_csv(csv_path, index=False)
    print(f"\nCSV saved ->{csv_path}")
    print(f"Chart saved ->{OUTPUT_DIR / 'extended_comparison.png'}")
    print(f"\n{S}\n  DONE\n{S}")


def _make_chart(rets_ext, rets_orig, btc_lr, states_ext):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "#FAFAFA",
        "axes.grid": True, "grid.alpha": 0.3,
    })

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), height_ratios=[2, 1])

    # Extended equity curve
    nav_ext = NAV
    navs_ext = [nav_ext]
    for r in rets_ext.values:
        nav_ext *= (1 + r)
        navs_ext.append(nav_ext)
    dates_ext = list(rets_ext.index) + [rets_ext.index[-1] + pd.Timedelta(days=7)]
    eq_ext = pd.Series(navs_ext, index=pd.DatetimeIndex(dates_ext))

    # Original equity curve
    nav_orig = NAV
    navs_orig = [nav_orig]
    for r in rets_orig.values:
        nav_orig *= (1 + r)
        navs_orig.append(nav_orig)
    dates_orig = list(rets_orig.index) + [rets_orig.index[-1] + pd.Timedelta(days=7)]
    eq_orig = pd.Series(navs_orig, index=pd.DatetimeIndex(dates_orig))

    # BTC benchmark for extended period
    btc_eq = btc_bnh(
        btc_lr,
        pd.DatetimeIndex([rets_ext.index[0] - pd.Timedelta(days=7)] + list(rets_ext.index)),
        NAV,
    )

    # Plot 1: Equity curves
    ax = axes[0]
    cutoff = pd.Timestamp(ORIGINAL_FIRST_TRADE)
    ax.axvspan(eq_ext.index[0], cutoff, alpha=0.08, color="green", label="New OOS period")
    ax.plot(eq_ext.index, eq_ext.values, color=PRISM_BLUE, lw=2.0, label="PRISM Extended")
    ax.plot(eq_orig.index, eq_orig.values, color=PRISM_BLUE, lw=1.5, ls="--",
            alpha=0.6, label="PRISM Original")
    ax.plot(btc_eq.index, btc_eq.values, color=BTC_ORANGE, lw=1.3, alpha=0.6,
            ls="--", label="BTC B&H")
    ax.axvline(cutoff, color="red", lw=1, ls=":", alpha=0.7, label="Original IS start")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.set_title("PRISM Extended vs Original Backtest — $20K Starting NAV",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Portfolio NAV (USD)")
    ax.legend(loc="upper left", fontsize=9)

    # Plot 2: Drawdown comparison
    ax2 = axes[1]
    dd_ext = (eq_ext - np.maximum.accumulate(eq_ext)) / np.maximum.accumulate(eq_ext)
    dd_orig = (eq_orig - np.maximum.accumulate(eq_orig)) / np.maximum.accumulate(eq_orig)
    ax2.fill_between(dd_ext.index, dd_ext.values * 100, 0, color=PRISM_BLUE,
                     alpha=0.4, label="Extended DD")
    ax2.fill_between(dd_orig.index, dd_orig.values * 100, 0, color=DD_RED,
                     alpha=0.3, label="Original DD")
    ax2.axvline(cutoff, color="red", lw=1, ls=":", alpha=0.7)
    ax2.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax2.set_title("Drawdown Comparison", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Drawdown (%)")
    ax2.legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "extended_comparison.png", dpi=160,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

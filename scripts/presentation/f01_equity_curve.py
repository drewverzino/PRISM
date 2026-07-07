"""F1 — Headline equity curve vs BTC and SPY buy-and-hold with regime ribbon + drawdown.

Reads: is_backtest.json, benchmarks.json (written by dump_results.py).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import dataload
import style


def main() -> None:
    style.apply_style()
    isb = dataload.load("is_backtest")
    bench = dataload.load("benchmarks")

    nav = dataload.to_series(isb["daily_nav"])
    nav = nav / nav.iloc[0]
    btc = dataload.to_series(bench["btc_nav"])
    btc = btc.reindex(nav.index).ffill()
    btc = btc / btc.dropna().iloc[0]
    spy = dataload.to_series(bench["spy_nav"])
    spy = spy.reindex(nav.index).ffill()
    spy = spy / spy.dropna().iloc[0]
    regime = dataload.to_series(isb["dominant_regime"])

    m = isb["metrics"]

    # taller aspect (1.69:1) so the curve reads large in the slide-9 side-by-side
    fig = plt.figure(figsize=(10.5, 6.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.6, 1.0],
                          top=0.95, bottom=0.085, left=0.07, right=0.975,
                          hspace=0.16)

    # --- NAV panel ---------------------------------------------------------
    ax = fig.add_subplot(gs[0])
    for start, end, name in dataload.regime_spans(regime):
        ax.axvspan(start, end, color=style.REGIME_COLORS[name], alpha=0.35, lw=0)
    ax.plot(nav.index, nav.values, color=style.ACCENT, lw=2.0, label="PRISM (net of costs)")
    ax.plot(btc.index, btc.values, color=style.BTC, lw=1.4, alpha=0.85,
            label="BTC buy & hold")
    ax.plot(spy.index, spy.values, color=style.SPY, lw=1.4, alpha=0.9,
            label="SPY buy & hold")
    ax.set_yscale("log")
    ax.set_ylabel("Growth of $1 (log scale)")
    ax.legend(loc="upper left")
    ax.tick_params(labelbottom=False)

    # regime legend chips
    for i, name in enumerate(["trending", "choppy", "stress"]):
        ax.scatter([], [], marker="s", s=90, color=style.REGIME_COLORS[name],
                   edgecolor=style.REGIME_EDGE[name], label=name.capitalize())
    ax.legend(loc="upper left", ncols=2, fontsize=10)

    # --- drawdown panel ---------------------------------------------------
    ax2 = fig.add_subplot(gs[1], sharex=ax)
    dd = nav / nav.cummax() - 1.0
    ax2.fill_between(dd.index, dd.values * 100, 0, color=style.NEG, alpha=0.35, lw=0)
    ax2.plot(dd.index, dd.values * 100, color=style.NEG, lw=1.0)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_ylim(min(dd.min() * 100 * 1.25, -5), 1)

    # --- metrics box -------------------------------------------------------
    # Sharpe is rf = 0 (deck convention) — recomputed from the stored weekly
    # return series for consistency with the other weekly-basis figures.
    weekly_simple = np.expm1(dataload.to_series(isb["weekly_returns"]))
    sharpe = float(weekly_simple.mean() / weekly_simple.std(ddof=1) * np.sqrt(52))
    txt = style.m(
        f"Sharpe {sharpe:.2f}   ·   CAGR {m['cagr']:.1%}   ·   "
        f"MaxDD {m['max_drawdown']:.1%} (daily basis)   ·   n={m['n_weekly_obs']} weekly obs")
    fig.text(0.965, 0.97, txt, ha="right", va="top", fontsize=12.5, fontweight="bold",
             color=style.INK,
             bbox=dict(boxstyle="square,pad=0.45", facecolor=style.PANEL,
                       edgecolor=style.GRID))

    style.assertion_title(
        fig,
        "DATA RECONSTRUCTION (backup) — replication on independently re-collected data",
        f"NOT the canonical backtest: original data store lost with research machine; this run uses "
        f"public-API re-collected data (options/OI/macro gaps documented) · {m['period_start']} to "
        f"{m['period_end']} · IS, costs included · 2022 path differs materially from canonical",
    )
    path = style.save(fig, "f01_equity_curve")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()

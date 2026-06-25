"""F11 — Gross leverage and net exposure through time, with regime ribbon.

Reads: is_backtest.json.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

import dataload
import style


def main() -> None:
    style.apply_style()
    isb = dataload.load("is_backtest")

    gross = dataload.to_series(isb["gross_leverage"])
    net = dataload.to_series(isb["net_exposure"])
    regime = dataload.to_series(isb["dominant_regime"])

    fig, ax = plt.subplots(figsize=style.FIGSIZE_WIDE)
    for start, end, name in dataload.regime_spans(regime):
        ax.axvspan(start, end, color=style.REGIME_COLORS[name], alpha=0.35, lw=0)
    ax.plot(gross.index, gross.values, color=style.ACCENT, lw=1.4,
            label="Gross leverage")
    ax.plot(net.index, net.values, color=style.INK, lw=1.1, alpha=0.8,
            label="Net exposure")
    ax.axhline(2.0, color=style.NEG, lw=1.2, ls="--")
    ax.text(gross.index[5], 2.04, "Hard cap 2.0× gross", fontsize=9.5,
            color=style.NEG, va="bottom")
    ax.axhline(0, color=style.MUTED, lw=0.8)
    ax.set_ylabel("× NAV")
    # regime key chips — same device as f01, same legend treatment
    for name in ["trending", "choppy", "stress"]:
        ax.scatter([], [], marker="s", s=90, color=style.REGIME_COLORS[name],
                   edgecolor=style.REGIME_EDGE[name], label=name.capitalize())
    ax.legend(loc="upper left", ncols=5, fontsize=10)
    ax.set_ylim(min(-0.4, net.min() * 1.1), 2.3)

    mean_gross = gross.mean()
    style.assertion_title(
        fig,
        "Exposure is a regime decision, not a constant",
        f"mean gross {mean_gross:.2f}x · de-risks in stress (red), extends in trends (blue) · "
        "vol-targeted sizing with Parkinson OHLC vol · cap 30%/asset · "
        "replication on re-collected data (mechanism illustration)",
    )
    fig.subplots_adjust(top=0.95, bottom=0.12, left=0.06, right=0.97)
    path = style.save(fig, "f11_exposure")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()

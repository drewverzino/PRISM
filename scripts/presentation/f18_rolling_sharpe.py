"""F18 — Rolling one-year Sharpe: the edge persists, not a one-period fluke.

Reads is_backtest.json (weekly_returns). 52-week rolling annualized Sharpe on the
deck's arithmetic (simple-return) convention. Message: the rolling one-year Sharpe is positive in
~99% of all windows and mostly above the 0.5 planning floor — the result is not
driven by a single sub-period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import dataload
import style


def main() -> None:
    style.apply_style()
    d = dataload.load("is_backtest")
    wr = pd.Series({pd.Timestamp(k): v for k, v in d["weekly_returns"].items()}).sort_index()
    wr = np.expm1(wr)  # arithmetic (simple) weekly returns — deck convention (2026-06-25)
    roll = wr.rolling(52).apply(lambda x: x.mean() / x.std(ddof=1) * np.sqrt(52)).dropna()
    pct_pos = float((roll > 0).mean())

    fig, ax = plt.subplots(figsize=style.FIGSIZE_HALF)
    fig.subplots_adjust(top=0.90, bottom=0.13, left=0.13, right=0.96)
    ax.plot(roll.index, roll.values, color=style.ACCENT, lw=2.0)
    ax.fill_between(roll.index, 0, roll.values, where=(roll.values > 0),
                    color=style.ACCENT, alpha=0.12)
    ax.axhline(0, color=style.INK, lw=0.9)
    ax.axhline(0.5, color=style.MUTED, lw=1.0, ls="--")
    ax.text(roll.index[3], 0.57, "planning floor (0.5)", fontsize=10, color=style.MUTED)
    ax.set_ylabel("Rolling 1-year Sharpe (weekly)")
    ax.set_ylim(min(-0.4, roll.min() - 0.1), roll.max() * 1.10)
    ax.set_title(f"Positive in {pct_pos:.0%} of all one-year windows", loc="left",
                 fontsize=11, color=style.MUTED)
    print("saved:", style.save(fig, "f18_rolling_sharpe"))


if __name__ == "__main__":
    main()

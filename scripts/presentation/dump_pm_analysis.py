#!/usr/bin/env python
"""PM-lens allocation analysis for the deck.

Computes, on the re-collected weekly return series (2020–2025):
  1. Sleeve blends: add w% PRISM (w = 0..30%) to (a) a weekly-rebalanced
     60/40 SPY/AGG book and (b) a 100% BTC book — Sharpe, vol, MaxDD, CAGR
     per blend.
  2. Tail behavior: BTC's worst N weeks vs PRISM (and SPY) in those weeks;
     same for SPY's worst weeks.
  3. Correlation structure: full-sample pairwise + rolling 26w PRISM-BTC /
     PRISM-SPY correlations.

Output: docs/presentation/data/pm_analysis.json.
Sharpe/vol convention matches the rest of the deck: ARITHMETIC (simple) weekly
returns, mean/std·√52, no rf (2026-06-25). Blends are formed in simple-return
space (portfolio returns are arithmetic-additive) and summarized on the same
simple returns, so every Sharpe in the deck is on one convention.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "docs" / "presentation" / "data"


def sharpe(w: pd.Series) -> float:
    # arithmetic (simple) Sharpe — matches the deck's reporting convention (2026-06-25)
    s = w.dropna()
    return float(s.mean() / s.std(ddof=1) * np.sqrt(52))


def max_dd(w: pd.Series) -> float:
    nav = (1 + w.dropna()).cumprod()
    return float((nav / nav.cummax() - 1).min())


def cagr(w: pd.Series) -> float:
    w = w.dropna()
    total = float((1 + w).prod())
    return float(total ** (52 / len(w)) - 1)


def vol(w: pd.Series) -> float:
    # arithmetic (simple) vol
    return float(w.dropna().std(ddof=1) * np.sqrt(52))


def metrics(w: pd.Series) -> dict:
    return {"sharpe": sharpe(w), "vol": vol(w), "max_dd": max_dd(w), "cagr": cagr(w)}


def weekly_simple_from_yf(ticker: str, start: str, end: str) -> pd.Series:
    import yfinance as yf
    px = yf.download(ticker, start=start, end=end, progress=False,
                     auto_adjust=True)["Close"].squeeze()
    px.index = pd.to_datetime(px.index).normalize()
    logret = np.log(px / px.shift(1)).dropna()
    return (np.exp(logret.resample("W-SUN").sum()) - 1).dropna()


def main() -> None:
    isb = json.loads((OUT / "is_backtest.json").read_text())
    bench = json.loads((OUT / "benchmarks.json").read_text())

    prism_log = pd.Series(isb["weekly_returns"])
    prism_log.index = pd.to_datetime(prism_log.index)
    prism = (np.exp(prism_log) - 1).sort_index()

    btc_nav = pd.Series(bench["btc_nav"])
    btc_nav.index = pd.to_datetime(btc_nav.index)
    btc = btc_nav.sort_index().resample("W-SUN").last().pct_change().dropna()

    start = str(prism.index.min().date())
    end = str((prism.index.max() + pd.Timedelta(days=7)).date())
    spy = weekly_simple_from_yf("SPY", start, end)
    agg = weekly_simple_from_yf("AGG", start, end)
    spy = spy.resample("W-SUN").last() if spy.index.freq is None else spy
    agg = agg.resample("W-SUN").last() if agg.index.freq is None else agg

    # 4-way intersection (60/40 book, correlations, tail — these need SPY/AGG)
    df = pd.DataFrame({"prism": prism, "btc": btc, "spy": spy, "agg": agg}).dropna()
    # BTC book + BTC/PRISM standalone use the FULL PRISM∩BTC window so BTC's
    # Sharpe matches the headline benchmark exactly (no SPY/AGG window haircut)
    df_btc = pd.DataFrame({"prism": prism, "btc": btc}).dropna()
    n = len(df)
    print(f"4-way obs: {n} ({df.index.min().date()}..{df.index.max().date()}) · "
          f"prism-btc obs: {len(df_btc)}")

    # ---- 1. sleeve blends (weekly rebalanced) ------------------------------
    base_6040 = 0.6 * df["spy"] + 0.4 * df["agg"]
    weights = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    blends = {"sixty_forty": {}, "btc": {}}
    for w in weights:
        blends["sixty_forty"][f"{w:.2f}"] = metrics((1 - w) * base_6040 + w * df["prism"])
        blends["btc"][f"{w:.2f}"] = metrics((1 - w) * df_btc["btc"] + w * df_btc["prism"])

    # ---- 2. tail behavior ---------------------------------------------------
    def worst_weeks(col: str, k: int = 6) -> list[dict]:
        idx = df[col].nsmallest(k).index
        return [{
            "week": str(i.date()),
            "btc": float(df.loc[i, "btc"]),
            "spy": float(df.loc[i, "spy"]),
            "prism": float(df.loc[i, "prism"]),
        } for i in sorted(idx)]

    tail = {
        "btc_worst6": worst_weeks("btc", 6),
        "spy_worst4": worst_weeks("spy", 4),
        "prism_mean_in_btc_worst6": float(np.mean([r["prism"] for r in worst_weeks("btc", 6)])),
        "btc_mean_in_btc_worst6": float(np.mean([r["btc"] for r in worst_weeks("btc", 6)])),
    }

    # ---- 3. correlations -----------------------------------------------------
    corr = df.corr().round(3).to_dict()
    roll_btc = df["prism"].rolling(26).corr(df["btc"]).dropna()
    roll_spy = df["prism"].rolling(26).corr(df["spy"]).dropna()

    payload = {
        "_provenance": ("Blends use the strategy weekly series; SPY/AGG via yfinance, "
                        "weekly W-SUN, weekly-rebalanced blends; Sharpe/vol on ARITHMETIC "
                        "(simple) weekly returns, mean/std·sqrt(52), no rf — one convention "
                        "with the rest of the deck"),
        "n_weeks": n,
        "period": [str(df.index.min().date()), str(df.index.max().date())],
        "standalone": {"prism": metrics(df_btc["prism"]),
                       "btc": metrics(df_btc["btc"]),
                       "spy": metrics(df["spy"])},
        "standalone_6040": metrics(base_6040),
        "blends": blends,
        "tail": tail,
        "corr": corr,
        "rolling26_corr_btc": {str(k.date()): float(v) for k, v in roll_btc.items()},
        "rolling26_corr_spy": {str(k.date()): float(v) for k, v in roll_spy.items()},
    }
    (OUT / "pm_analysis.json").write_text(json.dumps(payload, indent=2))

    print("\n=== standalone ===")
    for k in ["prism", "btc", "spy"]:
        m = payload["standalone"][k]
        print(f"{k:6s} sharpe {m['sharpe']:+.2f}  vol {m['vol']:.1%}  dd {m['max_dd']:.1%}")
    m = payload["standalone_6040"]
    print(f"60/40  sharpe {m['sharpe']:+.2f}  vol {m['vol']:.1%}  dd {m['max_dd']:.1%}")
    print("\n=== blends (sharpe / maxdd) ===")
    for w in weights:
        a = blends["sixty_forty"][f"{w:.2f}"]; b = blends["btc"][f"{w:.2f}"]
        print(f"w={w:.0%}:  60/40 {a['sharpe']:+.2f} / {a['max_dd']:.1%}   "
              f"BTC {b['sharpe']:+.2f} / {b['max_dd']:.1%}")
    print("\n=== BTC worst 6 weeks ===")
    for r in tail["btc_worst6"]:
        print(f"{r['week']}  BTC {r['btc']:+.1%}  SPY {r['spy']:+.1%}  PRISM {r['prism']:+.1%}")
    print(f"\ncorr prism-btc {corr['prism']['btc']:+.2f}  prism-spy {corr['prism']['spy']:+.2f}")


if __name__ == "__main__":
    main()

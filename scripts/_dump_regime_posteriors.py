"""Run run_v4_pipeline once and cache the CAUSAL blended regime posteriors to parquet.

The posteriors (p_trending/p_choppy/p_stress, rolling-HMM + rule-based blend, confirmed causal)
are the regime-routing input for the learned-multi-book Layer 1.5 (regime-conditional per-family
IC) and Layer 2 (regime-conditional combination). Cached so those steps don't re-run the daily
sim each iteration.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.signals.books.tf import TFBook
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
OOS_END = "2026-06-30"
OUT = Path("/private/tmp/claude-501/-Users-amv10802-Desktop-PRISM/"
           "4b2b88eb-077c-4170-89f3-547ba42da09c/scratchpad/blended_posterior.parquet")
_BOOKS = {"tf": TFBook, "ct": CTBook, "fc": FCBook}


def _to_grid(df, grid):
    out = df.copy()
    out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def main() -> None:
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    raw = {b: _to_grid(_BOOKS[b]().compute(fs), grid) for b in _BOOKS}
    res = run_v4_pipeline(
        fs, SYMBOLS, book_scores_override={b: raw[b] for b in _BOOKS},
        enable_daily_mode=True, cost_model="empirical", cost_nav=1e7, participation_cap=0.10)
    bp = res.blended_posterior.copy()
    bp.index = pd.Index([str(d)[:10] for d in bp.index], name="date")
    bp.to_parquet(OUT)
    dom = bp[["p_trending", "p_choppy", "p_stress"]].idxmax(axis=1).str.replace("p_", "")
    print("saved", OUT)
    print("shape", bp.shape, "cols", list(bp.columns))
    print("date range", bp.index.min(), "->", bp.index.max())
    print("dominant-regime day counts (whole):")
    print(dom.value_counts())
    print("dominant-regime day counts (2022-2024 gate):")
    g = dom[(dom.index >= "2022-01-01") & (dom.index <= "2024-12-31")]
    print(g.value_counts())


if __name__ == "__main__":
    main()

"""OVERNIGHT INFRA (2/3) — cache the books net_forecast + causal blended_posterior once.

Single run_v4_pipeline call (FS 2020, daily mode, empirical $10MM cost). Persists:
  auto_books_netfc.parquet   — books net_forecast (date x asset), the benchmark alpha.
  auto_blended_post.parquet  — causal p_trending/p_choppy/p_stress/exposure_scalar (regime classification).
Idempotent: skip if both exist (delete to force).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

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
_BOOKS = {"tf": TFBook, "ct": CTBook, "fc": FCBook}
SCRATCH = Path("/private/tmp/claude-501/-Users-amv10802-Desktop-PRISM/"
               "4b2b88eb-077c-4170-89f3-547ba42da09c/scratchpad")
NETFC = SCRATCH / "auto_books_netfc.parquet"
POST = SCRATCH / "auto_blended_post.parquet"


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date"); return out.reindex(grid)


def main() -> None:
    if NETFC.exists() and POST.exists():
        print("books artifacts exist — skipping (delete to force).")
        return
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    raw = {b: _to_grid(_BOOKS[b]().compute(fs), grid) for b in _BOOKS}
    res = run_v4_pipeline(fs, SYMBOLS, book_scores_override={b: raw[b] for b in _BOOKS},
                          enable_daily_mode=True, cost_model="empirical", cost_nav=1e7, participation_cap=0.10)
    nf = _to_grid(res.net_forecast, grid); nf.to_parquet(NETFC)
    bp = res.blended_posterior.copy()
    bp.index = pd.Index([str(d)[:10] for d in bp.index], name="date"); bp.to_parquet(POST)
    print("saved", NETFC, nf.shape, "and", POST, bp.shape)


if __name__ == "__main__":
    main()

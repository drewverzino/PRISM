"""Build/refresh the cached intraday_daily feature lake from the 5m parquet lake."""
from __future__ import annotations

import logging

from src.data.lake.intraday_features import build_intraday_daily

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    n = build_intraday_daily()
    print(f"intraday_daily: wrote {n} (symbol, date) rows")

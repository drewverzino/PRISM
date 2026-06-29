"""Build/refresh the cached intraday_daily feature lake from the 5m parquet lake."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.lake.intraday_features import build_intraday_daily  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    n = build_intraday_daily()
    print(f"intraday_daily: wrote {n} (symbol, date) rows")

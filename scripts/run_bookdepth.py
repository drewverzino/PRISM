"""Backfill Binance bookDepth (#5) into the lake, refine to book_depth, re-audit.

Heaviest of the Tier-1/2 set (~20k daily files, 2023-06+). Run standalone:
  uv run python scripts/run_bookdepth.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import duckdb

from src import config
from src.data.lake import audit_report, backfill as bf, refine as rf
from src.data.store import DataStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s | %(message)s",
                    handlers=[logging.FileHandler(config.PROJECT_ROOT / "logs" / "bookdepth.log"),
                              logging.StreamHandler(sys.stdout)])
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("bookdepth")


def main() -> int:
    log.info("=== bookDepth backfill START ===")
    bf.backfill_book_depth(config.DEFAULT_SYMBOLS, verify=False)
    con = duckdb.connect()
    store = DataStore(config.DB_PATH)
    try:
        bd = rf.refine_book_depth(con, rf._glob(config.LAKE_DIR, "book_depth_raw"))
        n = store.upsert("book_depth", bd)
        log.info("book_depth refined: %d rows", n)
    finally:
        store.close()
        con.close()
    path = audit_report.generate(
        current_db=config.DB_PATH,
        baseline_db=config.DB_PATH.parent / "prism.db.pre_lake_baseline",
        symbols=config.DEFAULT_SYMBOLS,
        out_dir=config.PROJECT_ROOT / "docs" / "data_quality",
    )
    log.info("=== bookDepth DONE — audit: %s ===", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

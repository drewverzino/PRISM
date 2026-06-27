"""Heal the spot-lake Jan-May 2026 gap caused by the write_parquet year-partition
clobber (fixed in flatfile_client). Re-fetches the lost months and re-refines all
spot-derived tables consistently.

Steps:
  1. Purge spot_klines_5m year=2026 partitions (incomplete) for all 18 symbols.
  2. Drop spot_klines_5m 2026 rows from the lake manifest (so re-fetch is not skipped).
  3. Re-fetch 2026 monthly (Jan-May) + trailing daily (June) — now merge-safe.
  4. Full refine_all -> ohlcv_spot / realized_vol / order_flow / perp_basis / book_depth.
  5. Regenerate the audit report.

Run AFTER any concurrent backfill (e.g. bookDepth) finishes, to avoid SQLite
write contention.  uv run python scripts/heal_spot_2026.py
"""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import config
from src.data.lake import audit_report, backfill as bf

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s | %(message)s",
                    handlers=[logging.FileHandler(config.PROJECT_ROOT / "logs" / "heal_spot.log"),
                              logging.StreamHandler(sys.stdout)])
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("heal")


def main() -> int:
    lake = config.LAKE_DIR
    log.info("=== HEAL spot 2026 START ===")

    # 1. purge incomplete year=2026 spot partitions
    purged = 0
    for sym in config.DEFAULT_SYMBOLS:
        p = lake / "spot_klines_5m" / f"symbol={sym}" / "year=2026"
        if p.exists():
            shutil.rmtree(p)
            purged += 1
    log.info("purged %d year=2026 spot partitions", purged)

    # 2. drop spot 2026 manifest rows
    mpath = lake / "_manifest.parquet"
    m = pd.read_parquet(mpath)
    before = len(m)
    mask = (m["dataset"] == "spot_klines_5m") & (m["period"].astype(str).str.startswith("2026"))
    m = m[~mask]
    m.to_parquet(mpath, index=False)
    log.info("dropped %d spot 2026 manifest rows", before - len(m))

    # 3. re-fetch (merge-safe write_parquet now)
    bf.backfill_spot(config.DEFAULT_SYMBOLS, verify=True)           # 2026 monthly Jan-May
    bf.backfill_spot_recent(config.DEFAULT_SYMBOLS, verify=True)    # June daily

    # 4. full refine
    r = bf.refine_all()
    log.info("refine_all: %s", r)

    # 5. audit
    path = audit_report.generate(
        current_db=config.DB_PATH,
        baseline_db=config.DB_PATH.parent / "prism.db.pre_lake_baseline",
        symbols=config.DEFAULT_SYMBOLS,
        out_dir=config.PROJECT_ROOT / "docs" / "data_quality",
    )
    log.info("=== HEAL DONE — audit: %s ===", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

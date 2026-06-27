"""Overnight flat-file backfill orchestrator (Spec #2 data remediation).

Stages (each refines into prism.db immediately, so the most acute fixes land
first even if later stages are slow):
  0. Snapshot the pre-lake baseline DB (once) for honest before/after comparison.
  1. Spot 5m -> daily OHLCV + realized_vol (all 18).
  2. Perp funding (8h) -> daily funding_rate (all 18) — fixes AVAX/ADA holes.
  3. Perp metrics (5m, daily files) -> open_interest + long_short_ratio (all 18)
     — extends the OI floor from 2023-10 back to 2021-12 / 2020-09.

Run:  uv run python scripts/run_overnight_backfill.py
Logs: logs/overnight_backfill.log (+ stdout)
"""

from __future__ import annotations

import logging
import sqlite3
import sys
import time
from pathlib import Path

# Allow running as a standalone script (python scripts/run_overnight_backfill.py):
# put the project root on sys.path so `import src...` resolves.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.data.lake import backfill as bf

LOG_PATH = config.PROJECT_ROOT / "logs" / "overnight_backfill.log"
BASELINE = config.DB_PATH.parent / "prism.db.pre_lake_baseline"


def _setup_logging() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s %(levelname)s %(name)s | %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt,
                        handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler(sys.stdout)])
    # quiet httpx per-request noise (thousands of lines)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return logging.getLogger("overnight")


def _snapshot_baseline(log: logging.Logger) -> None:
    if BASELINE.exists():
        log.info("baseline already exists: %s (not overwriting)", BASELINE)
        return
    log.info("snapshotting baseline -> %s", BASELINE)
    con = sqlite3.connect(str(config.DB_PATH))
    try:
        con.execute("PRAGMA wal_checkpoint(FULL)")
        con.execute(f"VACUUM INTO '{BASELINE}'")
    finally:
        con.close()
    log.info("baseline snapshot complete (%.1f MB)", BASELINE.stat().st_size / 1e6)


def main() -> int:
    log = _setup_logging()
    syms = config.DEFAULT_SYMBOLS
    log.info("=== OVERNIGHT BACKFILL START === %d symbols: %s", len(syms), syms)
    t0 = time.time()

    _snapshot_baseline(log)

    # Stage 1 — spot
    log.info("--- STAGE 1: spot 5m klines ---")
    bf.backfill_spot(syms, verify=True)
    r = bf.refine_all()
    log.info("STAGE 1 refine: ohlcv=%s rv=%s", r.get("ohlcv_spot"), r.get("realized_vol"))

    # Stage 2 — funding
    log.info("--- STAGE 2: perp funding ---")
    bf.backfill_funding(syms, verify=True)
    r = bf.refine_all()
    log.info("STAGE 2 refine: funding=%s", r.get("funding_rate"))

    # Stage 3 — metrics (OI + L/S); daily files, no per-file checksum
    log.info("--- STAGE 3: perp metrics (OI + L/S) — large daily-file pull ---")
    bf.backfill_metrics(syms, verify=False)
    r = bf.refine_all()
    log.info("STAGE 3 refine: oi=%s lsr=%s", r.get("open_interest"), r.get("long_short_ratio"))

    log.info("=== OVERNIGHT BACKFILL DONE in %.1f min ===", (time.time() - t0) / 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

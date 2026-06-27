"""Phase 4+5: 'go beyond' free data expansion + data-quality audit report.

Run AFTER scripts/run_overnight_backfill.py (it reads the final lake-refined
prism.db and the prism.db.pre_lake_baseline snapshot).

Expansion is deliberately surgical to avoid clobbering the clean Binance data:
  * on-chain (CoinMetrics free): MVRV(11)/NUPL + active addresses + BTC/ETH flows
  * free market-wide refreshes that do NOT write ohlcv_spot: fear_greed (full
    2018+), google_trends, dvol, commodity_prices
  * liquidations ONLY from Gate (the one derivative Binance has no flat files for)
Skipped, with documented reasons:
  * leverage_ratio  — CoinGlass is paid and no COINGLASS_API_KEY is set
  * tips_10y/recession_prob/credit_spread — FRED needs FRED_API_KEY (not set)
  * kraken_*/yfinance/gate-funding/oi/lsr — would overwrite the clean Binance rows

Then generates docs/data_quality/<date>-coverage-audit.md.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.data.backfill import BackfillOrchestrator
from src.data.fetchers.gate import GateFetcher
from src.data.lake import audit_report, onchain_expand
from src.data.store import DataStore

LOG_PATH = config.PROJECT_ROOT / "logs" / "data_expansion.log"
BASELINE = config.DB_PATH.parent / "prism.db.pre_lake_baseline"
TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")

# Free, non-clobbering market-wide sources -> widest sensible start.
FREE_REFRESH = {
    "alternative": "2018-01-01",   # fear_greed
    "pytrends": "2019-01-01",      # google_trends (rolling)
    "deribit": "2021-01-01",       # dvol (BTC/ETH)
    "commodities": "2017-01-01",   # commodity_prices
}
SKIPPED = {
    "leverage_ratio (coinglass)": "paid source; COINGLASS_API_KEY not set",
    "tips_10y/recession_prob/credit_spread (fred)": "FRED_API_KEY not set; existing rows retained",
    "kraken_ohlcv/kraken_funding": "registry fetcher targets main tables (would clobber); Phase-2 venue detail",
    "options_chain": "historical options not free-feasible (Deribit expired endpoints lack IV); deferred",
}


def _log() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s | %(message)s",
                        handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler(sys.stdout)])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return logging.getLogger("expansion")


def run_expansion(log: logging.Logger) -> None:
    # 1) On-chain (free)
    log.info("--- on-chain expansion (CoinMetrics free) ---")
    try:
        out = onchain_expand.expand_onchain()
        log.info("on-chain upserted: %s", out)
    except Exception as e:
        log.error("on-chain expansion failed: %s", e)

    # 2) Free market-wide refreshes (no ohlcv_spot writes)
    store = DataStore(config.DB_PATH)
    orch = BackfillOrchestrator(store)
    try:
        for source, start in FREE_REFRESH.items():
            log.info("--- refresh %s from %s ---", source, start)
            try:
                res = orch.backfill_source(source, config.DEFAULT_SYMBOLS, start, TODAY)
                log.info("%s: %s rows -> %s", source, res.total_rows, res.tables_written)
            except Exception as e:
                log.error("%s refresh failed: %s", source, e)

        # 3) Liquidations ONLY from Gate (preserve Binance funding/OI/LSR)
        log.info("--- liquidations (Gate, liquidations-only upsert) ---")
        try:
            data = GateFetcher().fetch_all(config.DEFAULT_SYMBOLS, "2021-01-01", TODAY)
            liq = data.get("liquidations")
            if liq is not None and not liq.empty:
                n = store.upsert("liquidations", liq)
                log.info("liquidations refreshed: %d rows (funding/OI/LSR from Gate intentionally NOT upserted)", n)
            else:
                log.info("Gate returned no liquidations rows")
        except Exception as e:
            log.error("gate liquidations failed: %s", e)
    finally:
        store.close()

    for k, v in SKIPPED.items():
        log.info("SKIPPED %s — %s", k, v)


def generate_report(log: logging.Logger) -> Path:
    log.info("--- generating data-quality audit report ---")
    return audit_report.generate(
        current_db=config.DB_PATH,
        baseline_db=BASELINE,
        symbols=config.DEFAULT_SYMBOLS,
        out_dir=config.PROJECT_ROOT / "docs" / "data_quality",
    )


def main() -> int:
    log = _log()
    log.info("=== DATA EXPANSION + AUDIT START ===")
    run_expansion(log)
    path = generate_report(log)
    log.info("=== DONE — report: %s ===", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

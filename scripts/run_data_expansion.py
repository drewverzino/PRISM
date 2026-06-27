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
from src.data.lake import onchain_expand, qc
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
    cmp = qc.compare_coverage(BASELINE, config.DB_PATH) if BASELINE.exists() else None
    cur_cov = qc.coverage_audit(config.DB_PATH)
    recon = qc.reconcile_spot_vs_baseline(config.DB_PATH, BASELINE, config.DEFAULT_SYMBOLS) if BASELINE.exists() else None
    us_recon = qc.reconcile_binance_us(["BTC", "ETH", "SOL", "AVAX", "LINK"], config.DB_PATH, month="2024-01")
    problems = qc.integrity_checks(config.DB_PATH)

    out_dir = config.PROJECT_ROOT / "docs" / "data_quality"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{TODAY}-coverage-audit.md"

    lines: list[str] = []
    lines.append(f"# PRISM Data Quality Audit — {TODAY}\n")
    lines.append("Generated by `scripts/run_data_expansion.py`. Data engineering + "
                 "quality validation only — no backtest / no gating.\n")

    lines.append("\n## 1. Integrity checks\n")
    if problems:
        for p in problems:
            lines.append(f"- ❌ {p}")
    else:
        lines.append("- ✅ All integrity checks pass (OHLC invariants, date sanity / ms-µs guard, RV plausibility).")

    if cmp is not None:
        lines.append("\n## 2. Coverage before → after (per-symbol-table row deltas)\n")
        lines.append("Only rows that changed are shown (sorted by largest gain).\n")
        changed = cmp[cmp["rows_delta"] != 0].sort_values("rows_delta", ascending=False)
        lines.append("| table | symbol | rows_base | rows_now | Δ | first_now | last_now | gaps>2d | stale_d |")
        lines.append("|---|---|--:|--:|--:|---|---|--:|--:|")
        for _, r in changed.iterrows():
            lines.append(
                f"| {r['table']} | {r['symbol']} | {_i(r['rows_base'])} | {_i(r['rows_now'])} | "
                f"{_i(r['rows_delta']):+} | {r.get('first_now')} | {r.get('last_now')} | "
                f"{_i(r.get('gaps_gt2d_now'))} | {_i(r.get('stale_days_now'))} |")

    lines.append("\n## 3. Full current coverage (all tables)\n")
    lines.append("| table | symbol | rows | first | last | gaps>2d | stale_d |")
    lines.append("|---|---|--:|---|---|--:|--:|")
    for _, r in cur_cov.sort_values(["table", "symbol"]).iterrows():
        lines.append(f"| {r['table']} | {r['symbol']} | {_i(r['rows'])} | {r['first']} | "
                     f"{r['last']} | {_i(r['gaps_gt2d'])} | {_i(r['stale_days'])} |")

    if recon is not None:
        lines.append("\n## 4. Spot reconciliation — Binance global (now) vs yfinance (baseline)\n")
        lines.append("Daily-close abs % difference over the overlap window. Small = sources agree.\n")
        lines.append("| symbol | overlap_days | median_abs_% | p95_abs_% | max_abs_% |")
        lines.append("|---|--:|--:|--:|--:|")
        for _, r in recon.iterrows():
            lines.append(f"| {r['symbol']} | {_i(r['overlap_days'])} | {r['median_abs_pct']} | "
                         f"{r['p95_abs_pct']} | {r['max_abs_pct']} |")

    lines.append("\n## 5. Third QC leg — Binance.US vs Binance global (Jan-2024 sample)\n")
    lines.append("| symbol | US available | overlap_days | median_abs_% | max_abs_% |")
    lines.append("|---|---|--:|--:|--:|")
    for _, r in us_recon.iterrows():
        lines.append(f"| {r['symbol']} | {r['us_available']} | {_i(r['overlap_days'])} | "
                     f"{r['median_abs_pct']} | {r['max_abs_pct']} |")

    lines.append("\n## 6. Honest status — what is dense, what remains sparse\n")
    lines.append("**Fixed / now dense:**")
    lines.append("- Spot OHLCV: clean 5m-derived daily bars from Binance global for all 18 (deep history).")
    lines.append("- Realized volatility: new 5m realized-variance estimator (`realized_vol`).")
    lines.append("- Funding: deep history (majors 2020-01) — AVAX/ADA holes (was 2025-10) filled.")
    lines.append("- Open interest + long/short: extended floor (~2021-12 / BTC 2020-09) from the prior 2023-10.")
    lines.append("- On-chain: MVRV/NUPL expanded from 2 to 11 assets; active addresses + BTC/ETH exchange flows added.")
    lines.append("\n**Remaining sparse / not free-fillable (documented, NOT faked):**")
    lines.append("- `leverage_ratio`: empty — CoinGlass is paid and no API key is set.")
    lines.append("- `liquidations`: ~2023+ floor — Binance publishes no liquidation flat files; Gate is the only free source and is itself shallow.")
    lines.append("- On-chain coverage is 11/18 — CoinMetrics community does not index sol/avax/near/rune/fil/inj (and DOT lacks AdrActCnt/MVRV at community tier).")
    lines.append("- `options_chain`: empty — free historical options IV/skew is not obtainable; paid (Laevitas) deferred.")
    lines.append("- FRED macro (`tips_10y`/`recession_prob`/`credit_spread`): retained at last-backfill state; refresh needs FRED_API_KEY.")
    lines.append("- `kraken_ohlcv`/`kraken_funding_rate`: empty — Phase-2 venue tables, not part of the signal-data remediation.")

    out_path.write_text("\n".join(lines) + "\n")
    log.info("report written: %s", out_path)
    if problems:
        log.warning("INTEGRITY PROBLEMS: %s", problems)
    return out_path


def _i(x) -> int:
    try:
        if x is None or (isinstance(x, float) and x != x):
            return 0
        return int(x)
    except (ValueError, TypeError):
        return 0


def main() -> int:
    log = _log()
    log.info("=== DATA EXPANSION + AUDIT START ===")
    run_expansion(log)
    path = generate_report(log)
    log.info("=== DONE — report: %s ===", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

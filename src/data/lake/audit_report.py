"""Generate the markdown data-quality audit report from QC primitives.

Pure reporting: reads the current store + the pre-lake baseline and writes a
markdown file. No strategy logic, no backtest.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

from src.data.lake import qc

log = logging.getLogger(__name__)


def _i(x) -> int:
    try:
        if x is None or (isinstance(x, float) and x != x):
            return 0
        return int(x)
    except (ValueError, TypeError):
        return 0


def generate(
    current_db: str | Path,
    baseline_db: str | Path,
    symbols: list[str],
    out_dir: str | Path,
    us_sample: list[str] | None = None,
) -> Path:
    """Build the audit report; return the written path."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    baseline_db = Path(baseline_db)
    us_sample = us_sample or ["BTC", "ETH", "SOL", "AVAX", "LINK"]

    has_base = baseline_db.exists()
    cur_cov = qc.coverage_audit(current_db)
    cmp = qc.compare_coverage(baseline_db, current_db) if has_base else None
    recon = qc.reconcile_spot_vs_baseline(current_db, baseline_db, symbols) if has_base else None
    us_recon = qc.reconcile_binance_us(us_sample, current_db, month="2024-01")
    problems = qc.integrity_checks(current_db)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{today}-coverage-audit.md"

    L: list[str] = []
    L.append(f"# PRISM Data Quality Audit — {today}\n")
    L.append("Data engineering + quality validation only — no backtest, no gating.\n")

    L.append("\n## 1. Integrity checks\n")
    if problems:
        L += [f"- ❌ {p}" for p in problems]
    else:
        L.append("- ✅ All integrity checks pass (OHLC invariants, date sanity / ms-µs guard, RV plausibility).")

    if cmp is not None:
        changed = cmp[cmp["rows_delta"] != 0].sort_values("rows_delta", ascending=False)
        L.append("\n## 2. Coverage before → after (changed rows only)\n")
        L.append("| table | symbol | rows_base | rows_now | Δ | first_now | last_now | gaps>2d | stale_d |")
        L.append("|---|---|--:|--:|--:|---|---|--:|--:|")
        for _, r in changed.iterrows():
            L.append(f"| {r['table']} | {r['symbol']} | {_i(r['rows_base'])} | {_i(r['rows_now'])} | "
                     f"{_i(r['rows_delta']):+} | {r.get('first_now')} | {r.get('last_now')} | "
                     f"{_i(r.get('gaps_gt2d_now'))} | {_i(r.get('stale_days_now'))} |")

    L.append("\n## 3. Full current coverage (all tables)\n")
    L.append("> Note: `gaps>2d` is calibrated for 24/7 daily crypto series. For weekday-only "
             "macro (`vix`/`dxy`/`cme_basis`/`tips_10y`/`commodity_prices`) and weekly/monthly "
             "series (`google_trends`/`recession_prob`), high gap counts reflect the market "
             "calendar / sampling frequency — they are expected, not data defects.\n")
    L.append("| table | symbol | rows | first | last | gaps>2d | stale_d |")
    L.append("|---|---|--:|---|---|--:|--:|")
    for _, r in cur_cov.sort_values(["table", "symbol"]).iterrows():
        L.append(f"| {r['table']} | {r['symbol']} | {_i(r['rows'])} | {r['first']} | "
                 f"{r['last']} | {_i(r['gaps_gt2d'])} | {_i(r['stale_days'])} |")

    if recon is not None:
        L.append("\n## 4. Spot reconciliation — Binance global (now) vs yfinance (baseline)\n")
        L.append("Daily-close abs % difference over the overlap window. Small = sources agree.\n")
        L.append("| symbol | overlap_days | median_abs_% | p95_abs_% | max_abs_% |")
        L.append("|---|--:|--:|--:|--:|")
        for _, r in recon.iterrows():
            L.append(f"| {r['symbol']} | {_i(r['overlap_days'])} | {r['median_abs_pct']} | "
                     f"{r['p95_abs_pct']} | {r['max_abs_pct']} |")

    L.append("\n## 5. Third QC leg — Binance.US vs Binance global (Jan-2024 sample)\n")
    L.append("| symbol | US available | overlap_days | median_abs_% | max_abs_% |")
    L.append("|---|---|--:|--:|--:|")
    for _, r in us_recon.iterrows():
        L.append(f"| {r['symbol']} | {r['us_available']} | {_i(r['overlap_days'])} | "
                 f"{r['median_abs_pct']} | {r['max_abs_pct']} |")

    L.append("\n## 6. Honest status — what is dense, what remains sparse\n")
    L.append("**Fixed / now dense:**")
    L.append("- Spot OHLCV: clean 5m-derived daily bars from Binance global for all 18 (deep history).")
    L.append("- Realized volatility: new 5m realized-variance estimator (`realized_vol`).")
    L.append("- Funding: deep history (majors 2020-01) — AVAX/ADA holes (was 2025-10) filled.")
    L.append("- Open interest + long/short: floor extended (~2021-12 / BTC 2020-09) from the prior 2023-10.")
    L.append("- On-chain: MVRV/NUPL expanded from 2 to 12 assets (11 with live data); active addresses + BTC/ETH exchange flows added.")
    L.append("- Spot/OI/RV freshness: trailing daily files close the monthly-archive lag — current to ~yesterday.")
    L.append("- Liquidations: deepened from Gate's 2023-10 floor to ~2022-05 (ICP 2021-09) via Coinalyze cross-exchange AGGREGATED data, all 18 assets.")
    L.append("- Macro: FRED `tips_10y` and `recession_prob` deepened to 2010 (API key now set).")
    L.append("- Microstructure/derived (data layer, not wired to books): `order_flow` (taker imbalance/CVD), "
             "`perp_basis`, `stablecoin_supply` (2018+), `crypto_macro` (BTC mcap + within-universe dominance + ETH/BTC), "
             "`book_depth` (order-book imbalance, 2023-06+), `spread_estimate` (Corwin-Schultz + Abdi-Ranaldo from 5m bars).")
    L.append("\n**Cost-modeling note (real-L1 validation):** Free tick-level L1 (bookTicker) is futures-only, "
             "2023-05..2024-03, then discontinued. A real-L1 sample shows BTC/ETH *quoted* spreads are ~0.03-0.06 bps "
             "(negligible). The OHLC spread estimators give 1-10 bps and OVERSTATE the quoted spread ~50x for majors — "
             "they are an effective-friction/impact proxy (right magnitude + cross-sectional ordering), NOT a quoted-spread "
             "measurement. Real trading cost for liquid crypto is fee+slippage dominated (the existing COST_BPS basis).")
    L.append("\n**Remaining sparse / not free-fillable (documented, NOT faked):**")
    L.append("- `leverage_ratio`: empty — CoinGlass key is configured but its plan tier returns 'Upgrade plan' on the historical endpoints; needs a CoinGlass plan upgrade.")
    L.append("- On-chain coverage is effectively 11/18 — CoinMetrics community omits sol/avax/near/rune/fil/inj; DOT returns data but is FROZEN at 2022-06 (community series discontinued), so it is unusable for current signals.")
    L.append("- `options_chain`: empty — free historical options IV/skew not obtainable; paid (Laevitas) deferred.")
    L.append("- `credit_spread` (BAMLH0A0HYM2): capped at ~3yr (2023-06+) by ICE-BofA's FRED redistribution licensing — confirmed via direct API probe, not fixable from FRED.")
    L.append("- Liquidations have no pre-2021/2022 history anywhere free — the derivatives-liquidation datasets industry-wide do not extend earlier.")
    L.append("- `kraken_ohlcv`/`kraken_funding_rate`: empty — Phase-2 venue tables, outside the signal-data remediation.")

    out_path.write_text("\n".join(L) + "\n")
    log.info("audit report written: %s (%d integrity problems)", out_path, len(problems))
    return out_path

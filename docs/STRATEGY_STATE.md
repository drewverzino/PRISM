# PRISM — Golden State (authoritative current truth)

**As of:** 2026-06-27 · **Branch merged to:** `master` · **Phase:** post Spec-#2 data remediation

This is the single authoritative statement of where PRISM stands. It supersedes the
scattered metrics in `CLAUDE.md` / `wiki/`. Where this file and others disagree, **this
file wins for current state** (the master design spec still governs architecture).

> **One-line truth:** The **data foundation has been rebuilt and validated** to an
> institutional standard. The **strategy's performance on this new data is NOT yet
> established** — prior Sharpe figures pre-date the data overhaul and must be re-validated.
> Do not quote a current Sharpe.

---

## 1. Data foundation — SOLID, validated (the deliverable)

Intraday 5-minute Parquet+DuckDB lake (`data/lake/`) refined into daily SQLite
(`data/prism.db`). Integrity checks **PASS**; spot reconciled 3 ways (Binance global vs
Binance.US vs yfinance, median |Δclose| 0.04–0.11%). Full per-asset coverage in
`docs/data_quality/2026-06-27-coverage-audit.md`.

| Table | Rows | Syms | Coverage | Source / notes |
|---|--:|--:|---|---|
| `ohlcv_spot` | 66,907 | 25 | 2014→2026-06-26 | Binance global 5m→daily (18 univ); yfinance pre-2017 / 7 non-univ |
| `realized_vol` | 43,682 | 18 | 2017→2026-06-26 | 5m realized variance (Andersen-Bollerslev) |
| `funding_rate` | 45,878 | 25 | 2019→2026-06 | Binance global perp (deep); **AVAX/ADA holes fixed** |
| `open_interest` | 36,784 | 25 | 2020-09→2026-06 | Binance metrics; floor extended from 2023-10 |
| `long_short_ratio` | 36,478 | 25 | 2020-09→2026-06 | Binance metrics |
| `liquidations` | 34,192 | 25 | 2021-09→2026-06 | **Coinalyze** aggregated (18) + Gate (7) |
| `mvrv` / `nupl` | 39,801 | 12 | 2010→2026-06 | CoinMetrics (expanded from 2→12 assets) |
| `addr_active` | 41,380 | 12 | 2010→2026-06 | CoinMetrics active addresses |
| `exchange_flow` | 9,519 | 2 | 2011→2026-06 | CoinMetrics BTC/ETH flows |
| `order_flow` | 44,042 | 18 | 2017→2026-06-26 | taker imbalance / CVD from 5m |
| `perp_basis` | 38,287 | 18 | 2020→2026-05 | perp-spot basis |
| `book_depth` | 20,150 | 18 | 2023-06→2026-06 | order-book imbalance (±1-5% bands) |
| `spread_estimate` | 44,042 | 18 | 2017→2026-06 | Corwin-Schultz + Abdi-Ranaldo (5m) |
| `transaction_cost` | 43,682 | 18 | 2017→2026-06 | fees+spread+impact+funding @ $10MM scale |
| `stablecoin_supply` | 3,099 | — | 2018→2026-06 | CoinMetrics USDT/USDC |
| `crypto_macro` | 2,562 | — | 2019→2026-06 | BTC mcap + dominance proxy + ETH/BTC |
| `dvol` | 3,844 | 2 | 2021→2026-06 | Deribit BTC/ETH implied vol |
| Macro (`vix`,`dxy`,`tips_10y`,`recession_prob`,`commodity_prices`,`credit_spread`,`cme_basis`,`fear_greed`,`google_trends`) | — | — | mostly 2010s→2026 | yfinance/FRED/alt.me; FRED deepened to 2010 |

**Sourcing:** Binance global flat files (`data.binance.vision`) primary for spot/funding/OI
(US-IP-reachable; funding/OI held as global-perp *proxy*). Binance.US used only as a QC
cross-check. See memory `intraday-flatfile-lake` for the full provenance + footguns.

---

## 2. Transaction cost & capacity — $10MM institutional baseline

Robust, calibrated, size- and regime-aware cost model (`transaction_cost`). Full analysis:
`docs/presentation/2026-06-27-cost-capacity-10MM.md`.

- **All-in 1-way cost @ $10MM** (1.5× gross, equal-weight, Binance spot+perp ADV, conservative):
  **~33 bps avg**, alt-driven — BTC/ETH ~12–13 bps; RUNE 104, ICP 49, INJ 44 bps.
- **Funding carry:** 3–8 bps/week on perp legs (first-order at multi-day holds).
- **Capacity curve:** equal-weight binds at **~$12MM (RUNE)**; inverse-vol (≈strategy)
  ~$16MM; **dropping RUNE alone → $78MM (6.5×)**; full liquidity-weighting → ~$1.6B but
  ~80% BTC/ETH. Recommended sizing path by AUM is in the artifact.
- **Honest caveats:** quoted spread is negligible for majors (~0.04 bps, real-L1 validated);
  the OHLC spread estimators are an *effective-friction* proxy, not quoted spread. Impact η=0.543
  is calibrated vs real book-walk and valid at $10MM (it over-extrapolates at retail size).

---

## 3. Strategy performance — NOT YET ESTABLISHED on the new data

**This is the critical honesty point.** The data foundation under the strategy was completely
rebuilt this session (price source yfinance→Binance, deep funding/OI, new features). Therefore:

- Prior figures — **IS Sharpe ~0.85 arith / 0.70 geo, CAGR ~20.5%, MaxDD −20.6%, CPCV 15/15,
  bootstrap-lower 0.275 (fails), WFCV-18 4/4** (the 2026-06-24 audit-remediated numbers in
  `CLAUDE.md`) — **pre-date this data overhaul and are now STALE.** They describe the
  old (yfinance, shallow-derivatives) dataset, not the current one.
- The strategy has **not been re-run** on the new data (deferred by directive — this was a
  data-only phase). **There is currently no validated performance number for the new dataset.**
- The frozen pre-overhaul baseline is preserved at `data/prism.db.pre_lake_baseline` for an
  honest before/after comparison.

**Do not present a Sharpe as "current."** The honest statement is: *"the edge was marginal on
the old data (Sharpe ~0.85, with the bootstrap lower bound failing); the data is now far richer
and cleaner; performance on the new data is pending re-validation."*

---

## 4. Known limitations (documented, not faked)

- `leverage_ratio`, `kraken_ohlcv`, `kraken_funding_rate`, `options_chain` — **empty.**
  CoinGlass key is present but its **tier returns "Upgrade plan"** on historical endpoints;
  free historical **options** do not exist (paid-only); Kraken venue tables are out of scope.
- **On-chain is 11/18 usable** — CoinMetrics community omits SOL/AVAX/NEAR/RUNE/FIL/INJ; DOT
  returns data but is **frozen at 2022-06** (community series discontinued).
- `credit_spread` capped at ~3yr (ICE-BofA FRED licensing). `perp_basis` ends 2026-05 (perp-1d
  monthly lag). `book_depth` is 2023-06+ and is aggregated ±1-5% depth, **not a full LOB.**
- All Binance funding/OI is **global-perp proxy**, not the live Coinbase/Kraken venue.

---

## 5. What changed this session (Spec #2)

Intraday flat-file lake; deep funding/OI; on-chain expansion; Coinalyze liquidations; FRED
deepened to 2010; microstructure (order_flow), perp_basis, stablecoins, crypto_macro, book_depth,
spread_estimate, and the transaction_cost model. Bugs found & fixed: `write_parquet`
year-partition clobber (+ heal), `store._SYMBOL_TABLES` stale symbol-filter, spread estimators
on daily→5m bars, CoinGlass crash-on-key, httpx API-key log leak, a memory-thrash incident
(run one heavy DuckDB refine at a time). All code TDD-covered; lake/cost/coinalyze suites green.

---

## 6. The next gate — re-validation on the new data (deferred strategy phase)

When work resumes on the strategy (not data):
1. Run the **nested walk-forward OOS** (per-fold retrain, purge+embargo) on the lake-refined
   data **and** the frozen baseline; report the fold distribution + bootstrap CI + regime
   coverage + deltas. **DSR and PBO are not used** — walk-forward is the trust anchor (CPCV
   only as a subsample-stability descriptor, never a gate).
2. Decide the realized-vol estimator swap (flag-gated) and wire `transaction_cost` into the
   backtest cost model (replacing flat `COST_BPS`), including funding carry.
3. Apply **participation-aware position caps** at scale (§2) before claiming $10MM capacity.
4. Keep universe/IC curation causal (the 2026-06-24 audit fixed a lookahead — don't reintroduce).

See memory `prism-revalidation-gate-pending`.

---

## Reproducibility
```bash
uv run python -m src data lake-backfill          # spot/funding/metrics → lake → refine
uv run python -m src data onchain-expand         # CoinMetrics on-chain
uv run python -m src data lake-audit             # regenerate the coverage/QC report
uv run python scripts/run_data_expansion.py      # full free sweep + audit
uv run pytest tests/data/lake/ -q                # data-layer tests
```

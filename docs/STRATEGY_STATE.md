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

## 3. Strategy performance — ESTABLISHED on the new data (2026-06-27 re-validation)

The deferred re-validation gate has been run. The empirical, size/regime-aware transaction-cost
model is wired into the backtest (`cost_model="empirical"`, daily mode, flag-gated; flat path
bit-exact). Full before/after battery: **`docs/presentation/2026-06-27-cost-revalidation.md`**
(JSON: `…-cost-revalidation.json`). Reproduce: `uv run python scripts/run_cost_revalidation.py`.

**Established net-of-cost numbers** — period 2020-02-09→2026-06-14, **n=332 weekly**, daily-mode
pipeline, causal IC curation, vs BTC buy-and-hold Sharpe **0.77** over the same window. The
**trust anchor is the nested walk-forward OOS** (per memory `validation-no-dsr-pbo`: DSR and PBO
are dropped; CPCV is a subsample-stability *descriptor*, not a gate):

| Cell | IS Sharpe | CAGR | MaxDD | **WFCV OOS (folds+ / mean)** | Boot 95% lo | Regime cells+ | CPCV mean (%pos)* |
|---|--:|--:|--:|--:|--:|--:|--:|
| A: **old** data, flat | 0.854 | 17.6% | −18.8% | **3/3 / 0.98** | +0.255 | 4/4 | 0.87 (100%) |
| B: **new** data, flat | 0.531 | 10.9% | −27.5% | **3/3 / 0.42** | −0.297 | 2/4 | 0.46 (73%) |
| C: **new** data, **empirical @ $10MM + cap** | **0.377** | **6.0%** | **−30.1%** | **3/3 / 0.27** | −0.462 | 2/4 | 0.34 (67%) |

_*CPCV = subsample-stability descriptor, not a gate. WFCV per-fold (2022/23/24): A 1.11/1.11/0.72;
B 0.47/0.34/0.44; C 0.14/0.30/0.38._

- **Cell A reproduces the documented old-data ~0.85** → the harness is trustworthy.
- **Data swap (A→B) roughly halves the edge** (0.85→0.53): the old Sharpe was substantially a
  property of the old (yfinance, shallow-derivatives) data, not the strategy.
- **Realistic $10MM costs (B→C) take another ~0.15** (0.53→0.38), as required (cost only lowers
  returns). Alt-driven (RUNE/ICP/INJ 40–105 bps; majors ~12–13 bps).
- **Cell C is the honest institutional headline and it is a near-null result:** nested
  walk-forward OOS is consistently positive (3/3 folds, 2022/23/24) but **weak (mean Sharpe 0.27)**
  and **below BTC buy-and-hold (0.77)**; the in-sample bootstrap 95% CI **includes zero/negative**
  (−0.46); regime-stability is 2/4.

**Do not present cell C as a winning strategy.** The defensible claim is a **disciplined near-null
result**: on clean data and real costs at scale, this signal set is not a statistically
distinguishable alpha (n=332 / Sharpe ~0.4 — indistinguishable from noise, Rule 9; the bootstrap CI
confirms it). The one genuine positive is consistently-positive (if weak) walk-forward OOS. This is
the validation framework doing its job before capital is risked.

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

## 6. Research program — completed experiments and current direction

### 6a. Cost re-validation (DONE — 2026-06-27)
Gate completed. See §3. The empirical $10MM cost model is wired and the before/after
is documented in `docs/presentation/2026-06-27-cost-revalidation.{md,json}`.

### 6b. Per-book ML — Phase 1 (DONE, merged to master 2026-06-27)
Full ML stack (`src/signals/ml/`, `src/validation/nested_wf.py`) built and run.
4-model bake-off (elastic net, LASSO, PLS, XGBoost) per book, causal nested walk-forward,
net-of-cost OOS IC gate. **Result: honest null on all 3 books** (ICs < 1 SE from zero;
mean net Sharpe negative everywhere). Artifacts: `docs/presentation/2026-06-27-{ct,tf,fc}-ml-phase1.json`.
Interpretation: the existing per-signal features carry no hidden ML-extractable edge — the signals
earn structurally, which is the integrity signal we wanted.

### 6c. Per-book ML — Phase 2 (IN PROGRESS — branch `feat/per-book-ml-phase2`)
Framework built (8 FeatureStore accessors, 21-seed feature registry, causal partition, nested WF seam).
Seed-pool measurement done: near-null (same conclusion as Phase 1). Full 270-feature transcription
(`A6`) pending before a final pool run. 2025/2026 folds added; 2025 is now spent (see
memory `prism-ml-phase1-done-phase2-designed`). Next action: complete registry transcription → re-run.

### 6d. Vol/regime enhancement program (DONE — 6 levers gated, null)
Tested: realized-vol sizing, RV emission in HMM, microstructure features in HMM, cross-book
correlation adjustment, macro-VIX overlay, PCA absorption ratio. ALL NULL or noise-band
(best lever: WFCV 0.274→0.297, fragile). HAR-RV untested. Recommend stopping; alpha is
not in the vol/regime layer at current feature set. See memory `prism-vol-regime-phase1a`.

### 6e. Current priorities
1. **Phase 2 ML feature transcription** (`A6`) — append ~270 features to registry, re-run
   `scripts/run_book_ml_phase2.py`, gate per-book OOS IC positive ≥3/4 folds.
2. **Cost-aware position optimization** — reduce turnover without IC loss (construction layer).
3. **Factor neutralization** — tighten cross-regime consistency.

Do NOT re-run DSR or PBO. Do NOT change template weights based on IS results. Keep universe
curation causal (2026-06-24 audit fix). See memory `validation-no-dsr-pbo`.

---

## Reproducibility
```bash
uv run python -m src data lake-backfill          # spot/funding/metrics → lake → refine
uv run python -m src data onchain-expand         # CoinMetrics on-chain
uv run python -m src data lake-audit             # regenerate the coverage/QC report
uv run python scripts/run_data_expansion.py      # full free sweep + audit
uv run pytest tests/data/lake/ -q                # data-layer tests
```

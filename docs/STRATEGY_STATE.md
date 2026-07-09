# PRISM — Golden State (authoritative current truth)

**As of:** 2026-06-28 · **Branch merged to:** `master` · **Phase:** post Spec-#2 data remediation +
"ship the books" research arc (see `docs/research/2026-06-28-research-consolidation.md` for the full
thread-by-thread ledger)

This is the single authoritative statement of where PRISM stands. It supersedes the
scattered metrics in `CLAUDE.md` / `wiki/`. Where this file and others disagree, **this
file wins for current state** (the master design spec still governs architecture).

> **One-line truth:** The data foundation has been rebuilt and validated to an institutional
> standard, and the strategy's performance on it **has now been established — and it is a
> disciplined near-null: IS Sharpe ≈ 0.38–0.50 net of $10MM costs, below BTC buy-and-hold (0.77)**
> (§3). The old ~0.85 was substantially a property of the old data. The entire ML/vol-regime/sizing
> research program is net-of-cost NULL; the one deployable gain (idle-cash yield) is an accounting
> overlay, not alpha. **Ship the hand-built books.** Lead any pitch with the methodology and the
> honest near-null, never with cell C as a winning strategy.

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
confirms it). This is the validation framework doing its job before capital is risked.

**Addendum (2026-06-28 re-run + 5-fold extension):**
- A re-run on a silently-rewritten `prism.db` reported cell C **0.497** (cell B 0.628) — ~0.1 higher
  than the 06-27 figures. Confirmed a **data-version effect, not noise** (pipeline deterministic;
  bit-identical reruns; DB rewritten 06-27 09:55/11:27). **Pin a data-version hash to any quoted metric.**
  The canonical published headline remains the 06-27 set (cell C **0.377**). Report:
  `docs/presentation/2026-06-28-cost-revalidation.{md,json}`.
- 🔴 **LIVE OPEN ITEM — 2026 (Jan–Jun, 06-27 battery) strategy-level OOS failure.** Extending WFCV
  from 3 to 5 folds exposed a **2026 fold ≈ −0.9 across ALL configs** on that battery's
  $10MM-empirical-cost basis (the 3-fold cutoff had hidden it), collapsing the 5-fold mean from
  ~0.27 to **0.06–0.18**. This is **not** a vol/regime-feature problem (identical with every lever
  on/off) — it is a strategy-level failure in the live paper-trading window. **Deferred by the
  user; the single most important follow-up.** Source: `2026-06-27-extended-folds-revalidation.md`.
  (Deck-basis contrast, refreshed 2026-07-09: the canonical $1MM 2026 YTD fold reads **−0.17** on
  28 wk — `wfcv_18asset.json`; different cost basis, same directional signal.)
- **Op gotcha:** the frozen baseline DB throws `sqlite3.OperationalError: disk I/O error` on a
  read-WRITE open — run cell A against a copy (read-only/immutable open is fine).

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

### 6c. Per-book ML — Phase 2 (DONE — NULL — merged to master via `feat/per-book-ml-phase2`)
Framework built (8 FeatureStore accessors, 21-seed feature registry, causal partition, nested WF seam).
Seed-pool measurement is a clean near-null: **5-fold mean OOS net Sharpe negative on all three books
(TF −0.18, CT −0.43, FC −0.85)**; TF's earlier 3-fold "+0.22" was a small-sample artifact that flipped
to −0.18 on adding 2025/2026. The full ~270-feature transcription (`A6`, `task_f79606b8`) is the only
open lever; prior is that breadth will not change the null. **The 2025 Rule-7 holdout was deliberately
spent in this run** (user-directed) and can no longer serve as a clean final OOS gate. Do NOT tune to
chase a number. See `2026-06-27-{tf,ct,fc}-ml-phase2.json`.

### 6d. Vol/regime enhancement program (DONE — 7 levers gated, all null)
Tested: realized-vol sizing, RV/microstructure/cross-book/VIX/PCA HMM emissions, **and HAR-RV +
GARCH(1,1) forecasters**. ALL NULL or noise-band (best lever 2b vol_of_vol+order_flow: WFCV 0.274→0.297,
fragile/2023-concentrated, not adopted). The HAR h=7 R²=0.998 is a **smoothing artifact** (the truth
proxy is a 21d-rolling RV); at the trustworthy h=1 horizon Parkinson ties-to-beats HAR and GARCH is
worse. New intraday data buys better vol/regime *measurement*, not alpha. All flags default bit-exact;
none adopted. See memory `prism-vol-regime-phase1a`.

### 6e. ML beyond per-book — all NULL/MIRAGE (DONE)
- **Meta-labeling** (triple-barrier keep/drop gate): NULL — secondary AUC ≈ 0.50 (chance) on all books;
  ship UNGATED. Merged to master via `feat/per-book-ml-phase2`. `2026-06-27-metalabel-summary.md`.
- **Factor-neutral pooled ML + label-overlap:** both NULL — neutralizing beta+vol zeroes the matched IC
  (−0.003), proving the signal WAS the tilt; disjoint-subsample == overlapping fit. The 0.951>books-0.806
  headline is a noise mirage (no reproduction in a clean cost-explicit backtest). `2026-06-28-factor-neutral-pooled-ml.md`.
- **Learned multi-book (5-family ensemble):** MIRAGE→NULL — best gross IC of the effort (+0.094) but net
  gate −1.25 vs books +0.42, loses GROSS at 0bps. Canonical **rank-IC ≠ PnL** case (low-vol tilt shorts
  the high-vol winners). memory `prism-learned-multibook-null`.
- **ML diversifying overlay:** MIRAGE — the "0.53→0.72" was a cvx-demeaning artifact (pure-noise overlay
  also "beat" books); under a fair harness no overlay beats the books. memory `prism-overnight-ml-loop`.
- **Triple-barrier signal-gen / daily cadence:** NULL — cost-aware barrier floor never binds; daily
  cadence churns (5×) and underperforms weekly. `prism-factor-neutral-pooled-ml-null`.

### 6f. Sizing & capital (DONE)
- **cvx MVO vs Carver:** NEAR-NULL as a return edge — at 0-cost cvx ≈ Carver (1.386 vs 1.379); the +0.13
  net gap was pure cost-savings within bootstrap noise; cvx runs hot. **Carver kept** (cvx reverted/deleted).
  The durable benefit (lower turnover/DD) is captured via the existing Carver `rebal_threshold` no-trade band.
- **Leverage frontier:** CAGR plateaus ~20% by vt 0.35; Sharpe/Calmar peak at vt 0.20 — current vt 0.26 is
  slightly past the efficiency optimum. Leverage is not a free CAGR lever.
- **✅ Idle-cash yield + no-trade band — DEPLOYED (merged `7f9cb04`).** The one deployable gain, and it is an
  accounting overlay not alpha: carver vt0.26 standalone CAGR 0.195→0.228→~0.24, Sharpe 0.87→0.99→~1.06.
  Both default-OFF (bit-exact), enabled via live yaml. **Contingent on idle collateral actually earning the
  rate** (T-bill sweep / paying venue). These are standalone numbers, NOT the §3 institutional harness.

### 6g. Current priorities
1. **🔴 Investigate the 2026-H1 strategy-level OOS failure** (§3 addendum) — the single most important
   open item; strategy-level, not a vol/regime feature.
2. **Operationalize idle-cash** (T-bill/paying-venue sweep) so the +~3–4pp CAGR is real.
3. **(Optional) Task A6** full-pool ML re-run — low expected value; do not treat as a rescue.

Do NOT re-run DSR or PBO (retired). Do NOT change template weights based on IS results. Keep universe
curation causal (2026-06-24 audit fix). Do NOT re-litigate the ML/vol/sizing nulls above. See memory
`validation-no-dsr-pbo` and `docs/research/2026-06-28-research-consolidation.md` for the full ledger.

---

## Reproducibility
```bash
uv run python -m src data lake-backfill          # spot/funding/metrics → lake → refine
uv run python -m src data onchain-expand         # CoinMetrics on-chain
uv run python -m src data lake-audit             # regenerate the coverage/QC report
uv run python scripts/run_data_expansion.py      # full free sweep + audit
uv run pytest tests/data/lake/ -q                # data-layer tests
```

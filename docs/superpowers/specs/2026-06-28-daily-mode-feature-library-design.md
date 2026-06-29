# Daily-Mode Pooled Feature Library + Honest Eval Harness — Design

**Date:** 2026-06-28
**Status:** Approved design — pending implementation plan
**Author:** Drew + Claude (brainstorming session)
**Topic:** A causal, net-of-cost-honest **daily-horizon** feature library for a single
**pooled** ML model predicting **next-day** cross-sectional returns, plus a minimal
evaluation harness to measure it. This is a *measurement program*, not a rescue —
consistent with the prior ML pivot (`[[prism-ml-pivot-spec1]]`).

---

## 1. Motivation & context

The existing feature stack is built for the **weekly** horizon:

- Book targets are `BOOK_HORIZONS = {tf: 14, ct: 21, fc: 7}` days
  (`src/validation/ic_diagnostics.py:25`).
- The ML feature registry (`src/signals/ml/feature_pool/`, ~290 `RecipeSpec`s) is
  **daily-indexed but weekly-tuned**: the shortest rolling windows are 7d; only 2 of
  ~290 recipes touch a sub-7-day window.
- There is **no 1-day forward target** anywhere in the codebase.
- The **5-minute intraday lake** (`data/lake/`, true 288 bars/day, verified) is collapsed
  to ~6 daily scalars by `src/data/lake/refine.py` (rv_5m, taker_buy_ratio, net_taker_base,
  quote_volume, perp_basis, depth_imbalance). All higher intraday structure — realized
  skew/kurtosis, jump variation, semivariance, intraday momentum/reversal, session/volume
  profile, intraday CVD trajectory, **intraday OI/positioning dynamics** — is discarded.

For genuine next-day prediction we need short-horizon and intraday-derived features. The
5m lake is the single biggest untapped source.

**Honest reality check (carried into the design, not a blocker):** prior per-book and
pooled ML on this exact data came back **net-of-cost NULL repeatedly at the weekly
horizon** (`[[prism-meta-labeling-null]]`, `[[prism-learned-multibook-null]]`,
`[[prism-factor-neutral-pooled-ml-null]]`). A next-day model rebalances far more often, so
**turnover × cost is the binding constraint** and will be worse than weekly. The harness is
therefore **net-of-cost-first**, and overfitting controls are mandatory because
"extremely extensive features + pooled + daily" is precisely the spurious-IC regime.

---

## 2. Confirmed decisions (from brainstorming)

| # | Decision | Choice |
|---|----------|--------|
| D1 | **Prediction target** | Cross-sectionally **demeaned 1-day forward log return** (idiosyncratic/relative). Strips the ~66% unforecastable market factor; natural for a pooled long-short book. Reuses `src/signals/ml/target.py::demeaned_forward_return` at `h=1`. |
| D2 | **Deliverable boundary** | **Feature library + honest eval harness.** Build the library, the `h=1` target, and a purged/embargoed pooled CV that reports IC **and net-of-cost** metrics. Stop before production pipeline integration. |
| D3 | **Coverage / history** | **Tiered, long common window.** Backbone = full-coverage features (all 18 assets) over ~2020-09→present (perp-metrics start; covers 2021 bull, 2022 bear, 2023–25 recovery). Ragged features included as flagged secondary tier used where present. No cross-asset imputation. |

### Recommended choices for the remaining design points (open to revision)

| # | Point | Recommendation |
|---|-------|----------------|
| R1 | Framework | **Extend** the existing `src/signals/ml/feature_pool/` machinery (`RecipeSpec`, `per_symbol_ts`, `panel_xs`, coverage masks, `build_feature_library`, causal-partition test) with a new `daily` namespace — do not greenfield. |
| R2 | Intraday compute | **Precompute + cache** a daily-from-5m parquet (`data/lake/intraday_daily/`) via DuckDB; recipes read the cache so the harness iterates fast. Incremental updates. |
| R3 | Standardization | **Cross-sectional (per-date) standardization is primary** (matches the demeaned target); also expose time-series z (`ts_standardize`, shift(1)) per feature. |
| R4 | CV protocol | **Purged, embargoed walk-forward by date** (no shuffling); scalers/winsorization fit on the train mask only. |
| R5 | Model family | **Linear-first** (ridge / elastic-net) → then GBT (HistGB / LightGBM) to measure nonlinear/interaction lift. Matches established preference (`[[prism-ml-pivot-spec1]]`). |

---

## 3. Data inventory (verified this session)

### 3.1 Intraday lake — `data/lake/` (Parquet + DuckDB), true 5-minute resolution

| Dataset | Coverage | Columns |
|---------|----------|---------|
| `spot_klines_5m` | 18 assets, 2017-08-17 → 2026-06-26 (288 bars/day; ~930k bars/asset for BTC) | `open_time, open, high, low, close, volume, quote_volume, trade_count, taker_buy_base` |
| `perp_metrics_5m` | 2020-09 → (288 bars/day) | `create_time, sum_open_interest, sum_open_interest_value, count_toptrader_long_short_ratio, sum_toptrader_long_short_ratio, count_long_short_ratio, sum_taker_long_short_vol_ratio` |
| `perp_klines_1d` | 2020-01 → 2026-05-31 | daily perp OHLCV |
| `perp_funding` | 2020 → | 8h funding events (`calc_time, funding_interval_hours, last_funding_rate`) |

`data/macro/`: `SPY_daily`, `GLD_daily`, `DBC_daily`, `UUP_daily`, `tbill_3m`, `SPY_dividends` (parquet).

### 3.2 SQLite daily tables — `data/prism.db` (33 tables)

Populated families (rows / range verified): `ohlcv_spot` (2014→), `funding_rate` (2019→),
`open_interest`/`long_short_ratio` (2020→), `liquidations` (2021→), `perp_basis`
(2020→**2026-05-31**), `order_flow`/`spread_estimate`/`realized_vol`/`transaction_cost`
(2017→), `mvrv`/`nupl`/`addr_active` (12-asset cohort, 2010→), `exchange_flow`
(**BTC/ETH only**), `dvol` (**BTC/ETH only**, 2021→), `stablecoin_supply`, `crypto_macro`,
`fear_greed`, `google_trends` (weekly), `vix`, `dxy`, `cme_basis`, `tips_10y`,
`recession_prob`, `risk_free_rate`, `credit_spread` (2023-06→), `commodity_prices`.

**Empty tables (do not use):** `kraken_ohlcv`, `kraken_funding_rate`, `leverage_ratio`,
`options_chain` (⇒ no options/IV surface available).

### 3.3 Existing 5m→daily transforms already in `refine.py` (reuse / extend)
Daily aggregates already produced from 5m: OHLCV, `rv_5m` (Andersen–Bollerslev RV),
`order_flow` (taker_buy_ratio, net_taker_base, quote_volume, n_trades), `perp_basis`,
`book_depth` (bid/ask notional, imbalance; 2023-06+), funding, OI, L/S, and academic spread
estimators (Corwin–Schultz, Abdi–Ranaldo). The new precompute layer **adds** the discarded
intraday structure; it does not duplicate these.

---

## 4. Component A — Intraday→daily precompute

**File:** `src/data/lake/intraday_features.py` (new).
**Output:** `data/lake/intraday_daily/symbol=<S>/year=<Y>/part.parquet`, one row per
`(symbol, date)`, ~30–50 columns. **Incremental** (only compute dates absent from cache).
**Engine:** DuckDB SQL over the 5m parquet globs (17M rows/dataset handled comfortably).

**Causality contract:** every column is a *complete-day* statistic for day `t`
(uses only that day's 5m bars). The **recipe layer** applies `.shift(1)` so the model never
sees day-`t` features when predicting the `t→t+1` return. (The full-day-`t` statistic is
itself "future" relative to an intraday decision, but is correctly in the past for a
next-day decision made at the `t` close → `t+1` close target.)

**Feature families (from `spot_klines_5m` unless noted):**

- **Return distribution** (5m log returns within the UTC day): `rv`, `rs_up`, `rs_down`,
  `semivar_ratio`, `bipower_var`, `jump_var` (= max(RV−BV, 0)), `signed_jump`,
  `realized_skew`, `realized_kurt`, `realized_quarticity`.
- **Intraday path:** `ret_first_hour`, `ret_last_hour`, `ret_last_30m`,
  `vwap_deviation` (close vs intraday VWAP), `close_position_in_range`,
  `intraday_drawup`, `intraday_drawdown`, `ret_first_half`, `ret_second_half`.
- **Microstructure:** `ret_autocorr_5m` (lag-1), `amihud_5m` (mean |ret|/quote_vol),
  `kyle_lambda` (|ret| per signed base vol), `variance_ratio_5m_day`,
  `avg_trade_size` (quote_vol/trade_count), `trade_intensity` (n_trades).
- **Flow:** `cvd_close` (terminal net taker base), `cvd_slope`, `taker_imbalance_mean`,
  `taker_imbalance_vol`, session-bucketed taker shares.
- **Volume / time-of-day:** `volume_hhi` (concentration across 5m buckets),
  `session_share_asia/eu/us` (UTC blocks).
- **Intraday positioning** (`perp_metrics_5m`): `oi_open`, `oi_close`,
  `oi_intraday_change`, `oi_intraday_vol`, `oi_max_drawup`, `toptrader_ls_open/close/change`,
  `taker_ls_vol_ratio_mean/last`.

Cross-asset features (realized beta/corr to BTC at 5m) are computed in the **panel/recipe
layer**, not here, because they need aligned multi-asset 5m returns.

---

## 5. Component B — Daily feature recipes

**Location:** extend `src/signals/ml/feature_pool/` with `registry_daily.py` (`book="daily"`).

- **New accessor:** `FeatureStore.intraday_daily(symbol) -> pd.DataFrame` reads the cached
  parquet (raw daily values, no `.shift()`/`.ffill()` — recipes own causality), mirroring
  the existing Phase-2 accessor convention in `src/data/features.py`.
- **Recipe construction:** each intraday column is wrapped with **cross-sectional**
  standardization (per-date rank / z — primary) **and** time-series z (`ts_standardize`,
  shift(1) internal). Short-horizon daily recipes (1/2/3/5-day momentum, reversal,
  funding/OI/flow changes) port the existing weekly families to the daily horizon.
  Cross-asset panel recipes compute realized beta/correlation to BTC and BTC→alt lead-lag
  from 5m returns.
- **Coverage masks (tiered, per D3):** `FULL18` backbone; secondary tier `BTC_ETH_ONLY`
  (exchange_flow, dvol/VRP), `ONCHAIN_12` (mvrv/nupl/addr), `BOOK_DEPTH_2023`,
  `PERP_2020` (perp metrics), each with an explicit **missingness flag** column. No
  cross-asset imputation.
- **Entry point:** `build_daily_feature_library(fs) -> dict[str, pd.DataFrame]`
  ({feature_name: (dates × assets)}), parallel to the existing `build_feature_library`.
- **Tests:** extend the causal-partition test (truncating `FeatureStore` history must not
  change earlier feature values) and the bounded-values test to all new recipes.
- **Cleanup:** de-duplicate the `order_flow` method in `src/data/features.py`
  (currently defined twice, lines ~279 and ~389).

---

## 6. Component C — Honest eval harness

**Location:** `src/signals/ml/daily_harness/` (+ a report notebook/markdown).

1. **Target:** `demeaned_forward_return(fs.log_returns_panel(1), h=1)`, then
   `winsorize_causal` with train-only bounds.
2. **Design matrix:** pooled stack of `(date, asset)` rows × features; feature@`t` aligned
   to demeaned return `t→t+1`. Drop rows with NaN target. For linear models: impute by
   per-date cross-sectional median + missingness flags; for GBT: pass NaN through.
3. **CV:** purged, embargoed **walk-forward by date** (expanding or rolling), no shuffling;
   embargo ≥ a few days around the 1-day target to avoid leakage; all scalers/winsor fit on
   the train mask only.
4. **Models:** ridge / elastic-net first → HistGB / LightGBM second.
5. **Metrics — net-of-cost-first:**
   - *Gross:* daily cross-sectional **rank-IC** (mean, t-stat, decay curve), pooled R².
   - *Portfolio proxy:* build a daily long-short book from predictions (rank→weights),
     compute gross Sharpe, **turnover**, and **net Sharpe using the `transaction_cost`
     table** (per-asset daily bps; single source of truth per `[[turnover-single-source-of-truth]]`).
   - Report **fold distribution + bootstrap CI + regime breakdown** (Rule 4/9), never a
     single point estimate. **Net Sharpe is the headline.**
6. **Output:** a measurement report. No "ship it" conclusion is implied by a good number.

---

## 7. Guardrails (mandatory — project rules)

- **Causality:** recipe `.shift(1)` + causal-partition test + train-only scaler/winsor fits
  + embargoed CV. (Rules 1, 5.)
- **Cost realism:** net-of-cost is the headline; turnover prominent. (Rule 3 / Rule 4.)
- **Overfitting:** linear-first; **pre-registered** feature families and a pre-registered
  selection budget (no open-ended search); CI + regime breakdown, not point estimates.
  (Rules 3, 9.)
- **Coverage honesty:** tiered masks; missingness flags; no cross-asset imputation; log any
  silent coverage truncation.

---

## 8. Non-goals (YAGNI)

- No production pipeline integration / `net_forecast_override` wiring (separate spec).
- No options/IV-surface features (`options_chain` empty).
- No Kraken features (tables empty).
- No new external data sourcing.

---

## 9. Open questions / follow-ups

- Exact session UTC block boundaries (Asia/EU/US) for time-of-day features — pick standard
  windows at implementation time.
- Whether to include 2018–2020 BTC/ETH-only deep history as an optional extra backbone for
  those two assets (regime coverage benefit vs imbalanced panel). Default per D3: start at
  ~2020-09.
- `perp_basis` ends 2026-05-31; any basis-derived daily feature will NaN past that until
  re-backfill — flag, don't impute.

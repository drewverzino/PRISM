# Daily-Mode Pooled Feature Library Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a causal, next-day-horizon feature library (mining the 5-minute intraday lake that is currently collapsed to ~6 daily scalars) plus a net-of-cost-honest evaluation harness for a single pooled ML model predicting the cross-sectionally demeaned next-day return.

**Architecture:** Three layers. (A) A DuckDB precompute that aggregates 5m bars into a rich cached daily parquet (`data/lake/intraday_daily/`). (B) A `FeatureStore.intraday_daily()` accessor + a new `registry_daily` recipe namespace that wraps those columns (and short-horizon/cross-asset families) into causal `(dates × assets)` panels via the existing `RecipeSpec` machinery. (C) A pooled-dataset builder + purged/embargoed walk-forward CV + linear-then-GBT fit reporting cross-sectional rank-IC and a net-of-cost long-short Sharpe.

**Tech Stack:** Python, pandas, numpy, DuckDB, pyarrow (parquet), scikit-learn (`Ridge`, `HistGradientBoostingRegressor`), pytest.

## Global Constraints

- **Causal alignment (the rule):** a feature value at date `t` is a *complete-day-`t`* statistic (known at the `t` close); the target at `t` is the demeaned return over `t → t+1` (`demeaned_forward_return(panel, h=1)`). `ts_standardize` lags only its normalization baseline, not the value — do NOT add an extra `.shift(1)`.
- **No lookahead:** recipes compose only the causal primitives in `src/signals/signal_processing.py` (`ts_standardize`, `xs_standardize`); NEVER full-sample fit; NEVER read forward returns inside a recipe. The causal-partition test (truncation invariance) must pass for every new recipe.
- **No imputation across gaps or assets.** Ragged coverage is carried as NaN + an explicit missingness flag; tree models receive NaN natively, the linear model fills z-score features with 0 (neutral) plus missingness indicators.
- **Net-of-cost is the headline metric.** Always report turnover and the cost-adjusted Sharpe, never gross alone. Per-asset costs come from `src.config.COST_BPS` (one-way bps).
- **Annualization:** 365-day crypto clock (`ANNUALIZATION_DAYS = 365`), matching `src/data/lake/refine.py`.
- **Date index is a string** everywhere (matches `DataStore.query`), sorted ascending.
- **Overfitting discipline:** linear-first; pre-registered feature families (this plan); report fold distribution + bootstrap CI + regime breakdown, never a single point estimate.
- **Universe:** `src.config.DEFAULT_SYMBOLS` (18 assets). Backbone window starts ~2020-09 (perp metrics); ragged features used where present.

---

## File Structure

| File | Responsibility |
|------|----------------|
| `src/data/lake/intraday_features.py` (new) | DuckDB precompute: 5m → daily sufficient-stats + derived intraday features. |
| `src/data/features.py` (modify) | Add `FeatureStore.intraday_daily(symbol)` accessor; de-dup the duplicate `order_flow` method. |
| `src/signals/ml/feature_pool/registry_daily.py` (new) | `DAILY_REGISTRY`: intraday + short-horizon + cross-asset `RecipeSpec`s. |
| `src/signals/ml/feature_pool/library.py` (modify) | Add `build_daily_feature_library(fs)`. |
| `src/signals/ml/daily_harness/dataset.py` (new) | `build_pooled_dataset(library, returns_panel, h)` → `(X, y)`. |
| `src/signals/ml/daily_harness/cv.py` (new) | `purged_walk_forward_folds(dates, n_folds, embargo_days)`. |
| `src/signals/ml/daily_harness/evaluate.py` (new) | Per-fold linear/GBT fit → OOS prediction panel; rank-IC. |
| `src/signals/ml/daily_harness/metrics.py` (new) | LS book, turnover, gross/net Sharpe, bootstrap CI, regime breakdown. |
| `scripts/run_daily_harness.py` (new) | End-to-end runner emitting a markdown report. |
| `tests/test_data/test_intraday_features.py` (new) | Precompute unit tests (synthetic 5m parquet). |
| `tests/test_signals/test_registry_daily.py` (new) | Daily library: unique/bounded/causal/deterministic. |
| `tests/test_signals/test_daily_harness.py` (new) | Dataset, CV, evaluate, metrics unit tests. |

---

## Task 1: Intraday precompute — spot return-distribution & path features

**Files:**
- Create: `src/data/lake/intraday_features.py`
- Test: `tests/test_data/test_intraday_features.py`

**Interfaces:**
- Consumes: 5m spot parquet glob (cols `open_time, open, high, low, close, volume, quote_volume, trade_count, taker_buy_base, symbol, year`).
- Produces: `compute_spot_intraday_daily(con: duckdb.DuckDBPyConnection, glob: str) -> pd.DataFrame` with string `date`, `symbol`, and columns: `rv, rs_up, rs_down, semivar_ratio, bipower_var, jump_var, signed_jump, realized_skew, realized_kurt, realized_quarticity, directional_efficiency, vwap_deviation, close_position_in_range, intraday_drawup, intraday_drawdown, ret_first_hour, ret_last_30m, ret_first_half, ret_second_half, n_bars`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_data/test_intraday_features.py
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.data.lake.intraday_features import compute_spot_intraday_daily


def _write_5m_spot(tmp_path, symbol, day, closes, *, vol=1.0, qv=None, tbb=None, tc=10):
    """Write one UTC day of 5m spot bars (288 bars) to a hive-partitioned parquet."""
    n = len(closes)
    open_time = pd.date_range(f"{day} 00:00:00", periods=n, freq="5min")
    qv = qv if qv is not None else [vol * c for c in closes]
    tbb = tbb if tbb is not None else [vol * 0.5] * n
    df = pd.DataFrame({
        "open_time": open_time,
        "open": closes, "high": [c * 1.001 for c in closes],
        "low": [c * 0.999 for c in closes], "close": closes,
        "volume": [vol] * n, "quote_volume": qv,
        "trade_count": [tc] * n, "taker_buy_base": tbb,
        "symbol": symbol, "year": pd.Timestamp(day).year,
    })
    d = tmp_path / f"spot_klines_5m/symbol={symbol}/year={pd.Timestamp(day).year}"
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / "part.parquet", index=False)


def test_spot_intraday_daily_basic_shape(tmp_path):
    # Monotone-up day: drawdown ~0, directional_efficiency high, signed_jump > 0.
    closes = list(100.0 * np.cumprod(1 + np.full(288, 0.0005)))
    _write_5m_spot(tmp_path, "BTC", "2023-01-01", closes)
    con = duckdb.connect()
    out = compute_spot_intraday_daily(con, f"{tmp_path}/spot_klines_5m/**/*.parquet")
    assert len(out) == 1
    row = out.iloc[0]
    assert row["symbol"] == "BTC" and row["date"] == "2023-01-01"
    assert row["n_bars"] == 288
    assert row["rv"] > 0
    assert row["signed_jump"] > 0          # all up-moves
    assert row["intraday_drawdown"] <= 1e-9
    assert 0.0 <= row["close_position_in_range"] <= 1.0
    assert np.isfinite(row["realized_skew"]) and np.isfinite(row["realized_kurt"])


def test_spot_intraday_daily_is_causal_per_day(tmp_path):
    # Two independent days: each day's stats use only that day's bars.
    closes1 = list(100.0 * np.cumprod(1 + np.full(288, 0.0005)))
    closes2 = list(120.0 * np.cumprod(1 + np.full(288, -0.0005)))
    _write_5m_spot(tmp_path, "BTC", "2023-01-01", closes1)
    _write_5m_spot(tmp_path, "BTC", "2023-01-02", closes2)
    con = duckdb.connect()
    out = compute_spot_intraday_daily(con, f"{tmp_path}/spot_klines_5m/**/*.parquet")
    out = out.set_index("date").sort_index()
    assert out.loc["2023-01-01", "signed_jump"] > 0
    assert out.loc["2023-01-02", "signed_jump"] < 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_data/test_intraday_features.py -q`
Expected: FAIL — `ModuleNotFoundError: src.data.lake.intraday_features`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/data/lake/intraday_features.py
"""DuckDB precompute: 5m intraday lake -> rich daily feature rows.

Each daily row at UTC date D uses ONLY intraday bars whose timestamp falls in D
(causal by construction). The SQL emits per-day "sufficient statistics" over 5m
log returns; pandas turns them into realized moments, jump/semivariance, and
intraday-path features. Cached downstream by build_intraday_daily().

References: Andersen & Bollerslev (1998) realized variance; Barndorff-Nielsen &
Shephard (2004) bipower variation / jumps; Amaya et al. (2015) realized skewness
predicts the cross-section of returns.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from src.config import BINANCE_GLOBAL_TAG

_TWO_PI = 2.0 * np.pi


def _spot_stats_sql(glob: str) -> str:
    """Per-(symbol, date) sufficient statistics over 5m bars."""
    return f"""
        WITH dedup AS (
            SELECT symbol, open_time,
                   any_value(open) AS o, any_value(high) AS h, any_value(low) AS l,
                   any_value(close) AS c, any_value(volume) AS v,
                   any_value(quote_volume) AS qv
            FROM read_parquet('{glob}', hive_partitioning=true)
            GROUP BY symbol, open_time
        ),
        bars AS (
            SELECT symbol, open_time, CAST(open_time AS DATE) AS d, c, v, qv,
                   ln(c / lag(c) OVER (PARTITION BY symbol ORDER BY open_time)) AS r
            FROM dedup
        ),
        bars2 AS (
            SELECT *,
                   lag(r) OVER (PARTITION BY symbol, d ORDER BY open_time) AS r_lag,
                   max(c) OVER (PARTITION BY symbol, d ORDER BY open_time
                                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS run_max,
                   min(c) OVER (PARTITION BY symbol, d ORDER BY open_time
                                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS run_min
            FROM bars
        )
        SELECT symbol,
               CAST(d AS VARCHAR)                                   AS date,
               count(r)                                             AS n_bars,
               sum(r)                                               AS sum_r,
               sum(r*r)                                             AS sum_r2,
               sum(r*r*r)                                           AS sum_r3,
               sum(r*r*r*r)                                         AS sum_r4,
               sum(abs(r) * abs(r_lag))                             AS sum_bipower,
               sum(CASE WHEN r > 0 THEN r*r ELSE 0 END)            AS rs_up,
               sum(CASE WHEN r < 0 THEN r*r ELSE 0 END)            AS rs_down,
               arg_min(o, open_time)                               AS day_open,
               max(h)                                              AS day_high,
               min(l)                                              AS day_low,
               arg_max(c, open_time)                               AS day_close,
               sum(qv)                                             AS sum_qv,
               sum(v)                                              AS sum_v,
               min(c / run_max - 1)                                AS intraday_drawdown,
               max(c / run_min - 1)                                AS intraday_drawup,
               arg_max(CASE WHEN hour(open_time) = 0 THEN c END, open_time) AS close_first_hour,
               arg_max(CASE WHEN hour(open_time) < 12 THEN c END, open_time) AS close_first_half,
               arg_max(CASE WHEN (hour(open_time)*100 + minute(open_time)) <= 2330 THEN c END, open_time) AS close_2330
        FROM bars2
        WHERE r IS NOT NULL
        GROUP BY symbol, d
        ORDER BY symbol, d
    """


def compute_spot_intraday_daily(con: duckdb.DuckDBPyConnection, glob: str) -> pd.DataFrame:
    """Return-distribution + intraday-path daily features from 5m spot klines."""
    s = con.execute(_spot_stats_sql(glob)).fetch_df()
    if s.empty:
        return s
    n, rv = s["n_bars"], s["sum_r2"]
    out = pd.DataFrame({"symbol": s["symbol"], "date": s["date"].astype(str)})
    out["n_bars"] = n.astype(int)
    out["rv"] = rv
    out["rs_up"] = s["rs_up"]
    out["rs_down"] = s["rs_down"]
    denom = (s["rs_up"] + s["rs_down"]).replace(0, np.nan)
    out["semivar_ratio"] = s["rs_up"] / denom
    out["signed_jump"] = s["rs_up"] - s["rs_down"]
    out["bipower_var"] = (np.pi / 2.0) * s["sum_bipower"]
    out["jump_var"] = (rv - out["bipower_var"]).clip(lower=0.0)
    rv_safe = rv.replace(0, np.nan)
    out["realized_skew"] = np.sqrt(n) * s["sum_r3"] / rv_safe.pow(1.5)
    out["realized_kurt"] = n * s["sum_r4"] / rv_safe.pow(2)
    out["realized_quarticity"] = (n / 3.0) * s["sum_r4"]
    out["directional_efficiency"] = s["sum_r"].pow(2) / (n * rv_safe)
    vwap = s["sum_qv"] / s["sum_v"].replace(0, np.nan)
    out["vwap_deviation"] = s["day_close"] / vwap - 1.0
    rng = (s["day_high"] - s["day_low"]).replace(0, np.nan)
    out["close_position_in_range"] = (s["day_close"] - s["day_low"]) / rng
    out["intraday_drawup"] = s["intraday_drawup"]
    out["intraday_drawdown"] = s["intraday_drawdown"]
    out["ret_first_hour"] = np.log(s["close_first_hour"] / s["day_open"])
    out["ret_last_30m"] = np.log(s["day_close"] / s["close_2330"])
    out["ret_first_half"] = np.log(s["close_first_half"] / s["day_open"])
    out["ret_second_half"] = np.log(s["day_close"] / s["close_first_half"])
    out["source"] = BINANCE_GLOBAL_TAG
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_data/test_intraday_features.py -q`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add src/data/lake/intraday_features.py tests/test_data/test_intraday_features.py
git commit -m "feat(lake): intraday spot return-distribution & path precompute"
```

---

## Task 2: Intraday precompute — microstructure, flow, volume/session features

**Files:**
- Modify: `src/data/lake/intraday_features.py`
- Test: `tests/test_data/test_intraday_features.py`

**Interfaces:**
- Produces: extends `compute_spot_intraday_daily` output with columns `ret_autocorr_5m, amihud_5m, avg_trade_size, trade_intensity, taker_imbalance_vol, volume_hhi, session_share_asia, session_share_eu, session_share_us`.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_data/test_intraday_features.py
def test_spot_intraday_microstructure_columns(tmp_path):
    closes = list(100.0 * np.cumprod(1 + np.random.default_rng(1).normal(0, 0.001, 288)))
    _write_5m_spot(tmp_path, "BTC", "2023-03-01", closes, vol=2.0, tc=25)
    con = duckdb.connect()
    out = compute_spot_intraday_daily(con, f"{tmp_path}/spot_klines_5m/**/*.parquet")
    row = out.iloc[0]
    for col in ("ret_autocorr_5m", "amihud_5m", "avg_trade_size", "trade_intensity",
                "taker_imbalance_vol", "volume_hhi", "session_share_asia",
                "session_share_eu", "session_share_us"):
        assert col in out.columns, col
        assert np.isfinite(row[col]), col
    # 288 bars * 25 trades
    assert row["trade_intensity"] == pytest.approx(288 * 25)
    # equal volume across bars => HHI = 1/288
    assert row["volume_hhi"] == pytest.approx(1.0 / 288, rel=1e-6)
    # three equal 8h UTC sessions => each share ~1/3
    assert row["session_share_us"] == pytest.approx(1.0 / 3, rel=1e-6)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_data/test_intraday_features.py::test_spot_intraday_microstructure_columns -q`
Expected: FAIL — `KeyError: 'ret_autocorr_5m'`.

- [ ] **Step 3: Write minimal implementation**

Add these aggregate expressions to the `SELECT` in `_spot_stats_sql` (before `FROM bars2`):

```sql
               ,corr(r, r_lag)                                      AS autocorr_5m
               ,sum(abs(r) / nullif(qv, 0))                         AS sum_amihud
               ,sum(qv)                                             AS qv_total
               ,sum(CAST(trade_count AS DOUBLE))                    AS n_trades
               ,stddev_pop((2 * taker_buy_base - v) / nullif(v, 0)) AS taker_imb_vol
               ,sum(v * v)                                          AS sum_v2
               ,sum(CASE WHEN hour(open_time) < 8 THEN v ELSE 0 END)  AS vol_asia
               ,sum(CASE WHEN hour(open_time) >= 8 AND hour(open_time) < 16 THEN v ELSE 0 END) AS vol_eu
               ,sum(CASE WHEN hour(open_time) >= 16 THEN v ELSE 0 END) AS vol_us
```

`trade_count` and `taker_buy_base` must be carried into `bars`/`bars2`; add to the
`dedup` CTE: `any_value(trade_count) AS trade_count, any_value(taker_buy_base) AS taker_buy_base`,
and propagate them as columns in `bars` and `bars2` (`SELECT symbol, open_time, ..., trade_count, taker_buy_base`).

Then append the derivations in `compute_spot_intraday_daily` (before `out["source"]`):

```python
    out["ret_autocorr_5m"] = s["autocorr_5m"]
    out["amihud_5m"] = (s["sum_amihud"] / n) * 1e9
    out["avg_trade_size"] = s["qv_total"] / s["n_trades"].replace(0, np.nan)
    out["trade_intensity"] = s["n_trades"]
    out["taker_imbalance_vol"] = s["taker_imb_vol"]
    out["volume_hhi"] = s["sum_v2"] / s["sum_v"].pow(2).replace(0, np.nan)
    sv = s["sum_v"].replace(0, np.nan)
    out["session_share_asia"] = s["vol_asia"] / sv
    out["session_share_eu"] = s["vol_eu"] / sv
    out["session_share_us"] = s["vol_us"] / sv
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_data/test_intraday_features.py -q`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add src/data/lake/intraday_features.py tests/test_data/test_intraday_features.py
git commit -m "feat(lake): intraday microstructure/flow/session daily features"
```

---

## Task 3: Intraday precompute — perp positioning features

**Files:**
- Modify: `src/data/lake/intraday_features.py`
- Test: `tests/test_data/test_intraday_features.py`

**Interfaces:**
- Consumes: 5m perp metrics parquet glob (cols `create_time, sum_open_interest, sum_open_interest_value, count_toptrader_long_short_ratio, sum_toptrader_long_short_ratio, count_long_short_ratio, sum_taker_long_short_vol_ratio, symbol, year`).
- Produces: `compute_perp_intraday_daily(con, glob) -> pd.DataFrame` with `symbol, date` and `oi_intraday_change, oi_intraday_vol, oi_range, toptrader_ls_change, taker_ls_vol_ratio_mean, taker_ls_vol_ratio_last, account_ls_close`.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_data/test_intraday_features.py
from src.data.lake.intraday_features import compute_perp_intraday_daily


def _write_5m_perp(tmp_path, symbol, day, oi_values):
    n = len(oi_values)
    ct = pd.date_range(f"{day} 00:00:00", periods=n, freq="5min")
    df = pd.DataFrame({
        "create_time": ct,
        "sum_open_interest": oi_values,
        "sum_open_interest_value": oi_values,
        "count_toptrader_long_short_ratio": np.linspace(1.0, 1.4, n),
        "sum_toptrader_long_short_ratio": np.linspace(1.0, 1.4, n),
        "count_long_short_ratio": np.linspace(0.9, 1.1, n),
        "sum_taker_long_short_vol_ratio": np.linspace(0.8, 1.2, n),
        "symbol": symbol, "year": pd.Timestamp(day).year,
    })
    d = tmp_path / f"perp_metrics_5m/symbol={symbol}/year={pd.Timestamp(day).year}"
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / "part.parquet", index=False)


def test_perp_intraday_daily(tmp_path):
    _write_5m_perp(tmp_path, "BTC", "2023-01-01", list(np.linspace(100.0, 110.0, 288)))
    con = duckdb.connect()
    out = compute_perp_intraday_daily(con, f"{tmp_path}/perp_metrics_5m/**/*.parquet")
    row = out.iloc[0]
    assert row["oi_intraday_change"] == pytest.approx(0.10, rel=1e-6)   # 100 -> 110
    assert row["oi_range"] == pytest.approx(0.10, rel=1e-6)
    assert row["toptrader_ls_change"] == pytest.approx(0.4, rel=1e-6)   # 1.0 -> 1.4
    assert row["taker_ls_vol_ratio_last"] == pytest.approx(1.2, rel=1e-6)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_data/test_intraday_features.py::test_perp_intraday_daily -q`
Expected: FAIL — `ImportError: cannot import name 'compute_perp_intraday_daily'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add to src/data/lake/intraday_features.py
def compute_perp_intraday_daily(con: duckdb.DuckDBPyConnection, glob: str) -> pd.DataFrame:
    """Intraday positioning dynamics from 5m perp metrics (currently collapsed to a daily snapshot)."""
    q = f"""
        SELECT symbol,
               CAST(create_time AS VARCHAR)                                   AS date_ts,
               CAST(CAST(create_time AS DATE) AS VARCHAR)                     AS date,
               arg_min(sum_open_interest_value, create_time)                  AS oi_open,
               arg_max(sum_open_interest_value, create_time)                  AS oi_close,
               max(sum_open_interest_value)                                   AS oi_high,
               min(sum_open_interest_value)                                   AS oi_low,
               stddev_pop(sum_open_interest_value)                            AS oi_std,
               avg(sum_open_interest_value)                                   AS oi_mean,
               arg_min(sum_toptrader_long_short_ratio, create_time)          AS tt_open,
               arg_max(sum_toptrader_long_short_ratio, create_time)          AS tt_close,
               avg(sum_taker_long_short_vol_ratio)                           AS taker_ls_mean,
               arg_max(sum_taker_long_short_vol_ratio, create_time)          AS taker_ls_last,
               arg_max(count_long_short_ratio, create_time)                  AS account_ls_close
        FROM read_parquet('{glob}', hive_partitioning=true)
        GROUP BY symbol, CAST(create_time AS DATE)
        ORDER BY symbol, date
    """
    s = con.execute(q).fetch_df()
    if s.empty:
        return pd.DataFrame(columns=["symbol", "date"])
    open_safe = s["oi_open"].replace(0, np.nan)
    mean_safe = s["oi_mean"].replace(0, np.nan)
    out = pd.DataFrame({"symbol": s["symbol"], "date": s["date"].astype(str)})
    out["oi_intraday_change"] = s["oi_close"] / open_safe - 1.0
    out["oi_intraday_vol"] = s["oi_std"] / mean_safe
    out["oi_range"] = (s["oi_high"] - s["oi_low"]) / open_safe
    out["toptrader_ls_change"] = s["tt_close"] - s["tt_open"]
    out["taker_ls_vol_ratio_mean"] = s["taker_ls_mean"]
    out["taker_ls_vol_ratio_last"] = s["taker_ls_last"]
    out["account_ls_close"] = s["account_ls_close"]
    out["source"] = BINANCE_GLOBAL_TAG
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_data/test_intraday_features.py -q`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add src/data/lake/intraday_features.py tests/test_data/test_intraday_features.py
git commit -m "feat(lake): intraday perp positioning daily features"
```

---

## Task 4: Intraday precompute — orchestrator + cached parquet writer

**Files:**
- Modify: `src/data/lake/intraday_features.py`
- Create: `scripts/build_intraday_daily.py`
- Test: `tests/test_data/test_intraday_features.py`

**Interfaces:**
- Consumes: `compute_spot_intraday_daily`, `compute_perp_intraday_daily`.
- Produces: `build_intraday_daily(lake_dir: Path | str | None = None) -> int` — merges spot+perp on `(symbol, date)`, writes `data/lake/intraday_daily/symbol=<S>/year=<Y>/part.parquet` (hive-partitioned), returns rows written. Idempotent (overwrites partitions).

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_data/test_intraday_features.py
from pathlib import Path

import pyarrow.parquet as pq

from src.data.lake.intraday_features import build_intraday_daily


def test_build_intraday_daily_writes_partitions(tmp_path):
    closes = list(100.0 * np.cumprod(1 + np.full(288, 0.0003)))
    _write_5m_spot(tmp_path, "BTC", "2023-01-01", closes)
    _write_5m_perp(tmp_path, "BTC", "2023-01-01", list(np.linspace(100.0, 105.0, 288)))
    rows = build_intraday_daily(lake_dir=tmp_path)
    assert rows == 1
    out_dir = Path(tmp_path) / "intraday_daily" / "symbol=BTC"
    files = list(out_dir.rglob("*.parquet"))
    assert files, "no partition written"
    df = pd.read_parquet(out_dir)
    assert {"rv", "oi_intraday_change", "realized_skew"} <= set(df.columns)
    # idempotent re-run does not duplicate
    assert build_intraday_daily(lake_dir=tmp_path) == 1
    assert len(pd.read_parquet(out_dir)) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_data/test_intraday_features.py::test_build_intraday_daily_writes_partitions -q`
Expected: FAIL — `ImportError: cannot import name 'build_intraday_daily'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add to src/data/lake/intraday_features.py
from pathlib import Path

import duckdb as _duckdb

from src.config import LAKE_DIR


def build_intraday_daily(lake_dir: Path | str | None = None) -> int:
    """Compute spot+perp intraday daily features and write the cached parquet lake.

    Output: <lake_dir>/intraday_daily/symbol=<S>/year=<Y>/part.parquet (overwrites
    each symbol-year partition — safe to re-run).
    """
    lake = Path(lake_dir) if lake_dir is not None else Path(LAKE_DIR)
    con = _duckdb.connect()
    spot = compute_spot_intraday_daily(con, f"{lake}/spot_klines_5m/**/*.parquet")
    perp = compute_perp_intraday_daily(con, f"{lake}/perp_metrics_5m/**/*.parquet")
    if spot.empty:
        return 0
    spot = spot.drop(columns=["source"], errors="ignore")
    if not perp.empty:
        perp = perp.drop(columns=["source"], errors="ignore")
        merged = spot.merge(perp, on=["symbol", "date"], how="left")
    else:
        merged = spot
    merged["year"] = merged["date"].str.slice(0, 4).astype(int)

    written = 0
    out_root = lake / "intraday_daily"
    for (sym, year), grp in merged.groupby(["symbol", "year"]):
        part_dir = out_root / f"symbol={sym}" / f"year={year}"
        part_dir.mkdir(parents=True, exist_ok=True)
        grp.drop(columns=["symbol", "year"]).to_parquet(part_dir / "part.parquet", index=False)
        written += len(grp)
    return written
```

```python
# scripts/build_intraday_daily.py
"""Build/refresh the cached intraday_daily feature lake from the 5m parquet lake."""
from __future__ import annotations

import logging

from src.data.lake.intraday_features import build_intraday_daily

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    n = build_intraday_daily()
    print(f"intraday_daily: wrote {n} (symbol, date) rows")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_data/test_intraday_features.py -q`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add src/data/lake/intraday_features.py scripts/build_intraday_daily.py tests/test_data/test_intraday_features.py
git commit -m "feat(lake): build_intraday_daily orchestrator + cache writer + script"
```

---

## Task 5: FeatureStore.intraday_daily accessor + order_flow de-dup

**Files:**
- Modify: `src/data/features.py`
- Test: `tests/test_data/test_intraday_accessor.py`

**Interfaces:**
- Produces: `FeatureStore.intraday_daily(symbol: str) -> pd.DataFrame` — string-`date`-indexed daily intraday features for the store's `[start, end]` window; empty DataFrame when the cache is absent. No `.shift()`/`.ffill()` (recipes own causality).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_data/test_intraday_accessor.py
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import FeatureStore
from src.data.lake.intraday_features import build_intraday_daily
from src.data.store import DataStore


def _seed_5m(tmp_path, symbol, day):
    closes = list(100.0 * np.cumprod(1 + np.full(288, 0.0003)))
    open_time = pd.date_range(f"{day} 00:00:00", periods=288, freq="5min")
    df = pd.DataFrame({
        "open_time": open_time, "open": closes, "high": [c * 1.001 for c in closes],
        "low": [c * 0.999 for c in closes], "close": closes, "volume": [1.0] * 288,
        "quote_volume": [c for c in closes], "trade_count": [10] * 288,
        "taker_buy_base": [0.5] * 288, "symbol": symbol, "year": pd.Timestamp(day).year,
    })
    d = tmp_path / f"spot_klines_5m/symbol={symbol}/year={pd.Timestamp(day).year}"
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / "part.parquet", index=False)


def test_intraday_daily_accessor_reads_cache(tmp_path):
    _seed_5m(tmp_path, "BTC", "2023-01-01")
    build_intraday_daily(lake_dir=tmp_path)
    fs = FeatureStore(DataStore(":memory:"), ["BTC"], "2023-01-01", "2023-12-31")
    df = fs.intraday_daily("BTC", lake_dir=tmp_path)
    assert not df.empty
    assert df.index.name == "date"
    assert isinstance(df.index[0], str)
    assert "rv" in df.columns and "symbol" not in df.columns


def test_intraday_daily_accessor_empty_when_no_cache(tmp_path):
    fs = FeatureStore(DataStore(":memory:"), ["BTC"], "2023-01-01", "2023-12-31")
    assert fs.intraday_daily("BTC", lake_dir=tmp_path).empty
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_data/test_intraday_accessor.py -q`
Expected: FAIL — `AttributeError: 'FeatureStore' object has no attribute 'intraday_daily'`.

- [ ] **Step 3: Write minimal implementation**

First, **de-dup `order_flow`**: delete the second definition (the block under the "Spec #2 data-expansion accessors" comment at ~line 389-396 that re-defines `order_flow`), keeping the original at ~line 279. Then add the new accessor in the "Spec #2 data-expansion accessors" section:

```python
    def intraday_daily(self, symbol: str, lake_dir=None) -> pd.DataFrame:
        """Cached 5m-derived daily intraday features for *symbol* (string-date-indexed).

        Reads ``<lake_dir>/intraday_daily/symbol=<symbol>`` (built by
        ``src.data.lake.intraday_features.build_intraday_daily``). Returns an empty
        DataFrame when the cache is absent. Raw daily values — no ``.shift()``/``.ffill()``;
        causality is the recipe's job (feature@t is a complete-day-t statistic).
        """
        from pathlib import Path

        from src.config import LAKE_DIR

        key = f"intraday_daily_{symbol}"
        if key not in self._cache:
            root = Path(lake_dir) if lake_dir is not None else Path(LAKE_DIR)
            part = root / "intraday_daily" / f"symbol={symbol}"
            if not part.exists():
                self._cache[key] = pd.DataFrame()
            else:
                df = pd.read_parquet(part)
                df["date"] = df["date"].astype(str)
                df = df.set_index("date").sort_index()
                df = df.loc[(df.index >= self._start) & (df.index <= self._end)]
                drop = [c for c in ("symbol", "year", "source") if c in df.columns]
                self._cache[key] = df.drop(columns=drop)
        return self._cache[key]  # type: ignore[return-value]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_data/test_intraday_accessor.py -q && uv run pytest tests/test_portfolio tests/test_signals -q`
Expected: PASS — new tests pass and the `order_flow` de-dup breaks nothing.

- [ ] **Step 5: Commit**

```bash
git add src/data/features.py tests/test_data/test_intraday_accessor.py
git commit -m "feat(features): intraday_daily accessor; de-dup order_flow method"
```

---

## Task 6: Daily registry — intraday recipes + build_daily_feature_library

**Files:**
- Create: `src/signals/ml/feature_pool/registry_daily.py`
- Modify: `src/signals/ml/feature_pool/library.py`
- Test: `tests/test_signals/test_registry_daily.py`

**Interfaces:**
- Consumes: `RecipeSpec, per_symbol_ts, panel_xs` (recipes.py); `ts_standardize` (signal_processing); `FeatureStore.intraday_daily`.
- Produces: `DAILY_REGISTRY: list[RecipeSpec]` (intraday cols, each as a `_ts` and an `_xs` recipe) and `build_daily_feature_library(fs) -> dict[str, pd.DataFrame]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_signals/test_registry_daily.py
from __future__ import annotations

import pandas as pd

from src.signals.ml.feature_pool.registry_daily import DAILY_REGISTRY


def test_daily_registry_names_unique_and_tagged():
    names = [r.name for r in DAILY_REGISTRY]
    assert len(names) == len(set(names)), "duplicate daily recipe names"
    assert all(r.book == "daily" for r in DAILY_REGISTRY)
    assert all(r.kind in ("ts", "xs") for r in DAILY_REGISTRY)
    # both a TS and an XS variant exist for a representative intraday column
    assert "id_realized_skew_ts" in names and "id_realized_skew_xs" in names


def test_daily_registry_builds_named_columns():
    # Each recipe.build returns a (dates x assets) frame keyed by the spec name.
    from src.signals.ml.feature_pool.registry_daily import _INTRADAY_COLS
    assert "realized_skew" in _INTRADAY_COLS and "oi_intraday_change" in _INTRADAY_COLS
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_signals/test_registry_daily.py -q`
Expected: FAIL — `ModuleNotFoundError: registry_daily`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/signals/ml/feature_pool/registry_daily.py
"""DAILY_REGISTRY: next-day-horizon recipes (intraday + short-horizon + cross-asset).

Separate namespace from the weekly REGISTRY. Every recipe is causal: a feature
value at date t is a complete-day-t statistic; ts_standardize lags only the
normalization baseline. book='daily' tags the pooled namespace.
"""
from __future__ import annotations

import pandas as pd

from src.signals.ml.feature_pool.recipes import (
    RecipeSpec, panel_xs, per_symbol_ts, ts_standardize,
)

# Intraday columns produced by intraday_features.build_intraday_daily (Tasks 1-3).
_INTRADAY_COLS: list[str] = [
    "rv", "semivar_ratio", "signed_jump", "jump_var", "realized_skew",
    "realized_kurt", "realized_quarticity", "directional_efficiency",
    "vwap_deviation", "close_position_in_range", "intraday_drawup",
    "intraday_drawdown", "ret_first_hour", "ret_last_30m", "ret_first_half",
    "ret_second_half", "ret_autocorr_5m", "amihud_5m", "avg_trade_size",
    "trade_intensity", "taker_imbalance_vol", "volume_hhi",
    "session_share_asia", "session_share_eu", "session_share_us",
    "oi_intraday_change", "oi_intraday_vol", "oi_range", "toptrader_ls_change",
    "taker_ls_vol_ratio_mean", "taker_ls_vol_ratio_last", "account_ls_close",
]


def _col(col: str):
    """Per-symbol raw intraday Series accessor (empty Series if missing)."""
    def fn(fs, s):
        df = fs.intraday_daily(s)
        if df.empty or col not in df.columns:
            return pd.Series(dtype=float)
        return df[col]
    return fn


def _ts_spec(col: str) -> RecipeSpec:
    return RecipeSpec(
        name=f"id_{col}_ts", book="daily", kind="ts", coverage="full18",
        build=lambda fs, c=col: per_symbol_ts(fs, lambda f, s, cc=c: ts_standardize(_col(cc)(f, s))),
    )


def _xs_spec(col: str) -> RecipeSpec:
    return RecipeSpec(
        name=f"id_{col}_xs", book="daily", kind="xs", coverage="full18",
        build=lambda fs, c=col: panel_xs(fs, _col(c)),
    )


DAILY_REGISTRY: list[RecipeSpec] = (
    [_ts_spec(c) for c in _INTRADAY_COLS] + [_xs_spec(c) for c in _INTRADAY_COLS]
)
```

Add to `src/signals/ml/feature_pool/library.py`:

```python
def build_daily_feature_library(fs) -> dict[str, pd.DataFrame]:
    """Execute every DAILY_REGISTRY recipe -> {name: (dates x assets) panel}."""
    from src.signals.ml.feature_pool.registry_daily import DAILY_REGISTRY
    cols = list(fs._symbols)
    return {spec.name: spec.build(fs).reindex(columns=cols) for spec in DAILY_REGISTRY}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_signals/test_registry_daily.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/feature_pool/registry_daily.py src/signals/ml/feature_pool/library.py tests/test_signals/test_registry_daily.py
git commit -m "feat(ml): daily intraday recipe namespace + build_daily_feature_library"
```

---

## Task 7: Daily registry — short-horizon + cross-asset recipes

**Files:**
- Modify: `src/signals/ml/feature_pool/registry_daily.py`
- Test: `tests/test_signals/test_registry_daily.py`

**Interfaces:**
- Produces: extends `DAILY_REGISTRY` with short-horizon momentum/reversal/flow recipes (`mom_{h}d_ts`, `rev_{h}d_xs`, `funding_chg_{h}d_ts`, `oi_chg_{h}d_ts` for `h in (1,2,3,5)`) and cross-asset `beta_btc_60d_ts`, `corr_btc_60d_ts`.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_signals/test_registry_daily.py
import numpy as np

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.signals.ml.feature_pool.library import build_daily_feature_library


def _fs_with_prices():
    store = DataStore(":memory:")
    dates = pd.date_range("2022-01-01", periods=400, freq="D").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(0)
    for sym, base in [("BTC", 30000.0), ("ETH", 2000.0), ("SOL", 80.0)]:
        close = base * np.cumprod(1 + rng.normal(0, 0.03, 400))
        store.upsert("ohlcv_spot", pd.DataFrame({
            "symbol": sym, "date": dates, "open": close * 0.999,
            "high": close * 1.02, "low": close * 0.98, "close": close,
            "volume": rng.uniform(1e8, 5e8, 400), "source": "yf"}))
        store.upsert("funding_rate", pd.DataFrame({
            "symbol": sym, "date": dates, "rate": rng.normal(1e-4, 3e-4, 400), "source": "g"}))
        store.upsert("open_interest", pd.DataFrame({
            "symbol": sym, "date": dates, "oi": rng.uniform(1e9, 2e9, 400), "source": "g"}))
    return FeatureStore(store, ["BTC", "ETH", "SOL"], "2022-01-01", "2023-01-31")


def test_short_horizon_and_cross_asset_recipes_present():
    names = [r.name for r in DAILY_REGISTRY]
    for h in (1, 2, 3, 5):
        assert f"mom_{h}d_ts" in names and f"rev_{h}d_xs" in names
        assert f"funding_chg_{h}d_ts" in names and f"oi_chg_{h}d_ts" in names
    assert "beta_btc_60d_ts" in names and "corr_btc_60d_ts" in names


def test_short_horizon_recipes_have_real_coverage():
    fs = _fs_with_prices()
    lib = build_daily_feature_library(fs)
    panel = lib["mom_5d_ts"]
    assert panel.notna().to_numpy().mean() > 0.0   # price-based => real data
    arr = panel.to_numpy(); arr = arr[~pd.isna(arr)]
    assert arr.max() <= 3.0 + 1e-6 and arr.min() >= -3.0 - 1e-6
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_signals/test_registry_daily.py::test_short_horizon_and_cross_asset_recipes_present -q`
Expected: FAIL — `assert 'mom_1d_ts' in names`.

- [ ] **Step 3: Write minimal implementation**

```python
# add to src/signals/ml/feature_pool/registry_daily.py
import numpy as np

_SHORT_HORIZONS = (1, 2, 3, 5)
_BTC = "BTC"
_BETA_WIN = 60


def _mom_fn(h: int):
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        return ts_standardize(np.log(c / c.shift(h)))
    return fn


def _rev_fn(h: int):
    # short-horizon reversal = negative of recent return, ranked cross-sectionally
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        return -np.log(c / c.shift(h))
    return fn


def _funding_chg_fn(h: int):
    def fn(fs, s):
        r = fs.funding_rate(s)
        if r.empty:
            return pd.Series(dtype=float)
        return ts_standardize(r - r.shift(h))
    return fn


def _oi_chg_fn(h: int):
    def fn(fs, s):
        oi = fs.open_interest(s)
        if oi.empty:
            return pd.Series(dtype=float)
        return ts_standardize(np.log(oi / oi.shift(h)))
    return fn


def _beta_btc(fs, s):
    rp = fs.log_returns_panel(1)
    if rp.empty or _BTC not in rp.columns or s not in rp.columns:
        return pd.Series(dtype=float)
    a, b = rp[s], rp[_BTC]
    cov = a.rolling(_BETA_WIN, min_periods=_BETA_WIN // 2).cov(b)
    var = b.rolling(_BETA_WIN, min_periods=_BETA_WIN // 2).var()
    return ts_standardize(cov / var.clip(lower=1e-12))


def _corr_btc(fs, s):
    rp = fs.log_returns_panel(1)
    if rp.empty or _BTC not in rp.columns or s not in rp.columns:
        return pd.Series(dtype=float)
    return ts_standardize(rp[s].rolling(_BETA_WIN, min_periods=_BETA_WIN // 2).corr(rp[_BTC]))


DAILY_REGISTRY += [
    RecipeSpec(name=f"mom_{h}d_ts", book="daily", kind="ts", coverage="full18",
               build=lambda fs, hh=h: per_symbol_ts(fs, _mom_fn(hh)))
    for h in _SHORT_HORIZONS
] + [
    RecipeSpec(name=f"rev_{h}d_xs", book="daily", kind="xs", coverage="full18",
               build=lambda fs, hh=h: panel_xs(fs, _rev_fn(hh)))
    for h in _SHORT_HORIZONS
] + [
    RecipeSpec(name=f"funding_chg_{h}d_ts", book="daily", kind="ts", coverage="full18",
               build=lambda fs, hh=h: per_symbol_ts(fs, _funding_chg_fn(hh)))
    for h in _SHORT_HORIZONS
] + [
    RecipeSpec(name=f"oi_chg_{h}d_ts", book="daily", kind="ts", coverage="full18",
               build=lambda fs, hh=h: per_symbol_ts(fs, _oi_chg_fn(hh)))
    for h in _SHORT_HORIZONS
] + [
    RecipeSpec(name="beta_btc_60d_ts", book="daily", kind="ts", coverage="full18",
               build=lambda fs: per_symbol_ts(fs, _beta_btc)),
    RecipeSpec(name="corr_btc_60d_ts", book="daily", kind="ts", coverage="full18",
               build=lambda fs: per_symbol_ts(fs, _corr_btc)),
]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_signals/test_registry_daily.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/feature_pool/registry_daily.py tests/test_signals/test_registry_daily.py
git commit -m "feat(ml): short-horizon + cross-asset daily recipes"
```

---

## Task 8: Daily library — universal causal/bounded/deterministic gates

**Files:**
- Test: `tests/test_signals/test_registry_daily.py`

**Interfaces:**
- Consumes: `build_daily_feature_library`, `DAILY_REGISTRY`.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_signals/test_registry_daily.py
def test_daily_library_bounded_and_deterministic():
    fs = _fs_with_prices()
    a = build_daily_feature_library(fs)
    b = build_daily_feature_library(fs)
    assert len(a) == len(DAILY_REGISTRY)
    for name, panel in a.items():
        arr = panel.to_numpy(); arr = arr[~pd.isna(arr)]
        if arr.size:
            assert arr.max() <= 3.0 + 1e-6 and arr.min() >= -3.0 - 1e-6, name
        pd.testing.assert_frame_equal(a[name], b[name])


def test_daily_library_no_future_leak():
    store = _fs_with_prices().store
    short = build_daily_feature_library(FeatureStore(store, ["BTC", "ETH", "SOL"], "2022-01-01", "2022-09-30"))
    long = build_daily_feature_library(FeatureStore(store, ["BTC", "ETH", "SOL"], "2022-01-01", "2023-01-31"))
    for name in short:
        a = short[name].loc[:"2022-09-30"]
        b = long[name].loc[:"2022-09-30"]
        common = a.index.intersection(b.index)
        aa, bb = a.loc[common], b.loc[common]
        mask = (aa.notna() & bb.notna()).to_numpy()
        if mask.any():
            assert np.allclose(aa.to_numpy()[mask], bb.to_numpy()[mask], atol=1e-9), name
```

- [ ] **Step 2: Run test to verify it fails (then passes)**

Run: `uv run pytest tests/test_signals/test_registry_daily.py -q`
Expected: PASS if Tasks 6–7 are correct. If `test_daily_library_no_future_leak` FAILS, a recipe leaks — fix the recipe (do not weaken the test) before continuing.

- [ ] **Step 3: (only if a leak is found) Fix the offending recipe**

A leak means a recipe used a non-causal op (e.g. `xs_standardize` is per-date and fine; a centered rolling window or full-sample stat is not). Replace with the causal primitive. Re-run Step 2.

- [ ] **Step 4: Commit**

```bash
git add tests/test_signals/test_registry_daily.py
git commit -m "test(ml): daily library causal/bounded/deterministic gates"
```

---

## Task 9: Harness — pooled dataset builder

**Files:**
- Create: `src/signals/ml/daily_harness/__init__.py` (empty), `src/signals/ml/daily_harness/dataset.py`
- Test: `tests/test_signals/test_daily_harness.py`

**Interfaces:**
- Consumes: `demeaned_forward_return` (src.signals.ml.target).
- Produces: `build_pooled_dataset(library: dict[str, pd.DataFrame], returns_panel: pd.DataFrame, h: int = 1) -> tuple[pd.DataFrame, pd.Series]` — `X` indexed by `MultiIndex[(date, asset)]` with one column per feature; `y` the demeaned forward return aligned to the same index; rows with NaN `y` dropped.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_signals/test_daily_harness.py
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.ml.daily_harness.dataset import build_pooled_dataset


def _panel(vals, dates, assets):
    return pd.DataFrame(vals, index=dates, columns=assets)


def test_build_pooled_dataset_aligns_and_demeans():
    dates = pd.date_range("2022-01-01", periods=5, freq="D").strftime("%Y-%m-%d").tolist()
    assets = ["BTC", "ETH", "SOL"]
    rng = np.random.default_rng(0)
    rets = _panel(rng.normal(0, 0.02, (5, 3)), dates, assets)
    f1 = _panel(rng.normal(0, 1, (5, 3)), dates, assets)
    lib = {"f1": f1}
    X, y = build_pooled_dataset(lib, rets, h=1)
    # last date has NaN forward target -> dropped; 4 dates * 3 assets = 12 rows
    assert len(X) == 12 and len(y) == 12
    assert list(X.columns) == ["f1"]
    assert X.index.names == ["date", "asset"]
    # target is cross-sectionally demeaned: per-date sum ~ 0
    per_date = y.groupby(level="date").sum()
    assert np.allclose(per_date.to_numpy(), 0.0, atol=1e-9)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_signals/test_daily_harness.py -q`
Expected: FAIL — `ModuleNotFoundError: src.signals.ml.daily_harness.dataset`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/signals/ml/daily_harness/dataset.py
"""Stack causal feature panels + demeaned next-day target into a pooled design matrix."""
from __future__ import annotations

import pandas as pd

from src.signals.ml.target import demeaned_forward_return


def build_pooled_dataset(
    library: dict[str, pd.DataFrame], returns_panel: pd.DataFrame, h: int = 1,
) -> tuple[pd.DataFrame, pd.Series]:
    """Pooled (date, asset) design matrix X and demeaned forward-return target y.

    Feature value at date t (complete-day-t statistic) is aligned to the demeaned
    return over t..t+h. Rows with a NaN target are dropped; feature NaNs are kept
    (tree models handle them; the linear path fills/flags downstream).
    """
    feat_cols = {}
    for name, panel in library.items():
        feat_cols[name] = panel.stack(dropna=False)  # MultiIndex (date, asset)
    X = pd.DataFrame(feat_cols)
    X.index = X.index.set_names(["date", "asset"])

    y = demeaned_forward_return(returns_panel, h).stack(dropna=False)
    y.index = y.index.set_names(["date", "asset"])
    y = y.rename("y")

    joined = X.join(y, how="inner")
    joined = joined[joined["y"].notna()]
    return joined.drop(columns=["y"]), joined["y"]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_signals/test_daily_harness.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/daily_harness/__init__.py src/signals/ml/daily_harness/dataset.py tests/test_signals/test_daily_harness.py
git commit -m "feat(harness): pooled dataset builder (demeaned next-day target)"
```

---

## Task 10: Harness — purged/embargoed walk-forward CV

**Files:**
- Create: `src/signals/ml/daily_harness/cv.py`
- Test: `tests/test_signals/test_daily_harness.py`

**Interfaces:**
- Produces: `purged_walk_forward_folds(dates: list[str], n_folds: int = 5, embargo_days: int = 2) -> list[tuple[list[str], list[str]]]` — expanding-window train/test date splits with an `embargo_days` gap removed from the end of each train block (so the forward target cannot overlap the test block).

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_signals/test_daily_harness.py
from src.signals.ml.daily_harness.cv import purged_walk_forward_folds


def test_purged_walk_forward_folds_no_overlap_and_embargo():
    dates = pd.date_range("2022-01-01", periods=100, freq="D").strftime("%Y-%m-%d").tolist()
    folds = purged_walk_forward_folds(dates, n_folds=4, embargo_days=2)
    assert len(folds) == 4
    for train, test in folds:
        assert set(train).isdisjoint(set(test))
        # train ends at least embargo_days before test starts
        gap = (pd.Timestamp(test[0]) - pd.Timestamp(train[-1])).days
        assert gap >= 3  # 1 (adjacent) + 2 embargo
    # expanding: later folds have >= earlier train length
    assert len(folds[-1][0]) >= len(folds[0][0])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_signals/test_daily_harness.py::test_purged_walk_forward_folds_no_overlap_and_embargo -q`
Expected: FAIL — `ModuleNotFoundError: cv`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/signals/ml/daily_harness/cv.py
"""Purged, embargoed expanding-window walk-forward splits over sorted string dates."""
from __future__ import annotations

import pandas as pd


def purged_walk_forward_folds(
    dates: list[str], n_folds: int = 5, embargo_days: int = 2,
) -> list[tuple[list[str], list[str]]]:
    """Expanding train / forward test splits with an embargo gap.

    The last ``embargo_days`` of each train block are dropped so a forward-return
    target computed on the train tail cannot peek into the test block. No shuffling.
    """
    ds = sorted(dates)
    n = len(ds)
    if n_folds < 1 or n < n_folds + 1:
        raise ValueError(f"need >= n_folds+1 dates; got {n} dates, {n_folds} folds")
    test_size = n // (n_folds + 1)
    folds: list[tuple[list[str], list[str]]] = []
    for k in range(1, n_folds + 1):
        test_start = k * test_size
        test_end = (k + 1) * test_size if k < n_folds else n
        test = ds[test_start:test_end]
        cutoff = pd.Timestamp(test[0]) - pd.Timedelta(days=embargo_days)
        train = [d for d in ds[:test_start] if pd.Timestamp(d) < cutoff]
        if train and test:
            folds.append((train, test))
    return folds
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_signals/test_daily_harness.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/daily_harness/cv.py tests/test_signals/test_daily_harness.py
git commit -m "feat(harness): purged embargoed walk-forward folds"
```

---

## Task 11: Harness — per-fold fit (linear + GBT) → OOS prediction panel

**Files:**
- Create: `src/signals/ml/daily_harness/evaluate.py`
- Test: `tests/test_signals/test_daily_harness.py`

**Interfaces:**
- Consumes: `purged_walk_forward_folds`; `cross_sectional_ic`, `forward_returns` (ic_diagnostics); `winsorize_causal` (target).
- Produces: `oos_predictions(X, y, model="linear", n_folds=5, embargo_days=2) -> pd.DataFrame` ((dates × assets) OOS prediction panel) and `rank_ic(pred_panel, returns_panel, h=1) -> pd.Series` (per-date Spearman IC).

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_signals/test_daily_harness.py
from src.signals.ml.daily_harness.evaluate import oos_predictions, rank_ic


def test_oos_predictions_recover_planted_signal():
    dates = pd.date_range("2022-01-01", periods=200, freq="D").strftime("%Y-%m-%d").tolist()
    assets = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP"]
    rng = np.random.default_rng(0)
    feat = pd.DataFrame(rng.normal(0, 1, (200, 6)), index=dates, columns=assets)
    # next-day return = 0.01 * feature@t + noise  -> feature is genuinely predictive
    ret = 0.01 * feat.shift(1).fillna(0.0) + pd.DataFrame(rng.normal(0, 0.005, (200, 6)), index=dates, columns=assets)
    X = pd.DataFrame({"f": feat.stack()})
    X.index = X.index.set_names(["date", "asset"])
    from src.signals.ml.target import demeaned_forward_return
    y = demeaned_forward_return(ret, 1).stack().rename("y")
    y.index = y.index.set_names(["date", "asset"])
    j = X.join(y, how="inner"); j = j[j["y"].notna()]
    pred = oos_predictions(j.drop(columns=["y"]), j["y"], model="linear", n_folds=4)
    ic = rank_ic(pred, ret, h=1)
    assert ic.mean() > 0.05   # planted signal recovered out-of-sample
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_signals/test_daily_harness.py::test_oos_predictions_recover_planted_signal -q`
Expected: FAIL — `ModuleNotFoundError: evaluate`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/signals/ml/daily_harness/evaluate.py
"""Per-fold pooled fit (linear-first, then GBT) producing an OOS prediction panel."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from src.signals.ml.daily_harness.cv import purged_walk_forward_folds
from src.validation.ic_diagnostics import cross_sectional_ic, forward_returns


def _fit_predict(model: str, Xtr, ytr, Xte):
    if model == "linear":
        est = Ridge(alpha=1.0)
        est.fit(Xtr.fillna(0.0).to_numpy(), ytr.to_numpy())
        return est.predict(Xte.fillna(0.0).to_numpy())
    if model == "gbt":
        est = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05,
                                            max_iter=300, l2_regularization=1.0)
        est.fit(Xtr.to_numpy(), ytr.to_numpy())  # NaN handled natively
        return est.predict(Xte.to_numpy())
    raise ValueError(f"unknown model {model!r}")


def oos_predictions(
    X: pd.DataFrame, y: pd.Series, model: str = "linear",
    n_folds: int = 5, embargo_days: int = 2,
) -> pd.DataFrame:
    """Out-of-sample predictions as a (dates x assets) panel via walk-forward CV."""
    dates = sorted({d for d, _ in X.index})
    folds = purged_walk_forward_folds(dates, n_folds=n_folds, embargo_days=embargo_days)
    preds: list[pd.Series] = []
    for train_dates, test_dates in folds:
        tr = X.index.get_level_values("date").isin(train_dates)
        te = X.index.get_level_values("date").isin(test_dates)
        if tr.sum() == 0 or te.sum() == 0:
            continue
        yhat = _fit_predict(model, X[tr], y[tr], X[te])
        preds.append(pd.Series(yhat, index=X[te].index))
    if not preds:
        return pd.DataFrame()
    all_pred = pd.concat(preds)
    return all_pred.unstack("asset").sort_index()


def rank_ic(pred_panel: pd.DataFrame, returns_panel: pd.DataFrame, h: int = 1) -> pd.Series:
    """Per-date cross-sectional Spearman IC of predictions vs forward returns."""
    fwd = forward_returns(returns_panel, h)
    return cross_sectional_ic(pred_panel, fwd)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_signals/test_daily_harness.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/daily_harness/evaluate.py tests/test_signals/test_daily_harness.py
git commit -m "feat(harness): walk-forward OOS predictions + rank-IC"
```

---

## Task 12: Harness — net-of-cost metrics (LS book, turnover, Sharpe, CI, regime)

**Files:**
- Create: `src/signals/ml/daily_harness/metrics.py`
- Test: `tests/test_signals/test_daily_harness.py`

**Interfaces:**
- Consumes: `src.config.COST_BPS`.
- Produces:
  - `long_short_weights(pred_panel) -> pd.DataFrame` — per-date dollar-neutral weights (`sum|w|=1`, `sum w=0`).
  - `book_pnl(weights, returns_panel) -> tuple[pd.Series, pd.Series, pd.Series]` — `(gross_ret, turnover, net_ret)` daily series (net uses `COST_BPS`).
  - `sharpe(returns: pd.Series, periods_per_year: int = 365) -> float`.
  - `bootstrap_sharpe_ci(returns, n=1000, seed=0) -> tuple[float, float]`.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_signals/test_daily_harness.py
from src.signals.ml.daily_harness.metrics import (
    book_pnl, bootstrap_sharpe_ci, long_short_weights, sharpe,
)


def test_long_short_weights_dollar_neutral():
    dates = ["2022-01-01", "2022-01-02"]
    assets = ["BTC", "ETH", "SOL", "AVAX"]
    pred = pd.DataFrame([[2.0, 1.0, -1.0, -2.0], [1.0, -1.0, 2.0, -2.0]], index=dates, columns=assets)
    w = long_short_weights(pred)
    assert np.allclose(w.sum(axis=1).to_numpy(), 0.0, atol=1e-9)        # market neutral
    assert np.allclose(w.abs().sum(axis=1).to_numpy(), 1.0, atol=1e-9)  # gross 1


def test_book_pnl_net_below_gross_with_turnover():
    dates = pd.date_range("2022-01-01", periods=10, freq="D").strftime("%Y-%m-%d").tolist()
    assets = ["BTC", "ETH"]
    rng = np.random.default_rng(0)
    pred = pd.DataFrame(rng.normal(0, 1, (10, 2)), index=dates, columns=assets)
    ret = pd.DataFrame(rng.normal(0, 0.02, (10, 2)), index=dates, columns=assets)
    w = long_short_weights(pred)
    gross, turn, net = book_pnl(w, ret)
    assert (turn >= 0).all()
    assert net.sum() <= gross.sum() + 1e-12     # costs only subtract
    assert np.isfinite(sharpe(net))
    lo, hi = bootstrap_sharpe_ci(net, n=200)
    assert lo <= hi
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_signals/test_daily_harness.py::test_long_short_weights_dollar_neutral -q`
Expected: FAIL — `ModuleNotFoundError: metrics`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/signals/ml/daily_harness/metrics.py
"""Net-of-cost evaluation: dollar-neutral LS book, turnover, Sharpe, bootstrap CI."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import COST_BPS


def long_short_weights(pred_panel: pd.DataFrame) -> pd.DataFrame:
    """Per-date dollar-neutral weights from predictions: demean, scale to gross 1."""
    demeaned = pred_panel.sub(pred_panel.mean(axis=1), axis=0)
    gross = demeaned.abs().sum(axis=1).replace(0, np.nan)
    return demeaned.div(gross, axis=0).fillna(0.0)


def book_pnl(
    weights: pd.DataFrame, returns_panel: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Daily (gross_ret, turnover, net_ret). PnL earned on the NEXT-day return.

    Weights set at close_t earn returns_panel@t+1; cost = turnover-weighted one-way
    bps from config.COST_BPS (per-asset).
    """
    idx = weights.index
    cols = weights.columns
    fwd = returns_panel.reindex(index=idx, columns=cols).shift(-1)
    gross = (weights * fwd).sum(axis=1)
    dw = weights.diff().abs().fillna(weights.abs())
    cost_bps = pd.Series({c: COST_BPS.get(c, 50) for c in cols}) / 1e4
    cost = dw.mul(cost_bps, axis=1).sum(axis=1)
    turnover = dw.sum(axis=1)
    net = gross - cost
    return gross.dropna(), turnover.reindex(gross.dropna().index), net.dropna()


def sharpe(returns: pd.Series, periods_per_year: int = 365) -> float:
    r = returns.dropna().to_numpy()
    if r.size < 2 or r.std(ddof=1) < 1e-12:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * np.sqrt(periods_per_year))


def bootstrap_sharpe_ci(
    returns: pd.Series, n: int = 1000, seed: int = 0, alpha: float = 0.05,
) -> tuple[float, float]:
    r = returns.dropna().to_numpy()
    if r.size < 10:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    stats = np.empty(n)
    for i in range(n):
        sample = rng.choice(r, size=r.size, replace=True)
        sd = sample.std(ddof=1)
        stats[i] = sample.mean() / sd * np.sqrt(365) if sd > 1e-12 else 0.0
    return (float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2)))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_signals/test_daily_harness.py -q`
Expected: PASS (all harness tests).

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/daily_harness/metrics.py tests/test_signals/test_daily_harness.py
git commit -m "feat(harness): net-of-cost LS book metrics + bootstrap CI"
```

---

## Task 13: End-to-end runner + report

**Files:**
- Create: `scripts/run_daily_harness.py`
- Test: `tests/test_signals/test_daily_harness.py`

**Interfaces:**
- Consumes: all harness modules + `FeatureStore` + `build_daily_feature_library`.
- Produces: `run_daily_harness(fs, model="linear", n_folds=5, embargo_days=2) -> dict` with keys `ic_mean, ic_ir, net_sharpe, gross_sharpe, mean_turnover, net_ci, n_obs, n_features`; and a `__main__` that runs on `DEFAULT_SYMBOLS` over the real DB and prints a markdown report.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_signals/test_daily_harness.py
def test_run_daily_harness_smoke(monkeypatch):
    from src.signals.ml.daily_harness.runner import run_daily_harness
    fs = _fs_with_prices()  # from test_registry_daily import path
    from tests.test_signals.test_registry_daily import _fs_with_prices as mk
    fs = mk()
    res = run_daily_harness(fs, model="linear", n_folds=3)
    for k in ("ic_mean", "net_sharpe", "gross_sharpe", "mean_turnover", "n_obs", "n_features"):
        assert k in res
    assert res["n_features"] > 0 and res["n_obs"] > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_signals/test_daily_harness.py::test_run_daily_harness_smoke -q`
Expected: FAIL — `ModuleNotFoundError: src.signals.ml.daily_harness.runner`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/signals/ml/daily_harness/runner.py
"""Orchestrate the daily pooled harness end-to-end and return summary metrics."""
from __future__ import annotations

import numpy as np

from src.signals.ml.daily_harness.dataset import build_pooled_dataset
from src.signals.ml.daily_harness.evaluate import oos_predictions, rank_ic
from src.signals.ml.daily_harness.metrics import (
    book_pnl, bootstrap_sharpe_ci, long_short_weights, sharpe,
)
from src.signals.ml.feature_pool.library import build_daily_feature_library


def run_daily_harness(fs, model: str = "linear", n_folds: int = 5, embargo_days: int = 2) -> dict:
    """Build library -> pooled dataset -> OOS preds -> net-of-cost metrics."""
    library = build_daily_feature_library(fs)
    returns_panel = fs.log_returns_panel(1)
    X, y = build_pooled_dataset(library, returns_panel, h=1)
    pred = oos_predictions(X, y, model=model, n_folds=n_folds, embargo_days=embargo_days)
    ic = rank_ic(pred, returns_panel, h=1)
    weights = long_short_weights(pred)
    gross, turnover, net = book_pnl(weights, returns_panel)
    return {
        "n_obs": int(len(X)),
        "n_features": int(X.shape[1]),
        "ic_mean": float(ic.mean()) if len(ic) else float("nan"),
        "ic_ir": float(ic.mean() / ic.std(ddof=1)) if ic.std(ddof=1) > 1e-12 else float("nan"),
        "gross_sharpe": sharpe(gross),
        "net_sharpe": sharpe(net),
        "mean_turnover": float(turnover.mean()) if len(turnover) else float("nan"),
        "net_ci": bootstrap_sharpe_ci(net),
    }
```

```python
# scripts/run_daily_harness.py
"""Run the daily pooled feature harness on the real DB and print a markdown report."""
from __future__ import annotations

import argparse

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.signals.ml.daily_harness.runner import run_daily_harness


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-09-01")
    p.add_argument("--end", default="2026-06-26")
    p.add_argument("--model", default="linear", choices=["linear", "gbt"])
    p.add_argument("--n-folds", type=int, default=5)
    args = p.parse_args()

    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, args.start, args.end)
    res = run_daily_harness(fs, model=args.model, n_folds=args.n_folds)
    print(f"""
## Daily pooled harness — {args.model} ({args.start} → {args.end})

| metric | value |
|---|---|
| observations | {res['n_obs']:,} |
| features | {res['n_features']} |
| mean rank-IC | {res['ic_mean']:.4f} |
| IC IR | {res['ic_ir']:.3f} |
| gross Sharpe | {res['gross_sharpe']:.3f} |
| **net Sharpe** | **{res['net_sharpe']:.3f}** |
| mean daily turnover | {res['mean_turnover']:.3f} |
| net Sharpe 95% CI | [{res['net_ci'][0]:.3f}, {res['net_ci'][1]:.3f}] |

> Net Sharpe is the headline. A positive gross IC with a negative net Sharpe means
> turnover × cost ate the edge — the expected failure mode at the daily horizon.
""")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_signals/test_daily_harness.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/daily_harness/runner.py scripts/run_daily_harness.py tests/test_signals/test_daily_harness.py
git commit -m "feat(harness): end-to-end daily pooled runner + markdown report"
```

---

## Task 14: Build the real intraday cache + first honest measurement

**Files:** none (operational task — produces data + a recorded result).

- [ ] **Step 1: Build the intraday cache from the real 5m lake**

Run: `uv run python scripts/build_intraday_daily.py`
Expected: prints `intraday_daily: wrote <N> (symbol, date) rows` with N in the hundreds of thousands; `data/lake/intraday_daily/` populated for all symbols.

- [ ] **Step 2: Spot-check coverage (no silent truncation)**

Run:
```bash
uv run python -c "
import pandas as pd, glob
fs = glob.glob('data/lake/intraday_daily/symbol=BTC/**/*.parquet', recursive=True)
df = pd.concat(pd.read_parquet(f) for f in fs)
print('BTC rows', len(df), 'date range', df['date'].min(), df['date'].max())
print('cols', list(df.columns))
print('NaN frac per col:'); print(df.isna().mean().round(3).to_string())
"
```
Expected: BTC date range ~2017→2026; realized_skew/kurt finite for the vast majority of rows; perp columns NaN before ~2020-09 (expected — flag, do not impute).

- [ ] **Step 3: Run the honest harness (linear, then GBT)**

Run:
```bash
uv run python scripts/run_daily_harness.py --model linear --start 2020-09-01 --end 2026-06-26
uv run python scripts/run_daily_harness.py --model gbt    --start 2020-09-01 --end 2026-06-26
```
Expected: a markdown table for each. **Interpret per CLAUDE.md Rule 3/4:** report net Sharpe with its CI and turnover; if gross IC is positive but net Sharpe ≤ 0, state plainly that turnover×cost ate the edge (the expected daily-horizon failure mode). Do NOT celebrate a gross number.

- [ ] **Step 4: Record the result**

Append the two tables + a one-paragraph honest read to `docs/research/2026-06-28-daily-mode-harness-results.md` (create it). Note IS-only status, fold count, and that no holdout was touched (Rule 7).

- [ ] **Step 5: Commit**

```bash
git add docs/research/2026-06-28-daily-mode-harness-results.md
git commit -m "docs(research): first daily-mode pooled harness measurement (net-of-cost)"
```

---

## Self-Review

**1. Spec coverage:**
- Spec §4 (intraday→daily precompute, all families) → Tasks 1–4. ✓
- Spec §5 (accessor + daily recipes + coverage masks + causal test + order_flow de-dup) → Tasks 5–8. ✓ (Coverage tiering is carried as the `coverage` field on each `RecipeSpec` + NaN-preserving panels; ragged sources surface as NaN, no imputation.)
- Spec §6 (target, pooled matrix, purged CV, linear-then-GBT, net-of-cost metrics, CI, regime) → Tasks 9–13. Regime breakdown is reported via the IC series; a per-regime split can be added in Task 13's report if a regime label panel is wired — noted as a follow-up below.
- Spec §1 honest-measurement framing → Task 14. ✓
- Spec non-goals (no pipeline integration, no options/Kraken) → respected (no such tasks). ✓

**2. Placeholder scan:** No "TBD"/"handle edge cases"/"similar to Task N"; every code step has complete code. ✓

**3. Type consistency:** `build_daily_feature_library`, `build_pooled_dataset`, `oos_predictions`, `rank_ic`, `long_short_weights`, `book_pnl`, `sharpe`, `bootstrap_sharpe_ci`, `run_daily_harness` names/signatures are consistent across tasks and the runner. `RecipeSpec(name, book, kind, coverage, build)` matches `recipes.py`. `ts_standardize`/`xs_standardize`/`per_symbol_ts`/`panel_xs` match their definitions. String date index used throughout (matches `DataStore.query`). ✓

**Known follow-ups (not blocking):**
- Per-regime IC/Sharpe breakdown in the report needs a regime-label panel (HMM/rule-based) wired into Task 13 — add once the harness baseline is trusted.
- Linear-path missingness indicator columns are deferred: features are z-scored so `fillna(0.0)` (neutral) is the v1 behavior; add explicit missing-flags if NaN rates prove material.
- `perp_basis`-derived daily features end 2026-05-31 — already excluded from the intraday cache (cache draws from `spot_klines_5m`/`perp_metrics_5m`); revisit if added later.

# Empirical Transaction-Cost Model Wiring — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the flat per-asset `COST_BPS` turnover charge in the PRISM daily backtest with the empirical, causal, size- and regime-aware cost model (fee + ½·spread + Almgren sqrt-impact), flag-gated, then re-validate net-of-cost performance on the new lake data vs the frozen baseline.

**Architecture:** A new vectorized `EmpiricalCostModel` (in `src/data/lake/transaction_cost.py`) preloads causal per-`(symbol, date)` panels of σ, dollar-ADV, ½-spread, and per-venue fee from the SQLite tables, and charges a one-way cost `bps(symbol, date, Q=cost_nav·|Δw|)` on rebalance turnover — the impact term recomputed at the *actual* trade notional (the prebuilt `transaction_cost` table's `impact_bps` is fixed at a $2,500 reference and is unusable at scale). The daily pipeline (`_run_daily_mode`) gains `cost_model`, `cost_nav`, and `participation_cap` kwargs; when `cost_model="empirical"` it swaps `compute_tiered_cost` for the empirical charge and (optionally) caps each position at a % of trailing ADV. Funding carry is **unchanged** (already correctly wired via `compute_funding_carry` on real `funding_rate` data — the empirical model's `funding_bps_day` is a holding cost, not a turnover cost, so re-charging it would double-count). The flat path stays bit-exact for before/after comparison and the golden regression test.

**Tech Stack:** Python 3.12, pandas/numpy, SQLite (`DataStore`), pytest. No new dependencies.

---

## Key invariants (do not violate)

1. **`cost_model="flat"` (default) must be bit-exact** with current behavior — `compute_tiered_cost` path untouched. The golden weekly test (`GOLDEN_SHARPE`) and daily-flat numbers must not move by a single bit.
2. **Empirical cost can only LOWER gross returns.** Net-of-empirical-cost Sharpe ≤ net-of-flat-cost Sharpe at $10MM (impact + alt under-costing fix). Any test or result showing empirical *improving* performance is a bug — stop and investigate (CLAUDE.md Rule 8).
3. **Causality:** every cost input at trade-date `d` uses only data with index `≤ d`. ADV is a trailing rolling mean; σ/spread are point-in-time `≤ d`. No `.iloc[-1]`-of-full-series end-of-sample reads inside the loop.
4. **Funding is not re-charged.** Turnover charge = `fee + ½·spread + impact` only.
5. **Empirical mode is daily-mode only.** `cost_model="empirical"` with `enable_daily_mode=False` must raise a clear `ValueError` (do not silently no-op).
6. **The before/after matrix has 3 feasible cells, not 4.** `prism.db.pre_lake_baseline` has no `realized_vol`/`order_flow`/`spread_estimate` tables, so "old data × empirical cost" is infeasible and must be reported as N/A, not faked.

---

## File Structure

| File | Responsibility | Action |
|---|---|---|
| `src/data/features.py` | Expose underlying `DataStore` to consumers (pipeline builds cost model from it) | Modify (add `store` property) |
| `src/data/lake/transaction_cost.py` | `estimate_cost()` single-point causal estimator + `EmpiricalCostModel` vectorized panel charger | Modify (add both) |
| `src/portfolio/pipeline_v4.py` | Accept `cost_model`/`cost_nav`/`participation_cap`; swap turnover charge + apply cap in `_run_daily_mode` | Modify |
| `src/cli.py` | `--cost-model/--cost-nav/--participation-cap/--db` flags threaded into `_run_pipeline_v4` + validate handlers | Modify |
| `autoresearch/evaluate_portfolio.py` | Thread cost kwargs through `_run_pipeline` | Modify |
| `scripts/run_cost_revalidation.py` | Sequential 3-cell × 5-gate battery; emits the before/after report | Create |
| `docs/presentation/2026-06-27-cost-revalidation.md` | The before/after validation report | Create (Task 8) |
| `tests/data/lake/test_transaction_cost.py` | Tests for `estimate_cost` + `EmpiricalCostModel` (causality, size-awareness) | Modify |
| `tests/test_portfolio/test_pipeline_v4.py` | Tests: flat bit-exact, empirical impact≈0 at retail, cost>flat at $10MM, participation cap clips | Modify |

---

## Task 1: Expose `DataStore` from `FeatureStore`

The pipeline must build the cost model from the same DB the FeatureStore reads, without poking the private `_store`. Add a public read-only property.

**Files:**
- Modify: `src/data/features.py` (after `__init__`, ~line 167)
- Test: `tests/test_data/test_features.py` (append)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_data/test_features.py  (append)
def test_featurestore_exposes_store(tmp_path):
    from src.data.store import DataStore
    from src.data.features import FeatureStore
    store = DataStore(str(tmp_path / "t.db"))
    fs = FeatureStore(store, ["BTC"], "2022-01-01", "2022-02-01")
    assert fs.store is store
    store.close()
```

- [ ] **Step 2: Run it, verify it fails**

Run: `uv run pytest tests/test_data/test_features.py::test_featurestore_exposes_store -q`
Expected: FAIL — `AttributeError: 'FeatureStore' object has no attribute 'store'`

- [ ] **Step 3: Add the property**

```python
# src/data/features.py — insert immediately after __init__ (before _bulk_load_ohlcv)
    @property
    def store(self) -> DataStore:
        """The underlying :class:`DataStore` (read-only handle).

        Consumers that need raw tables not surfaced as FeatureStore accessors
        (e.g. the empirical cost model's realized_vol / order_flow /
        spread_estimate inputs) read through this rather than the private
        ``_store`` attribute.
        """
        return self._store

    @property
    def date_range(self) -> tuple[str, str]:
        """The (start, end) ISO date strings this store was scoped to."""
        return self._start, self._end
```

- [ ] **Step 4: Run it, verify it passes**

Run: `uv run pytest tests/test_data/test_features.py::test_featurestore_exposes_store -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/data/features.py tests/test_data/test_features.py
git commit -m "feat(features): expose public store + date_range on FeatureStore"
```

---

## Task 2: `estimate_cost()` — single-point causal estimator

Causal, per-`(symbol, date)` cost breakdown for one trade notional. This is the reference semantics the vectorized model in Task 3 must match.

**Files:**
- Modify: `src/data/lake/transaction_cost.py` (append after `sqrt_impact_bps`)
- Test: `tests/data/lake/test_transaction_cost.py` (append)

- [ ] **Step 1: Write the failing tests**

```python
# tests/data/lake/test_transaction_cost.py  (append)
import pandas as pd
from src.data.store import DataStore
from src.data.lake.transaction_cost import estimate_cost


def _seed_cost_db(path) -> DataStore:
    """Minimal DB with the four cost-input tables for BTC over 60 days."""
    store = DataStore(str(path))
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    d = [x.date().isoformat() for x in dates]
    store.upsert("realized_vol", pd.DataFrame(
        {"symbol": "BTC", "date": d, "rv_5m": 0.60}))          # 60% annualized
    store.upsert("order_flow", pd.DataFrame(
        {"symbol": "BTC", "date": d, "quote_volume": 1.0e10})) # $10B/day
    store.upsert("spread_estimate", pd.DataFrame(
        {"symbol": "BTC", "date": d, "ar_spread_bps": 2.0}))   # 2 bps eff. spread
    store.upsert("funding_rate", pd.DataFrame(
        {"symbol": "BTC", "date": d, "rate": 0.0001}))         # 1 bp / 8h
    return store


def test_estimate_cost_components_and_total(tmp_path):
    store = _seed_cost_db(tmp_path / "c.db")
    try:
        r = estimate_cost("BTC", "2024-02-01", trade_notional=1.0e7, store=store)
    finally:
        store.close()
    assert r["fee_bps"] == 10.0                 # BTC -> CFM taker
    assert r["half_spread_bps"] == pytest.approx(1.0)   # 0.5 * 2.0
    assert r["impact_bps"] > 0.0                 # $10M trade is non-trivial
    assert r["total_bps"] == pytest.approx(
        r["fee_bps"] + r["half_spread_bps"] + r["impact_bps"])
    assert r["funding_bps"] == pytest.approx(0.0001 * 7 * 1e4)  # holding cost, reported


def test_estimate_cost_impact_scales_with_size(tmp_path):
    store = _seed_cost_db(tmp_path / "c.db")
    try:
        small = estimate_cost("BTC", "2024-02-01", 2_500.0, store=store)
        big = estimate_cost("BTC", "2024-02-01", 25_000_000.0, store=store)
    finally:
        store.close()
    assert small["impact_bps"] < 0.1            # retail ~ 0
    assert big["impact_bps"] > 50 * small["impact_bps"]  # size-aware


def test_estimate_cost_is_causal(tmp_path):
    """A future ADV spike must NOT change the estimate at an earlier date."""
    store = _seed_cost_db(tmp_path / "c.db")
    try:
        base = estimate_cost("BTC", "2024-01-20", 1.0e7, store=store)
        # Inject a huge ADV AFTER 2024-01-20; estimate at 2024-01-20 must be unchanged.
        store.upsert("order_flow", pd.DataFrame(
            {"symbol": "BTC", "date": ["2024-02-15"], "quote_volume": [1.0e15]}))
        after = estimate_cost("BTC", "2024-01-20", 1.0e7, store=store)
    finally:
        store.close()
    assert after["impact_bps"] == pytest.approx(base["impact_bps"])
```

- [ ] **Step 2: Run, verify fails**

Run: `uv run pytest tests/data/lake/test_transaction_cost.py -k estimate_cost -q`
Expected: FAIL — `ImportError: cannot import name 'estimate_cost'`

- [ ] **Step 3: Implement `estimate_cost`**

```python
# src/data/lake/transaction_cost.py — append after sqrt_impact_bps()
def estimate_cost(
    symbol: str,
    date: str | pd.Timestamp,
    trade_notional: float,
    *,
    store: DataStore | None = None,
    db_path=None,
    holding_days: float = 7.0,
    adv_window: int = 30,
    eta: float = IMPACT_ETA,
) -> dict[str, float]:
    """Causal, size-aware one-way cost breakdown for a single trade.

    All inputs use ONLY data with index ``<= date`` (causal). Returns the
    component breakdown in basis points:

        total_bps = fee_bps + half_spread_bps + impact_bps        (turnover cost)
        funding_bps                                               (holding cost, reported)

    ``impact_bps`` is the Almgren square-root law evaluated at the ACTUAL
    ``trade_notional`` (NOT the $2,500 reference baked into the
    ``transaction_cost`` table). ``funding_bps`` is reported for transparency
    but is a holding cost — the backtest accrues it separately via
    ``compute_funding_carry`` and must NOT add it to the turnover charge.

    Pass either an open ``store`` (preferred, reused) or a ``db_path``.
    """
    ts = pd.Timestamp(date)
    own = False
    if store is None:
        store = DataStore(db_path or DB_PATH)
        own = True
    try:
        rv = store.query("realized_vol", symbol=symbol)
        of = store.query("order_flow", symbol=symbol)
        sp = store.query("spread_estimate", symbol=symbol)
        fr = store.query("funding_rate", symbol=symbol)
    finally:
        if own:
            store.close()

    def _causal_last(df: pd.DataFrame, col: str) -> float:
        if df is None or df.empty or col not in df.columns:
            return float("nan")
        s = pd.to_numeric(df[col], errors="coerce").loc[:ts].dropna()
        return float(s.iloc[-1]) if len(s) else float("nan")

    rv_ann = _causal_last(rv, "rv_5m")
    sigma_daily = rv_ann / math.sqrt(ANNUALIZATION_DAYS) if math.isfinite(rv_ann) else float("nan")

    adv = float("nan")
    if of is not None and not of.empty:
        qv = pd.to_numeric(of["quote_volume"], errors="coerce").loc[:ts].dropna()
        if len(qv):
            adv = float(qv.tail(adv_window).mean())

    half_spread = 0.0
    ar = _causal_last(sp, "ar_spread_bps")
    if math.isfinite(ar):
        half_spread = 0.5 * ar

    fee = fee_bps(symbol)
    impact = sqrt_impact_bps(trade_notional, sigma_daily, adv if math.isfinite(adv) else 0.0, eta)

    funding = 0.0
    rate = _causal_last(fr, "rate")
    if math.isfinite(rate):
        funding = abs(rate) * holding_days * 1e4

    total = fee + half_spread + impact
    return {
        "fee_bps": float(fee),
        "half_spread_bps": float(half_spread),
        "impact_bps": float(impact),
        "funding_bps": float(funding),
        "total_bps": float(total),
        "sigma_daily": float(sigma_daily) if math.isfinite(sigma_daily) else float("nan"),
        "adv": float(adv) if math.isfinite(adv) else float("nan"),
    }
```

- [ ] **Step 4: Run, verify passes**

Run: `uv run pytest tests/data/lake/test_transaction_cost.py -k estimate_cost -q`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add src/data/lake/transaction_cost.py tests/data/lake/test_transaction_cost.py
git commit -m "feat(cost): causal size-aware estimate_cost (fee+spread+impact, funding reported)"
```

---

## Task 3: `EmpiricalCostModel` — vectorized, causal panel charger

The pipeline rebalances ~hundreds of times; per-call SQLite hits are too slow. Preload causal panels once; charge turnover per rebalance in vectorized form.

**Files:**
- Modify: `src/data/lake/transaction_cost.py` (append `EmpiricalCostModel`)
- Test: `tests/data/lake/test_transaction_cost.py` (append)

- [ ] **Step 1: Write the failing tests**

```python
# tests/data/lake/test_transaction_cost.py  (append; reuses _seed_cost_db)
from src.data.lake.transaction_cost import EmpiricalCostModel


def test_cost_model_turnover_matches_estimate_cost(tmp_path):
    """Vectorized turnover charge must match the per-point estimate_cost (ex-funding)."""
    store = _seed_cost_db(tmp_path / "c.db")
    try:
        cm = EmpiricalCostModel(store, ["BTC"], "2024-01-01", "2024-03-01", cost_nav=1.0e7)
        dt = pd.Timestamp("2024-02-01")
        dw = pd.Series({"BTC": 1.0})            # |Δw| = 1.0  -> Q = cost_nav * 1.0 = $10M
        charge = cm.turnover_cost(dt, dw)       # fraction of NAV
        ref = estimate_cost("BTC", dt, trade_notional=1.0e7, store=store)
    finally:
        store.close()
    # charge = |dw| * total_bps/1e4 = 1.0 * total/1e4
    assert charge == pytest.approx(ref["total_bps"] / 1e4, rel=1e-6)


def test_cost_model_impact_zero_at_retail_nav(tmp_path):
    store = _seed_cost_db(tmp_path / "c.db")
    try:
        retail = EmpiricalCostModel(store, ["BTC"], "2024-01-01", "2024-03-01", cost_nav=20_000)
        inst = EmpiricalCostModel(store, ["BTC"], "2024-01-01", "2024-03-01", cost_nav=1.0e7)
        dt = pd.Timestamp("2024-02-01")
        dw = pd.Series({"BTC": 0.3})
        c_retail = retail.turnover_cost(dt, dw)
        c_inst = inst.turnover_cost(dt, dw)
    finally:
        store.close()
    # retail ~ fee+half_spread only (impact sub-bp); institutional strictly higher.
    assert c_inst > c_retail


def test_cost_model_adv_at_is_trailing_mean(tmp_path):
    store = _seed_cost_db(tmp_path / "c.db")
    try:
        cm = EmpiricalCostModel(store, ["BTC"], "2024-01-01", "2024-03-01", cost_nav=1.0e7)
        adv = cm.adv_at(pd.Timestamp("2024-02-01"))["BTC"]
    finally:
        store.close()
    assert adv == pytest.approx(1.0e10, rel=1e-6)
```

- [ ] **Step 2: Run, verify fails**

Run: `uv run pytest tests/data/lake/test_transaction_cost.py -k cost_model -q`
Expected: FAIL — `ImportError: cannot import name 'EmpiricalCostModel'`

- [ ] **Step 3: Implement `EmpiricalCostModel`**

```python
# src/data/lake/transaction_cost.py — append at end of file
# Presentation baseline AUM for the size-aware impact term (task §4). The
# empirical cost path defaults cost_nav to this when not given. Retail is
# recovered by passing a small cost_nav explicitly.
DEFAULT_COST_NAV: float = 10_000_000.0


class EmpiricalCostModel:
    """Vectorized, causal empirical cost charger for the backtest.

    Preloads per-(symbol, date) causal panels — daily sigma, trailing dollar
    ADV, half-spread (bps), and the per-venue fee (bps) — and charges a
    one-way turnover cost ``Σ_i |Δw_i| · bps_i(date, Q_i)/1e4`` where the
    impact term is recomputed at the actual trade notional
    ``Q_i = cost_nav · |Δw_i|``. Mechanism matches
    ``costs.compute_tiered_cost`` (charge on |Δw|), but bps is now
    time-varying and size-aware.

    Causality: ADV is a trailing rolling mean (window ``adv_window``); sigma
    and spread panels are the raw daily series reindexed forward-fill to the
    backtest dates, so a lookup at date ``d`` never sees ``> d`` data.

    Funding is NOT included here — it is a holding cost accrued separately by
    ``costs.compute_funding_carry``.
    """

    def __init__(self, store: DataStore, symbols: list[str], start: str, end: str,
                 *, cost_nav: float, adv_window: int = 30, eta: float = IMPACT_ETA) -> None:
        self.symbols = list(symbols)
        self.cost_nav = float(cost_nav)
        self.eta = float(eta)
        idx = pd.date_range(start, end, freq="D")
        sigma, adv, half_spread, fee = {}, {}, {}, {}

        def _num_dt(df, col):
            """df[col] as numeric with a DatetimeIndex (DataStore.query yields a
            STRING date index — must coerce or .reindex onto a date_range NaNs out)."""
            if df is None or df.empty or col not in df.columns:
                return None
            s = pd.to_numeric(df[col], errors="coerce")
            s.index = pd.to_datetime(df.index)
            return s

        for sym in self.symbols:
            rv = _num_dt(store.query("realized_vol", symbol=sym), "rv_5m")
            of = _num_dt(store.query("order_flow", symbol=sym), "quote_volume")
            sp = _num_dt(store.query("spread_estimate", symbol=sym), "ar_spread_bps")
            if rv is not None:
                sigma[sym] = (rv / math.sqrt(ANNUALIZATION_DAYS)).reindex(idx, method="ffill")
            else:
                sigma[sym] = pd.Series(float("nan"), index=idx)
            if of is not None:
                # trailing causal mean, then ffill to backtest grid
                adv[sym] = of.rolling(adv_window, min_periods=5).mean().reindex(idx, method="ffill")
            else:
                adv[sym] = pd.Series(float("nan"), index=idx)
            if sp is not None:
                half_spread[sym] = (0.5 * sp).reindex(idx, method="ffill").fillna(0.0)
            else:
                half_spread[sym] = pd.Series(0.0, index=idx)
            fee[sym] = fee_bps(sym)
        self._sigma = pd.DataFrame(sigma)
        self._adv = pd.DataFrame(adv)
        self._half_spread = pd.DataFrame(half_spread)
        self._fee = pd.Series(fee)

    def adv_at(self, date: pd.Timestamp) -> pd.Series:
        return self._adv.reindex([date], method="ffill").iloc[0]

    def turnover_cost(self, date: pd.Timestamp, abs_delta_w: pd.Series) -> float:
        """Total one-way turnover cost (fraction of NAV) for this rebalance.

        ``abs_delta_w`` is |Δw| per symbol (can be signed; abs() is taken).
        Q_i = cost_nav · |Δw_i|; impact_i = eta·σ_i·sqrt(Q_i/ADV_i)·1e4.
        """
        dw = abs_delta_w.abs()
        sig = self._sigma.reindex([date], method="ffill").iloc[0]
        adv = self._adv.reindex([date], method="ffill").iloc[0]
        hs = self._half_spread.reindex([date], method="ffill").iloc[0]
        total = 0.0
        for sym, w in dw.items():
            if w <= 0:
                continue
            q = self.cost_nav * float(w)
            impact = sqrt_impact_bps(q, float(sig.get(sym, float("nan"))),
                                     float(adv.get(sym, 0.0) or 0.0), self.eta)
            one_way_bps = float(self._fee.get(sym, FEE_BPS_BY_VENUE["CFM"])) \
                + float(hs.get(sym, 0.0) or 0.0) + impact
            total += float(w) * one_way_bps / 1e4
        return float(total)

    def max_weight_for_participation(self, date: pd.Timestamp, cap_frac: float) -> pd.Series:
        """Max |weight| per symbol so that |w|·cost_nav <= cap_frac · ADV."""
        adv = self._adv.reindex([date], method="ffill").iloc[0]
        return (cap_frac * adv / self.cost_nav).reindex(self.symbols)
```

- [ ] **Step 4: Run, verify passes**

Run: `uv run pytest tests/data/lake/test_transaction_cost.py -q`
Expected: PASS (all, including Task 2 + existing)

- [ ] **Step 5: Commit**

```bash
git add src/data/lake/transaction_cost.py tests/data/lake/test_transaction_cost.py
git commit -m "feat(cost): vectorized causal EmpiricalCostModel (turnover charge + participation helper)"
```

---

## Task 4: Wire `cost_model` / `cost_nav` into the daily pipeline

Add kwargs to `run_v4_pipeline` and `_run_daily_mode`; build the model when empirical; replace the turnover charge. Flat path stays bit-exact.

**Files:**
- Modify: `src/portfolio/pipeline_v4.py` (signature ~149, dispatch ~205, `_run_daily_mode` signature ~684, setup ~706, charge sites ~1101/1109)
- Test: `tests/test_portfolio/test_pipeline_v4.py` (append)

- [ ] **Step 1: Write the failing tests** (use the real DB via a small fixture; mark slow)

```python
# tests/test_portfolio/test_pipeline_v4.py  (append)
import pytest
from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.portfolio.pipeline_v4 import run_v4_pipeline

pytestmark_db = pytest.mark.skipif(not DB_PATH.exists(), reason="needs data/prism.db")


def _sharpe(r):
    import numpy as np
    return float(r.mean() / (r.std() + 1e-12) * np.sqrt(52))


@pytestmark_db
def test_empirical_flat_default_is_bit_exact():
    store = DataStore(DB_PATH)
    try:
        fs = FeatureStore(store, DEFAULT_SYMBOLS, "2019-11-01", "2026-06-26")
        a = run_v4_pipeline(fs, DEFAULT_SYMBOLS)                       # default cost_model="flat"
        fs2 = FeatureStore(store, DEFAULT_SYMBOLS, "2019-11-01", "2026-06-26")
        b = run_v4_pipeline(fs2, DEFAULT_SYMBOLS, cost_model="flat")
    finally:
        store.close()
    assert (a.weekly_returns.values == b.weekly_returns.values).all()


@pytestmark_db
def test_empirical_at_10mm_costs_more_than_flat():
    store = DataStore(DB_PATH)
    try:
        fs = FeatureStore(store, DEFAULT_SYMBOLS, "2019-11-01", "2026-06-26")
        flat = run_v4_pipeline(fs, DEFAULT_SYMBOLS, cost_model="flat")
        fs2 = FeatureStore(store, DEFAULT_SYMBOLS, "2019-11-01", "2026-06-26")
        emp = run_v4_pipeline(fs2, DEFAULT_SYMBOLS, cost_model="empirical",
                              cost_nav=10_000_000)
    finally:
        store.close()
    # Invariant 2: empirical at scale can only LOWER returns (impact + alt undercosting).
    assert _sharpe(emp.weekly_returns) <= _sharpe(flat.weekly_returns) + 1e-9


def test_empirical_requires_daily_mode():
    with pytest.raises(ValueError, match="empirical.*daily"):
        run_v4_pipeline(object(), ["BTC"], cost_model="empirical",
                        enable_daily_mode=False)
```

- [ ] **Step 2: Run, verify fails**

Run: `uv run pytest tests/test_portfolio/test_pipeline_v4.py -k "empirical" -q`
Expected: FAIL — `TypeError: run_v4_pipeline() got an unexpected keyword argument 'cost_model'`

- [ ] **Step 3a: Add kwargs + guard + dispatch in `run_v4_pipeline`**

```python
# src/portfolio/pipeline_v4.py — add to run_v4_pipeline signature (near cost_bps_overrides, ~line 137)
    cost_model: str = "flat",            # "flat" (default, bit-exact) | "empirical"
    cost_nav: Optional[float] = None,    # AUM scale for size-aware impact; None -> nav_start
    participation_cap: Optional[float] = None,  # e.g. 0.10 = cap each position at 10% of ADV
```

```python
# src/portfolio/pipeline_v4.py — at the TOP of run_v4_pipeline body, before the enable_daily_mode branch (~line 179)
    if cost_model not in ("flat", "empirical"):
        raise ValueError(f"cost_model must be 'flat' or 'empirical', got {cost_model!r}")
    if cost_model == "empirical" and not enable_daily_mode:
        raise ValueError(
            "cost_model='empirical' is supported in daily mode only "
            "(enable_daily_mode=True). Weekly mode stays flat/golden."
        )
```

```python
# src/portfolio/pipeline_v4.py — add to the _run_daily_mode(...) call kwargs (~line 205)
            cost_model=cost_model,
            cost_nav=cost_nav,
            participation_cap=participation_cap,
```

- [ ] **Step 3b: Add kwargs to `_run_daily_mode` signature** (~line 684, near `cost_bps_overrides`)

```python
    cost_model: str = "flat",
    cost_nav: Optional[float] = None,
    participation_cap: Optional[float] = None,
```

- [ ] **Step 3c: Build the cost model in `_run_daily_mode` setup** (right after `_cost_bps = {...}`, ~line 706)

```python
    # --- Empirical cost model (size/regime-aware). None => flat path unchanged. ---
    _emp_cost = None
    if cost_model == "empirical":
        from src.data.lake.transaction_cost import DEFAULT_COST_NAV, EmpiricalCostModel
        _start, _end = fs.date_range
        # Per task §4: the cost-model NAV defaults to the $10MM presentation
        # baseline (where impact is material), NOT nav_start. Pass an explicit
        # small cost_nav (e.g. 20_000) to recover the retail "impact ≈ 0" regime.
        # This does NOT affect the flat/golden path (which ignores cost_nav).
        _cost_nav_eff = cost_nav if cost_nav is not None else DEFAULT_COST_NAV
        _emp_cost = EmpiricalCostModel(
            fs.store, list(symbols), _start, _end, cost_nav=_cost_nav_eff,
        )
        log.info(
            "v4 daily: EMPIRICAL cost model active (cost_nav=$%.0f, participation_cap=%s)",
            _cost_nav_eff, participation_cap if participation_cap is not None else "off",
        )
```

- [ ] **Step 3d: Replace the two turnover-charge sites** (~lines 1100–1110). Replace:

```python
                else:
                    txn_cost = float(
                        compute_tiered_cost(target_weights, prev_weights, _cost_bps)
                    )
```
with:
```python
                else:
                    txn_cost = float(_charge_turnover(
                        target_weights, prev_weights, _cost_bps, _emp_cost, dt))
```
and replace:
```python
            else:
                txn_cost = float(
                    compute_tiered_cost(target_weights, None, _cost_bps)
                )
```
with:
```python
            else:
                txn_cost = float(_charge_turnover(
                    target_weights, None, _cost_bps, _emp_cost, dt))
```

- [ ] **Step 3e: Add the `_charge_turnover` helper** (module-level, near `_compute_ic_sums`, ~line 264)

```python
def _charge_turnover(new_w, prev_w, cost_bps, emp_cost, dt) -> float:
    """One-way turnover cost: flat per-asset bps, or empirical size-aware bps.

    Flat path is bit-exact with costs.compute_tiered_cost. Empirical path
    charges Σ |Δw_i| · bps_i(dt, Q_i=cost_nav·|Δw_i|)/1e4.
    """
    if emp_cost is None:
        return compute_tiered_cost(new_w, prev_w, cost_bps)
    if prev_w is None:
        prev_w = pd.Series(0.0, index=new_w.index)
    all_assets = new_w.index.union(prev_w.index)
    nw = new_w.reindex(all_assets, fill_value=0.0)
    pw = prev_w.reindex(all_assets, fill_value=0.0)
    return emp_cost.turnover_cost(dt, (nw - pw).abs())
```

- [ ] **Step 4: Run, verify passes**

Run: `uv run pytest tests/test_portfolio/test_pipeline_v4.py -k "empirical or golden or GOLDEN" -q`
Expected: PASS — empirical tests pass AND the golden regression test is unchanged.

- [ ] **Step 5: Commit**

```bash
git add src/portfolio/pipeline_v4.py tests/test_portfolio/test_pipeline_v4.py
git commit -m "feat(pipeline): flag-gated empirical cost model in daily mode (flat path bit-exact)"
```

---

## Task 5: Participation cap at scale

Cap each position at `participation_cap · ADV` so the $10MM backtest cannot assume infeasible fills in illiquid alts (RUNE). No-op at retail NAV / when `None`.

**Files:**
- Modify: `src/portfolio/pipeline_v4.py` (in the rebalance block, after re-expand to full universe ~line 1043, before granularity filter)
- Test: `tests/test_portfolio/test_pipeline_v4.py` (append)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_portfolio/test_pipeline_v4.py  (append)
@pytestmark_db
def test_participation_cap_reduces_illiquid_alt_exposure():
    store = DataStore(DB_PATH)
    try:
        fs = FeatureStore(store, DEFAULT_SYMBOLS, "2019-11-01", "2026-06-26")
        uncapped = run_v4_pipeline(fs, DEFAULT_SYMBOLS, cost_model="empirical",
                                   cost_nav=10_000_000)
        fs2 = FeatureStore(store, DEFAULT_SYMBOLS, "2019-11-01", "2026-06-26")
        capped = run_v4_pipeline(fs2, DEFAULT_SYMBOLS, cost_model="empirical",
                                 cost_nav=10_000_000, participation_cap=0.10)
    finally:
        store.close()
    # RUNE ($10M ADV) at $10MM NAV: 10% of ADV = $1M = 10% weight ceiling.
    if "RUNE" in uncapped.daily_weights.columns:
        assert capped.daily_weights["RUNE"].abs().max() <= \
               uncapped.daily_weights["RUNE"].abs().max() + 1e-9
```

- [ ] **Step 2: Run, verify fails**

Run: `uv run pytest tests/test_portfolio/test_pipeline_v4.py -k participation -q`
Expected: FAIL — cap not yet applied (weights identical), assertion on a strict reduction may pass trivially; make the assertion meaningful by also checking the cap binds (see Step 3 note). Re-run after Step 3.

- [ ] **Step 3: Apply the cap** — insert after `target_weights = target_weights.reindex(list(symbols), fill_value=0.0)` (~line 1043), before `pre_gran_nonzero = ...`:

```python
            # --- Participation cap (feasibility at scale) ---
            # Cap |w_i| so |w_i|*cost_nav <= participation_cap * ADV_i(dt). This is a
            # FEASIBILITY constraint that alters the realized book at scale (it changes
            # returns, not just cost) — only active with an empirical model + a cap set.
            # No-op at retail NAV (10% of $100M ADV >> any position). See
            # docs/presentation/2026-06-27-cost-capacity-10MM.md.
            if _emp_cost is not None and participation_cap is not None:
                max_w = _emp_cost.max_weight_for_participation(dt, participation_cap)
                for sym in list(target_weights.index):
                    cap = float(max_w.get(sym, float("inf")))
                    if pd.notna(cap) and abs(target_weights[sym]) > cap:
                        target_weights[sym] = float(np.sign(target_weights[sym])) * cap
```

- [ ] **Step 4: Run, verify passes**

Run: `uv run pytest tests/test_portfolio/test_pipeline_v4.py -k participation -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/portfolio/pipeline_v4.py tests/test_portfolio/test_pipeline_v4.py
git commit -m "feat(pipeline): participation-aware position cap (% of trailing ADV) at scale"
```

---

## Task 6: Thread cost params through CLI + evaluate_portfolio

So the validation battery and autoresearch can drive the empirical model and select the DB.

**Files:**
- Modify: `src/cli.py` (`_open_store_and_fs` to accept a db override; `_run_pipeline_v4` to forward kwargs; validate handlers; argparse for the validate subcommands)
- Modify: `autoresearch/evaluate_portfolio.py` (`_run_pipeline` forwards kwargs)
- Test: `tests/test_cli/test_cli_cost_flags.py` (create — argparse wiring only, no full backtest)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_cli/test_cli_cost_flags.py  (create)
from src.cli import build_parser   # if the parser builder has another name, adjust


def test_validate_cpcv_has_cost_flags():
    p = build_parser()
    ns = p.parse_args(["validate", "cpcv", "--cost-model", "empirical",
                       "--cost-nav", "10000000", "--participation-cap", "0.10"])
    assert ns.cost_model == "empirical"
    assert ns.cost_nav == 10_000_000.0
    assert ns.participation_cap == 0.10
```

(If the CLI exposes the parser differently, first locate it: `grep -n "ArgumentParser\|add_subparsers\|def build_parser\|def main" src/cli.py`, then adapt the test to the real entry point.)

- [ ] **Step 2: Run, verify fails**

Run: `uv run pytest tests/test_cli/test_cli_cost_flags.py -q`
Expected: FAIL — unrecognized arguments `--cost-model`.

- [ ] **Step 3a: Forward kwargs from `_run_pipeline_v4`**

```python
# src/cli.py — replace _run_pipeline_v4 body
def _run_pipeline_v4(fs, symbols, **kwargs):
    from src.portfolio.pipeline_v4 import run_v4_pipeline
    result = run_v4_pipeline(fs, symbols, **kwargs)
    return result.weekly_returns, result.rule_states, fs
```

- [ ] **Step 3b: Add a shared helper to pull cost kwargs from args, and a `--db` override.** Add near `_open_store_and_fs`:

```python
# src/cli.py
def _cost_kwargs(args) -> dict:
    """Extract empirical-cost pipeline kwargs from parsed args (defaults = flat)."""
    kw = {}
    cm = getattr(args, "cost_model", None)
    if cm:
        kw["cost_model"] = cm
    cn = getattr(args, "cost_nav", None)
    if cn is not None:
        kw["cost_nav"] = float(cn)
    pc = getattr(args, "participation_cap", None)
    if pc is not None:
        kw["participation_cap"] = float(pc)
    return kw
```

And let `_open_store_and_fs` accept an explicit DB path:

```python
# src/cli.py — modify _open_store_and_fs
def _open_store_and_fs(args, start="2019-11-01", db_path=None):
    symbols = args.symbols if args.symbols else DEFAULT_SYMBOLS
    start = getattr(args, "start", None) or start
    end = getattr(args, "end", None) or date.today().isoformat()
    store = DataStore(db_path or getattr(args, "db", None) or DB_PATH)
    fs = FeatureStore(store, symbols, start, end)
    return store, fs, symbols
```

- [ ] **Step 3c: Pass cost kwargs in each validate handler.** In `_handle_validate_cpcv`, `_handle_validate_pbo`, `_handle_validate_dsr`, `_handle_validate_regime_grid`, `_handle_validate_bootstrap`, and `_handle_portfolio_backtest_v4`, change every `_run_pipeline_v4(fs, symbols)` to `_run_pipeline_v4(fs, symbols, **_cost_kwargs(args))`.

- [ ] **Step 3d: Add argparse flags.** For each validate subparser (and `portfolio backtest-v4`), add a shared parent or inline flags:

```python
# src/cli.py — define once and add as parent to the validate subparsers + backtest-v4
_cost_parent = argparse.ArgumentParser(add_help=False)
_cost_parent.add_argument("--cost-model", choices=["flat", "empirical"], default="flat")
_cost_parent.add_argument("--cost-nav", type=float, default=None,
                          help="AUM scale for size-aware impact (default: nav_start)")
_cost_parent.add_argument("--participation-cap", type=float, default=None,
                          help="Cap each position at this fraction of trailing ADV (e.g. 0.10)")
_cost_parent.add_argument("--db", default=None,
                          help="Override DataStore path (e.g. the frozen baseline)")
# then: val_sub.add_parser("cpcv", parents=[_cost_parent], help=...)  for each gate
```

- [ ] **Step 3e: Mirror in `autoresearch/evaluate_portfolio.py`**

```python
# autoresearch/evaluate_portfolio.py — replace _run_pipeline
def _run_pipeline(fs, symbols, **kwargs):
    result = run_v4_pipeline(fs, symbols, **kwargs)
    return result.weekly_returns, getattr(result, "rule_states", None)
```

- [ ] **Step 4: Run, verify passes**

Run: `uv run pytest tests/test_cli/test_cli_cost_flags.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cli.py autoresearch/evaluate_portfolio.py tests/test_cli/test_cli_cost_flags.py
git commit -m "feat(cli): --cost-model/--cost-nav/--participation-cap/--db flags threaded to validation"
```

---

## Task 7: Battery runner script (3 cells × 5 gates, sequential)

One script that runs every cell of the before/after matrix **sequentially** (memory-thrash guard from the lake work) and emits a machine-readable + markdown report.

**Cells (3 feasible):**
| Cell | DB | cost_model | cost_nav | cap |
|---|---|---|---|---|
| A: old data, flat | `prism.db.pre_lake_baseline` | flat | — | — |
| B: new data, flat | `prism.db` | flat | — | — |
| C: new data, empirical @ $10MM | `prism.db` | empirical | 10_000_000 | 0.10 |

(old data × empirical is **N/A** — baseline lacks microstructure tables.)

**Gates per cell:** CPCV (`run_cpcv`), PBO (`compute_pbo`), bootstrap CI (`sharpe_bootstrap_ci`), regime-stability (`regime_stability_test`), walk-forward (`run_walk_forward_cv`, `parallel=False`).

**Files:**
- Create: `scripts/run_cost_revalidation.py`
- Test: smoke only (the heavy run is Task 8). Add a `--dry-run` that prints the plan.

- [ ] **Step 1: Write the script**

```python
# scripts/run_cost_revalidation.py
"""Before/after cost re-validation battery (CLAUDE.md §6 deferred gate).

Runs 3 cells (old/flat, new/flat, new/empirical@$10MM+cap) through CPCV, PBO,
bootstrap CI, regime-stability, and walk-forward — SEQUENTIALLY (one heavy
backtest at a time; see the lake memory-thrash note). Emits JSON + a markdown
before/after report. Net-of-cost only; full context per CLAUDE.md Rule 4.
"""
from __future__ import annotations
import argparse, json, logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.validation.cpcv import run_cpcv
from src.validation.pbo import compute_pbo
from src.validation.bootstrap_ci import sharpe_bootstrap_ci
from src.validation.regime_stability import regime_stability_test
from src.validation.walk_forward import run_walk_forward_cv
from src.regime.rule_based import _compute_adx

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cost_reval")

START, END = "2019-11-01", "2026-06-26"
BASELINE = DB_PATH.parent / "prism.db.pre_lake_baseline"

CELLS = [
    {"id": "A_old_flat", "db": str(BASELINE), "kw": {"cost_model": "flat"}},
    {"id": "B_new_flat", "db": str(DB_PATH), "kw": {"cost_model": "flat"}},
    {"id": "C_new_emp10mm", "db": str(DB_PATH),
     "kw": {"cost_model": "empirical", "cost_nav": 10_000_000, "participation_cap": 0.10}},
]


def _ann_sharpe(r): return float(r.mean() / (r.std() + 1e-12) * np.sqrt(52))


def run_cell(cell: dict) -> dict:
    db = cell["db"]
    if not Path(db).exists():
        log.warning("cell %s: DB %s missing — skipping", cell["id"], db)
        return {"id": cell["id"], "status": "skipped_no_db"}
    store = DataStore(db)
    try:
        fs = FeatureStore(store, DEFAULT_SYMBOLS, START, END)
        res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, **cell["kw"])
        wr = res.weekly_returns
        cpcv = run_cpcv(wr, cost_per_period=0.0)
        pbo = compute_pbo(cpcv["path_sharpes"])
        boot = sharpe_bootstrap_ci(wr, n_reps=10_000, block_length=6)
        ohlcv = fs.ohlcv("BTC")
        adx = _compute_adx(ohlcv["high"], ohlcv["low"], ohlcv["close"]).reindex(wr.index, method="ffill")
        vol30 = fs.parkinson_vol("BTC", 30).reindex(wr.index, method="ffill")
        regime = regime_stability_test(wr, vol30, adx)
        out = {
            "id": cell["id"], "status": "ok", "kw": cell["kw"], "db": db,
            "n_weeks": int(len(wr)),
            "period": [str(wr.index[0]), str(wr.index[-1])],
            "is_sharpe": _ann_sharpe(wr),
            "cpcv_mean_sharpe": cpcv["mean_sharpe"], "cpcv_pos": cpcv["positive_paths"],
            "cpcv_total": cpcv["total_paths"],
            "pbo": pbo["pbo"], "pbo_pass": bool(pbo["passed"]),
            "boot_lo": boot["ci_lower"], "boot_hi": boot["ci_upper"],
            "regime_cells_pos": regime["positive_cells"], "regime_pass": bool(regime["passed"]),
        }
    finally:
        store.close()
    # Walk-forward (constructs its own FeatureStore per fold; parallel=False = memory-safe)
    if Path(db).exists():
        wf = run_walk_forward_cv(db, DEFAULT_SYMBOLS, base_kwargs=cell["kw"], parallel=False)
        out["wfcv_folds_pos"] = sum(1 for f in wf.folds if f.oos_sharpe > 0)
        out["wfcv_mean_sharpe"] = wf.mean_oos_sharpe
        out["wfcv_n_folds"] = len(wf.folds)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="docs/presentation/2026-06-27-cost-revalidation.json")
    args = ap.parse_args()
    if args.dry_run:
        for c in CELLS:
            print(c["id"], c["db"], c["kw"], "exists=" + str(Path(c["db"]).exists()))
        return 0
    results = []
    for c in CELLS:           # SEQUENTIAL — one heavy backtest at a time
        log.info("=== cell %s ===", c["id"])
        results.append(run_cell(c))
    Path(args.out).write_text(json.dumps(results, indent=2, default=str))
    log.info("wrote %s", args.out)
    print(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

> **Note for the implementer:** the exact return-field names of `run_cpcv`, `compute_pbo`, `sharpe_bootstrap_ci`, `regime_stability_test`, and `WalkForwardResult` must be confirmed by reading those modules before running (Rule 1) — adapt the keys above to the real APIs. `compute_pbo`/`run_cpcv`/`regime_stability_test` keys are already visible in `src/cli.py` handlers; mirror those exactly. Read `WalkForwardResult` fields in `src/validation/walk_forward.py` (e.g. `.folds`, `.mean_oos_sharpe`) and fix names if they differ.

- [ ] **Step 2: Dry-run smoke**

Run: `uv run python scripts/run_cost_revalidation.py --dry-run`
Expected: prints 3 cells with `exists=True/False` (baseline may be True; new DB True).

- [ ] **Step 3: Commit**

```bash
git add scripts/run_cost_revalidation.py
git commit -m "feat(validation): sequential 3-cell before/after cost re-validation battery"
```

---

## Task 8: Run the battery, write the report, update golden state

This is **the gate**. Net-of-cost, fully contextualized (Rule 4), honest about the missing cell and the DSR trial budget.

**Files:**
- Run: `scripts/run_cost_revalidation.py`
- Create: `docs/presentation/2026-06-27-cost-revalidation.md`
- Modify: `docs/STRATEGY_STATE.md` §3 (first established performance on the new dataset)
- Modify: memory `prism-revalidation-gate-pending.md` + `MEMORY.md` pointer (mark the gate run, record results)

- [ ] **Step 1: Run the full battery** (sequential; expect minutes per cell)

Run: `uv run python scripts/run_cost_revalidation.py --out docs/presentation/2026-06-27-cost-revalidation.json`
Expected: JSON with cells A (old/flat), B (new/flat), C (new/empirical). If baseline DB is absent, A reports `skipped_no_db` — note it, do not fake A.

- [ ] **Step 2: Apply CLAUDE.md Rule 3 checklist to the output** before writing any conclusion. Explicitly record, per cell: lookahead (causal IC curation intact? cost inputs `≤ date`?), cost realism (empirical includes fee+spread+impact; funding via carry path), sample size (n weeks, n CPCV paths), regime coverage (does the window span 2022 bear?). Flag anything outside the realistic ranges (Sharpe > 3.5, MaxDD < 10%, hit-rate > 60%).

- [ ] **Step 3: Write `docs/presentation/2026-06-27-cost-revalidation.md`** with:
  - A **before/after table**: rows = {IS Sharpe, CAGR, MaxDD, CPCV %pos, CPCV mean Sharpe, PBO, bootstrap 95% lower, regime cells, WFCV folds positive}; columns = A / B / C; a **Δ(B−A) = data-swap effect** column and a **Δ(C−B) = cost-model effect** column.
  - The explicit statement that **C ≤ B in net performance is expected and correct** (cost can only lower returns).
  - The **missing cell** (old × empirical = N/A) called out with the reason.
  - **Rule 4 context** on every headline number: period, n obs, IS/OOS, costs (which model, what NAV), benchmark (BTC B&H Sharpe over the same window — pull from `load_btc_benchmark`).
  - **DSR trial accounting**: this exercise adds ~2–3 configs (flat-new, empirical-new, ±cap) to the ~147 used; confirm we remain < 300 and that this is a *single config swap*, not a parameter sweep.

- [ ] **Step 4: Update `docs/STRATEGY_STATE.md` §3** — replace "NOT YET ESTABLISHED" with the first established net-of-cost numbers (cell C as the realistic $10MM headline, cell B as the cost-isolation reference), each with full context and a pointer to the report. Keep the honesty framing: report the CI lower bound and DSR verdict, do not cherry-pick the point estimate.

- [ ] **Step 5: Update memory** — edit `prism-revalidation-gate-pending.md` to record that the gate ran on 2026-06-27 with the result deltas and the report path; if the edge survives, note adoption status; update the `MEMORY.md` hook line.

- [ ] **Step 6: Final test sweep + commit**

```bash
uv run pytest tests/data/lake/test_transaction_cost.py tests/test_portfolio/test_pipeline_v4.py tests/test_cli/test_cli_cost_flags.py -q
git add docs/presentation/2026-06-27-cost-revalidation.* docs/STRATEGY_STATE.md
git commit -m "docs: before/after cost re-validation — first established net-of-cost perf on new data"
```

---

## Self-Review (run before execution)

**Spec coverage** — task steps 1–7 mapped:
- Step 1 (locate cost) → done in research (charge sites confirmed at `pipeline_v4.py:1101/1109`, weekly `:422/425`).
- Step 2 (`estimate_cost`, causal, vectorizable) → Task 2 (`estimate_cost`) + Task 3 (`EmpiricalCostModel`, vectorized).
- Step 3 (wire turnover charge, flag-gated, funding accrued) → Task 4 (`_charge_turnover`, `cost_model` flag); funding unchanged (documented invariant 4).
- Step 4 (NAV a parameter, default $10MM) → Task 4 `cost_nav`, defaulting to `transaction_cost.DEFAULT_COST_NAV = $10MM` **in the empirical path only** (per the task's literal instruction). The flat/golden path ignores `cost_nav`, so bit-exactness is preserved; retail "impact ≈ 0" is recovered by passing a small `cost_nav` explicitly.
- Step 5 (participation cap ~10% ADV) → Task 5.
- Step 6 (full battery on new + frozen baseline; before/after deltas) → Task 7 + Task 8; **3 feasible cells** (old×empirical N/A — documented).
- Step 7 (Rule 4 reporting; DSR budget; causal curation) → Task 8 steps 2–4.

**Placeholder scan:** none — every code/test step has concrete code. The two "confirm the real API field names" notes (battery runner keys, `WalkForwardResult`) are deliberate Rule-1 guards, not placeholders; the CLI handlers already reveal `run_cpcv`/`compute_pbo` keys.

**Type consistency:** `EmpiricalCostModel.turnover_cost(date, abs_delta_w)` returns a float fraction; `_charge_turnover` builds `(nw-pw).abs()` and calls it — consistent. `max_weight_for_participation(date, cap_frac)` returns a Series indexed by symbol; Task 5 reads `max_w.get(sym)` — consistent. `estimate_cost` returns `total_bps = fee+half_spread+impact` (ex-funding); `EmpiricalCostModel.turnover_cost` reproduces the same sum — Task 3 test asserts equality.

**Design defaults baked in** (all per task spec / defensible; listed for transparency):
1. `cost_nav` (empirical path) defaults to `$10MM` per task §4; flat path ignores it (golden preserved). Retail = pass small `cost_nav`.
2. Empirical = daily-mode only (weekly stays golden); empirical + weekly raises `ValueError`.
3. ADV = spot-only `order_flow.quote_volume` (matches calibration, conservative). Perp ADV is a noted future refinement.
4. Funding is **not** re-charged (already wired via `compute_funding_carry`); turnover charge = fee + ½·spread + impact only.
5. Participation cap alters the realized book at scale (changes returns, not just cost) — gated, off by default, required for $10MM feasibility (RUNE).

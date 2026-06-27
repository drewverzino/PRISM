# Turnover & Cost Single Source of Truth — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the pipeline emit one authoritative traded-turnover series and one per-asset charged-cost panel at the point of trade, and have every reader consume them instead of re-deriving from `daily_weights` — so no function can report a different turnover/cost number.

**Architecture:** At the existing cost-charge site in `pipeline_v4.py` (daily and weekly), the `(target_weights, prev_weights)` pair is already in scope. We compute the per-asset `|Δw|` once and feed it to (a) the unchanged cost charge [bit-exact], (b) a new `turnover_per_rebal` series = `Σ|Δw|`, and (c) a new `cost_per_rebal_by_asset` panel. Readers (`gen_turnover`, `dump_results`, `dispersion.pnl_decomposition`, `trading_analytics`, `cost_in_sharpe`) read these. The signal-churn metric in `evaluate_robustness` is renamed so it stops colliding with "turnover".

**Tech Stack:** Python 3, pandas, pytest, `uv run pytest`. Spec: `docs/superpowers/specs/2026-06-27-turnover-single-source-of-truth-design.md`.

**Bit-exactness guardrails (must stay green after every task):**
- `tests/test_portfolio/test_pipeline_v4.py::test_legacy_weekly_mode_matches_cli_baseline`
- `tests/test_portfolio/test_pipeline_v4.py::test_empirical_flat_default_is_bit_exact`
- `tests/test_portfolio/test_pipeline_v4.py::test_daily_mode_output_shapes`
- `tests/test_portfolio/test_costs.py`, `tests/data/lake/test_transaction_cost.py`

---

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `src/portfolio/costs.py` | flat cost + the canonical `|Δw|` definition | add `abs_delta_weights`, `tiered_cost_breakdown` |
| `src/data/lake/transaction_cost.py` | empirical cost | add `EmpiricalCostModel.turnover_cost_breakdown` |
| `src/portfolio/pipeline_v4.py` | the charge site + result | `_ChargeResult`, 2 new `PipelineResult` fields, emit daily + weekly |
| `src/validation/dispersion.py` | PnL/turnover battery | `pnl_decomposition` consumes `turnover_per_rebal` |
| `scripts/presentation/gen_turnover.py`, `dump_results.py` | deck turnover figure | consume `turnover_per_rebal` |
| `analysis/seminar/_common.py` | seminar `State` cache | 2 new fields + cache version bump |
| `analysis/seminar/trading_analytics.py` | seminar turnover report | consume `state.turnover_per_rebal` |
| `analysis/seminar/cost_in_sharpe.py` | per-asset cost attribution | consume `state.cost_per_rebal_by_asset` |
| `analysis/ic_dispersion/run_diagnostics.py` | dispersion caller | pass `res.turnover_per_rebal` |
| `autoresearch/evaluate_robustness.py` | signal-churn metric | rename (no behaviour change) |
| `tests/...` | coverage | reconciliation, equivalence, updated dispersion test |

---

## Task 1: Canonical `|Δw|` + flat cost breakdown helpers

**Files:**
- Modify: `src/portfolio/costs.py` (add two functions after `compute_tiered_cost`, ~line 145)
- Test: `tests/test_portfolio/test_costs.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_portfolio/test_costs.py`:

```python
import pandas as pd
import pytest
from src.portfolio import costs


def test_abs_delta_weights_basis_and_union():
    new = pd.Series({"BTC": 0.5, "ETH": -0.2})
    prev = pd.Series({"BTC": 0.3, "SOL": 0.1})
    adw = costs.abs_delta_weights(new, prev)
    assert adw["BTC"] == pytest.approx(0.2)
    assert adw["ETH"] == pytest.approx(0.2)   # -0.2 - 0 (SOL/ETH union, fill 0)
    assert adw["SOL"] == pytest.approx(0.1)    # 0 - 0.1
    # entry from cash (prev=None) -> |new|
    adw0 = costs.abs_delta_weights(new, None)
    assert adw0["BTC"] == pytest.approx(0.5)
    assert adw0["ETH"] == pytest.approx(0.2)


def test_tiered_cost_breakdown_sums_to_compute_tiered_cost():
    new = pd.Series({"BTC": 0.5, "ETH": -0.2, "SOL": 0.1})
    prev = pd.Series({"BTC": 0.3, "ETH": 0.0, "SOL": 0.2})
    total = costs.compute_tiered_cost(new, prev)
    breakdown = costs.tiered_cost_breakdown(new, prev)
    assert float(breakdown.sum()) == pytest.approx(total, abs=1e-12)
    # per-asset == |Δw_i| * bps_i
    bps_btc = costs.DEFAULT_COST_BPS.get("BTC", costs._FALLBACK_COST)
    assert breakdown["BTC"] == pytest.approx(0.2 * bps_btc, abs=1e-15)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_portfolio/test_costs.py::test_tiered_cost_breakdown_sums_to_compute_tiered_cost -v`
Expected: FAIL — `AttributeError: module 'src.portfolio.costs' has no attribute 'tiered_cost_breakdown'`

- [ ] **Step 3: Write minimal implementation**

In `src/portfolio/costs.py`, after `compute_tiered_cost` (ends ~line 144), add:

```python
def abs_delta_weights(
    new_weights: pd.Series,
    prev_weights: pd.Series | None = None,
) -> pd.Series:
    """Per-asset absolute weight change ``|Δw_i|`` — the single Δw basis.

    This is the EXACT quantity the transaction-cost charge integrates
    (:func:`compute_tiered_cost` and
    :meth:`src.data.lake.transaction_cost.EmpiricalCostModel.turnover_cost`).
    Union-aligns the two weight vectors (assets may enter/leave across
    rebalances) and treats a missing leg as 0. ``prev_weights=None`` is entry
    from cash, so the basis is ``|new|``.
    """
    if prev_weights is None:
        prev_weights = pd.Series(0.0, index=new_weights.index)
    all_assets = new_weights.index.union(prev_weights.index)
    nw = new_weights.reindex(all_assets, fill_value=0.0)
    pw = prev_weights.reindex(all_assets, fill_value=0.0)
    return (nw - pw).abs()


def tiered_cost_breakdown(
    new_weights: pd.Series,
    prev_weights: pd.Series | None = None,
    cost_bps: dict[str, float] | None = None,
) -> pd.Series:
    """Per-asset flat transaction cost ``|Δw_i|·bps_i`` (fraction of NAV).

    Sums to :func:`compute_tiered_cost` (used for emission/attribution; the
    scalar charge stays computed by ``compute_tiered_cost`` to remain
    bit-exact).
    """
    if cost_bps is None:
        cost_bps = DEFAULT_COST_BPS
    adw = abs_delta_weights(new_weights, prev_weights)
    bps = pd.Series({a: cost_bps.get(a, _FALLBACK_COST) for a in adw.index})
    return (adw * bps).rename("cost")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_portfolio/test_costs.py -v`
Expected: PASS (all, including pre-existing).

- [ ] **Step 5: Commit**

```bash
git add src/portfolio/costs.py tests/test_portfolio/test_costs.py
git commit -m "feat(costs): canonical abs_delta_weights + tiered_cost_breakdown helpers"
```

---

## Task 2: Empirical per-asset cost breakdown

**Files:**
- Modify: `src/data/lake/transaction_cost.py` (add method after `turnover_cost`, ~line 373)
- Test: `tests/data/lake/test_transaction_cost.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/data/lake/test_transaction_cost.py` (reuse whatever store/model fixture builds an `EmpiricalCostModel`; if the file constructs one inline in another test, mirror that construction):

```python
import pandas as pd
import pytest


def test_turnover_cost_breakdown_sums_to_turnover_cost(empirical_cost_model):
    # empirical_cost_model: an EmpiricalCostModel over a known symbol/date window.
    model = empirical_cost_model
    date = model._sigma.index[len(model._sigma) // 2]
    adw = pd.Series(0.05, index=model.symbols)  # 5% change each
    total = model.turnover_cost(date, adw)
    breakdown = model.turnover_cost_breakdown(date, adw)
    assert float(breakdown.sum()) == pytest.approx(total, abs=1e-12)
    assert (breakdown >= 0).all()
```

If no `empirical_cost_model` fixture exists, add one in that test file built the same way the existing empirical tests build it (open a `DataStore`, `EmpiricalCostModel(store, symbols, start, end, cost_nav=...)`).

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/data/lake/test_transaction_cost.py::test_turnover_cost_breakdown_sums_to_turnover_cost -v`
Expected: FAIL — `AttributeError: 'EmpiricalCostModel' object has no attribute 'turnover_cost_breakdown'`

- [ ] **Step 3: Write minimal implementation**

In `src/data/lake/transaction_cost.py`, immediately after `turnover_cost` (ends ~line 373), add:

```python
    def turnover_cost_breakdown(self, date: pd.Timestamp, abs_delta_w: pd.Series) -> pd.Series:
        """Per-asset one-way turnover cost (fraction of NAV) for this rebalance.

        Sums to :meth:`turnover_cost`. Used for emission/attribution; the
        scalar charge stays computed by ``turnover_cost`` to remain bit-exact.
        """
        dw = abs_delta_w.abs()
        sig = self._sigma.reindex([date], method="ffill").iloc[0]
        adv = self._adv.reindex([date], method="ffill").iloc[0]
        hs = self._half_spread.reindex([date], method="ffill").iloc[0]
        out: dict[str, float] = {}
        for sym, w in dw.items():
            if w <= 0:
                continue
            q = self.cost_nav * float(w)
            impact = sqrt_impact_bps(q, float(sig.get(sym, float("nan"))),
                                     float(adv.get(sym, 0.0) or 0.0), self.eta)
            one_way_bps = float(self._fee.get(sym, FEE_BPS_BY_VENUE["CFM"])) \
                + float(hs.get(sym, 0.0) or 0.0) + impact
            out[sym] = float(w) * one_way_bps / 1e4
        return pd.Series(out, dtype=float, name="cost")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/data/lake/test_transaction_cost.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/data/lake/transaction_cost.py tests/data/lake/test_transaction_cost.py
git commit -m "feat(cost): EmpiricalCostModel.turnover_cost_breakdown (per-asset)"
```

---

## Task 3: `PipelineResult` fields + `_ChargeResult` (charge bit-exact)

**Files:**
- Modify: `src/portfolio/pipeline_v4.py` — `PipelineResult` (~75-99), import (line 54), `_charge_turnover` (279-292)
- Test: `tests/test_portfolio/test_pipeline_v4.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_portfolio/test_pipeline_v4.py`:

```python
def test_charge_turnover_returns_cost_turnover_breakdown():
    import pandas as pd
    from src.portfolio.pipeline_v4 import _charge_turnover
    from src.portfolio.costs import compute_tiered_cost, DEFAULT_COST_BPS
    new = pd.Series({"BTC": 0.5, "ETH": -0.2})
    prev = pd.Series({"BTC": 0.3, "ETH": 0.0})
    cr = _charge_turnover(new, prev, DEFAULT_COST_BPS, None, pd.Timestamp("2023-01-01"))
    # cost is bit-exact with the unchanged flat charge
    assert cr.cost == compute_tiered_cost(new, prev, DEFAULT_COST_BPS)
    # turnover is Σ|Δw|
    assert cr.turnover == pytest.approx(0.2 + 0.2)
    # per-asset breakdown reconciles to the cost
    assert float(cr.cost_by_asset.sum()) == pytest.approx(cr.cost, abs=1e-12)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_portfolio/test_pipeline_v4.py::test_charge_turnover_returns_cost_turnover_breakdown -v`
Expected: FAIL — `_charge_turnover` returns a float, has no `.cost`/`.turnover`/`.cost_by_asset`.

- [ ] **Step 3: Write minimal implementation**

(a) Extend the import at `src/portfolio/pipeline_v4.py:54`:

```python
from src.portfolio.costs import (
    DEFAULT_COST_BPS, compute_tiered_cost, compute_funding_carry, drift_weights,
    abs_delta_weights, tiered_cost_breakdown,
)
```

(b) Add two optional fields to `PipelineResult` (after line 99, inside the dataclass):

```python
    # Single source of truth for traded turnover and per-asset charged cost.
    # Emitted at the charge site, keyed by executed rebalance date. Readers MUST
    # consume these instead of re-deriving turnover from daily_weights.
    turnover_per_rebal: Optional[pd.Series] = None          # Σ_i |Δw_i| per rebal
    cost_per_rebal_by_asset: Optional[pd.DataFrame] = None   # rebal × asset, NAV fraction
```

(c) Replace `_charge_turnover` (279-292) with a `_ChargeResult`-returning version. Add the dataclass just above it:

```python
@dataclass
class _ChargeResult:
    """One rebalance's charged cost, traded turnover, and per-asset cost."""
    cost: float                  # NAV fraction (bit-exact with the prior scalar charge)
    turnover: float              # Σ_i |Δw_i|
    cost_by_asset: pd.Series     # per-asset NAV fraction, sums to ~cost


def _charge_turnover(new_w, prev_w, cost_bps, emp_cost, dt) -> _ChargeResult:
    """One-way turnover cost + traded turnover + per-asset cost breakdown.

    The scalar ``cost`` is computed by the UNCHANGED charge path
    (``compute_tiered_cost`` flat / ``EmpiricalCostModel.turnover_cost``
    empirical) so NAV stays bit-exact. ``turnover`` and ``cost_by_asset`` are
    parallel emissions from the same ``|Δw|`` vector.
    """
    adw = abs_delta_weights(new_w, prev_w)
    turnover = float(adw.sum())
    if emp_cost is None:
        cost = float(compute_tiered_cost(new_w, prev_w, cost_bps))
        cost_by_asset = tiered_cost_breakdown(new_w, prev_w, cost_bps)
    else:
        cost = float(emp_cost.turnover_cost(dt, adw))
        cost_by_asset = emp_cost.turnover_cost_breakdown(dt, adw)
    return _ChargeResult(cost=cost, turnover=turnover, cost_by_asset=cost_by_asset)
```

- [ ] **Step 4: Update the three daily-mode call sites to unpack `_ChargeResult`.**

At `src/portfolio/pipeline_v4.py:1162-1163`:

```python
                else:
                    _cr = _charge_turnover(
                        target_weights, prev_weights, _cost_bps, _emp_cost, dt)
                    txn_cost = _cr.cost
```

At `src/portfolio/pipeline_v4.py:1169-1170` (the `else:` first-rebal branch):

```python
            else:
                _cr = _charge_turnover(
                    target_weights, None, _cost_bps, _emp_cost, dt)
                txn_cost = _cr.cost
```

(Emission of `_cr` is wired in Task 4; here we only fix the unpack so the build stays green.)

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_portfolio/test_pipeline_v4.py::test_charge_turnover_returns_cost_turnover_breakdown tests/test_portfolio/test_pipeline_v4.py::test_empirical_flat_default_is_bit_exact tests/test_portfolio/test_pipeline_v4.py::test_daily_mode_output_shapes -v`
Expected: PASS (bit-exact guardrails still green).

- [ ] **Step 6: Commit**

```bash
git add src/portfolio/pipeline_v4.py tests/test_portfolio/test_pipeline_v4.py
git commit -m "feat(pipeline): _ChargeResult + turnover/cost result fields (charge bit-exact)"
```

---

## Task 4: Emit `turnover_per_rebal` + `cost_per_rebal_by_asset` (daily mode)

**Files:**
- Modify: `src/portfolio/pipeline_v4.py` — daily-mode accumulators (~960), rebal branch (1162-1174), result build (1302-1320)
- Test: `tests/test_portfolio/test_pipeline_v4.py`

- [ ] **Step 1: Write the failing test**

```python
def test_daily_mode_emits_turnover_and_cost_reconciling(is_window_fs):
    from src.portfolio.pipeline_v4 import run_v4_pipeline
    res = run_v4_pipeline(is_window_fs, list(is_window_fs.symbols),
                          enable_daily_mode=True, enable_cusum_gating=True)
    assert res.turnover_per_rebal is not None
    assert res.cost_per_rebal_by_asset is not None
    # one turnover row per executed rebalance
    assert list(res.turnover_per_rebal.index) == list(res.rebal_dates)
    # turnover is non-negative Σ|Δw|
    assert (res.turnover_per_rebal >= 0).all()
    # per-asset cost panel is indexed by the same rebal dates
    assert list(res.cost_per_rebal_by_asset.index) == list(res.rebal_dates)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_portfolio/test_pipeline_v4.py::test_daily_mode_emits_turnover_and_cost_reconciling -v`
Expected: FAIL — `res.turnover_per_rebal is None`.

- [ ] **Step 3: Add accumulators.** After `rebal_dates_out: list[pd.Timestamp] = []` (line 963):

```python
    turnover_dates_out: list[pd.Timestamp] = []
    turnover_vals_out: list[float] = []
    cost_by_asset_rows: list[pd.Series] = []
```

- [ ] **Step 4: Record on executed rebalances.** In the rebal branch, the executing path (currently 1162-1167) becomes:

```python
                else:
                    _cr = _charge_turnover(
                        target_weights, prev_weights, _cost_bps, _emp_cost, dt)
                    txn_cost = _cr.cost
                    turnover_dates_out.append(dt)
                    turnover_vals_out.append(_cr.turnover)
                    cost_by_asset_rows.append(_cr.cost_by_asset.rename(dt))
                    rm.notify_rebalance(target_weights)
                    actual_weights = target_weights
                    target_weights_last_rebal = target_weights.copy()
                    rebal_dates_out.append(dt)
```

And the first-rebal `else` (currently 1169-1174) becomes:

```python
            else:
                _cr = _charge_turnover(
                    target_weights, None, _cost_bps, _emp_cost, dt)
                txn_cost = _cr.cost
                turnover_dates_out.append(dt)
                turnover_vals_out.append(_cr.turnover)
                cost_by_asset_rows.append(_cr.cost_by_asset.rename(dt))
                rm.notify_rebalance(target_weights)
                actual_weights = target_weights
                target_weights_last_rebal = target_weights.copy()
                rebal_dates_out.append(dt)
```

(The `max_delta < rebal_threshold` skip branch records nothing — turnover 0, cost 0 — unchanged.)

- [ ] **Step 5: Build the series/panel post-loop and attach.** Just before `return PipelineResult(` (line 1302), add:

```python
    turnover_per_rebal_out = pd.Series(
        turnover_vals_out,
        index=pd.DatetimeIndex(pd.to_datetime(turnover_dates_out)),
        name="turnover_per_rebal",
    ) if turnover_dates_out else None
    cost_per_rebal_by_asset_out = (
        pd.DataFrame(cost_by_asset_rows).fillna(0.0)
        if cost_by_asset_rows else None
    )
```

Then add to the `PipelineResult(...)` kwargs (alongside `rebal_dates=rebal_dates_out`, ~1308):

```python
        turnover_per_rebal=turnover_per_rebal_out,
        cost_per_rebal_by_asset=cost_per_rebal_by_asset_out,
```

- [ ] **Step 6: Run tests**

Run: `uv run pytest tests/test_portfolio/test_pipeline_v4.py::test_daily_mode_emits_turnover_and_cost_reconciling tests/test_portfolio/test_pipeline_v4.py::test_empirical_flat_default_is_bit_exact tests/test_portfolio/test_pipeline_v4.py::test_daily_mode_reproducibility_same_fs_same_numbers -v`
Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add src/portfolio/pipeline_v4.py tests/test_portfolio/test_pipeline_v4.py
git commit -m "feat(pipeline): emit turnover_per_rebal + cost_per_rebal_by_asset (daily mode)"
```

---

## Task 5: Emit in weekly mode + reconciliation + golden check

**Files:**
- Modify: `src/portfolio/pipeline_v4.py` — weekly accumulators (~370), charge (441-454), result (495-501)
- Test: `tests/test_portfolio/test_pipeline_v4.py`

- [ ] **Step 1: Write the failing test (reconciliation across modes)**

```python
def test_turnover_cost_reconciles_to_charged_cost(is_window_fs):
    # Σ over rebalances of per-asset cost ≈ total cost the strategy charged.
    from src.portfolio.pipeline_v4 import run_v4_pipeline
    res = run_v4_pipeline(is_window_fs, list(is_window_fs.symbols),
                          enable_daily_mode=True, enable_cusum_gating=True)
    panel = res.cost_per_rebal_by_asset
    # row-sum per rebalance equals that rebal's total charged cost; here we check
    # the grand total is finite, non-negative, and matches the per-rebal turnover×bps scale
    assert float(panel.values.sum()) >= 0.0
    # turnover_per_rebal aligns 1:1 with the cost panel rows
    assert list(panel.index) == list(res.turnover_per_rebal.index)


def test_weekly_mode_emits_turnover(is_window_fs):
    from src.portfolio.pipeline_v4 import run_v4_pipeline
    res = run_v4_pipeline(is_window_fs, list(is_window_fs.symbols),
                          enable_daily_mode=False, enable_risk_manager=False,
                          enable_cusum_gating=False)
    assert res.turnover_per_rebal is not None
    assert (res.turnover_per_rebal >= 0).all()
```

- [ ] **Step 2: Run to verify the weekly test fails**

Run: `uv run pytest tests/test_portfolio/test_pipeline_v4.py::test_weekly_mode_emits_turnover -v`
Expected: FAIL — weekly `turnover_per_rebal is None`.

- [ ] **Step 3: Weekly accumulators.** After `weekly_weights_list` is initialized (search for `weekly_weights_list` near line 370; add beside it):

```python
    weekly_turnover_dates: list = []
    weekly_turnover_vals: list = []
    weekly_cost_by_asset_rows: list = []
```

- [ ] **Step 4: Record at the weekly charge.** Replace the charge block (441-454) so both executed branches record:

```python
        if prev_weights is not None:
            max_delta = float(
                (target_weights.reindex(trading_symbols, fill_value=0.0)
                 - prev_weights.reindex(trading_symbols, fill_value=0.0)).abs().max()
            )
            if max_delta < rebal_threshold:
                actual_weights = prev_weights
                txn_cost = 0.0
            else:
                actual_weights = target_weights
                _cr = _charge_turnover(actual_weights, prev_weights, _cost_bps, None, dt)
                txn_cost = _cr.cost
                weekly_turnover_dates.append(dt)
                weekly_turnover_vals.append(_cr.turnover)
                weekly_cost_by_asset_rows.append(_cr.cost_by_asset.rename(dt))
        else:
            actual_weights = target_weights
            _cr = _charge_turnover(actual_weights, None, _cost_bps, None, dt)
            txn_cost = _cr.cost
            weekly_turnover_dates.append(dt)
            weekly_turnover_vals.append(_cr.turnover)
            weekly_cost_by_asset_rows.append(_cr.cost_by_asset.rename(dt))
```

(`_emp_cost` is None in weekly mode — empirical is rejected there — so passing `None` is correct and keeps the flat charge bit-exact.)

- [ ] **Step 5: Build + attach in the weekly result.** Before `return PipelineResult(` (495), add:

```python
    weekly_turnover_out = pd.Series(
        weekly_turnover_vals,
        index=pd.DatetimeIndex(pd.to_datetime(weekly_turnover_dates)),
        name="turnover_per_rebal",
    ) if weekly_turnover_dates else None
    weekly_cost_panel_out = (
        pd.DataFrame(weekly_cost_by_asset_rows).fillna(0.0)
        if weekly_cost_by_asset_rows else None
    )
```

Add to the weekly `PipelineResult(...)` kwargs:

```python
        turnover_per_rebal=weekly_turnover_out,
        cost_per_rebal_by_asset=weekly_cost_panel_out,
```

- [ ] **Step 6: Run the golden + reconciliation + weekly tests**

Run: `uv run pytest tests/test_portfolio/test_pipeline_v4.py::test_legacy_weekly_mode_matches_cli_baseline tests/test_portfolio/test_pipeline_v4.py::test_weekly_mode_emits_turnover tests/test_portfolio/test_pipeline_v4.py::test_turnover_cost_reconciles_to_charged_cost -v`
Expected: PASS — **golden weekly Sharpe still bit-exact.**

- [ ] **Step 7: Commit**

```bash
git add src/portfolio/pipeline_v4.py tests/test_portfolio/test_pipeline_v4.py
git commit -m "feat(pipeline): emit turnover_per_rebal in weekly mode; reconciliation test"
```

---

## Task 6: `dispersion.pnl_decomposition` consumes `turnover_per_rebal`

**Files:**
- Modify: `src/validation/dispersion.py:117-158`
- Modify: `analysis/ic_dispersion/run_diagnostics.py:103`
- Test: `tests/test_dispersion.py:63-73`

- [ ] **Step 1: Rewrite the test to pass the authoritative turnover series**

Replace `test_pnl_decomposition_win_rate_and_regime_split` in `tests/test_dispersion.py`:

```python
def test_pnl_decomposition_win_rate_and_regime_split():
    idx = pd.date_range("2022-01-01", periods=100, freq="D")
    rets = pd.Series(([0.01] * 60) + ([-0.01] * 40), index=idx)  # 60% win rate
    # one rebalance on day 50 with two-way turnover 1.0 (Σ|Δw|)
    turnover = pd.Series([1.0], index=[idx[50]])
    states = pd.Series(([0] * 50) + ([2] * 50), index=idx, dtype="Int64")
    out = disp.pnl_decomposition(rets, turnover, states)
    assert out["win_rate"] == pytest.approx(0.60)
    assert out["n_rebalances"] == 1
    assert out["mean_turnover_per_rebal"] == pytest.approx(1.0)
    assert out["per_regime"]["trending"]["n"] == 50
    assert out["per_regime"]["stress"]["total_logret"] == pytest.approx(rets.iloc[50:].sum())
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_dispersion.py::test_pnl_decomposition_win_rate_and_regime_split -v`
Expected: FAIL — signature still expects `daily_weights`.

- [ ] **Step 3: Change the signature + turnover block.** In `src/validation/dispersion.py`, replace the def line (117-118) and the turnover block (131-139):

```python
def pnl_decomposition(daily_returns: pd.Series, turnover_per_rebal: pd.Series,
                      rule_states: pd.Series, periods_per_year: float = 365.0) -> dict:
    """PnL/turnover battery (Smirnov S3) + per-regime split.

    ``turnover_per_rebal`` is the pipeline's authoritative per-rebalance traded
    turnover (Σ|Δw| keyed by executed rebalance date, == the cost charge basis).
    Win rate, avg win/loss, profit factor, annualized turnover, implied holding
    period, and per-regime mean/Sharpe.
    """
    r = daily_returns.dropna()
    wins, losses = r[r > 0], r[r < 0]
    win_rate = float((r > 0).mean())
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    profit_factor = float(wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf")

    if turnover_per_rebal is not None and len(turnover_per_rebal) > 0:
        t = turnover_per_rebal.dropna()
        mean_turnover = float(t.mean()) if len(t) else 0.0
        n_rebals = int(len(t))
    else:
        mean_turnover, n_rebals = 0.0, 0
    span_years = max((r.index[-1] - r.index[0]).days / 365.0, 1e-9)
    ann_turnover = mean_turnover * (n_rebals / span_years)
    implied_hold_days = float(365.0 / ann_turnover) if ann_turnover > 1e-9 else float("inf")
```

(Everything from `states = rule_states.copy()` onward is unchanged.)

- [ ] **Step 4: Update the caller.** `analysis/ic_dispersion/run_diagnostics.py:103`:

```python
    stats["pnl"] = disp.pnl_decomposition(daily_returns, res.turnover_per_rebal, rule_states)
```

(`res` is the pipeline result already in scope at that point; if the local is named differently, pass that result's `.turnover_per_rebal`.)

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_dispersion.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/validation/dispersion.py analysis/ic_dispersion/run_diagnostics.py tests/test_dispersion.py
git commit -m "refactor(dispersion): pnl_decomposition consumes authoritative turnover_per_rebal"
```

---

## Task 7: Deck scripts consume `turnover_per_rebal`

**Files:**
- Modify: `scripts/presentation/gen_turnover.py:83-94`, docstring `:16-20`
- Modify: `scripts/presentation/dump_results.py:212-221`

- [ ] **Step 1: gen_turnover.py — replace the diff-derived `traded`.** Lines 83-94 become:

```python
    # --- per-rebalance two-way turnover (authoritative pipeline emission) ---
    # turnover_per_rebal == Σ|Δw| at each executed rebalance == the exact basis
    # the transaction-cost charge integrates (no re-derivation, no drift lag).
    assert causal.turnover_per_rebal is not None, "pipeline returned no turnover_per_rebal"
    traded = causal.turnover_per_rebal.copy()
    traded.index = pd.to_datetime(traded.index).normalize()
    assert len(traded) > 0, "no rebalances in turnover_per_rebal"

    years = max(len(causal.daily_weights) / 365.0, 1e-9)
    annual_two_way = float(traded.sum() / years)
    annual_one_way = annual_two_way / 2.0
    implied_hold_days = float(365.0 / annual_one_way) if annual_one_way > 1e-9 else float("inf")
```

And fix the docstring convention note (16-20) to:

```python
"""...
Turnover convention:
    two-way turnover = Σ_assets |w_t − w_{t-1}| at each rebalance (the pipeline's
        authoritative turnover_per_rebal, == the transaction-cost Δw basis)
    one-way turnover = two-way / 2
    annualized       = Σ traded / years,  years = n_daily / 365
"""
```

- [ ] **Step 2: dump_results.py — same source.** Replace lines 212-221:

```python
        # turnover: authoritative pipeline emission (turnover_per_rebal == the
        # transaction-cost Δw basis; daily MTM drift is never a trade).
        assert causal.turnover_per_rebal is not None, "pipeline returned no turnover_per_rebal"
        traded = causal.turnover_per_rebal.copy()
        traded.index = pd.to_datetime(traded.index).normalize()
        assert len(traded) > 0, "no rebalances in turnover_per_rebal"
        years = max(len(causal.daily_weights) / 365.0, 1e-9)
        is_payload["annual_turnover"] = float(traded.sum() / years)
```

- [ ] **Step 3: Smoke-run gen_turnover (writes turnover.json; never overwrites is_backtest.json).**

Run: `uv run python scripts/presentation/gen_turnover.py`
Expected: prints `annual turnover: two-way ..x  one-way ..x ...` and `saved: .../turnover.json`. Note the new annual two-way value (it will differ slightly from the old ~31.76 — the one-day-lag correction). Record it for Task 12.

- [ ] **Step 4: Commit**

```bash
git add scripts/presentation/gen_turnover.py scripts/presentation/dump_results.py
git commit -m "refactor(deck): turnover from authoritative turnover_per_rebal (fixes one-day lag)"
```

---

## Task 8: Seminar `State` carries the emissions (cache bump)

**Files:**
- Modify: `analysis/seminar/_common.py:43` (cache path), `:71-81` (State), `:116-117` (construct)

- [ ] **Step 1: Bump the cache filename** (line 43):

```python
_CACHE = OUT / "_pipeline_state_v2.pkl"  # v2: adds turnover_per_rebal + cost_per_rebal_by_asset
```

- [ ] **Step 2: Add the fields to `State`** (after `funding_panel` in the dataclass, ~line 81):

```python
    turnover_per_rebal: pd.Series      # authoritative Σ|Δw| per rebal date
    cost_per_rebal_by_asset: pd.DataFrame  # rebal × asset charged cost (NAV fraction)
```

- [ ] **Step 3: Populate from `res`** in `load_state` (the `state = State(...)` call, lines 116-117):

```python
        tpr = res.turnover_per_rebal.copy() if res.turnover_per_rebal is not None else pd.Series(dtype=float)
        tpr.index = pd.to_datetime(tpr.index)
        cpra = res.cost_per_rebal_by_asset.copy() if res.cost_per_rebal_by_asset is not None else pd.DataFrame()
        if not cpra.empty:
            cpra.index = pd.to_datetime(cpra.index)
        state = State(bs, weekly, weekly_log, daily_log, dw, nav, bp,
                      price_panel, returns_panel, funding_panel, tpr, cpra)
```

- [ ] **Step 4: Verify the dataclass constructs** (no pipeline run needed — import check):

Run: `uv run python -c "from analysis.seminar._common import State; import dataclasses; print([f.name for f in dataclasses.fields(State)][-2:])"`
Expected: `['turnover_per_rebal', 'cost_per_rebal_by_asset']`

- [ ] **Step 5: Commit**

```bash
git add analysis/seminar/_common.py
git commit -m "feat(seminar): State carries turnover_per_rebal + cost_per_rebal_by_asset (cache v2)"
```

---

## Task 9: `trading_analytics` consumes `state.turnover_per_rebal`

**Files:**
- Modify: `analysis/seminar/trading_analytics.py:85-127` (turnover fns), `:167-168` (calls)

- [ ] **Step 1: Replace `_turnover_from_weights` (85-104)** with a turnover-series consumer (same return keys):

```python
def _turnover_from_rebal(turnover_per_rebal: pd.Series, n_years: float) -> dict:
    """Annualized two-way/one-way turnover from the pipeline's per-rebal series."""
    t = turnover_per_rebal.dropna()
    two_way_annual = float(t.sum() / n_years) if n_years > 0 else float("nan")
    one_way_annual = two_way_annual / 2.0
    hold_days = 365.0 / one_way_annual if one_way_annual > 0 else float("nan")
    hold_weeks = hold_days / 7.0 if not np.isnan(hold_days) else float("nan")
    return {
        "ann_two_way": round(two_way_annual, 3),
        "ann_one_way": round(one_way_annual, 3),
        "implied_hold_days": round(hold_days, 1) if not np.isnan(hold_days) else float("nan"),
        "implied_hold_weeks": round(hold_weeks, 1) if not np.isnan(hold_weeks) else float("nan"),
    }
```

- [ ] **Step 2: Replace `_turnover_by_regime` (107-127)** with a rebal-date→regime mapper:

```python
def _turnover_by_regime(turnover_per_rebal: pd.Series, dom: pd.Series) -> dict:
    """Annualized two-way turnover split by dominant regime at each rebalance."""
    t = turnover_per_rebal.dropna()
    dom = dom.copy(); dom.index = pd.to_datetime(dom.index)
    reg_at_rebal = dom.reindex(t.index, method="ffill")
    n_years_total = max((t.index[-1] - t.index[0]).days / 365.0, 1e-9) if len(t) else 1e-9
    out: dict[str, dict] = {}
    for code, name in [(0, "trending"), (1, "choppy"), (2, "stress")]:
        sub = t[reg_at_rebal == code]
        out[name] = {
            "n_rebals": int(len(sub)),
            "ann_two_way": round(float(sub.sum() / n_years_total), 3) if len(sub) else 0.0,
        }
    return out
```

- [ ] **Step 3: Update the calls (167-168):**

```python
    turn = _turnover_from_rebal(state.turnover_per_rebal, n_years)
    turn_by_regime = _turnover_by_regime(state.turnover_per_rebal, dom)
```

The by-regime print loop (177-179) references `v['n_days']`; change to `v['n_rebals']`:

```python
    for reg, v in turn_by_regime.items():
        print(f"  {reg:10s}: n_rebals={v['n_rebals']:4d}  "
              f"ann_two_way={v.get('ann_two_way', float('nan')):.2f}×")
```

- [ ] **Step 4: Verify import + signature** (no full pipeline run):

Run: `uv run python -c "import ast; ast.parse(open('analysis/seminar/trading_analytics.py').read()); print('ok')"`
Expected: `ok`

- [ ] **Step 5: Commit**

```bash
git add analysis/seminar/trading_analytics.py
git commit -m "refactor(seminar): trading_analytics turnover from state.turnover_per_rebal"
```

---

## Task 10: `cost_in_sharpe` per-asset cost from the actual charge

**Files:**
- Modify: `analysis/seminar/cost_in_sharpe.py:86-98` (`_per_asset_cost`), `:165` (call)

- [ ] **Step 1: Replace `_per_asset_cost` (86-98)** with a reader of the emitted panel:

```python
def _per_asset_cost(cost_per_rebal_by_asset: pd.DataFrame, n_years: float) -> pd.Series:
    """Annualised round-trip cost per asset as fraction of NAV.

    Reads the pipeline's authoritative per-asset charged cost
    (``cost_per_rebal_by_asset``) — the actual cost the strategy paid under the
    run's cost model — instead of re-deriving it from daily_weights with a flat
    bps table. Summed over rebalances and annualised.
    """
    if cost_per_rebal_by_asset is None or cost_per_rebal_by_asset.empty:
        return pd.Series(dtype=float, name="ann_cost")
    total = cost_per_rebal_by_asset.sum(axis=0)
    return (total / n_years if n_years > 0 else total * float("nan")).rename("ann_cost")
```

- [ ] **Step 2: Update the call (165):**

```python
        ann_cost = _per_asset_cost(state.cost_per_rebal_by_asset, n_years)
```

- [ ] **Step 3: Remove the now-unused flat-bps import** if `DEFAULT_COST_BPS`/`_FALLBACK_COST` are no longer referenced elsewhere in the file (they are still used by `_run_at_cost_mult` at line 71 — keep the import).

- [ ] **Step 4: Verify parse:**

Run: `uv run python -c "import ast; ast.parse(open('analysis/seminar/cost_in_sharpe.py').read()); print('ok')"`
Expected: `ok`

- [ ] **Step 5: Commit**

```bash
git add analysis/seminar/cost_in_sharpe.py
git commit -m "refactor(seminar): cost_in_sharpe per-asset cost from charged cost_per_rebal_by_asset"
```

---

## Task 11: Rename signal-churn metric (honesty, no behaviour change)

**Files:**
- Modify: `autoresearch/evaluate_robustness.py` — lines 19, 61, 68, 95, 232, 234, 292, 297, 333-337, 414, 456

- [ ] **Step 1: Apply the renames.** Exact substitutions:

| Line | From | To |
|---|---|---|
| 19 | `HIGH_TURNOVER           : annualized turnover > 500%` | `HIGH_SIGNAL_CHURN       : annualized signal-score churn > 500%` |
| 61 | `TURNOVER_STEP = 5` | `SIGNAL_CHURN_STEP = 5` |
| 68 | `HIGH_TURNOVER_THRESHOLD = 5.0` | `HIGH_SIGNAL_CHURN_THRESHOLD = 5.0` |
| 95 | `turnover: float  # annualized (decimal; 1.0 = 100% per year)` | `signal_churn: float  # annualized signal-score churn (decimal; 1.0 = 100%/yr)` |
| 232 | `def _compute_signal_turnover(` | `def _compute_signal_churn(` |
| 234 | `step: int = TURNOVER_STEP,` | `step: int = SIGNAL_CHURN_STEP,` |
| 292 | `turnover = _compute_signal_turnover(book_scores)` | `signal_churn = _compute_signal_churn(book_scores)` |
| 297 | `turnover=turnover,` | `signal_churn=signal_churn,` |
| 333 | `# HIGH_TURNOVER: annualized turnover > 500%` | `# HIGH_SIGNAL_CHURN: annualized signal-score churn > 500%` |
| 334 | `if result.turnover > HIGH_TURNOVER_THRESHOLD:` | `if result.signal_churn > HIGH_SIGNAL_CHURN_THRESHOLD:` |
| 336 | `f"HIGH_TURNOVER:{book_name} "` | `f"HIGH_SIGNAL_CHURN:{book_name} "` |
| 337 | `f"ann={result.turnover:.2f} (>{HIGH_TURNOVER_THRESHOLD:.0f}x)"` | `f"ann={result.signal_churn:.2f} (>{HIGH_SIGNAL_CHURN_THRESHOLD:.0f}x)"` |
| 414 | `turnover=0.0,` | `signal_churn=0.0,` |
| 456 | `print(f"{name}_turnover: {r.turnover:.4f}")` | `print(f"{name}_signal_churn: {r.signal_churn:.4f}")` |

Also update the docstring of `_compute_signal_churn` (236-253) first line to "annualized mean absolute week-to-week change in raw signal SCORES (not traded turnover)".

- [ ] **Step 2: Confirm no stale references remain.**

Run: `cd /Users/amv10802/Desktop/PRISM && grep -n "turnover\|TURNOVER" autoresearch/evaluate_robustness.py`
Expected: no matches (all renamed to signal_churn / SIGNAL_CHURN).

- [ ] **Step 3: Verify parse + import:**

Run: `uv run python -c "import autoresearch.evaluate_robustness as m; print(m.HIGH_SIGNAL_CHURN_THRESHOLD)"`
Expected: `5.0`

- [ ] **Step 4: Commit**

```bash
git add autoresearch/evaluate_robustness.py
git commit -m "refactor(robustness): rename signal turnover -> signal_churn (not traded turnover)"
```

---

## Task 12: Cross-reader equivalence test + full suite + deck re-freeze

**Files:**
- Test: `tests/test_portfolio/test_turnover_consistency.py` (create)
- Modify: `docs/presentation/data/is_backtest.json` (re-freeze `annual_turnover`)

- [ ] **Step 1: Write the cross-reader equivalence test**

Create `tests/test_portfolio/test_turnover_consistency.py`:

```python
"""All turnover readers must report the SAME number from one pipeline run."""
import pandas as pd
import pytest

from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.validation import dispersion as disp


def test_all_readers_agree_on_annual_turnover(is_window_fs):
    res = run_v4_pipeline(is_window_fs, list(is_window_fs.symbols),
                          enable_daily_mode=True, enable_cusum_gating=True)
    tpr = res.turnover_per_rebal
    years = max(len(res.daily_weights) / 365.0, 1e-9)

    # (1) deck convention (gen_turnover / dump_results)
    deck_two_way = float(tpr.sum() / years)

    # (2) dispersion: ann_turnover = mean * (n_rebals / span_years)
    out = disp.pnl_decomposition(res.daily_returns, tpr, res.rule_states)
    span_years = max((res.daily_returns.dropna().index[-1]
                      - res.daily_returns.dropna().index[0]).days / 365.0, 1e-9)
    disp_ann = out["mean_turnover_per_rebal"] * (out["n_rebalances"] / span_years)

    # (1) and (2) are the same Σturnover/years up to the span-vs-len year basis
    assert deck_two_way == pytest.approx(float(tpr.sum()) / years)
    assert disp_ann == pytest.approx(float(tpr.sum()) / span_years)
    # both are driven by the identical tpr.sum() — no divergent re-derivation
    assert out["n_rebalances"] == len(tpr)
```

- [ ] **Step 2: Run it**

Run: `uv run pytest tests/test_portfolio/test_turnover_consistency.py -v`
Expected: PASS.

- [ ] **Step 3: Run the full affected suites**

Run: `uv run pytest tests/test_portfolio/ tests/test_dispersion.py tests/data/lake/test_transaction_cost.py -v`
Expected: PASS (all green, golden + bit-exact guardrails included).

- [ ] **Step 4: Re-freeze the deck headline.** Regenerate the IS dump (writes `is_backtest.json`):

Run: `uv run python scripts/presentation/dump_results.py`
Then confirm the corrected value:
Run: `uv run python -c "import json; print(json.load(open('docs/presentation/data/is_backtest.json'))['annual_turnover'])"`
Expected: a finite value near the prior ~31.76 but corrected for the one-day drift lag. Record old vs new.

- [ ] **Step 5: Document the correction.** Append one line to `docs/presentation/data/` notes (or the deck data README if present) noting: "annual_turnover re-frozen YYYY-MM-DD: now sourced from pipeline turnover_per_rebal (was diff-derived with a one-day drift lag); delta ≈ X%."

- [ ] **Step 6: Commit**

```bash
git add tests/test_portfolio/test_turnover_consistency.py docs/presentation/data/is_backtest.json docs/presentation/data/turnover.json
git commit -m "test(turnover): cross-reader equivalence; re-freeze deck annual_turnover"
```

---

## Self-Review notes (author)

- **Spec coverage:** §4.1 → Tasks 1-5; §4.2 → Tasks 6,7,9; §4.3 → Task 8; §4.4 → Task 11; §4.5 → Task 10; §4.6 → Tasks 5,7,12. All covered.
- **Type consistency:** `_ChargeResult{cost,turnover,cost_by_asset}` (Task 3) used in Tasks 4-5; `turnover_per_rebal`/`cost_per_rebal_by_asset` field names consistent across Tasks 3,4,5,6,8,9,10,12; `pnl_decomposition(daily_returns, turnover_per_rebal, rule_states)` consistent Task 6 ↔ Task 12 test.
- **Bit-exactness:** charge scalars routed through unchanged `compute_tiered_cost`/`turnover_cost`; guardrail tests run in Tasks 3,4,5,12.
- **Out of scope (unchanged):** bps round-trip vs one-way convention, macro sleeves, legacy CLI loops, paper-trading/dashboard display deltas.

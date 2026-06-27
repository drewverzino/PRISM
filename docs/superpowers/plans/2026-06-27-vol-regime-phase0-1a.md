# Vol/Regime Upgrade — Phase 0 + Phase 1a Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a 5-minute realized-vol accessor and a `vol_estimator` flag, swap the v4 daily-mode sizing denominator from Parkinson to realized vol behind that flag, and gate the swap through the true backtest sim (WFCV net-of-cost @ $10MM) vs the Cell-C incumbent.

**Architecture:** A new `FeatureStore.realized_vol()` reads the precomputed `realized_vol` table (5m RV), rescaled to Parkinson's 252-day annualization so the swap is leverage-neutral, with a Parkinson fallback for gaps. A single `vol_estimator` kwarg threads through `run_v4_pipeline → _run_daily_mode` and selects the estimator at the one place the per-asset sizing-vol dict is built (`pipeline_v4.py:967`); both the sizing denominator and the RiskManager stop-loss vol consume that dict, so the swap is consistent. Default `"parkinson"` is bit-exact with today. Validation reuses the existing `run_cost_revalidation.py` battery (the WFCV gate is the trust anchor).

**Tech Stack:** Python 3.11, pandas/numpy, pytest, uv, DuckDB/SQLite (`DataStore`), the v4 pipeline (`run_v4_pipeline`).

**Spec:** [`2026-06-27-vol-regime-upgrade-design.md`](../specs/2026-06-27-vol-regime-upgrade-design.md) — this plan implements §5 (realized-vol half) + §6.1 (variant 1a) + §4 (validation).

---

## Scope & deferrals

**In scope:** `FeatureStore.realized_vol()`/`realized_vol_panel()`; the `vol_estimator: "parkinson"|"realized"` flag; the daily-mode chokepoint swap; golden bit-exactness; the 1a validation cell + run + interpretation; the stale-CLAUDE.md doc fix.

**Deferred to later plans (noted so nothing is silently dropped):**
- **HAR-RV forecaster + `vol_estimator="har"`** → Phase 1b plan.
- **RV/microstructure HMM emissions** → Phase 2 plan.
- **The silent `0.5`-vol fallback** ([`pipeline_v4.py:1118,1259`](../../../src/portfolio/pipeline_v4.py:1118)): the spec proposed "log-and-skip," but the in-code comment shows the `0.5` is **load-bearing for weekly/daily golden bit-exactness** (it only fires when `dt` is entirely outside a symbol's data range — true warm-up). `realized_vol()`'s internal Parkinson fallback already prevents a silent *wrong* substitution for the realized estimator. Changing the `0.5` itself risks the golden test for no measurement benefit, so it is **deferred** and flagged to the user rather than done here.

**Resolved during planning:** `run_v4_pipeline`'s defaults already equal `combined_e2_bv26` (base_vol_target=0.26, `enable_daily_mode=True`, `enable_cusum_gating=True`, `regime_conditional_cusum=S30_REGIME_CUSUM`, `enable_risk_manager=False`), so the `run_cost_revalidation.py` cells (which pass only cost kwargs) already run the true-sim config. Spec open-question #1 closed.

---

## File Structure

- **Modify** `src/data/features.py` — add `realized_vol()` + `realized_vol_panel()` (mirror `parkinson_vol`/`parkinson_vol_panel`).
- **Modify** `src/portfolio/pipeline_v4.py` — add `vol_estimator` to `run_v4_pipeline` (validate + pass through) and `_run_daily_mode` (param + estimator selection at the sizing-vol chokepoint; rename `parkinson_21d_series` → `sizing_vol_series`).
- **Modify** `scripts/run_cost_revalidation.py` — add the `C_realized` cell.
- **Modify** `CLAUDE.md` — fix the 3 stale/phantom command lines.
- **Test** `tests/test_features.py` — realized_vol unit tests.
- **Test** `tests/test_portfolio/test_pipeline_v4.py` — flag validation + (opt-in) realized-path integration.

---

### Task 1: `FeatureStore.realized_vol()` + `realized_vol_panel()`

**Files:**
- Modify: `src/data/features.py` (add methods after `parkinson_vol_panel`, ~line 637)
- Test: `tests/test_features.py`

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_features.py` (the `store` fixture already seeds BTC/ETH `ohlcv_spot`; we add `realized_vol` rows for BTC only so the ETH path exercises the Parkinson fallback):

```python
def test_realized_vol_rescales_365_to_252(store):
    """rv_5m is stored on the 365-day clock; the accessor rescales to 252."""
    dates = pd.date_range("2024-01-01", periods=60, freq="D").strftime("%Y-%m-%d").tolist()
    rv_df = pd.DataFrame({
        "symbol": "BTC", "date": dates,
        "rv_5m": np.full(60, 0.80),      # 80% annualized on the 365 clock
        "n_bars": 288, "source": "binance_global",
    })
    store.upsert("realized_vol", rv_df)
    fs = FeatureStore(store, ["BTC", "ETH"], "2024-01-01", "2024-03-01")
    rv = fs.realized_vol("BTC", 21).dropna()
    assert np.isclose(rv.iloc[-1], 0.80 * np.sqrt(252.0 / 365.0), atol=1e-9)


def test_realized_vol_falls_back_to_parkinson_when_missing(store):
    """No realized_vol rows for ETH -> identical to parkinson_vol."""
    fs = FeatureStore(store, ["BTC", "ETH"], "2024-01-01", "2024-03-01")
    rv = fs.realized_vol("ETH", 21)
    pk = fs.parkinson_vol("ETH", 21)
    pd.testing.assert_series_equal(rv, pk, check_names=False)


def test_realized_vol_rejects_nondefault_window(store):
    fs = FeatureStore(store, ["BTC"], "2024-01-01", "2024-03-01")
    with pytest.raises(NotImplementedError):
        fs.realized_vol("BTC", 30)


def test_realized_vol_panel_shape(store):
    fs = FeatureStore(store, ["BTC", "ETH"], "2024-01-01", "2024-03-01")
    panel = fs.realized_vol_panel(21)
    assert list(panel.columns) == ["BTC", "ETH"]
    assert len(panel) > 0
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_features.py -q -k realized_vol`
Expected: FAIL with `AttributeError: 'FeatureStore' object has no attribute 'realized_vol'`.

- [ ] **Step 3: Implement the accessors**

In `src/data/features.py`, add after `parkinson_vol_panel` (~line 637):

```python
    def realized_vol(self, symbol: str, window: int = 21) -> pd.Series:
        """Annualized 5-minute realized volatility for *symbol*, on the 252 clock.

        Reads the precomputed ``realized_vol`` table (``rv_5m`` =
        ``sqrt(mean(daily realized variance, 21d) * 365)``; Andersen-Bollerslev RV
        from 5-minute log returns — see ``src/data/lake/refine.py``). The stored
        value is annualized on the 365-day crypto clock; this accessor rescales by
        ``sqrt(252/365)`` so it is a drop-in, leverage-neutral replacement for
        ``parkinson_vol`` (which annualizes on 252). Where ``rv_5m`` is missing for
        a ``(symbol, date)``, falls back to Parkinson vol so the series has no extra
        gaps beyond Parkinson's own warm-up.

        Only ``window == 21`` is supported: ``rv_5m`` is already a 21-day rolling
        annualized vol; other windows would require re-rolling the raw daily
        variance, which is not stored. Fail fast rather than silently return 21d.
        """
        if window != 21:
            raise NotImplementedError(
                "realized_vol supports window=21 only (the precomputed rv_5m series); "
                f"got window={window}. Extend src/data/lake/refine.py for other windows."
            )
        key = f"realized_vol_{symbol}_{window}"
        if key not in self._cache:
            pk = self.parkinson_vol(symbol, window)  # fallback + warm-up semantics
            df = self._store.query(
                "realized_vol", symbol=symbol, start=self._start, end=self._end
            )
            if df.empty or "rv_5m" not in df.columns:
                out = pk
            else:
                rv = df["rv_5m"].astype(float) * np.sqrt(252.0 / 365.0)
                out = rv.combine_first(pk)  # rv where present, parkinson where gapped
            self._cache[key] = out.rename("realized_vol")
        return self._cache[key]  # type: ignore[return-value]

    def realized_vol_panel(self, window: int = 21) -> pd.DataFrame:
        """Wide realized-vol DataFrame: rows=dates, columns=symbols.

        Mirrors ``parkinson_vol_panel``; cached per window. Parkinson fallback
        inside ``realized_vol`` needs OHLCV, so pre-warm it.
        """
        key = f"_realized_vol_panel_{window}"
        if key not in self._cache:
            self._bulk_load_ohlcv()
            self._cache[key] = pd.DataFrame(
                {sym: self.realized_vol(sym, window) for sym in self._symbols}
            )
        return self._cache[key]  # type: ignore[return-value]
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_features.py -q -k realized_vol`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/data/features.py tests/test_features.py
git commit -m "feat(features): realized_vol accessor (5m RV, 252-rescaled, parkinson fallback)"
```

---

### Task 2: `vol_estimator` flag → daily-mode sizing chokepoint

**Files:**
- Modify: `src/portfolio/pipeline_v4.py` (signature ~110-160 + dispatch ~198-227; `_run_daily_mode` signature ~734-765; chokepoint ~967-969; consumers ~1117, ~1258)
- Test: `tests/test_portfolio/test_pipeline_v4.py`

- [ ] **Step 1: Write the failing validation test**

Add to `tests/test_portfolio/test_pipeline_v4.py` (no DB needed — validation happens before any data access):

```python
def test_vol_estimator_rejects_invalid_value(tmp_path):
    """vol_estimator must be 'parkinson' or 'realized'."""
    from src.data.store import DataStore
    from src.data.features import FeatureStore
    from src.portfolio.pipeline_v4 import run_v4_pipeline
    fs = FeatureStore(DataStore(":memory:"), ["BTC"], "2024-01-01", "2024-02-01")
    with pytest.raises(ValueError, match="vol_estimator"):
        run_v4_pipeline(fs, ["BTC"], vol_estimator="bogus")


def test_vol_estimator_realized_requires_daily_mode():
    from src.data.store import DataStore
    from src.data.features import FeatureStore
    from src.portfolio.pipeline_v4 import run_v4_pipeline
    fs = FeatureStore(DataStore(":memory:"), ["BTC"], "2024-01-01", "2024-02-01")
    with pytest.raises(ValueError, match="daily mode"):
        run_v4_pipeline(fs, ["BTC"], vol_estimator="realized", enable_daily_mode=False)
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest tests/test_portfolio/test_pipeline_v4.py -q -k vol_estimator`
Expected: FAIL with `TypeError: run_v4_pipeline() got an unexpected keyword argument 'vol_estimator'`.

- [ ] **Step 3a: Add the param + validation to `run_v4_pipeline`**

In `src/portfolio/pipeline_v4.py`, add to the `run_v4_pipeline` signature (after `base_vol_target`, ~line 122):

```python
    vol_estimator: str = "parkinson",   # "parkinson" (default, bit-exact) | "realized"
    #   Selects the per-asset SIZING vol estimator only (denominator of vol targeting +
    #   RiskManager stop-loss). "realized" uses the 5m realized-vol table (252-rescaled).
    #   Conviction / HMM / rule-based / book signals stay on Parkinson (Phase-1 scope).
```

Add validation next to the `cost_model` checks (~line 190):

```python
    if vol_estimator not in ("parkinson", "realized"):
        raise ValueError(
            f"vol_estimator must be 'parkinson' or 'realized', got {vol_estimator!r}"
        )
    if vol_estimator == "realized" and not enable_daily_mode:
        raise ValueError(
            "vol_estimator='realized' is supported in daily mode only "
            "(enable_daily_mode=True); weekly mode stays on Parkinson/golden."
        )
```

In the `_run_daily_mode(...)` call (~line 198-227), pass it through (add near `base_vol_target=base_vol_target,`):

```python
            vol_estimator=vol_estimator,
```

- [ ] **Step 3b: Add the param to `_run_daily_mode` and select the estimator**

In `_run_daily_mode` signature (~line 746, after `base_vol_target: float,`) add:

```python
    vol_estimator: str = "parkinson",
```

Replace the chokepoint at ~line 967-969:

```python
    parkinson_21d_series: dict[str, pd.Series] = {
        sym: fs.parkinson_vol(sym, 21) for sym in trading_symbols
    }
```

with:

```python
    # Per-asset SIZING vol, selected by vol_estimator at this single chokepoint.
    # Both vol_t (sizing denominator) and the RiskManager stop-loss vol below
    # consume this dict, so the swap is consistent. Per-symbol series (NOT a
    # DataFrame) preserves the ragged-index / dt-membership semantics the 0.5
    # fallback below relies on.
    if vol_estimator == "realized":
        sizing_vol_series: dict[str, pd.Series] = {
            sym: fs.realized_vol(sym, 21) for sym in trading_symbols
        }
    else:  # "parkinson" — default, bit-exact with pre-flag behavior
        sizing_vol_series = {
            sym: fs.parkinson_vol(sym, 21) for sym in trading_symbols
        }
```

Rename the two consumers within `_run_daily_mode` (only these two references):
- ~line 1117: `parkinson_21d_series[sym]` → `sizing_vol_series[sym]`
- ~line 1258: `parkinson_21d_series[sym]` → `sizing_vol_series[sym]`

(Use a scoped find/replace of `parkinson_21d_series` → `sizing_vol_series` inside `_run_daily_mode`; there are exactly 3 occurrences — the definition and the two reads.)

- [ ] **Step 4: Run the validation tests to verify they pass**

Run: `uv run pytest tests/test_portfolio/test_pipeline_v4.py -q -k vol_estimator`
Expected: PASS (2 tests).

- [ ] **Step 5: Add the (opt-in) realized-path integration test**

This one needs the real `data/prism.db` (wired via the worktree `data/` symlink), so mark it `integration` (deselected by default per `pyproject.toml addopts`). Add to `tests/test_portfolio/test_pipeline_v4.py`:

```python
@pytest.mark.integration
def test_realized_estimator_runs_and_differs_from_parkinson():
    """vol_estimator='realized' runs the true-sim daily mode and shifts results."""
    from src.config import DB_PATH, DEFAULT_SYMBOLS
    from src.data.store import DataStore
    from src.data.features import FeatureStore
    from src.portfolio.pipeline_v4 import run_v4_pipeline
    store = DataStore(str(DB_PATH))
    try:
        fs = FeatureStore(store, DEFAULT_SYMBOLS, "2020-02-01", "2026-06-26")
        base = run_v4_pipeline(fs, DEFAULT_SYMBOLS)                       # parkinson
        rv = run_v4_pipeline(fs, DEFAULT_SYMBOLS, vol_estimator="realized")
    finally:
        store.close()
    assert rv.weekly_returns is not None and not rv.weekly_returns.dropna().empty
    # Same length / index; different values (estimator actually changed sizing).
    assert len(rv.weekly_returns) == len(base.weekly_returns)
    assert not np.allclose(
        rv.weekly_returns.fillna(0).values, base.weekly_returns.fillna(0).values
    )
```

- [ ] **Step 6: Verify golden bit-exactness of the default path + run the opt-in test**

Run (default `"parkinson"` path must be unchanged — run the existing pipeline_v4 suite):
`uv run pytest tests/test_portfolio/test_pipeline_v4.py -q`
Expected: PASS (the previously-passing tests still pass; the 2 golden/shape tests now find `data/prism.db` via the symlink).

Run the opt-in realized test:
`uv run pytest tests/test_portfolio/test_pipeline_v4.py -q -m integration -k realized_estimator`
Expected: PASS (realized runs and differs).

- [ ] **Step 7: Commit**

```bash
git add src/portfolio/pipeline_v4.py tests/test_portfolio/test_pipeline_v4.py
git commit -m "feat(pipeline): vol_estimator flag (parkinson|realized) at daily-mode sizing chokepoint"
```

---

### Task 3: Add the `C_realized` validation cell

**Files:**
- Modify: `scripts/run_cost_revalidation.py` (`CELLS` ~line 57-65; `write_markdown` order ~line 186)

- [ ] **Step 1: Add the cell + report order**

In `scripts/run_cost_revalidation.py`, add to `CELLS` (after `C_new_emp10mm`):

```python
    "C_realized": {
        "db": str(DB_PATH),
        "label": "C+RV: new data, empirical @ $10MM, realized vol",
        "kw": {"cost_model": "empirical", "cost_nav": 10_000_000,
               "participation_cap": 0.10, "vol_estimator": "realized"},
    },
```

In `write_markdown`, extend the order list (~line 186):

```python
    order = ["A_old_flat", "B_new_flat", "C_new_emp10mm", "C_realized"]
```

- [ ] **Step 2: Verify the cell is registered (dry run — no heavy backtest)**

Run: `uv run python scripts/run_cost_revalidation.py --dry-run --cells C_new_emp10mm C_realized`
Expected output includes a line:
`C_realized        C+RV: new data, empirical @ $10MM, realized vol   db_exists=True  kw={'cost_model': 'empirical', 'cost_nav': 10000000, 'participation_cap': 0.1, 'vol_estimator': 'realized'}`

- [ ] **Step 3: Commit**

```bash
git add scripts/run_cost_revalidation.py
git commit -m "test(validation): add C_realized cell (realized-vol estimator @ $10MM)"
```

---

### Task 4: Run the gate and interpret (Phase 1a result)

**Files:**
- Output: `docs/presentation/2026-06-27-vol-realized-revalidation.{md,json}`

> This is a long-running (~40-60 min for 2 cells; each runs IS + WFCV(3 folds, each a full pipeline) + bootstrap 10k + CPCV + regime) **run-and-observe** task, not TDD. It requires the worktree `data/` symlink to the shared `prism.db` + `prism.db.pre_lake_baseline`.

- [ ] **Step 1: Confirm the shared data is reachable**

Run: `uv run python -c "from src.config import DB_PATH; import pathlib; print(DB_PATH, pathlib.Path(DB_PATH).exists(), (DB_PATH.parent/'prism.db.pre_lake_baseline').exists())"`
Expected: both `True`.

- [ ] **Step 2: Run the incumbent-vs-realized battery**

Run:
```bash
uv run python scripts/run_cost_revalidation.py --cells C_new_emp10mm C_realized \
  --out-md docs/presentation/2026-06-27-vol-realized-revalidation.md \
  --out-json docs/presentation/2026-06-27-vol-realized-revalidation.json
```
Expected: completes, writes both files. Capture the `C_new_emp10mm` vs `C_realized` rows.

- [ ] **Step 3: Interpret against the gate (apply the Rule-3 humility checklist)**

Compare `C_realized` vs `C_new_emp10mm` on the **trust anchor** and guards:
- WFCV `wfcv_folds_positive` (still ≥3/3 — and the optional 2025 4th fold if added) and `wfcv_mean_fold_sharpe` (did it rise vs 0.27?).
- `boot_lo` (must not degrade materially below −0.46).
- `regime_positive_cells` (must not drop below 2/4).
- `btc_bh_sharpe` reported, not gated.

Write a short honest verdict in the `.md`: **ship** (WFCV improves, no guard degrades), or **null/kill** (no improvement → realized vol does not move net-of-cost OOS; revert to `"parkinson"` default — which the flag already is). Per Rule 4, report the fold distribution + CI, never a bare IS Sharpe. A null is a valid result.

- [ ] **Step 4: Commit the result**

```bash
git add docs/presentation/2026-06-27-vol-realized-revalidation.md docs/presentation/2026-06-27-vol-realized-revalidation.json
git commit -m "docs(validation): Phase 1a realized-vol gate result (C+RV vs Cell C)"
```

**Optional enhancement (decision #5 — 4th OOS fold):** to add a 2025 fold, pass custom folds. In a scratch run only (do not change `DEFAULT_FOLDS` globally unless adopting), call `run_walk_forward_cv(..., folds=DEFAULT_FOLDS + [("2020-01-01","2024-12-31","2025-01-01","2025-12-31")])`. Report 3-fold (for Cell-C comparability) and 4-fold side by side.

---

### Task 5: Doc hygiene — fix the stale/phantom CLAUDE.md commands

**Files:**
- Modify: `CLAUDE.md` (the "Commands" block — `analysis/full_simulation/run_simulation.py` and `src.paper_trading.{rebalance_engine,position_tracker,mcp_server}` lines)

- [ ] **Step 1: Replace the phantom commands**

Find the `# --- Full simulation ---` block referencing `analysis/full_simulation/run_simulation.py` and replace it to point at the real entry point:

```bash
# --- Full backtest simulation (true day-by-day NAV sim) ---
# The canonical sim is run_v4_pipeline daily-mode (combined_e2_bv26). The seminar
# battery is the read-only consumer; the cost-revalidation battery is the gate.
uv run python scripts/run_cost_revalidation.py --dry-run   # show the validation plan
```

Find the `# --- Paper trading infrastructure (src/paper_trading/) ---` block and replace the three non-existent `python -m src.paper_trading.{rebalance_engine,position_tracker,mcp_server}` lines with the real module list + entry point:

```bash
# --- Paper trading infrastructure (src/paper_trading/) ---
# Real modules: runner.py (rebalance engine), store.py, config.py, monitor.py.
# (No rebalance_engine/position_tracker/mcp_server modules exist.)
uv run python -m src live compute-rebalance --nav 20000   # weekly paper rebalance
uv run python -m src live status
```

- [ ] **Step 2: Verify the referenced commands resolve**

Run: `uv run python scripts/run_cost_revalidation.py --dry-run --cells C_new_emp10mm`
Expected: prints the plan line (no file-not-found).

- [ ] **Step 3: Commit**

```bash
git add CLAUDE.md
git commit -m "docs(CLAUDE): replace phantom full_simulation/paper_trading commands with real entry points"
```

---

## Self-Review

**Spec coverage (§ of the design doc → task):**
- §5.1 `realized_vol()` accessor (252-rescale, fallback) → Task 1. ✔
- §5.4 `vol_estimator` flag threaded to the daily-mode sizing fetch (+ RiskManager consumer) → Task 2. ✔
- §6.1 variant 1a (realized estimate, sizing-only) → Task 2 (mechanism) + Task 4 (gate). ✔
- §4 validation through the true sim (`run_cost_revalidation` battery, WFCV gate, $10MM empirical, Cell-C incumbent) → Tasks 3-4. ✔
- §5.5 doc hygiene → Task 5. ✔
- §5.2 HAR-RV, §5.3 `0.5`-fallback, Phase 2 → **deferred** (documented in Scope & deferrals). ✔ (gap is intentional and flagged)

**Placeholder scan:** none — every code/test step shows real code; every run step shows the exact command + expected output.

**Type/name consistency:** `realized_vol(symbol, window=21)` and `realized_vol_panel(window=21)` used consistently; the chokepoint dict is renamed `parkinson_21d_series → sizing_vol_series` at all 3 sites; `vol_estimator` literal values `"parkinson"|"realized"` consistent across signature, validation, selection, and the validation cell.

**Note for the executor:** the `0.5`-fallback deferral and the spec's "log-and-skip" wording differ — that is intentional (golden bit-exactness); do not "fix" the `0.5` in this plan.

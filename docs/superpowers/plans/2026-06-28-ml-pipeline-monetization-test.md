# ML Forecast Pipeline-Monetization Test + Vol-Scaled Target — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Route the pooled ML OOS forecast through PRISM's real pipeline monetization (vol-targeting + correlation + caps + CUSUM/no-trade-band) plus the idle-cash overlay, add a vol-scaled target, and produce an apples-to-apples net-of-cost comparison matrix vs the production books.

**Architecture:** A new `net_forecast_override` seam in `run_v4_pipeline` lets the ML forecast replace the book-combined forecast (bypassing book-IC curation) while keeping the production constructor, gating, and costs. A new `pipeline_eval` module maps OOS predictions → [−1,+1] forecasts (z-score→tanh), runs the pipeline + idle cash, and computes net metrics. A matrix runner sweeps {linear,gbt}×{raw,vol-scaled target} and the books baseline.

**Tech Stack:** Python, pandas, numpy, scikit-learn, pytest. Reuses `src/portfolio/{pipeline_v4,constructor,costs,idle_cash}.py`, `src/signals/ml/{target,daily_harness/*}.py`.

## Global Constraints

- **Causal alignment:** OOS predictions are walk-forward-causal; vol panel for the target is as-of-t (Parkinson-21d); forecast mapping is per-date; idle-cash rf is ffilled-causal.
- **Bit-exactness:** `net_forecast_override=None` and `target="demeaned"` reproduce current behavior exactly (golden regression tests must still pass).
- **Forecast mapping:** per date, cross-sectional z-score → `tanh`, output in [−1,+1].
- **Eligibility under override:** book-IC curation is BYPASSED; eligibility = per-date forecast availability (`net_forecast.notna()`), `trading_symbols = list(symbols)`.
- **Idle cash:** `idle_cash.add_idle_cash(daily_returns, daily_weights, rf_series=fs.risk_free_rate())` — note arg order (returns first), applied identically to ML and books.
- **Apples-to-apples:** identical OOS sub-window, idle-cash, and cost model for ML and books; metrics restricted to `[first_oos_date, end]`.
- **Crypto annualization:** 365 days.
- **Locked:** no template-weight or book-logic changes; holdout untouched; no live wiring.

---

## File Structure

| File | Responsibility |
|------|----------------|
| `src/portfolio/pipeline_v4.py` (modify) | Add `net_forecast_override` param (run_v4_pipeline + _run_daily_mode) + override/curation-bypass block before `compute_conviction`. |
| `src/signals/ml/target.py` (modify) | Add `vol_scaled_demeaned_forward_return`. |
| `src/signals/ml/daily_harness/dataset.py` (modify) | `build_pooled_dataset` gains `target`/`vol_panel`. |
| `src/signals/ml/daily_harness/runner.py` (modify) | `run_daily_harness` gains `target`; supplies the vol panel. |
| `src/signals/ml/daily_harness/pipeline_eval.py` (new) | `predictions_to_forecast`, `evaluate_via_pipeline`, `evaluate_books_baseline`, `_cagr`/`_max_drawdown`. |
| `scripts/run_daily_harness_matrix.py` (new) | Sweep the matrix + books baseline; emit markdown. |
| `tests/test_portfolio/test_net_forecast_override.py` (new) | Override bit-exact + zero-cash + curation-bypass. |
| `tests/test_signals/test_pipeline_eval.py` (new) | Mapping + integration smoke. |
| `tests/test_signals/test_daily_harness.py` (modify) | Vol-scaled target + selector tests. |

---

## Task 1: `net_forecast_override` seam in the pipeline

**Files:**
- Modify: `src/portfolio/pipeline_v4.py` (run_v4_pipeline signature ~line 55; daily dispatch ~line 311; `_run_daily_mode` signature ~line 858; override block after net_forecast assignment ~line 1016, BEFORE `compute_conviction` at line 1021)
- Test: `tests/test_portfolio/test_net_forecast_override.py`

**Interfaces:**
- Produces: `run_v4_pipeline(..., net_forecast_override: Optional[pd.DataFrame] = None)` and the same kwarg on `_run_daily_mode`. When a panel is passed, it replaces `net_forecast` (reindexed to dates×symbols) and sets eligibility to `net_forecast.notna()`, `trading_symbols=list(symbols)`. When `None`, behavior is unchanged.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_portfolio/test_net_forecast_override.py
from __future__ import annotations

import os

import pandas as pd
import pytest

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline

pytestmark = pytest.mark.skipif(
    not os.path.exists(DB_PATH), reason="needs real prism.db (daily pipeline warm-up)"
)


@pytest.fixture(scope="module")
def fs():
    return FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, "2022-01-01", "2023-06-01")


def test_override_none_is_bit_exact(fs):
    base = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True)
    over = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True, net_forecast_override=None)
    pd.testing.assert_series_equal(base.daily_returns, over.daily_returns)


def test_override_zero_forecast_is_cash(fs):
    base = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True)
    zero = pd.DataFrame(0.0, index=base.net_forecast.index, columns=base.net_forecast.columns)
    res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True, net_forecast_override=zero)
    # zero forecast -> zero target weights every day -> flat book
    assert float(res.daily_weights.abs().to_numpy().sum()) < 1e-9


def test_override_panel_drives_weights(fs):
    base = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True)
    # constant long-BTC / short-ETH forecast -> book must hold a nonzero net position
    f = pd.DataFrame(0.0, index=base.net_forecast.index, columns=base.net_forecast.columns)
    if "BTC" in f.columns:
        f["BTC"] = 0.8
    if "ETH" in f.columns:
        f["ETH"] = -0.8
    res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True, net_forecast_override=f)
    assert float(res.daily_weights.abs().to_numpy().sum()) > 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_portfolio/test_net_forecast_override.py -q`
Expected: FAIL — `TypeError: run_v4_pipeline() got an unexpected keyword argument 'net_forecast_override'`.

- [ ] **Step 3: Add the parameter to `run_v4_pipeline`**

In the `run_v4_pipeline` signature, after the `blended_posterior_override: Optional[pd.DataFrame] = None,` line (~line 55), add:

```python
    net_forecast_override: Optional[pd.DataFrame] = None,
```

- [ ] **Step 4: Forward it in the daily dispatch**

In the `if enable_daily_mode:` block that calls `_run_daily_mode(...)` (~line 312), after `blended_posterior_override=blended_posterior_override,` add:

```python
            net_forecast_override=net_forecast_override,
```

- [ ] **Step 5: Add the parameter to `_run_daily_mode`**

In the `_run_daily_mode` signature, after `blended_posterior_override: Optional[pd.DataFrame] = None,` (~line 858), add:

```python
    net_forecast_override: Optional[pd.DataFrame] = None,
```

- [ ] **Step 6: Apply the override BEFORE conviction**

Immediately after the `net_forecast = compute_net_forecast_v4(...)` call completes (~line 1016) and BEFORE `conviction = compute_conviction(net_forecast, ...)` (line 1021), insert:

```python
        if net_forecast_override is not None:
            # The ML forecast IS the alpha: replace the book-combined forecast and
            # bypass book-IC curation (eligibility = per-date forecast availability).
            # Placed before compute_conviction so conviction uses the overridden forecast.
            net_forecast = net_forecast_override.reindex(
                index=net_forecast.index, columns=net_forecast.columns
            )
            eligible_panel = net_forecast.notna()
            trading_symbols = list(symbols)
            _time_varying_curation = True
            log.info(
                "v4 daily: net_forecast_override active — book-IC curation bypassed; "
                "eligibility = per-date forecast availability"
            )
```

- [ ] **Step 7: Run the override tests + the golden regression**

Run:
```
cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_portfolio/test_net_forecast_override.py tests/test_portfolio/test_pipeline_v4.py -q
```
Expected: new tests PASS; the existing `TestWeeklyModeGolden` / daily golden tests still PASS (override defaults to None → bit-exact).

- [ ] **Step 8: Commit**

```bash
git add src/portfolio/pipeline_v4.py tests/test_portfolio/test_net_forecast_override.py
git commit -m "feat(pipeline): net_forecast_override seam (ML alpha through real monetization)"
```

---

## Task 2: Vol-scaled target

**Files:**
- Modify: `src/signals/ml/target.py`
- Test: `tests/test_signals/test_daily_harness.py`

**Interfaces:**
- Consumes: `forward_returns` (ic_diagnostics).
- Produces: `vol_scaled_demeaned_forward_return(returns_panel: pd.DataFrame, vol_panel: pd.DataFrame, h: int = 1) -> pd.DataFrame` — forward h-day return divided by as-of-t vol, then cross-sectionally demeaned.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_signals/test_daily_harness.py
from src.signals.ml.target import vol_scaled_demeaned_forward_return


def test_vol_scaled_demeaned_forward_return():
    import numpy as np
    dates = pd.date_range("2022-01-01", periods=4, freq="D").strftime("%Y-%m-%d").tolist()
    assets = ["A", "B", "C"]
    rets = pd.DataFrame(
        [[0.02, 0.04, -0.06], [0.01, -0.02, 0.03], [0.00, 0.05, -0.05], [0.0, 0.0, 0.0]],
        index=dates, columns=assets,
    )
    vol = pd.DataFrame(0.02, index=dates, columns=assets)  # constant vol
    out = vol_scaled_demeaned_forward_return(rets, vol, h=1)
    # last date has NaN forward target
    assert out.iloc[:-1].notna().all().all()
    # cross-sectional demean => each row sums to ~0
    assert np.allclose(out.iloc[:-1].sum(axis=1).to_numpy(), 0.0, atol=1e-9)
    # scaling: row0 fwd = rets.row1 = [0.01,-0.02,0.03]; /0.02 = [0.5,-1.0,1.5]; demean(=0.333)
    assert out.iloc[0]["A"] == pytest.approx(0.5 - (0.5 - 1.0 + 1.5) / 3, abs=1e-9)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_daily_harness.py::test_vol_scaled_demeaned_forward_return -q`
Expected: FAIL — `ImportError: cannot import name 'vol_scaled_demeaned_forward_return'`.

- [ ] **Step 3: Implement**

```python
# add to src/signals/ml/target.py
def vol_scaled_demeaned_forward_return(
    returns_panel: pd.DataFrame, vol_panel: pd.DataFrame, h: int = 1
) -> pd.DataFrame:
    """Risk-adjusted, cross-sectionally demeaned forward h-day return.

    ``forward_returns(returns_panel, h) / vol_panel`` (vol as-of-t, causal), then
    subtract the per-date cross-sectional mean. Normalizing by volatility aligns the
    training objective with a risk-weighted book (mitigates the rank-IC≠PnL low-vol
    tilt). ``vol_panel`` must be aligned to ``returns_panel`` (same dates × assets);
    non-positive / NaN vols propagate as NaN (no fill).
    """
    fwd = forward_returns(returns_panel, h)
    vol = vol_panel.reindex(index=fwd.index, columns=fwd.columns)
    vol = vol.where(vol > 0)
    risk_adj = fwd / vol
    return risk_adj.sub(risk_adj.mean(axis=1), axis=0)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_daily_harness.py::test_vol_scaled_demeaned_forward_return -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/target.py tests/test_signals/test_daily_harness.py
git commit -m "feat(ml): vol-scaled (risk-adjusted) demeaned forward-return target"
```

---

## Task 3: Target selector in dataset + runner

**Files:**
- Modify: `src/signals/ml/daily_harness/dataset.py`, `src/signals/ml/daily_harness/runner.py`
- Test: `tests/test_signals/test_daily_harness.py`

**Interfaces:**
- Produces: `build_pooled_dataset(library, returns_panel, h=1, target="demeaned", vol_panel=None)` and `run_daily_harness(fs, model="linear", n_folds=5, embargo_days=2, target="demeaned")`. `target="vol_scaled"` requires `vol_panel`.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_signals/test_daily_harness.py
def test_build_pooled_dataset_vol_scaled_target():
    import numpy as np
    dates = pd.date_range("2022-01-01", periods=6, freq="D").strftime("%Y-%m-%d").tolist()
    assets = ["A", "B", "C"]
    rng = np.random.default_rng(0)
    rets = pd.DataFrame(rng.normal(0, 0.02, (6, 3)), index=dates, columns=assets)
    vol = pd.DataFrame(0.02, index=dates, columns=assets)
    lib = {"f1": pd.DataFrame(rng.normal(0, 1, (6, 3)), index=dates, columns=assets)}
    X, y = build_pooled_dataset(lib, rets, h=1, target="vol_scaled", vol_panel=vol)
    assert len(X) == len(y) > 0
    # demeaned per date => grouped sum ~0
    assert np.allclose(y.groupby(level="date").sum().to_numpy(), 0.0, atol=1e-9)


def test_build_pooled_dataset_vol_scaled_requires_vol_panel():
    dates = ["2022-01-01", "2022-01-02"]
    rets = pd.DataFrame([[0.01, -0.01], [0.0, 0.0]], index=dates, columns=["A", "B"])
    lib = {"f1": pd.DataFrame([[1.0, -1.0], [0.5, -0.5]], index=dates, columns=["A", "B"])}
    with pytest.raises(ValueError):
        build_pooled_dataset(lib, rets, h=1, target="vol_scaled", vol_panel=None)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_daily_harness.py::test_build_pooled_dataset_vol_scaled_target -q`
Expected: FAIL — `TypeError: build_pooled_dataset() got an unexpected keyword argument 'target'`.

- [ ] **Step 3: Implement the selector in `dataset.py`**

Change the signature and target construction. Current target line is `y = demeaned_forward_return(returns_panel, h).stack()`. Replace the signature and that line:

```python
def build_pooled_dataset(
    library: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    h: int = 1,
    target: str = "demeaned",
    vol_panel: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
```

and where `y` (the target panel) is built, replace with:

```python
    from src.signals.ml.target import (
        demeaned_forward_return,
        vol_scaled_demeaned_forward_return,
    )
    if target == "demeaned":
        target_panel = demeaned_forward_return(returns_panel, h)
    elif target == "vol_scaled":
        if vol_panel is None:
            raise ValueError("target='vol_scaled' requires vol_panel")
        target_panel = vol_scaled_demeaned_forward_return(returns_panel, vol_panel, h)
    else:
        raise ValueError(f"unknown target {target!r}")
    y = target_panel.stack()
```

(Keep the existing index-naming, NaN-target drop, and the existing `demeaned_forward_return` import handling — if `demeaned_forward_return` was imported at module top, leave it; the local import above is harmless but prefer the existing top-level import and only add `vol_scaled_demeaned_forward_return` there.)

- [ ] **Step 4: Thread `target` through `runner.py`**

In `run_daily_harness`, add `target: str = "demeaned"` to the signature, and build the dataset with it:

```python
    vol_panel = fs.parkinson_vol_panel(21) if target == "vol_scaled" else None
    X, y = build_pooled_dataset(library, returns_panel, h=1, target=target, vol_panel=vol_panel)
```

- [ ] **Step 5: Run tests**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_daily_harness.py -q`
Expected: PASS (new + existing, including the original `test_build_pooled_dataset_aligns_and_demeans` — default `target="demeaned"` is bit-exact).

- [ ] **Step 6: Commit**

```bash
git add src/signals/ml/daily_harness/dataset.py src/signals/ml/daily_harness/runner.py tests/test_signals/test_daily_harness.py
git commit -m "feat(harness): target selector (demeaned | vol_scaled) in dataset + runner"
```

---

## Task 4: `pipeline_eval` — forecast mapping + pipeline + idle cash

**Files:**
- Create: `src/signals/ml/daily_harness/pipeline_eval.py`
- Test: `tests/test_signals/test_pipeline_eval.py`

**Interfaces:**
- Consumes: `run_v4_pipeline` (with `net_forecast_override`), `idle_cash.add_idle_cash`, `metrics.sharpe`, `metrics.bootstrap_sharpe_ci`.
- Produces:
  - `predictions_to_forecast(pred_panel: pd.DataFrame) -> pd.DataFrame` — per-date cross-sectional z-score → tanh, in [−1,+1].
  - `evaluate_via_pipeline(fs, symbols, pred_panel, **pipeline_kwargs) -> dict` with keys `net_sharpe, net_ci, mean_turnover, n_rebals, cagr, max_dd, n_days, oos_start`.
  - `evaluate_books_baseline(fs, symbols, oos_start, **pipeline_kwargs) -> dict` (same keys).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_signals/test_pipeline_eval.py
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from src.signals.ml.daily_harness.pipeline_eval import (
    evaluate_books_baseline,
    evaluate_via_pipeline,
    predictions_to_forecast,
)


def test_predictions_to_forecast_bounds_and_sign():
    dates = ["2022-01-01", "2022-01-02"]
    assets = ["A", "B", "C", "D"]
    pred = pd.DataFrame([[3.0, 1.0, -1.0, -3.0], [0.0, 0.0, 0.0, 0.0]], index=dates, columns=assets)
    f = predictions_to_forecast(pred)
    arr = f.to_numpy()
    assert np.nanmax(arr) <= 1.0 + 1e-9 and np.nanmin(arr) >= -1.0 - 1e-9
    # row 0: highest pred -> most positive forecast; lowest -> most negative
    assert f.loc["2022-01-01", "A"] > f.loc["2022-01-01", "D"]
    # row 1: all equal -> z-score 0 -> tanh 0
    assert np.allclose(f.loc["2022-01-02"].to_numpy(), 0.0, atol=1e-9)


@pytest.mark.skipif(
    not os.path.exists(__import__("src.config", fromlist=["DB_PATH"]).DB_PATH),
    reason="needs real prism.db for the daily pipeline",
)
def test_evaluate_via_pipeline_and_books_smoke():
    from src.config import DB_PATH, DEFAULT_SYMBOLS
    from src.data.features import FeatureStore
    from src.data.store import DataStore

    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, "2022-01-01", "2023-06-01")
    # synthetic OOS predictions on the back half of the window
    rp = fs.log_returns_panel(1)
    oos_dates = rp.index[len(rp) // 2:]
    rng = np.random.default_rng(0)
    pred = pd.DataFrame(rng.normal(0, 1, (len(oos_dates), len(DEFAULT_SYMBOLS))),
                        index=oos_dates, columns=DEFAULT_SYMBOLS)
    res = evaluate_via_pipeline(fs, DEFAULT_SYMBOLS, pred)
    for k in ("net_sharpe", "net_ci", "mean_turnover", "cagr", "max_dd", "n_days", "oos_start"):
        assert k in res
    assert res["n_days"] > 0
    books = evaluate_books_baseline(fs, DEFAULT_SYMBOLS, res["oos_start"])
    assert "net_sharpe" in books and books["n_days"] > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_pipeline_eval.py -q`
Expected: FAIL — `ModuleNotFoundError: ...pipeline_eval`.

- [ ] **Step 3: Implement `pipeline_eval.py`**

```python
# src/signals/ml/daily_harness/pipeline_eval.py
"""Monetize an OOS prediction panel through PRISM's real pipeline + idle cash.

Maps predictions -> [-1,+1] forecast (cross-sectional z-score -> tanh), runs
run_v4_pipeline with net_forecast_override (so the ML forecast is the alpha but
vol-targeting / correlation / caps / CUSUM-no-trade-band / costs are production),
adds idle-cash yield, and reports net-of-cost metrics over the OOS sub-window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.portfolio.idle_cash import add_idle_cash
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.signals.ml.daily_harness.metrics import bootstrap_sharpe_ci, sharpe


def predictions_to_forecast(pred_panel: pd.DataFrame) -> pd.DataFrame:
    """Per-date cross-sectional z-score -> tanh, mapped to [-1, +1]."""
    mu = pred_panel.mean(axis=1)
    sigma = pred_panel.std(axis=1).replace(0, np.nan)
    z = pred_panel.sub(mu, axis=0).div(sigma, axis=0)
    return np.tanh(z)


def _cagr(returns: pd.Series, ppy: int = 365) -> float:
    r = returns.dropna()
    if len(r) == 0:
        return float("nan")
    total = float((1.0 + r).prod())
    yrs = len(r) / ppy
    return total ** (1.0 / yrs) - 1.0 if yrs > 0 and total > 0 else float("nan")


def _max_drawdown(returns: pd.Series) -> float:
    r = returns.dropna()
    if len(r) == 0:
        return float("nan")
    eq = (1.0 + r).cumprod()
    return float((eq / eq.cummax() - 1.0).min())


def _metrics_from_result(result, fs, oos_start) -> dict:
    """Apply idle cash, restrict to [oos_start, end], compute net metrics."""
    daily_rets = result.daily_returns
    daily_w = result.daily_weights
    rf = fs.risk_free_rate()
    econ = add_idle_cash(daily_rets, daily_w, rf_series=(rf if rf is not None and len(rf) else None))
    econ.index = pd.to_datetime(econ.index)
    econ = econ[econ.index >= pd.Timestamp(oos_start)]
    tpr = result.turnover_per_rebal
    if tpr is not None and len(tpr):
        tpr = tpr.copy()
        tpr.index = pd.to_datetime(tpr.index)
        tpr = tpr[tpr.index >= pd.Timestamp(oos_start)]
    return {
        "net_sharpe": sharpe(econ, periods_per_year=365),
        "net_ci": bootstrap_sharpe_ci(econ),
        "mean_turnover": float(tpr.mean()) if tpr is not None and len(tpr) else float("nan"),
        "n_rebals": int(len(tpr)) if tpr is not None else 0,
        "cagr": _cagr(econ),
        "max_dd": _max_drawdown(econ),
        "n_days": int(len(econ)),
        "oos_start": str(pd.Timestamp(oos_start).date()),
    }


def evaluate_via_pipeline(fs, symbols, pred_panel: pd.DataFrame, **pipeline_kwargs) -> dict:
    """Monetize OOS predictions through the real pipeline + idle cash."""
    forecast = predictions_to_forecast(pred_panel)
    oos_start = pred_panel.index.min()
    result = run_v4_pipeline(
        fs, symbols, enable_daily_mode=True,
        net_forecast_override=forecast, **pipeline_kwargs,
    )
    return _metrics_from_result(result, fs, oos_start)


def evaluate_books_baseline(fs, symbols, oos_start, **pipeline_kwargs) -> dict:
    """Production books over the full window; metrics restricted to the same OOS sub-window."""
    result = run_v4_pipeline(fs, symbols, enable_daily_mode=True, **pipeline_kwargs)
    return _metrics_from_result(result, fs, oos_start)
```

- [ ] **Step 4: Run tests**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_pipeline_eval.py -q`
Expected: PASS (the mapping test always; the smoke test runs given the real DB).

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/daily_harness/pipeline_eval.py tests/test_signals/test_pipeline_eval.py
git commit -m "feat(harness): pipeline_eval — forecast mapping + real-pipeline monetization + idle cash"
```

---

## Task 5: Matrix runner script

**Files:**
- Create: `scripts/run_daily_harness_matrix.py`
- Test: `tests/test_signals/test_pipeline_eval.py` (add a hermetic table-formatting test)

**Interfaces:**
- Consumes: `build_daily_feature_library`, `oos_predictions`, `evaluate_via_pipeline`, `evaluate_books_baseline`.
- Produces: `format_matrix_table(rows: list[dict]) -> str` (markdown) and a `main()` that sweeps {linear,gbt}×{demeaned,vol_scaled} + books and prints/writes the table.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_signals/test_pipeline_eval.py
def test_format_matrix_table():
    from scripts.run_daily_harness_matrix import format_matrix_table
    rows = [
        {"label": "books", "net_sharpe": 0.40, "net_ci": (0.1, 0.7),
         "mean_turnover": 0.3, "cagr": 0.12, "max_dd": -0.2, "n_days": 900},
        {"label": "linear / vol_scaled", "net_sharpe": -1.2, "net_ci": (-1.8, -0.6),
         "mean_turnover": 0.9, "cagr": -0.1, "max_dd": -0.4, "n_days": 900},
    ]
    md = format_matrix_table(rows)
    assert "books" in md and "net Sharpe" in md and "-1.2" in md
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_pipeline_eval.py::test_format_matrix_table -q`
Expected: FAIL — `ModuleNotFoundError: scripts.run_daily_harness_matrix`.

- [ ] **Step 3: Implement the script**

```python
# scripts/run_daily_harness_matrix.py
"""Faithful net-of-cost matrix: {linear,gbt} x {demeaned,vol_scaled} ML forecasts
monetized through the real pipeline + idle cash, vs the production books baseline.

Usage:
    uv run python scripts/run_daily_harness_matrix.py --start 2020-09-01 --end 2026-06-26
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.signals.ml.daily_harness.dataset import build_pooled_dataset  # noqa: E402
from src.signals.ml.daily_harness.evaluate import oos_predictions  # noqa: E402
from src.signals.ml.daily_harness.pipeline_eval import (  # noqa: E402
    evaluate_books_baseline,
    evaluate_via_pipeline,
)
from src.signals.ml.feature_pool.library import build_daily_feature_library  # noqa: E402


def format_matrix_table(rows: list[dict]) -> str:
    head = (
        "| config | net Sharpe | net 95% CI | mean turnover | CAGR | MaxDD | n_days |\n"
        "|---|--:|--:|--:|--:|--:|--:|\n"
    )
    body = ""
    for r in rows:
        lo, hi = r["net_ci"]
        body += (
            f"| {r['label']} | {r['net_sharpe']:.3f} | [{lo:.2f}, {hi:.2f}] | "
            f"{r['mean_turnover']:.3f} | {r['cagr']:.2%} | {r['max_dd']:.2%} | {r['n_days']} |\n"
        )
    return head + body


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-09-01")
    p.add_argument("--end", default="2026-06-26")
    p.add_argument("--n-folds", type=int, default=5)
    args = p.parse_args()

    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, args.start, args.end)
    library = build_daily_feature_library(fs)
    returns_panel = fs.log_returns_panel(1)
    vol_panel = fs.parkinson_vol_panel(21)

    rows = []
    first_oos = None
    for target in ("demeaned", "vol_scaled"):
        vp = vol_panel if target == "vol_scaled" else None
        X, y = build_pooled_dataset(library, returns_panel, h=1, target=target, vol_panel=vp)
        for model in ("linear", "gbt"):
            pred = oos_predictions(X, y, model=model, n_folds=args.n_folds)
            if pred.empty:
                continue
            first_oos = pred.index.min() if first_oos is None else min(first_oos, pred.index.min())
            m = evaluate_via_pipeline(fs, DEFAULT_SYMBOLS, pred)
            m["label"] = f"{model} / {target}"
            rows.append(m)

    if first_oos is not None:
        books = evaluate_books_baseline(fs, DEFAULT_SYMBOLS, first_oos)
        books["label"] = "books (baseline)"
        rows = [books] + rows

    table = format_matrix_table(rows)
    print(f"\n## Faithful net-of-cost matrix ({args.start} -> {args.end})\n\n{table}")
    print("\n> All ML cells: OOS forecast -> z-score->tanh -> real pipeline (vol-target +"
          " correlation + caps + no-trade-band) + idle cash. Books over the same OOS window.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_pipeline_eval.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/run_daily_harness_matrix.py tests/test_signals/test_pipeline_eval.py
git commit -m "feat(harness): net-of-cost matrix runner (ML cells vs books baseline)"
```

---

## Task 6: Run the matrix on real data + record results

**Files:** Create `docs/research/2026-06-28-ml-monetization-matrix-results.md` (operational task).

- [ ] **Step 1: Run the matrix**

Run:
```
cd /Users/amv10802/Desktop/PRISM && uv run python scripts/run_daily_harness_matrix.py --start 2020-09-01 --end 2026-06-26 --n-folds 5 2>&1 | tee /tmp/ml_matrix.txt
```
Expected: a markdown table with rows {books, linear/demeaned, gbt/demeaned, linear/vol_scaled, gbt/vol_scaled}; net Sharpe, CI, turnover, CAGR, MaxDD per row. Output pristine (no RuntimeWarning).

- [ ] **Step 2: Interpret per the backtest checklist (Rule 3/4)**

Compare each ML cell's net Sharpe (with CI) to the books baseline over the same OOS window. Report which (if any) ML cell beats the books net-of-cost; state turnover for each. Apply the checklist: lookahead (OOS WF + override causal), cost realism (real pipeline costs + idle cash), regime coverage (window spans 2021 bull / 2022 bear / 2023-25 recovery), sample size (single OOS path → cite the bootstrap CI). Key question to answer explicitly: **did the no-trade-band monetization rescue net Sharpe (churn was the killer) or not (direction is the killer)?** Do not celebrate a gross/IS number.

- [ ] **Step 3: Write the results doc**

Create `docs/research/2026-06-28-ml-monetization-matrix-results.md` with: the matrix table, the books-vs-ML verdict, the churn-vs-direction conclusion, the checklist interpretation, IS/OOS status (OOS, single path + CI), and that the holdout was untouched (Rule 7).

- [ ] **Step 4: Commit**

```bash
git add docs/research/2026-06-28-ml-monetization-matrix-results.md
git commit -m "docs(research): faithful net-of-cost matrix (ML through real pipeline vs books)"
```

---

## Self-Review

**1. Spec coverage:**
- §3.1 net_forecast_override + curation bypass → Task 1 (override before conviction, eligibility=notna, bit-exact None). ✓
- §3.2 vol-scaled target → Task 2. ✓
- §3.3 target selector → Task 3. ✓
- §3.4 predictions_to_forecast + evaluate_via_pipeline + evaluate_books_baseline + idle cash + OOS-window restriction → Task 4. ✓
- §3.5 matrix runner + results doc → Tasks 5–6. ✓
- §2 D1 (z→tanh) Task 4; D2 (matrix+books) Task 5; D3 (override) Task 1; D4 (Parkinson-21d) Tasks 3/5; D5 (idle cash arg order) Task 4; D6 (reuse 5-fold WF) Tasks 5/4. ✓
- §5 guardrails: bit-exact (Task 1 Step 7 golden), causality (OOS WF + as-of-t vol), apples-to-apples (same oos_start both sides, Task 4). ✓

**2. Placeholder scan:** No TBD/"handle edge cases"/"similar to Task N"; every code step is complete. ✓

**3. Type consistency:** `net_forecast_override` (Optional[pd.DataFrame]) consistent across run_v4_pipeline/dispatch/_run_daily_mode (Task 1). `build_pooled_dataset(..., target, vol_panel)` (Task 3) matches the matrix runner's call (Task 5) and runner.py (Task 3). `evaluate_via_pipeline`/`evaluate_books_baseline`/`predictions_to_forecast` signatures (Task 4) match the matrix runner's usage (Task 5). `add_idle_cash(daily_returns, daily_weights, rf_series=...)` arg order matches the verified source. `sharpe`/`bootstrap_sharpe_ci` reused from metrics.py. ✓

**Known follow-ups (not blocking):**
- Single OOS path per cell (bootstrap CI is the uncertainty measure); a nested re-fold through the pipeline is a heavier follow-up.
- `mean_turnover` from the pipeline is per-rebal (gated), not per-day — not directly comparable to the naive harness's per-day 1.27; report both bases in the results doc narrative.

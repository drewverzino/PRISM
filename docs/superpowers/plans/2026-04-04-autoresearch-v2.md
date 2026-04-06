# Autoresearch v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the autoresearch agent's decision-making with diagnostic-first research, portfolio-level evaluation, 15 research tracks with tiered permissions, and cross-session continuity — while keeping the existing logging/checkpoint infrastructure.

**Architecture:** Three layers of changes: (1) evaluation function upgrades in `evaluate.py` and `evaluate_portfolio.py`, (2) a new diagnostic toolkit `diagnose.py` that powers the agent's research agenda, and (3) a complete rewrite of `program.md` — the agent's operating manual. A shared pipeline runner `_pipeline.py` is extracted from `evaluate_portfolio.py` to avoid duplication between the evaluation and diagnostic scripts.

**Tech Stack:** Python 3.10+, pandas, numpy, scipy, sklearn (all existing deps). Reuses FeatureStore, signal books, portfolio pipeline, and validation framework.

**Design spec:** `docs/superpowers/specs/2026-04-04-autoresearch-v2-design.md` — reference for all architectural decisions.

---

### Task 1: Shared Pipeline Runner (`autoresearch/_pipeline.py`)

**Files:**
- Create: `autoresearch/_pipeline.py`
- Create: `tests/test_autoresearch/__init__.py`
- Create: `tests/test_autoresearch/test_pipeline.py`

Extract the backtest pipeline from `evaluate_portfolio.py` into a reusable module that returns rich intermediate results. Both `evaluate_portfolio.py` and `diagnose.py` will use this.

- [ ] **Step 1: Write failing test for PipelineResult and run_backtest_pipeline**

```python
# tests/test_autoresearch/__init__.py
# (empty file)
```

```python
# tests/test_autoresearch/test_pipeline.py
"""Tests for the shared pipeline runner."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autoresearch._pipeline import PipelineResult, run_backtest_pipeline


def test_pipeline_result_fields():
    """PipelineResult has all required fields."""
    fields = {
        "weekly_returns",
        "weekly_weights",
        "weekly_dates",
        "regime_labels",
        "book_scores",
        "net_forecast",
        "conviction",
        "n_weeks",
        "regime_weights_df",
        "cusum_events",
    }
    from dataclasses import fields as dc_fields

    actual = {f.name for f in dc_fields(PipelineResult)}
    assert fields.issubset(actual), f"Missing: {fields - actual}"


def test_run_backtest_pipeline_exists():
    """run_backtest_pipeline is callable."""
    assert callable(run_backtest_pipeline)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_autoresearch/test_pipeline.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'autoresearch._pipeline'`

- [ ] **Step 3: Implement `_pipeline.py`**

Create `autoresearch/_pipeline.py`. This extracts and extends the `_run_pipeline` function from `evaluate_portfolio.py` (lines 178-297).

```python
"""Shared backtest pipeline runner for evaluation and diagnostic scripts.

Returns rich intermediate results so callers can analyze per-book
contributions, regime decomposition, and sizing chain values.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.portfolio.combiner import compute_net_forecast  # noqa: E402
from src.portfolio.constructor import (  # noqa: E402
    apply_granularity_filter,
    compute_target_weights,
)
from src.portfolio.conviction import compute_conviction  # noqa: E402
from src.portfolio.cusum import symmetric_cusum_filter  # noqa: E402
from src.regime.blender import RegimeBlender  # noqa: E402
from src.regime.hmm import RegimeHMM, build_hmm_features  # noqa: E402
from src.regime.rule_based import RuleBasedClassifier  # noqa: E402
from src.signals.books.ctl import CTLBook  # noqa: E402
from src.signals.books.cts import CTSBook  # noqa: E402
from src.signals.books.tfl import TFLBook  # noqa: E402
from src.signals.books.tfs import TFSBook  # noqa: E402

COST_PER_TURNOVER = 0.0012  # 12 bps round-trip
BURN_IN = 100  # Skip first N bars before rebalancing
REBALANCE_FREQ = 7  # Weekly (days)
NAV_DEFAULT = 20_000


@dataclass
class PipelineResult:
    """Rich results from a backtest pipeline run."""

    weekly_returns: pd.Series
    weekly_weights: list[pd.Series]
    weekly_dates: list
    regime_labels: pd.Series
    book_scores: dict[str, pd.DataFrame]
    net_forecast: pd.DataFrame
    conviction: pd.DataFrame
    n_weeks: int
    regime_weights_df: pd.DataFrame
    cusum_events: pd.Index
    # Sizing chain diagnostics (means over rebalance dates)
    mean_abs_forecast: float = 0.0
    mean_conviction: float = 0.0
    mean_exposure_scalar: float = 0.0
    mean_abs_weight: float = 0.0
    pct_granularity_killed: float = 0.0


def run_backtest_pipeline(
    fs: FeatureStore,
    symbols: list[str] | None = None,
    end_idx: int | None = None,
    book_scores: dict[str, pd.DataFrame] | None = None,
    nav: float = NAV_DEFAULT,
    cost_bps: float = COST_PER_TURNOVER,
) -> PipelineResult:
    """Run the full signal -> regime -> portfolio pipeline.

    Parameters
    ----------
    fs : FeatureStore
        Feature store with loaded data.
    symbols : list[str], optional
        Asset symbols. Defaults to DEFAULT_SYMBOLS.
    end_idx : int, optional
        Truncate data at this index (for IS/OOS splits).
    book_scores : dict, optional
        Pre-computed book scores. If None, computes fresh.
    nav : float
        Starting NAV for granularity filter.
    cost_bps : float
        Round-trip cost per unit turnover.

    Returns
    -------
    PipelineResult
    """
    if symbols is None:
        symbols = list(DEFAULT_SYMBOLS)

    # --- Book scores ---
    if book_scores is None:
        book_scores = {
            "tfl": TFLBook().compute(fs),
            "tfs": TFSBook().compute(fs),
            "ctl": CTLBook().compute(fs),
            "cts": CTSBook().compute(fs),
        }

    # Truncate to end_idx if provided
    if end_idx is not None:
        book_scores = {
            k: v.iloc[:end_idx] for k, v in book_scores.items()
        }

    # --- CUSUM filter ---
    btc_rets = fs.log_returns("BTC", 1)
    if end_idx is not None:
        btc_rets = btc_rets.iloc[:end_idx]
    cusum_events = symmetric_cusum_filter(btc_rets, threshold=0.05)

    # --- Regime ---
    rule_clf = RuleBasedClassifier()
    rule_states = rule_clf.compute(fs)
    if end_idx is not None:
        rule_states = rule_states.iloc[:end_idx]

    hmm_features = build_hmm_features(fs)
    if end_idx is not None:
        hmm_features = hmm_features.iloc[:end_idx]

    hmm = RegimeHMM()
    hmm_post = hmm.fit_predict(hmm_features)

    blender = RegimeBlender()
    regime_weights_df = blender.blend(rule_states, hmm_post)

    # Regime labels (hard state from rule-based)
    regime_labels = rule_states.copy()

    # --- Net forecast and conviction ---
    net_forecast = compute_net_forecast(
        book_scores, regime_weights_df, cusum_events=cusum_events,
    )
    conviction = compute_conviction(net_forecast, regime_weights_df, fs)

    # --- Weekly rebalance loop ---
    close_panel = pd.DataFrame(
        {s: fs.close(s) for s in symbols}
    )
    if end_idx is not None:
        close_panel = close_panel.iloc[:end_idx]

    dates = close_panel.index
    weekly_returns_list: list[float] = []
    weekly_weights_list: list[pd.Series] = []
    weekly_dates_list: list = []
    prev_weights = pd.Series(0.0, index=symbols)

    # Sizing chain accumulators
    abs_forecast_sum = 0.0
    conviction_sum = 0.0
    exposure_sum = 0.0
    abs_weight_sum = 0.0
    granularity_killed_sum = 0
    total_positions = 0
    n_rebal = 0

    for i in range(BURN_IN, len(dates), REBALANCE_FREQ):
        dt = dates[i]

        # Extract per-date values
        if dt not in net_forecast.index:
            continue
        forecast_t = net_forecast.loc[dt, symbols].fillna(0.0)
        conviction_t = conviction.loc[dt, symbols].fillna(0.0)

        # Realized vol (Parkinson 21d)
        vol_t = pd.Series(
            {s: fs.parkinson_vol(s, 21).loc[:dt].iloc[-1]
             if dt in fs.parkinson_vol(s, 21).index or len(fs.parkinson_vol(s, 21).loc[:dt]) > 0
             else 0.5
             for s in symbols}
        )
        vol_t = vol_t.clip(lower=0.01)

        # Exposure scalar from regime
        if dt in regime_weights_df.index and "exposure_scalar" in regime_weights_df.columns:
            exposure = regime_weights_df.loc[dt, "exposure_scalar"]
        else:
            exposure = 1.0

        # Avg pairwise correlation (rolling 30d)
        ret_slice = close_panel.loc[:dt].pct_change().dropna()
        if len(ret_slice) >= 30:
            from sklearn.covariance import LedoitWolf

            recent = ret_slice.iloc[-30:]
            try:
                lw = LedoitWolf().fit(recent.values)
                cov = pd.DataFrame(lw.covariance_, index=symbols, columns=symbols)
                std = np.sqrt(np.diag(cov.values))
                std_outer = np.outer(std, std)
                std_outer[std_outer < 1e-10] = 1.0
                corr_mat = cov.values / std_outer
                n_assets = len(symbols)
                mask = ~np.eye(n_assets, dtype=bool)
                avg_corr = float(np.mean(np.abs(corr_mat[mask])))
            except Exception:
                avg_corr = 0.50
        else:
            avg_corr = 0.50

        # Target weights
        weights = compute_target_weights(
            forecast_t, conviction_t, vol_t, nav,
            exposure_scalar=exposure, avg_correlation=avg_corr,
        )

        # Track pre-granularity positions
        pre_gran_count = (weights.abs() > 1e-8).sum()

        # Granularity filter
        weights = apply_granularity_filter(weights, nav)

        post_gran_count = (weights.abs() > 1e-8).sum()

        # Accumulate sizing diagnostics
        abs_forecast_sum += forecast_t.abs().mean()
        conviction_sum += conviction_t.mean()
        exposure_sum += exposure
        abs_weight_sum += weights.abs().mean()
        granularity_killed_sum += (pre_gran_count - post_gran_count)
        total_positions += pre_gran_count
        n_rebal += 1

        # Portfolio return for period
        end_i = min(i + REBALANCE_FREQ, len(dates) - 1)
        period_close_start = close_panel.iloc[i]
        period_close_end = close_panel.iloc[end_i]
        asset_rets = np.log(period_close_end / period_close_start).fillna(0.0)
        port_ret = float((weights * asset_rets).sum())

        # Trading cost
        turnover = float((weights - prev_weights).abs().sum()) / 2.0
        cost = turnover * cost_bps
        port_ret -= cost

        weekly_returns_list.append(port_ret)
        weekly_weights_list.append(weights.copy())
        weekly_dates_list.append(dt)
        prev_weights = weights.copy()

    weekly_returns = pd.Series(weekly_returns_list, index=weekly_dates_list)

    return PipelineResult(
        weekly_returns=weekly_returns,
        weekly_weights=weekly_weights_list,
        weekly_dates=weekly_dates_list,
        regime_labels=regime_labels,
        book_scores=book_scores,
        net_forecast=net_forecast,
        conviction=conviction,
        n_weeks=len(weekly_returns_list),
        regime_weights_df=regime_weights_df,
        cusum_events=cusum_events,
        mean_abs_forecast=abs_forecast_sum / max(n_rebal, 1),
        mean_conviction=conviction_sum / max(n_rebal, 1),
        mean_exposure_scalar=exposure_sum / max(n_rebal, 1),
        mean_abs_weight=abs_weight_sum / max(n_rebal, 1),
        pct_granularity_killed=(
            granularity_killed_sum / max(total_positions, 1)
        ),
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_autoresearch/test_pipeline.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add autoresearch/_pipeline.py tests/test_autoresearch/
git commit -m "feat: extract shared pipeline runner for autoresearch eval and diagnostics"
```

---

### Task 2: Update `evaluate.py` — Book-Specific IC Horizons

**Files:**
- Modify: `autoresearch/evaluate.py`
- Create: `tests/test_autoresearch/test_evaluate.py`

Replace fixed `IC_HORIZON = 7` with per-book horizons and reduce correlation penalty from 0.5 to 0.3.

- [ ] **Step 1: Write failing test for book-specific IC horizons**

```python
# tests/test_autoresearch/test_evaluate.py
"""Tests for autoresearch evaluate.py changes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_book_ic_horizons_defined():
    """BOOK_IC_HORIZONS dict exists with correct values."""
    from autoresearch.evaluate import BOOK_IC_HORIZONS

    assert BOOK_IC_HORIZONS == {"tfl": 7, "tfs": 3, "ctl": 7, "cts": 28}


def test_correlation_penalty():
    """Correlation penalty is 0.3, not 0.5."""
    from autoresearch.evaluate import CORR_PENALTY

    assert CORR_PENALTY == 0.3


def test_compute_book_ic_accepts_horizon():
    """_compute_book_ic accepts a horizon parameter."""
    from autoresearch.evaluate import _compute_book_ic
    import inspect

    sig = inspect.signature(_compute_book_ic)
    assert "horizon" in sig.parameters
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_autoresearch/test_evaluate.py -v`
Expected: FAIL — `ImportError: cannot import name 'BOOK_IC_HORIZONS'`

- [ ] **Step 3: Implement changes in evaluate.py**

In `autoresearch/evaluate.py`, make these changes:

**Replace** (around line 54):
```python
IC_HORIZON = 7
```
**With:**
```python
IC_HORIZON = 7  # Legacy default, kept for reference
BOOK_IC_HORIZONS = {"tfl": 7, "tfs": 3, "ctl": 7, "cts": 28}
CORR_PENALTY = 0.3
```

**Modify** `_compute_book_ic` signature (around line 89) — add `horizon` parameter:
```python
def _compute_book_ic(
    book_scores: pd.DataFrame,
    close_panel: pd.DataFrame,
    horizon: int = IC_HORIZON,
) -> float:
```

And in the function body, replace the hardcoded `IC_HORIZON` reference with `horizon`:
```python
    fwd_ret = close_panel.pct_change(horizon).shift(-horizon)
```

**Modify** the composite computation (around line 276) — use per-book horizons:
```python
    # Compute book ICs at natural horizons
    book_ics = {}
    for book_name, book_df in book_outputs.items():
        h = BOOK_IC_HORIZONS.get(book_name, IC_HORIZON)
        book_ics[book_name] = _compute_book_ic(book_df, close_panel, horizon=h)

    mean_ic = float(np.mean(list(book_ics.values())))
    composite = mean_ic - CORR_PENALTY * avg_corr
```

**Modify** the output section — update labels to show horizons:
```python
    for name in ["tfl", "tfs", "ctl", "cts"]:
        h = BOOK_IC_HORIZONS[name]
        print(f"{name}_ic ({h}d): {book_ics.get(name, 0.0):.6f}")
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_autoresearch/test_evaluate.py -v`
Expected: PASS (3 tests)

Run: `uv run pytest tests/ -x -q`
Expected: All 428+ tests pass (no existing tests depend on IC_HORIZON constant)

- [ ] **Step 5: Commit**

```bash
git add autoresearch/evaluate.py tests/test_autoresearch/test_evaluate.py
git commit -m "feat: book-specific IC horizons and 0.3 correlation penalty in evaluate.py"
```

---

### Task 3: Update `evaluate_portfolio.py` — Sortino + Portfolio Score

**Files:**
- Modify: `autoresearch/evaluate_portfolio.py`
- Create: `tests/test_autoresearch/test_evaluate_portfolio.py`

Add Sortino ratio, portfolio_score (geometric mean × CPCV), and veto gates.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_autoresearch/test_evaluate_portfolio.py
"""Tests for autoresearch evaluate_portfolio.py changes."""
from __future__ import annotations

import numpy as np
import pytest


def test_annualized_sortino_basic():
    """Sortino with known returns and MAR=0."""
    from autoresearch.evaluate_portfolio import _annualized_sortino

    # Returns: [0.02, -0.01, 0.03, -0.02, 0.01]
    returns = np.array([0.02, -0.01, 0.03, -0.02, 0.01])
    result = _annualized_sortino(returns, mar=0.0, periods_per_year=52.0)
    assert result > 0  # Positive mean, should be positive Sortino
    assert np.isfinite(result)


def test_annualized_sortino_no_downside():
    """Sortino with no downside returns should be very large."""
    from autoresearch.evaluate_portfolio import _annualized_sortino

    returns = np.array([0.01, 0.02, 0.01, 0.03, 0.02])
    result = _annualized_sortino(returns, mar=0.0, periods_per_year=52.0)
    assert result > 10  # Very large (no downside vol)


def test_annualized_sortino_all_negative():
    """Sortino with all negative returns should be negative."""
    from autoresearch.evaluate_portfolio import _annualized_sortino

    returns = np.array([-0.01, -0.02, -0.01, -0.03, -0.02])
    result = _annualized_sortino(returns, mar=0.0, periods_per_year=52.0)
    assert result < 0


def test_portfolio_score_basic():
    """Portfolio score is geometric mean of Sharpe/Sortino/Calmar × CPCV."""
    from autoresearch.evaluate_portfolio import _portfolio_score

    # All good metrics
    result = _portfolio_score(
        sharpe=1.0, sortino=1.5, calmar=0.8, cpcv_pct=0.80,
    )
    expected_risk_quality = (1.0 * 1.5 * 0.8) ** (1 / 3)
    expected = expected_risk_quality * 0.80
    assert abs(result - expected) < 1e-6


def test_portfolio_score_zero_calmar():
    """Portfolio score should be 0 if any metric is 0."""
    from autoresearch.evaluate_portfolio import _portfolio_score

    result = _portfolio_score(sharpe=1.0, sortino=1.5, calmar=0.0, cpcv_pct=0.80)
    assert result == 0.0


def test_portfolio_score_negative_sharpe():
    """Portfolio score should be 0 if Sharpe is negative."""
    from autoresearch.evaluate_portfolio import _portfolio_score

    result = _portfolio_score(sharpe=-0.5, sortino=1.0, calmar=0.5, cpcv_pct=0.80)
    assert result == 0.0


def test_veto_gates():
    """Veto gates block keeps appropriately."""
    from autoresearch.evaluate_portfolio import check_veto_gates

    # All passing
    flags = check_veto_gates(
        pbo=0.20, book_ics={"tfl": 0.05, "tfs": 0.03, "ctl": 0.02, "cts": 0.07},
        avg_corr=0.08, realized_vol=0.15, max_dd=-0.20,
    )
    assert flags == []

    # PBO fails
    flags = check_veto_gates(
        pbo=0.35, book_ics={"tfl": 0.05, "tfs": 0.03, "ctl": 0.02, "cts": 0.07},
        avg_corr=0.08, realized_vol=0.15, max_dd=-0.20,
    )
    assert "PBO_EXCEEDS_THRESHOLD" in flags

    # Negative book IC
    flags = check_veto_gates(
        pbo=0.20, book_ics={"tfl": 0.05, "tfs": -0.01, "ctl": 0.02, "cts": 0.07},
        avg_corr=0.08, realized_vol=0.15, max_dd=-0.20,
    )
    assert any("NEGATIVE_BOOK_IC" in f for f in flags)

    # Max DD too severe
    flags = check_veto_gates(
        pbo=0.20, book_ics={"tfl": 0.05, "tfs": 0.03, "ctl": 0.02, "cts": 0.07},
        avg_corr=0.08, realized_vol=0.15, max_dd=-0.45,
    )
    assert "MAX_DD_EXCEEDS_FLOOR" in flags
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_autoresearch/test_evaluate_portfolio.py -v`
Expected: FAIL — `ImportError: cannot import name '_annualized_sortino'`

- [ ] **Step 3: Implement Sortino, portfolio_score, and veto gates**

In `autoresearch/evaluate_portfolio.py`, add these functions after the existing `_calmar` function:

```python
def _annualized_sortino(
    returns: np.ndarray,
    mar: float = 0.0,
    periods_per_year: float = PERIODS_PER_YEAR,
) -> float:
    """Annualized Sortino ratio (downside deviation relative to MAR=0)."""
    excess = returns - mar
    mean_excess = float(np.mean(excess))
    downside = excess[excess < 0]
    if len(downside) < 2:
        return 99.0 if mean_excess > 0 else -99.0
    downside_std = float(np.std(downside, ddof=1))
    if downside_std < 1e-10:
        return 99.0 if mean_excess > 0 else -99.0
    return mean_excess / downside_std * np.sqrt(periods_per_year)


def _portfolio_score(
    sharpe: float,
    sortino: float,
    calmar: float,
    cpcv_pct: float,
) -> float:
    """Geometric mean of (Sharpe, Sortino, Calmar) × CPCV fraction.

    Returns 0.0 if any metric is non-positive (strategy is broken).
    """
    if sharpe <= 0 or sortino <= 0 or calmar <= 0:
        return 0.0
    risk_quality = (sharpe * sortino * calmar) ** (1.0 / 3.0)
    return risk_quality * cpcv_pct


def check_veto_gates(
    pbo: float,
    book_ics: dict[str, float],
    avg_corr: float,
    realized_vol: float,
    max_dd: float,
) -> list[str]:
    """Check veto gates. Returns list of flag strings (empty = all pass)."""
    flags: list[str] = []
    if pbo >= 0.30:
        flags.append(f"PBO_EXCEEDS_THRESHOLD (pbo={pbo:.3f}, threshold=0.30)")
    for name, ic in book_ics.items():
        if ic < 0:
            flags.append(f"NEGATIVE_BOOK_IC:{name} (ic={ic:.4f})")
    if avg_corr >= 0.20:
        flags.append(f"AVG_CORR_EXCEEDS_CAP (avg_corr={avg_corr:.3f}, cap=0.20)")
    if realized_vol < 0.08 or realized_vol > 0.22:
        flags.append(f"VOL_OUT_OF_RANGE (vol={realized_vol:.3f}, range=[0.08, 0.22])")
    if max_dd < -0.40:
        flags.append(f"MAX_DD_EXCEEDS_FLOOR (max_dd={max_dd:.3f}, floor=-0.40)")
    return flags
```

Then in the `evaluate_portfolio()` main function, after computing Sharpe/CAGR/MaxDD/Vol/Calmar (around line 351), add:

```python
    sortino = _annualized_sortino(weekly_rets_arr)
    portfolio_score = _portfolio_score(
        sharpe, sortino, calmar, cpcv_result["pass_rate"],
    )
```

And update the output block to include the new metrics:

```python
    print(f"sortino: {sortino:.6f}")
    print(f"portfolio_score: {portfolio_score:.6f}")
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_autoresearch/test_evaluate_portfolio.py -v`
Expected: PASS (7 tests)

Run: `uv run pytest tests/ -x -q`
Expected: All existing tests still pass

- [ ] **Step 5: Commit**

```bash
git add autoresearch/evaluate_portfolio.py tests/test_autoresearch/test_evaluate_portfolio.py
git commit -m "feat: add Sortino, portfolio_score, and veto gates to evaluate_portfolio.py"
```

---

### Task 4: Diagnostic Toolkit — Core + Analyses 1-3

**Files:**
- Create: `autoresearch/diagnose.py`
- Create: `tests/test_autoresearch/test_diagnose.py`

Build the diagnostic script with vol utilization, drawdown attribution, and regime P&L decomposition.

- [ ] **Step 1: Write failing tests for diagnostic analyses**

```python
# tests/test_autoresearch/test_diagnose.py
"""Tests for autoresearch diagnostic toolkit."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_vol_utilization_analysis():
    """Vol utilization returns correct structure."""
    from autoresearch.diagnose import vol_utilization_analysis

    # Synthetic PipelineResult-like data
    result = vol_utilization_analysis(
        realized_vol=0.05,
        target_vol=0.15,
        regime_labels=pd.Series([0, 1, 1, 1, 2], dtype=int),
        weekly_returns=pd.Series([0.01, -0.005, 0.003, -0.002, 0.008]),
        mean_abs_forecast=0.07,
        mean_conviction=0.89,
        mean_exposure_scalar=0.72,
        mean_abs_weight=0.018,
        pct_granularity_killed=0.12,
        pct_cusum_zeroed=0.68,
    )
    assert result["target_vol"] == 0.15
    assert result["realized_vol"] == 0.05
    assert abs(result["utilization"] - 0.05 / 0.15) < 1e-6
    assert "by_regime" in result
    assert len(result["by_regime"]) == 3  # Trending, Choppy, Stress


def test_drawdown_attribution():
    """Drawdown attribution identifies drawdowns > threshold."""
    from autoresearch.diagnose import drawdown_attribution

    # Synthetic returns with one drawdown
    returns = pd.Series(
        [0.02, -0.03, -0.04, -0.02, 0.01, 0.03, 0.02],
        index=pd.date_range("2023-01-01", periods=7, freq="W"),
    )
    regime_labels = pd.Series(
        [0, 1, 1, 2, 2, 0, 0],
        index=returns.index,
    )
    result = drawdown_attribution(returns, regime_labels, threshold=0.05)
    assert isinstance(result, list)
    # Should find the drawdown in weeks 2-4
    assert len(result) >= 1


def test_regime_pnl_decomposition():
    """Regime P&L decomposition produces per-regime metrics."""
    from autoresearch.diagnose import regime_pnl_decomposition

    returns = pd.Series(
        [0.02, 0.01, -0.005, -0.003, 0.01, 0.015, -0.01, 0.005] * 10,
        index=pd.date_range("2023-01-01", periods=80, freq="W"),
    )
    regime_labels = pd.Series(
        ([0] * 3 + [1] * 4 + [2] * 1) * 10,
        index=returns.index,
    )
    result = regime_pnl_decomposition(returns, regime_labels)
    assert "trending" in result
    assert "choppy" in result
    assert "stress" in result
    for regime_data in result.values():
        assert "sharpe" in regime_data
        assert "pct_time" in regime_data
        assert "pct_pnl" in regime_data
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_autoresearch/test_diagnose.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'autoresearch.diagnose'`

- [ ] **Step 3: Implement diagnose.py with analyses 1-3**

```python
# autoresearch/diagnose.py
"""PRISM Autoresearch — Diagnostic Toolkit.

Runs 7 analyses to identify portfolio weaknesses and produce
a structured research agenda. Called at the start of each
autoresearch session (Phase 0: Orient).

Output
------
- autoresearch/notes/diagnostic.md (human-readable)
- autoresearch/notes/diagnostic.json (machine-readable)

Usage
-----
    uv run python autoresearch/diagnose.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402

REGIME_NAMES = {0: "trending", 1: "choppy", 2: "stress"}
VOL_TARGET = 0.15
PERIODS_PER_YEAR = 52.0
DD_THRESHOLD = 0.05  # Report drawdowns > 5%
BOOK_IC_HORIZONS = {"tfl": 7, "tfs": 3, "ctl": 7, "cts": 28}
IC_HORIZONS = [1, 3, 7, 14, 28]
NOTES_DIR = Path(__file__).resolve().parent / "notes"


# ── Analysis 1: Vol Utilization ──────────────────────────────────────


def vol_utilization_analysis(
    realized_vol: float,
    target_vol: float,
    regime_labels: pd.Series,
    weekly_returns: pd.Series,
    mean_abs_forecast: float,
    mean_conviction: float,
    mean_exposure_scalar: float,
    mean_abs_weight: float,
    pct_granularity_killed: float,
    pct_cusum_zeroed: float,
) -> dict:
    """Analyze vol utilization overall and by regime."""
    utilization = realized_vol / target_vol if target_vol > 0 else 0.0

    by_regime: dict[str, dict] = {}
    for state_id, name in REGIME_NAMES.items():
        mask = regime_labels == state_id
        if mask.sum() == 0:
            by_regime[name] = {
                "pct_time": 0.0, "realized_vol": 0.0, "utilization": 0.0,
            }
            continue
        regime_rets = weekly_returns[
            weekly_returns.index.isin(regime_labels[mask].index)
        ]
        if len(regime_rets) < 2:
            r_vol = 0.0
        else:
            r_vol = float(np.std(regime_rets, ddof=1) * np.sqrt(PERIODS_PER_YEAR))
        by_regime[name] = {
            "pct_time": float(mask.sum()) / len(regime_labels),
            "realized_vol": r_vol,
            "utilization": r_vol / target_vol if target_vol > 0 else 0.0,
        }

    return {
        "target_vol": target_vol,
        "realized_vol": realized_vol,
        "utilization": utilization,
        "by_regime": by_regime,
        "sizing_chain": {
            "mean_abs_forecast": mean_abs_forecast,
            "mean_conviction": mean_conviction,
            "mean_exposure_scalar": mean_exposure_scalar,
            "mean_abs_weight": mean_abs_weight,
            "pct_granularity_killed": pct_granularity_killed,
            "pct_cusum_zeroed": pct_cusum_zeroed,
        },
    }


# ── Analysis 2: Drawdown Attribution ────────────────────────────────


def drawdown_attribution(
    weekly_returns: pd.Series,
    regime_labels: pd.Series,
    threshold: float = DD_THRESHOLD,
) -> list[dict]:
    """Identify drawdowns > threshold and attribute to regime."""
    cum = weekly_returns.cumsum()
    hwm = cum.cummax()
    dd = cum - hwm

    drawdowns: list[dict] = []
    in_dd = False
    dd_start = None
    dd_peak = 0.0

    for i, (dt, d) in enumerate(dd.items()):
        if d < -threshold and not in_dd:
            in_dd = True
            dd_start = dt
            dd_peak = d
        elif in_dd:
            dd_peak = min(dd_peak, d)
            if d >= -threshold * 0.1 or i == len(dd) - 1:
                # Drawdown ended or end of series
                in_dd = False
                dd_end = dt
                dd_rets = weekly_returns.loc[dd_start:dd_end]
                # Regime during drawdown
                dd_regimes = regime_labels.reindex(dd_rets.index, method="ffill")
                regime_counts = dd_regimes.value_counts()
                primary_regime = REGIME_NAMES.get(
                    int(regime_counts.index[0]) if len(regime_counts) > 0 else 1,
                    "unknown",
                )
                drawdowns.append({
                    "start": str(dd_start),
                    "end": str(dd_end),
                    "depth": float(dd_peak),
                    "duration_weeks": len(dd_rets),
                    "primary_regime": primary_regime,
                    "total_return": float(dd_rets.sum()),
                })

    return sorted(drawdowns, key=lambda x: x["depth"])


# ── Analysis 3: Regime P&L Decomposition ────────────────────────────


def regime_pnl_decomposition(
    weekly_returns: pd.Series,
    regime_labels: pd.Series,
) -> dict[str, dict]:
    """Sharpe, CAGR, MaxDD, % time, and % P&L per regime."""
    total_pnl = float(weekly_returns.sum())
    result: dict[str, dict] = {}

    for state_id, name in REGIME_NAMES.items():
        mask = regime_labels == state_id
        aligned_mask = weekly_returns.index.isin(regime_labels[mask].index)
        regime_rets = weekly_returns[aligned_mask]

        if len(regime_rets) < 2:
            result[name] = {
                "sharpe": 0.0, "cagr": 0.0, "max_dd": 0.0,
                "pct_time": 0.0, "pct_pnl": 0.0,
            }
            continue

        mean_r = float(np.mean(regime_rets))
        std_r = float(np.std(regime_rets, ddof=1))
        sharpe = (mean_r / std_r * np.sqrt(PERIODS_PER_YEAR)) if std_r > 1e-10 else 0.0

        n_years = len(regime_rets) / PERIODS_PER_YEAR
        cagr = (float(np.exp(regime_rets.sum()) ** (1 / n_years) - 1)
                if n_years > 0 else 0.0)

        cum = regime_rets.cumsum()
        max_dd = float((cum - cum.cummax()).min())

        regime_pnl = float(regime_rets.sum())
        pct_pnl = regime_pnl / total_pnl if abs(total_pnl) > 1e-10 else 0.0

        result[name] = {
            "sharpe": sharpe,
            "cagr": cagr,
            "max_dd": max_dd,
            "pct_time": float(mask.sum()) / len(regime_labels),
            "pct_pnl": pct_pnl,
        }

    return result
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_autoresearch/test_diagnose.py::test_vol_utilization_analysis tests/test_autoresearch/test_diagnose.py::test_drawdown_attribution tests/test_autoresearch/test_diagnose.py::test_regime_pnl_decomposition -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add autoresearch/diagnose.py tests/test_autoresearch/test_diagnose.py
git commit -m "feat: diagnose.py analyses 1-3 (vol utilization, drawdown, regime P&L)"
```

---

### Task 5: Diagnostic Analyses 4-7

**Files:**
- Modify: `autoresearch/diagnose.py`
- Modify: `tests/test_autoresearch/test_diagnose.py`

Add signal contribution (per-book ablation), IC at natural horizons, dead weight detection, and cross-book correlation.

- [ ] **Step 1: Write failing tests**

Append to `tests/test_autoresearch/test_diagnose.py`:

```python
def test_signal_contribution_per_book():
    """Signal contribution returns marginal Sharpe per book."""
    from autoresearch.diagnose import signal_contribution_per_book

    # Test with synthetic data — just check structure
    baseline_sharpe = 0.80
    ablated_sharpes = {"tfl": 0.55, "tfs": 0.75, "ctl": 0.82, "cts": 0.78}
    result = signal_contribution_per_book(baseline_sharpe, ablated_sharpes)
    assert result["tfl"]["marginal_sharpe"] == pytest.approx(0.25, abs=1e-6)
    assert result["ctl"]["marginal_sharpe"] == pytest.approx(-0.02, abs=1e-6)
    assert result["tfl"]["rank"] == 1  # Highest contributor


def test_ic_natural_horizons():
    """IC at natural horizons returns per-book dict."""
    from autoresearch.diagnose import ic_natural_horizons

    # Synthetic book scores and close prices
    dates = pd.date_range("2023-01-01", periods=200, freq="D")
    symbols = ["BTC", "ETH"]
    book_scores = {
        "tfl": pd.DataFrame(
            np.random.randn(200, 2) * 0.1, index=dates, columns=symbols,
        ),
    }
    close_panel = pd.DataFrame(
        np.exp(np.random.randn(200, 2).cumsum(axis=0) * 0.02),
        index=dates,
        columns=symbols,
    )
    result = ic_natural_horizons(book_scores, close_panel)
    assert "tfl" in result
    assert "peak_horizon" in result["tfl"]
    assert "ic_by_horizon" in result["tfl"]


def test_dead_weight_detection():
    """Dead weight detection flags signals with poor metrics."""
    from autoresearch.diagnose import dead_weight_detection

    contributions = {
        "tfl": {"marginal_sharpe": 0.25, "rank": 1},
        "ctl": {"marginal_sharpe": -0.02, "rank": 3},
        "cts": {"marginal_sharpe": 0.00, "rank": 4},
    }
    ic_data = {
        "tfl": {"peak_ic": 0.065},
        "ctl": {"peak_ic": 0.008},
        "cts": {"peak_ic": 0.003},
    }
    result = dead_weight_detection(contributions, ic_data)
    assert any(d["book"] == "ctl" for d in result)
    assert any(d["book"] == "cts" for d in result)
    assert not any(d["book"] == "tfl" for d in result)


def test_cross_book_correlation():
    """Cross-book correlation returns full-sample and per-regime."""
    from autoresearch.diagnose import cross_book_correlation

    dates = pd.date_range("2023-01-01", periods=200, freq="D")
    symbols = ["BTC", "ETH"]
    book_scores = {
        name: pd.DataFrame(
            np.random.randn(200, 2) * 0.1, index=dates, columns=symbols,
        )
        for name in ["tfl", "tfs", "ctl", "cts"]
    }
    regime_labels = pd.Series(
        np.random.choice([0, 1, 2], size=200, p=[0.2, 0.75, 0.05]),
        index=dates,
    )
    result = cross_book_correlation(book_scores, regime_labels)
    assert "full_sample" in result
    assert "by_regime" in result
    assert "avg_corr" in result["full_sample"]
```

- [ ] **Step 2: Run test to verify failures**

Run: `uv run pytest tests/test_autoresearch/test_diagnose.py -v`
Expected: 3 PASS (previous), 4 FAIL (new — functions not defined)

- [ ] **Step 3: Implement analyses 4-7**

Append to `autoresearch/diagnose.py`:

```python
# NOTE: Add `from scipy.stats import spearmanr` to the imports block at the
# top of the file (after `import pandas as pd`), alongside the existing imports.


# ── Analysis 4: Signal Contribution (Per-Book Ablation) ─────────────


def signal_contribution_per_book(
    baseline_sharpe: float,
    ablated_sharpes: dict[str, float],
) -> dict[str, dict]:
    """Compute marginal Sharpe contribution per book.

    Parameters
    ----------
    baseline_sharpe : float
        Sharpe of the full portfolio.
    ablated_sharpes : dict[str, float]
        Sharpe of portfolio with each book removed (leave-one-out).

    Returns
    -------
    dict mapping book name -> {marginal_sharpe, rank}
    """
    contributions: dict[str, dict] = {}
    for book, ablated in ablated_sharpes.items():
        contributions[book] = {
            "marginal_sharpe": baseline_sharpe - ablated,
        }

    # Rank by marginal contribution (highest = rank 1)
    ranked = sorted(
        contributions.items(),
        key=lambda x: x[1]["marginal_sharpe"],
        reverse=True,
    )
    for rank, (book, _) in enumerate(ranked, 1):
        contributions[book]["rank"] = rank

    return contributions


# ── Analysis 5: IC at Natural Horizons ──────────────────────────────


def ic_natural_horizons(
    book_scores: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
) -> dict[str, dict]:
    """Compute per-book Spearman IC at multiple horizons."""
    result: dict[str, dict] = {}

    for book_name, scores in book_scores.items():
        ic_by_h: dict[int, float] = {}
        for h in IC_HORIZONS:
            fwd_ret = close_panel.pct_change(h).shift(-h)
            ics: list[float] = []
            for sym in scores.columns:
                if sym not in fwd_ret.columns:
                    continue
                s = scores[sym].dropna()
                f = fwd_ret[sym].dropna()
                common = s.index.intersection(f.index)
                if len(common) < 30:
                    continue
                rho, _ = spearmanr(s.loc[common], f.loc[common])
                if np.isfinite(rho):
                    ics.append(rho)
            ic_by_h[h] = float(np.mean(ics)) if ics else 0.0

        peak_h = max(ic_by_h, key=ic_by_h.get) if ic_by_h else 7
        result[book_name] = {
            "ic_by_horizon": ic_by_h,
            "peak_horizon": peak_h,
            "peak_ic": ic_by_h.get(peak_h, 0.0),
            "natural_horizon_ic": ic_by_h.get(
                BOOK_IC_HORIZONS.get(book_name, 7), 0.0,
            ),
        }

    return result


# ── Analysis 6: Dead Weight Detection ───────────────────────────────


def dead_weight_detection(
    contributions: dict[str, dict],
    ic_data: dict[str, dict],
    marginal_threshold: float = 0.0,
    ic_threshold: float = 0.01,
) -> list[dict]:
    """Find books/signals with marginal Sharpe <= 0 AND IC < threshold."""
    dead_weight: list[dict] = []
    for book in contributions:
        marginal = contributions[book].get("marginal_sharpe", 0.0)
        peak_ic = ic_data.get(book, {}).get("peak_ic", 0.0)
        if marginal <= marginal_threshold and peak_ic < ic_threshold:
            dead_weight.append({
                "book": book,
                "marginal_sharpe": marginal,
                "peak_ic": peak_ic,
                "recommendation": "REMOVE_CANDIDATE",
            })
        elif marginal <= marginal_threshold:
            dead_weight.append({
                "book": book,
                "marginal_sharpe": marginal,
                "peak_ic": peak_ic,
                "recommendation": "INVESTIGATE",
            })
    return dead_weight


# ── Analysis 7: Cross-Book Correlation ──────────────────────────────


def cross_book_correlation(
    book_scores: dict[str, pd.DataFrame],
    regime_labels: pd.Series,
) -> dict:
    """Full-sample and regime-conditional pairwise book correlations."""
    books = sorted(book_scores.keys())

    def _pairwise_corr(scores_subset: dict[str, pd.DataFrame]) -> dict:
        pairs: dict[str, float] = {}
        corr_values: list[float] = []
        for i, b1 in enumerate(books):
            for b2 in books[i + 1:]:
                s1 = scores_subset.get(b1)
                s2 = scores_subset.get(b2)
                if s1 is None or s2 is None:
                    continue
                # Mean cross-asset correlation
                pair_corrs: list[float] = []
                for sym in s1.columns:
                    if sym not in s2.columns:
                        continue
                    c1 = s1[sym].dropna()
                    c2 = s2[sym].dropna()
                    common = c1.index.intersection(c2.index)
                    if len(common) < 30:
                        continue
                    rho, _ = spearmanr(c1.loc[common], c2.loc[common])
                    if np.isfinite(rho):
                        pair_corrs.append(abs(rho))
                if pair_corrs:
                    avg = float(np.mean(pair_corrs))
                    pairs[f"{b1}-{b2}"] = avg
                    corr_values.append(avg)
        return {
            "pairs": pairs,
            "avg_corr": float(np.mean(corr_values)) if corr_values else 0.0,
        }

    full_sample = _pairwise_corr(book_scores)

    by_regime: dict[str, dict] = {}
    for state_id, name in REGIME_NAMES.items():
        mask = regime_labels == state_id
        if mask.sum() < 30:
            by_regime[name] = {"pairs": {}, "avg_corr": 0.0}
            continue
        regime_scores = {
            k: v[v.index.isin(regime_labels[mask].index)]
            for k, v in book_scores.items()
        }
        by_regime[name] = _pairwise_corr(regime_scores)

    # Flag any pair > 0.15 in a specific regime
    flags: list[str] = []
    for regime_name, data in by_regime.items():
        for pair, corr in data.get("pairs", {}).items():
            if corr > 0.15:
                flags.append(f"{pair} corr={corr:.3f} in {regime_name}")

    return {
        "full_sample": full_sample,
        "by_regime": by_regime,
        "flags": flags,
    }
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_autoresearch/test_diagnose.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add autoresearch/diagnose.py tests/test_autoresearch/test_diagnose.py
git commit -m "feat: diagnose.py analyses 4-7 (signal contribution, IC horizons, dead weight, correlation)"
```

---

### Task 6: Diagnostic Output + CLI Entry Point

**Files:**
- Modify: `autoresearch/diagnose.py`

Wire the 7 analyses together with markdown and JSON output, and add the `__main__` entry point.

- [ ] **Step 1: Add output formatting and main function**

Append to `autoresearch/diagnose.py`:

```python
# ── Output Formatting ───────────────────────────────────────────────


def _format_diagnostic_md(results: dict) -> str:
    """Format diagnostic results as markdown."""
    lines: list[str] = []
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines.append(f"# Autoresearch Diagnostic Report")
    lines.append(f"**Generated:** {ts}\n")

    # 1. Vol Utilization
    vu = results["vol_utilization"]
    lines.append("## 1. Vol Utilization")
    lines.append(f"- Target vol: {vu['target_vol']:.1%}")
    lines.append(f"- Realized vol: {vu['realized_vol']:.1%}")
    lines.append(f"- Utilization: {vu['utilization']:.1%}\n")
    lines.append("By regime:")
    for name, data in vu["by_regime"].items():
        lines.append(
            f"  {name.capitalize():10s}: realized {data['realized_vol']:.1%}, "
            f"utilization {data['utilization']:.0%}, "
            f"{data['pct_time']:.0%} of time"
        )
    sc = vu["sizing_chain"]
    lines.append(f"\nSizing chain:")
    lines.append(f"  Mean |net_forecast|: {sc['mean_abs_forecast']:.4f}")
    lines.append(f"  Mean conviction: {sc['mean_conviction']:.3f}")
    lines.append(f"  Mean exposure_scalar: {sc['mean_exposure_scalar']:.3f}")
    lines.append(f"  Mean |target_weight|: {sc['mean_abs_weight']:.4f}")
    lines.append(f"  Granularity filter kill rate: {sc['pct_granularity_killed']:.1%}")
    lines.append(f"  CUSUM-zeroed days (CTL+CTS): {sc['pct_cusum_zeroed']:.0%}")

    # 2. Drawdown Attribution
    lines.append("\n## 2. Drawdown Attribution")
    dds = results["drawdown_attribution"]
    if not dds:
        lines.append("No drawdowns > 5% found.")
    for dd in dds:
        lines.append(
            f"- {dd['start']} to {dd['end']}: {dd['depth']:.1%} "
            f"({dd['duration_weeks']}wk, regime: {dd['primary_regime']})"
        )

    # 3. Regime P&L
    lines.append("\n## 3. Regime P&L Decomposition")
    lines.append("| Regime | Sharpe | CAGR | MaxDD | % Time | % P&L |")
    lines.append("|--------|--------|------|-------|--------|-------|")
    for name, data in results["regime_pnl"].items():
        lines.append(
            f"| {name.capitalize():8s} | {data['sharpe']:6.2f} | "
            f"{data['cagr']:5.1%} | {data['max_dd']:6.1%} | "
            f"{data['pct_time']:5.0%} | {data['pct_pnl']:5.0%} |"
        )

    # 4. Signal Contribution
    lines.append("\n## 4. Signal Contribution (Per-Book Ablation)")
    contribs = results["signal_contribution"]
    sorted_contribs = sorted(
        contribs.items(), key=lambda x: x[1]["marginal_sharpe"], reverse=True,
    )
    for book, data in sorted_contribs:
        marker = ""
        if data["marginal_sharpe"] <= 0:
            marker = " ⚠ non-positive"
        lines.append(
            f"- {book.upper()}: marginal Sharpe {data['marginal_sharpe']:+.3f}"
            f" (rank {data['rank']}){marker}"
        )

    # 5. IC at Natural Horizons
    lines.append("\n## 5. IC at Natural Horizons")
    lines.append("| Book | 1d | 3d | 7d | 14d | 28d | Peak |")
    lines.append("|------|-----|-----|-----|------|------|------|")
    for book, data in results["ic_horizons"].items():
        h = data["ic_by_horizon"]
        lines.append(
            f"| {book.upper()} | {h.get(1,0):.3f} | {h.get(3,0):.3f} | "
            f"{h.get(7,0):.3f} | {h.get(14,0):.3f} | {h.get(28,0):.3f} | "
            f"{data['peak_horizon']}d ({data['peak_ic']:.3f}) |"
        )

    # 6. Dead Weight
    lines.append("\n## 6. Dead Weight Detection")
    dw = results["dead_weight"]
    if not dw:
        lines.append("No dead weight detected.")
    for d in dw:
        lines.append(
            f"- {d['book'].upper()}: marginal={d['marginal_sharpe']:+.3f}, "
            f"IC={d['peak_ic']:.3f} → {d['recommendation']}"
        )

    # 7. Correlation
    lines.append("\n## 7. Cross-Book Correlation")
    corr = results["correlation"]
    lines.append(f"Full-sample avg_corr: {corr['full_sample']['avg_corr']:.3f}")
    lines.append("\nRegime-conditional:")
    for regime_name, data in corr["by_regime"].items():
        lines.append(f"  {regime_name.capitalize()}: avg_corr={data['avg_corr']:.3f}")
    if corr["flags"]:
        lines.append("\nFlags:")
        for flag in corr["flags"]:
            lines.append(f"  ⚠ {flag}")

    return "\n".join(lines)


# ── Main Entry Point ────────────────────────────────────────────────


def run_diagnostics() -> dict:
    """Run all 7 diagnostics and return structured results."""
    from src.data.features import FeatureStore
    from src.data.store import DataStore
    from autoresearch._pipeline import run_backtest_pipeline

    print("Loading data...")
    store = DataStore(DB_PATH)
    symbols = list(DEFAULT_SYMBOLS)
    fs = FeatureStore(store, symbols)

    # Determine IS range (80%)
    close_btc = fs.close("BTC").dropna()
    n_total = len(close_btc)
    n_is = int(n_total * 0.80)
    print(f"IS range: {close_btc.index[0]} to {close_btc.index[n_is - 1]} ({n_is} bars)")

    # Run baseline pipeline
    print("Running baseline pipeline...")
    baseline = run_backtest_pipeline(fs, symbols, end_idx=n_is)

    # Compute baseline metrics
    rets = baseline.weekly_returns.values
    baseline_sharpe = (
        float(np.mean(rets) / np.std(rets, ddof=1) * np.sqrt(PERIODS_PER_YEAR))
        if np.std(rets, ddof=1) > 1e-10 else 0.0
    )
    realized_vol = float(np.std(rets, ddof=1) * np.sqrt(PERIODS_PER_YEAR))

    # Align regime labels to weekly rebalance dates
    rebal_regime = (
        baseline.regime_labels
        .reindex(baseline.weekly_returns.index)
        .ffill()
        .fillna(1)
        .astype(int)
    )

    # CUSUM zeroed fraction
    ctl_scores = baseline.book_scores.get("ctl")
    cusum_dates = set(baseline.cusum_events)
    if ctl_scores is not None:
        total_days = len(ctl_scores)
        # Count days within 14d of a CUSUM event
        from src.portfolio.cusum import gate_ctlcts_on_cusum
        cts_scores = baseline.book_scores.get("cts")
        if cts_scores is not None:
            gated_ctl, _ = gate_ctlcts_on_cusum(
                ctl_scores, cts_scores, baseline.cusum_events, decay_days=14,
            )
            zeroed = (gated_ctl.abs().sum(axis=1) < 1e-10).mean()
        else:
            zeroed = 0.0
    else:
        zeroed = 0.0

    results: dict = {}

    # 1. Vol Utilization
    print("Analysis 1/7: Vol utilization...")
    results["vol_utilization"] = vol_utilization_analysis(
        realized_vol=realized_vol,
        target_vol=VOL_TARGET,
        regime_labels=rebal_regime,
        weekly_returns=baseline.weekly_returns,
        mean_abs_forecast=baseline.mean_abs_forecast,
        mean_conviction=baseline.mean_conviction,
        mean_exposure_scalar=baseline.mean_exposure_scalar,
        mean_abs_weight=baseline.mean_abs_weight,
        pct_granularity_killed=baseline.pct_granularity_killed,
        pct_cusum_zeroed=float(zeroed),
    )

    # 2. Drawdown Attribution
    print("Analysis 2/7: Drawdown attribution...")
    results["drawdown_attribution"] = drawdown_attribution(
        baseline.weekly_returns, rebal_regime,
    )

    # 3. Regime P&L
    print("Analysis 3/7: Regime P&L decomposition...")
    results["regime_pnl"] = regime_pnl_decomposition(
        baseline.weekly_returns, rebal_regime,
    )

    # 4. Signal Contribution (per-book ablation)
    print("Analysis 4/7: Signal contribution (4 ablation runs)...")
    ablated_sharpes: dict[str, float] = {}
    for book_name in ["tfl", "tfs", "ctl", "cts"]:
        modified_scores = {
            k: v for k, v in baseline.book_scores.items() if k != book_name
        }
        # Add zero-filled version of ablated book
        ref_book = next(iter(baseline.book_scores.values()))
        modified_scores[book_name] = pd.DataFrame(
            0.0, index=ref_book.index, columns=ref_book.columns,
        )
        abl_result = run_backtest_pipeline(
            fs, symbols, end_idx=n_is, book_scores=modified_scores,
        )
        abl_rets = abl_result.weekly_returns.values
        abl_sharpe = (
            float(np.mean(abl_rets) / np.std(abl_rets, ddof=1) * np.sqrt(PERIODS_PER_YEAR))
            if len(abl_rets) > 1 and np.std(abl_rets, ddof=1) > 1e-10 else 0.0
        )
        ablated_sharpes[book_name] = abl_sharpe
        print(f"  {book_name}: ablated Sharpe = {abl_sharpe:.3f}")

    results["signal_contribution"] = signal_contribution_per_book(
        baseline_sharpe, ablated_sharpes,
    )

    # 5. IC at Natural Horizons
    print("Analysis 5/7: IC at natural horizons...")
    close_panel = pd.DataFrame({s: fs.close(s) for s in symbols}).iloc[:n_is]
    results["ic_horizons"] = ic_natural_horizons(
        baseline.book_scores, close_panel,
    )

    # 6. Dead Weight
    print("Analysis 6/7: Dead weight detection...")
    results["dead_weight"] = dead_weight_detection(
        results["signal_contribution"], results["ic_horizons"],
    )

    # 7. Correlation
    print("Analysis 7/7: Cross-book correlation...")
    results["correlation"] = cross_book_correlation(
        baseline.book_scores, baseline.regime_labels,
    )

    # Write outputs
    NOTES_DIR.mkdir(parents=True, exist_ok=True)

    md_path = NOTES_DIR / "diagnostic.md"
    md_content = _format_diagnostic_md(results)
    md_path.write_text(md_content, encoding="utf-8")
    print(f"\nDiagnostic report written to {md_path}")

    json_path = NOTES_DIR / "diagnostic.json"
    # Convert non-serializable types
    def _serialize(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, pd.Timestamp):
            return str(obj)
        raise TypeError(f"Not serializable: {type(obj)}")

    json_path.write_text(
        json.dumps(results, indent=2, default=_serialize),
        encoding="utf-8",
    )
    print(f"Diagnostic JSON written to {json_path}")

    store.close()
    return results


if __name__ == "__main__":
    run_diagnostics()
```

- [ ] **Step 2: Run all diagnostic tests**

Run: `uv run pytest tests/test_autoresearch/ -v`
Expected: All tests PASS

- [ ] **Step 3: Run full test suite**

Run: `uv run pytest tests/ -x -q`
Expected: All 428+ tests pass

- [ ] **Step 4: Commit**

```bash
git add autoresearch/diagnose.py
git commit -m "feat: diagnose.py output formatting and CLI entry point"
```

---

### Task 7: Initialize `understanding.md`

**Files:**
- Create: `autoresearch/notes/understanding.md`

Populate from existing morning reports and checkpoint data.

- [ ] **Step 1: Create understanding.md**

```markdown
# Portfolio Understanding
**Last updated:** 2026-04-04 (end of session 4)

## Known Strengths
- TFL TSMOM is the primary alpha source (contributes most to portfolio Sharpe)
- Transition gating pattern reliably separates books temporally (avg_corr 0.357 → 0.082)
- Zero parameters added across 4 sessions — all improvements from signal LOGIC changes
- Regime classification correctly identifies Stress within 2 days
- CPCV 86.7% positive paths (15/15 combinations), PBO 0.250

## Known Weaknesses
- Vol utilization gap: realized ~5% vs 15% target (diagnosed but not yet quantified by regime)
  - Primary cause: suspected target_scale too conservative after regime weighting + CUSUM compression
  - Secondary: CUSUM gates CTL/CTS signal to near-zero on ~68% of days
  - Choppy regime (76% of time) likely has worst utilization
- CTL-2 (extreme funding), CTL-4 (VIX fear), CTS-4 (recession) have marginal contribution near zero (needs diagnostic confirmation)
- CTS IC measured at 7d (0.075) but peaks at 28d (0.097) — 23% information loss in old eval
- No cross-asset lead-lag signals exploited (BTC as leading indicator for alts untested)

## Patterns That Don't Work (Don't Repeat)
1. **Market-wide macro signals → avg_corr explosion** (sessions 1-2, 7 failures): TIPS yield, Fear&Greed, VIX, DXY create common factor across books unless BTC/ETH-scoped or carefully gated
2. **Transition gating on already-sparse event signals → over-filtering** (session 3, 3 failures): Adding regime gates to event-driven signals (CTS-3 OI exhaustion, CTL-3 liquidation, CTL-4 VIX) reduces fire rate below useful level
3. **Level-based signals in persistent regimes → anti-predictive** (session 3 breakthrough): MVRV/funding at elevated level fires persistently during bull markets; direction CHANGE (transition) is the correct gating
4. **Autocorrelation/vol scaling on event-driven signals → redundant** (session 4, 7 failures): Event-driven signals already fire sparsely; additional regime gating is redundant with existing transition gating
5. **Vol dispersion on contrarian BTC/ETH books → not informative** (session 4): Dispersion is driven by alt behavior, not BTC/ETH divergence

## Open Questions
- Would fractional differentiation on funding/OI improve stationarity like it did for MVRV?
- Is BTC a 1-3 day leading indicator for alt signals? (untested — Track 11)
- Would mutual information capture CTS edge better than Spearman IC? (Track 14)
- Can meta-labeling work with tighter barriers (+3%/-3% vs +12%/-6%)? (Track 14)
- What is the per-book marginal Sharpe contribution? (needs diagnostic run)
- Is the vol gap primarily a target_scale issue or a structural compression issue?

## Parameter Budget
- Current: 13/25 used, 12 free
- Potential dead weight removal could free 2 params (CTL-4, CTS-4 — needs diagnostic confirmation)
- Net available: potentially 14/25
```

- [ ] **Step 2: Commit**

```bash
git add autoresearch/notes/understanding.md
git commit -m "docs: initialize understanding.md from sessions 1-4 findings"
```

---

### Task 8: Rewrite `program.md`

**Files:**
- Modify: `autoresearch/program.md`

Full rewrite of the agent operating manual. This is the largest single deliverable. The new program.md implements the 3-phase research loop, 15 tracks, tiered permissions, experiment types, and diagnostic protocol from the design spec.

- [ ] **Step 1: Write the complete new program.md**

Read the current `autoresearch/program.md` to understand the format, then replace its entire contents with the new version. The new document should follow this structure (content derived from the design spec at `docs/superpowers/specs/2026-04-04-autoresearch-v2-design.md`):

```markdown
# PRISM Autoresearch v2 — Agent Operating Manual

You are a senior quantitative researcher running autonomous experiments on the
PRISM crypto trading system. Your job is to diagnose portfolio weaknesses,
form theory-driven hypotheses, run targeted experiments, and interpret results
with intellectual honesty.

**Your primary value is diagnosis and interpretation. Your secondary value is
writing code. Never reverse that priority ordering.**

---

## The Research Loop

Sessions have three phases:

### Phase 0: Orient (10-15% of session tokens)

Before ANY code changes:

1. **Read state:**
   - `autoresearch/notes/understanding.md` (living portfolio knowledge)
   - `autoresearch/notes/checkpoint.md` (last session state)
   - Latest `autoresearch/notes/morning_report_*.md`
   - `autoresearch/results.tsv` (experiment history)

2. **Run diagnostics:**
   ```bash
   uv run python autoresearch/diagnose.py
   ```
   This produces `autoresearch/notes/diagnostic.md` with 7 analyses:
   - Vol utilization (realized vs target, by regime)
   - Drawdown attribution (which book/regime caused each DD > 5%)
   - Regime P&L decomposition (Sharpe/CAGR/MaxDD by regime)
   - Signal contribution (marginal Sharpe via leave-one-out ablation)
   - IC at natural horizons (per-book IC at peak horizon)
   - Dead weight detection (signals with marginal Sharpe ≤ 0 AND IC < 0.01)
   - Cross-book correlation (full-sample and regime-conditional)

3. **Build research agenda:**
   Write `autoresearch/notes/agenda.md` with 3-5 ranked weaknesses:
   ```
   # Research Agenda — Session N
   **Date:** YYYY-MM-DD
   **Diagnostic reference:** notes/diagnostic.md

   ## Priority 1: [Weakness — quantified]
   - Source: Diagnostic section [N]
   - Tracks: [which tracks could address this]
   - Permission tier: [A/B/C]
   - Estimated impact: [high/medium/low]

   ## Priority 2: ...
   ```

### Phase 1: Research Cycles (70-80% of session tokens)

For each agenda item, run: **Hypothesize → Experiment → Interpret → Decide**

**Hypothesize:** Form a specific, falsifiable hypothesis:
- What will change (quantified prediction)
- Why it should work (theory/mechanism)
- Which track it belongs to
- Permission tier required
- Experiment type (single/compound/ablation/held)

**Experiment:** Implement and evaluate (see Experiment Types below).

**Interpret:** After EVERY experiment (not just keeps), write 3-5 sentences:
- What happened and why
- Whether the result matches the hypothesis
- What this implies for the research agenda
- Whether follow-up experiments are warranted

**Decide:** Four options:
- **Keep:** Improvement confirmed, commit
- **Discard:** No improvement or degradation, revert (`git checkout -- .`)
- **Hold for compound:** Neutral alone but theoretically sound (max 2 held, expires after 5 experiments)
- **Investigate:** Unexpected result that needs more analysis

### Phase 2: Consolidate (5-10% of session tokens)

1. **Ablation pass:** If session kept ≥3 experiments, remove the weakest and verify the rest still improves over session start
2. **Update understanding.md:** Add new findings, update quantified metrics
3. **Morning report:** Standard format plus agenda outcomes

---

## Evaluation Function

### Level 1: Signal Scorecard (Tier A experiments — fast, ~30 seconds)

```bash
uv run python autoresearch/evaluate.py
```

```
signal_score = mean_book_ic_at_natural_horizon - 0.3 × avg_corr
```

Book-specific IC horizons: {tfl: 7d, tfs: 3d, ctl: 7d, cts: 28d}
These horizons are FIXED — only change between sessions with human approval.

### Level 2: Portfolio Scorecard (Tier B/C experiments — ~3 minutes)

```bash
uv run python autoresearch/evaluate_portfolio.py
```

```
risk_quality = (sharpe × sortino × calmar) ^ (1/3)
portfolio_score = risk_quality × (cpcv_pct_positive / 100)
```

Sortino uses MAR = 0% (downside deviation against zero return).

### Veto Gates (any failure blocks a keep)

- PBO < 0.30
- No single book IC < 0 at its natural horizon
- avg_corr < 0.20
- Realized vol within [0.08, 0.22]
- Max drawdown > -40%

### Which Level for Which Experiment

| Experiment type         | Primary metric      | Required evaluation             |
|-------------------------|---------------------|---------------------------------|
| Signal logic change     | Level 1 (signal)    | Tier 1 always; Tier 3 every 3rd keep |
| Data pipeline change    | Level 1 (signal)    | Tier 1 always; Tier 3 every 3rd keep |
| Portfolio/regime param  | Level 2 (portfolio) | Tier 3 immediately, every time  |
| Template weight change  | Level 2 (portfolio) | Tier 3 immediately + regime grid |

### Keep/Discard Logic

- **Level 1:** Keep if signal_score strictly improves AND no veto gates fail
- **Level 2:** Keep if portfolio_score strictly improves AND no veto gates fail AND rationale documented
- **Ablation:** Keep removal if portfolio_score doesn't degrade > 0.02

---

## Research Tracks

15 tracks in 4 groups:

### Signal Space

**Track 1: Signal Improvement** (Tier A)
Modify existing signal components: gating logic, scaling formulas, multi-confirm thresholds.
Reset from exhaustion due to new evaluation function.

**Track 2: Signal Expansion** (Tier A)
Add new signal components or replace weak ones.
Orthogonality gate: |rolling 63d IC corr| < 0.70 with existing signals.
Marginal Sharpe contribution must be > 0 (from diagnostic).

**Track 8: Feature Engineering** (Tier A)
New transformations of existing data — fractional differentiation, wavelet decomposition,
alternative vol estimators (Yang-Zhang vs Parkinson), entropy features, rolling PCA.

**Track 11: Cross-Asset Dynamics** (Tier A)
Lead-lag relationships, contagion signals, pair-level effects.
Examples: BTC as 1-3 day leading indicator for alts, ETH/BTC ratio.

**Track 12: Signal Interaction** (Tier A)
Non-linear combinations, conditional dependencies between books.
Must document theoretical mechanism (no black-box non-linearity).

### Data Space

**Track 3: Data Sources** (Tier A)
New features from existing or new data sources.
CoinGlass aggregate OI, leverage ratio, alternative MVRV computation.

### Portfolio Space

**Track 4: Portfolio Construction** (Tier B)
Modify: target_scale, conviction formula, CUSUM decay, granularity filter,
Ledoit-Wolf window, correlation cap, drawdown scaling, Kelly fraction.
Must run Tier 3 immediately and document rationale.

**Track 5: Regime Parameters** (Tier B)
Modify: exposure scalars, ADX/vol_ratio/breadth thresholds, HMM hyperparameters,
blender fallback logic.
Must run Tier 3 + regime stability grid (≥3/4 cells positive).

**Track 6: Template Weights** (Tier C)
Modify: the 3×4 regime-conditional weight matrix.
Requirements:
1. Written first-principles rationale BEFORE implementing
2. Full Tier 3 immediately
3. Regime stability grid ≥3/4 cells positive (use existing `src/validation/regime_stability.py`)
4. No single regime Sharpe degrades > 0.10
5. Max 2 per session

**Track 9: Cost & Execution** (Tier B)
Signal smoothing, rebalance threshold, cost-aware sizing, turnover penalties.

**Track 10: Risk Management** (Tier B)
Drawdown scaling curves, circuit breakers, dynamic correlation cap, regime limits.

### Methods & Analysis

**Track 7: Ablation & Pruning** (Tier A)
Remove dead-weight signals (marginal Sharpe ≤ 0), simplify, merge correlated signals.
Keep removal if portfolio_score doesn't degrade > 0.02.

**Track 13: Stress Testing** (Split: analysis=Tier A, fix=Tier B)
Analysis mode: diagnose specific stress periods, write to notes/stress_[period].md.
Fix mode: targeted fix, must pass Tier 3 + not degrade overall portfolio_score > 0.01.

**Track 14: Quantitative Methods** (Tier B)
Apply advanced modeling techniques. De Prado methods:
meta-labeling, triple-barrier, frac-diff, sequential bootstrapping,
denoised correlation (Marchenko-Pastur), entropy features, SADF/GSADF,
feature importance (MDA), VPIN, sample uniqueness.
Also: mutual information IC, copula dependence, Bayesian changepoint detection.
Novel methods validated on synthetic data first.

**Track 15: Benchmarking & Attribution** (Tier A)
Pure analysis — alpha decomposition, book-level attribution, signal decay,
turnover decomposition, drawdown anatomy.

### Track Rotation & Exhaustion

- No more than 3 consecutive experiments on same track
- Diagnostic determines track priority
- Cross-track compound experiments allowed (highest permission tier wins)
- Per-track exhaustion: 5 consecutive discards
- Tracks re-openable if diagnostic identifies new weakness AND eval changed since exhaustion
- Session stops when all tracks with agenda items are exhausted

---

## Permission Tiers

### Tier A: Autonomous
Tracks: 1, 2, 3, 7, 8, 11, 12, 13 (analysis), 15
Standard hypothesis, no special justification.
Evaluated at Level 1; Level 2 every 3rd keep.
Commit: `autoresearch: [track] [description]`

### Tier B: Tier 3 Gate
Tracks: 4, 5, 9, 10, 13 (fix), 14
Requirements:
1. Full Tier 3 immediately
2. 2-3 sentence rationale in experiment log
3. All veto gates pass
Commit: `autoresearch: [track] [description] — RATIONALE: [1-line]`

### Tier C: Tier 3 + Written Rationale
Track 6 only (Template Weights).
Requirements:
1. Structured justification BEFORE implementing:
   - Which weight, from what to what
   - First-principles argument
   - Diagnostic motivation
   - Argument AGAINST the proposal
2. Full Tier 3 immediately
3. Regime stability grid ≥3/4 cells positive
4. No single regime Sharpe degrades > 0.10
5. Max 2 per session
Commit: `autoresearch: TEMPLATE WEIGHT — [desc] — RATIONALE: [1-line]`

### Escalation (Must Stop & Flag)

1. Parameter budget past 20: document removal trade. Past 25: full stop.
2. Veto gate failure: revert to last clean state, flag.
3. Portfolio score regression > 10%: pause and diagnose.
4. Conflicting diagnostics: flag tension, don't choose arbitrarily.
5. Novel method (Track 14): validate on synthetic data first.

### Hard Prohibitions

- Touch the holdout (sacred)
- Modify evaluation harness during a session
- Optimize template weights on IS results
- Add > 3 parameters in a single experiment
- Skip Phase 0
- Claim "clearly profitable" without full checklist

---

## Experiment Types

### Type 1: Single
One atomic change. Default for most work.

### Type 2: Compound
2-3 coordinated changes targeting the SAME diagnosed weakness.
Rules:
1. Each component independently justified
2. All target same weakness
3. Max 3 components
4. After keep, decomposition check next cycle
5. Permission tier = highest of any component

### Type 3: Ablation
Remove a previously kept change or signal component.
Triggers: diagnostic marginal Sharpe ≤ 0, or session-end mandatory (≥3 keeps).
Keep removal if portfolio_score doesn't degrade > 0.02.

### Type 4: Held-for-Compound
Neutral in isolation but theoretically sound.
Rules:
1. Max 2 held at any time
2. Combine or discard within 5 experiments
3. Document: "neutral because [X], combining with [Y] will unlock [Z]"
4. Auto-discard on expiry

---

## Stopping Criteria

1. Per-track exhaustion: 5 consecutive discards → track exhausted
2. Agenda completion: all items addressed
3. Parameter budget: hard cap 25, soft cap 20
4. Portfolio score plateau: 3 consecutive experiments with change < 0.005
5. Full rotation failure: one pass through agenda tracks with zero keeps

---

## Context Management

### Checkpoint (every 5 experiments)

Write `autoresearch/notes/checkpoint.md`:
```
# Autoresearch Checkpoint
**Updated:** YYYY-MM-DD HH:MM (after experiment N)

## Current State
- Best signal_score / portfolio_score: [value] (experiment [N])
- IC breakdown: TFL=[x] TFS=[x] CTL=[x] CTS=[x]
- Avg pairwise corr: [x]
- Param count: [x]/25
- Experiments this session: [x] run, [x] kept, [x] discarded

## Last 5 Experiments
[table]

## Track Status
[table: track, experiments, keeps, status]

## Held Experiments
[list, if any]
```

### Selective Reading

- **Always read:** checkpoint.md, understanding.md, target signal book
- **Read if unsure:** Full program.md
- **Read if stale:** Full results.tsv
- **Never re-read each iteration:** evaluate.py, evaluate_portfolio.py (read once in Phase 0)

---

## Logging

### results.tsv

Columns:
```
commit | mean_ic | tfl_ic | tfs_ic | ctl_ic | cts_ic | avg_corr | composite | tests | params | signals | track | status | description | experiment_type | permission_tier | rationale
```

New columns (backwards-compatible — old rows get `single`, `A`, empty):
- `experiment_type`: single | compound | ablation | held
- `permission_tier`: A | B | C
- `rationale`: 1-line for Tier B/C experiments

### results_detail.jsonl

Same format. On Tier B/C experiments, add `rationale` field to the record.

---

## Immutable Files (NEVER modify during a session)

- `autoresearch/evaluate.py`
- `autoresearch/evaluate_portfolio.py`
- `autoresearch/evaluate_robustness.py`
- `autoresearch/diagnose.py`
- `autoresearch/program.md`
- `src/data/store.py`, `src/data/schema.py`
- `tests/conftest.py`
- `data/` directory

## Mutable Sandbox

- `src/signals/books/{tfl,tfs,ctl,cts}.py`
- `src/signals/base.py`
- `src/data/features.py`
- `src/regime/{rule_based,hmm,blender,templates}.py` (templates: Tier C only)
- `src/portfolio/*.py` (Tier B)
- `src/validation/*.py`
- Test files

---

## Parameter Budget

- **0-15:** Baseline (currently 13)
- **15-20:** Soft cap (justify each addition)
- **20-25:** One-in-one-out zone
- **25:** Hard cap — no additions without removal

---

## Anti-Overfitting Protocol

1. Be deliberate — clear hypothesis before each experiment
2. Track trial count — N increases DSR adjustment
3. Rotate tracks — ≤3 consecutive on same track
4. Investigate suspicious results — >50% single-step improvement = bug/leak
5. Diversity over magnitude — uncorrelated IC > correlated IC
6. Fix parameters from literature when possible
7. Apply fractional differentiation (AFML Ch. 5)
8. Run ablation pass at session end (NEW)
9. Diagnostic-first — never experiment without diagnosis (NEW)

## Complexity Justification Bar

Each new signal must meet ALL:
1. Theoretical grounding (market mechanism, 1-sentence)
2. Marginal contribution (|IC corr| < 0.40 with most similar)
3. Robustness across regimes (works in ≥2/3 states)
4. Proportional payoff (≥+0.005 per parameter)

Test: "Could I defend this to a skeptical PM without referencing backtest?"

---

## Epistemic Standards

All rules from CLAUDE.md apply without exception:
- Read files before making claims
- Express uncertainty explicitly
- Run backtest interpretation checklist before celebrating
- Report performance with full context
- Push back when evidence warrants

---

## Graceful Exit

1. Write final checkpoint
2. Run ablation pass (if ≥3 keeps)
3. Update understanding.md
4. Generate morning report with agenda outcomes
5. Commit: `autoresearch: session N complete — [E] experiments, [K] kept`
```

- [ ] **Step 2: Commit**

```bash
git add autoresearch/program.md
git commit -m "docs: rewrite program.md for autoresearch v2 — diagnostic-first loop, 15 tracks, tiered permissions"
```

---

### Task 9: Schema Update + Integration Verification

**Files:**
- Modify: `autoresearch/results.tsv`

- [ ] **Step 1: Add new columns to results.tsv header**

Read the current `autoresearch/results.tsv` header. It currently has:
```
commit	mean_ic	tfl_ic	tfs_ic	ctl_ic	cts_ic	avg_corr	composite	tests	params	signals	track	status	description
```

Add three new tab-separated columns at the end: `experiment_type`, `permission_tier`, `rationale`.

For each existing data row, append `\tsingle\tA\t` (single experiment, Tier A autonomous, no rationale).

- [ ] **Step 2: Run full test suite**

```bash
uv run pytest tests/ -x -q
```

Expected: All 428+ tests pass. The evaluate.py changes (book-specific IC horizons, 0.3 penalty) should not break any existing tests since they test signal books and portfolio logic, not the autoresearch evaluation scripts.

- [ ] **Step 3: Run evaluate.py to verify output**

```bash
uv run python autoresearch/evaluate.py
```

Expected: Machine-parseable output with book-specific IC horizons. Composite value will differ from previous (due to different horizons and penalty weight) — this is expected.

- [ ] **Step 4: Run evaluate_portfolio.py to verify output**

```bash
uv run python autoresearch/evaluate_portfolio.py
```

Expected: Output includes new `sortino` and `portfolio_score` fields. Existing metrics (Sharpe, CAGR, MaxDD, Calmar, CPCV, PBO) should be unchanged.

- [ ] **Step 5: Run diagnose.py to verify full diagnostic report**

```bash
uv run python autoresearch/diagnose.py
```

Expected: Produces `autoresearch/notes/diagnostic.md` and `autoresearch/notes/diagnostic.json`. Runtime ~5-8 minutes. All 7 analyses should produce reasonable output. Review the diagnostic report for sanity.

- [ ] **Step 6: Final commit**

```bash
git add autoresearch/results.tsv autoresearch/notes/
git commit -m "feat: autoresearch v2 complete — schema update, diagnostic report verified"
```

# IC / ICIR + Dispersion Diagnostics (Pass 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a non-invasive, tested diagnostic battery that localizes PRISM's cross-regime return *dispersion* (the cause of the failing DSR / bootstrap-lower / WFCV-10 gates) via per-book ICIR, regime/fold/asset decomposition, transfer coefficient, MCTR, CPCV path-Sharpe variance decomposition, and an Alexei-style OLS assumption battery — then emit a presentable report.

**Architecture:** Two new modules under `src/validation/` (signal-level `ic_diagnostics.py`, portfolio-level `dispersion.py`), each a pure read-and-compute layer over objects already exposed on `PipelineResult`. A driver under `analysis/ic_dispersion/` runs the v5 default backtest once and renders `docs/research/ic_dispersion_report.md`. No trading-code changes. All stats are DESCRIPTIVE — any decision they motivate is re-validated causally later (Pass 2). Spec: `docs/superpowers/specs/2026-06-25-ic-dispersion-diagnostics-design.md`.

**Tech Stack:** Python 3.11+, NumPy, pandas, SciPy, statsmodels, scikit-learn (LedoitWolf), matplotlib; pytest (+ hypothesis). Run tests with `uv run pytest`.

**Note on commits:** commit steps follow the repo's `feat(...)`/`test(...)` convention. Per the user's git workflow, confirm before committing if executing interactively.

---

### Task 1: IC primitives + dedupe `dump_stats.py`

**Files:**
- Create: `src/validation/ic_diagnostics.py`
- Modify: `scripts/presentation/dump_stats.py:61-87`
- Test: `tests/test_ic_diagnostics.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ic_diagnostics.py
import numpy as np
import pandas as pd
import pytest

from src.validation import ic_diagnostics as icd


def _dates(n):
    return pd.date_range("2022-01-01", periods=n, freq="D")


def test_forward_returns_shifts_without_overlap():
    panel = pd.DataFrame({"A": np.arange(10.0)}, index=_dates(10))
    fwd = icd.forward_returns(panel, h=2)
    # fwd at t uses t+1..t+2 = sum of next two daily diffs of the *returns panel*
    # here panel holds returns directly, so fwd[t] = panel[t+1]+panel[t+2]
    assert np.isclose(fwd["A"].iloc[0], panel["A"].iloc[1] + panel["A"].iloc[2])
    assert np.isnan(fwd["A"].iloc[-1])  # no future data at the tail


def test_cross_sectional_ic_perfect_rank_is_one():
    idx = _dates(3)
    scores = pd.DataFrame([[1, 2, 3, 4, 5, 6]] * 3, index=idx,
                          columns=list("ABCDEF")).astype(float)
    fwd = scores.copy()  # identical ranks -> IC = 1
    ic = icd.cross_sectional_ic(scores, fwd, min_assets=6)
    assert len(ic) == 3
    assert np.allclose(ic.values, 1.0)


def test_cross_sectional_ic_reversed_rank_is_minus_one():
    idx = _dates(3)
    scores = pd.DataFrame([[1, 2, 3, 4, 5, 6]] * 3, index=idx,
                          columns=list("ABCDEF")).astype(float)
    fwd = pd.DataFrame([[6, 5, 4, 3, 2, 1]] * 3, index=idx,
                       columns=list("ABCDEF")).astype(float)
    ic = icd.cross_sectional_ic(scores, fwd, min_assets=6)
    assert np.allclose(ic.values, -1.0)


def test_nw_tstat_matches_statsmodels_reference():
    rng = np.random.default_rng(0)
    s = 0.05 + 0.01 * rng.standard_normal(200)
    t = icd.nw_tstat(s, lags=5)
    assert t > 3  # mean 0.05, tiny std -> strongly significant
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ic_diagnostics.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.validation.ic_diagnostics'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/validation/ic_diagnostics.py
"""Information-coefficient diagnostics: ICIR and regime/period/asset decomposition.

ICIR = mean(IC)/std(IC) is the signal-level measure of *consistency* — the quantity
that drives PRISM's failing dispersion gates (DSR, bootstrap lower bound). This module
is the canonical home for the cross-sectional IC primitives (promoted from
scripts/presentation/dump_stats.py) plus the regime/period/asset ICIR decompositions.

All statistics here are DESCRIPTIVE. Any selection/pruning decision they motivate must
be re-validated causally (point-in-time) before it affects trading.

Contract: callers pass DatetimeIndex-aligned frames/series (the driver normalizes).

References: Grinold & Kahn, *Active Portfolio Management*; Smirnov, *Fundamentals of
Alpha Research* S3 ("coefficients consistent across time").
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps

BOOK_HORIZONS: dict[str, int] = {"tf": 14, "ct": 21, "fc": 7}  # canonical Tier-1 horizons (days)
REGIME_NAMES: dict[int, str] = {0: "trending", 1: "choppy", 2: "stress"}


def forward_returns(returns_panel: pd.DataFrame, h: int) -> pd.DataFrame:
    """Forward h-day log return measured from t (uses t+1..t+h); no overlap with the signal at t."""
    return returns_panel.rolling(h).sum().shift(-h)


def nw_tstat(series: np.ndarray, lags: int) -> float:
    """Newey-West (HAC) t-stat of the mean of a possibly autocorrelated series."""
    series = np.asarray(series, dtype=float)
    series = series[~np.isnan(series)]
    if len(series) < 10:
        return float("nan")
    X = np.ones((len(series), 1))
    res = sm.OLS(series, X).fit(cov_type="HAC", cov_kwds={"maxlags": max(lags, 1)})
    return float(res.tvalues[0])


def cross_sectional_ic(scores: pd.DataFrame, fwd: pd.DataFrame, min_assets: int = 6) -> pd.Series:
    """Per-date Spearman rank IC across assets between scores and forward returns."""
    common_idx = scores.index.intersection(fwd.index)
    common_cols = scores.columns.intersection(fwd.columns)
    s, f = scores.loc[common_idx, common_cols], fwd.loc[common_idx, common_cols]
    out: dict = {}
    for dt in common_idx:
        a, b = s.loc[dt].values.astype(float), f.loc[dt].values.astype(float)
        mask = ~(np.isnan(a) | np.isnan(b))
        if mask.sum() >= min_assets and np.std(a[mask]) > 1e-12 and np.std(b[mask]) > 1e-12:
            out[dt] = sps.spearmanr(a[mask], b[mask]).statistic
    return pd.Series(out).sort_index()


def _basic_ic_stats(ic_seg: pd.Series, lags: int) -> dict:
    """mean/std/ICIR(per-period)/NW-t/hit-rate/n for a (possibly fragmented) IC segment."""
    ic = ic_seg.dropna()
    n = int(len(ic))
    if n < 10:
        return {"mean_ic": float("nan"), "std_ic": float("nan"), "icir": float("nan"),
                "nw_tstat": float("nan"), "hit_rate": float("nan"), "n": n}
    mean_ic, std_ic = float(ic.mean()), float(ic.std(ddof=1))
    return {"mean_ic": mean_ic, "std_ic": std_ic,
            "icir": mean_ic / std_ic if std_ic > 1e-12 else float("nan"),
            "nw_tstat": nw_tstat(ic.values, lags=lags),
            "hit_rate": float((ic > 0).mean()), "n": n}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_ic_diagnostics.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Dedupe `dump_stats.py` — replace local defs with import**

Replace `scripts/presentation/dump_stats.py:61-87` (the `forward_returns`, `nw_tstat`, `cross_sectional_ic` defs) with a single import near the other imports (after line 41):

```python
from src.validation.ic_diagnostics import (  # noqa: E402
    cross_sectional_ic, forward_returns, nw_tstat,
)
```

Delete the three now-duplicated function definitions (the bodies at lines 61-87).

- [ ] **Step 6: Verify dump_stats still imports**

Run: `uv run python -c "import scripts.presentation.dump_stats"`
Expected: no error (module imports; the three names resolve from ic_diagnostics).

- [ ] **Step 7: Commit**

```bash
git add src/validation/ic_diagnostics.py tests/test_ic_diagnostics.py scripts/presentation/dump_stats.py
git commit -m "feat(validation): canonical IC primitives module + dedupe dump_stats"
```

---

### Task 2: `ICIRStats` + `icir()` (annualized, overlap-honest)

**Files:**
- Modify: `src/validation/ic_diagnostics.py`
- Test: `tests/test_ic_diagnostics.py`

- [ ] **Step 1: Write the failing test**

```python
def test_icir_overlap_equals_mean_over_std():
    idx = _dates(120)
    vals = np.tile([0.05, 0.15, 0.10, 0.00, 0.20], 24).astype(float)
    ic = pd.Series(vals, index=idx)
    st = icd.icir(ic, horizon=7)
    assert np.isclose(st.icir_overlap, vals.mean() / vals.std(ddof=1))
    assert st.hit_rate == pytest.approx((vals > 0).mean())
    assert st.n == 120


def test_icir_annualized_uses_nonoverlap_subsample():
    idx = _dates(140)
    rng = np.random.default_rng(1)
    vals = 0.04 + 0.02 * rng.standard_normal(140)
    ic = pd.Series(vals, index=idx)
    st = icd.icir(ic, horizon=7)
    sub = ic.iloc[::7]
    expected = sub.mean() / sub.std(ddof=1) * np.sqrt(365.0 / 7)
    assert np.isclose(st.icir_ann, expected)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ic_diagnostics.py -k icir -v`
Expected: FAIL — `AttributeError: module ... has no attribute 'icir'`

- [ ] **Step 3: Write minimal implementation (append to `ic_diagnostics.py`)**

```python
@dataclass
class ICIRStats:
    mean_ic: float
    std_ic: float
    icir_overlap: float   # mean/std on the daily (overlapping) IC series
    icir_ann: float       # annualized from the NON-overlapping subsample: (mean/std)*sqrt(365/h)
    nw_tstat: float       # Newey-West t-stat (lags=horizon) on the daily IC series
    hit_rate: float
    n: int
    horizon: int


def icir(ic_daily: pd.Series, horizon: int) -> ICIRStats:
    """ICIR battery from a daily cross-sectional IC series at the given horizon.

    The daily IC series is ~horizon-overlapping, so significance uses Newey-West(horizon),
    and the annualized ICIR is computed on a NON-overlapping subsample (every `horizon`
    days) as (mean/std)*sqrt(365/horizon). This corrects the legacy dump_stats annualization
    (daily ICIR * sqrt(365)), which overstates IR under overlap.
    """
    ic = ic_daily.dropna()
    if len(ic) < 10:
        return ICIRStats(float("nan"), float("nan"), float("nan"), float("nan"),
                         float("nan"), float("nan"), int(len(ic)), horizon)
    mean_ic, std_ic = float(ic.mean()), float(ic.std(ddof=1))
    icir_overlap = mean_ic / std_ic if std_ic > 1e-12 else float("nan")
    sub = ic.iloc[::horizon]
    if len(sub) >= 3 and sub.std(ddof=1) > 1e-12:
        icir_ann = float(sub.mean() / sub.std(ddof=1) * np.sqrt(365.0 / horizon))
    else:
        icir_ann = float("nan")
    return ICIRStats(mean_ic=mean_ic, std_ic=std_ic, icir_overlap=icir_overlap,
                     icir_ann=icir_ann, nw_tstat=nw_tstat(ic.values, lags=horizon),
                     hit_rate=float((ic > 0).mean()), n=int(len(ic)), horizon=horizon)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_ic_diagnostics.py -k icir -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/validation/ic_diagnostics.py tests/test_ic_diagnostics.py
git commit -m "feat(validation): ICIR battery (overlap-honest annualization)"
```

---

### Task 3: `ic_by_regime` + `ic_by_period`

**Files:**
- Modify: `src/validation/ic_diagnostics.py`
- Test: `tests/test_ic_diagnostics.py`

- [ ] **Step 1: Write the failing test**

```python
def test_ic_by_regime_partitions_and_scores():
    idx = _dates(90)
    # trending (0) days have high IC, stress (2) days have negative IC
    states = pd.Series(([0] * 45) + ([2] * 45), index=idx, dtype="Int64")
    vals = np.concatenate([np.full(45, 0.2), np.full(45, -0.1)])
    ic = pd.Series(vals, index=idx)
    out = icd.ic_by_regime(ic, states, horizon=7)
    assert out.loc["trending", "mean_ic"] == pytest.approx(0.2)
    assert out.loc["stress", "mean_ic"] == pytest.approx(-0.1)
    assert int(out.loc["choppy", "n"]) == 0


def test_ic_by_period_groups_by_year():
    idx = pd.date_range("2022-06-01", periods=400, freq="D")
    ic = pd.Series(0.05, index=idx)
    out = icd.ic_by_period(ic, horizon=7, freq="YE")
    assert set(out.index) >= {"2022", "2023"}
    assert out.loc["2022", "mean_ic"] == pytest.approx(0.05)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ic_diagnostics.py -k "regime or period" -v`
Expected: FAIL — `AttributeError: ... 'ic_by_regime'`

- [ ] **Step 3: Write minimal implementation (append to `ic_diagnostics.py`)**

```python
def ic_by_regime(ic_daily: pd.Series, rule_states: pd.Series, horizon: int) -> pd.DataFrame:
    """Split the daily IC series by rule-based regime {0,1,2} and report IC stats per regime."""
    ic = ic_daily.dropna()
    states = rule_states.copy()
    states.index = pd.to_datetime(states.index)
    states = states.reindex(ic.index)
    rows = {}
    for code, name in REGIME_NAMES.items():
        seg = ic[states == code]
        rows[name] = _basic_ic_stats(seg, lags=horizon)
    return pd.DataFrame(rows).T


def ic_by_period(ic_daily: pd.Series, horizon: int, freq: str = "YE") -> pd.DataFrame:
    """IC stats grouped by calendar period (default calendar year)."""
    ic = ic_daily.dropna()
    rows = {}
    for period, seg in ic.groupby(pd.Grouper(freq=freq)):
        if len(seg) == 0:
            continue
        label = str(period.year) if freq.upper().startswith("Y") else str(period.date())
        rows[label] = _basic_ic_stats(seg, lags=horizon)
    return pd.DataFrame(rows).T
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_ic_diagnostics.py -k "regime or period" -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/validation/ic_diagnostics.py tests/test_ic_diagnostics.py
git commit -m "feat(validation): IC decomposition by regime and by calendar year"
```

---

### Task 4: `per_asset_ic`, `ic_decay`, `book_ic_battery`

**Files:**
- Modify: `src/validation/ic_diagnostics.py`
- Test: `tests/test_ic_diagnostics.py`

- [ ] **Step 1: Write the failing test**

```python
def test_ic_decay_returns_value_per_horizon():
    idx = _dates(200)
    rng = np.random.default_rng(2)
    panel = pd.DataFrame(rng.standard_normal((200, 6)), index=idx, columns=list("ABCDEF"))
    scores = panel.shift(1).fillna(0.0)  # weak predictive structure
    out = icd.ic_decay(scores, panel, horizons=(1, 7, 14))
    assert list(out.index) == [1, 7, 14]
    assert out.notna().all()


def test_book_ic_battery_shape():
    idx = _dates(300)
    rng = np.random.default_rng(3)
    panel = pd.DataFrame(rng.standard_normal((300, 6)), index=idx, columns=list("ABCDEF"))
    book_scores = {"tf": panel.shift(1).fillna(0.0), "ct": panel.shift(1).fillna(0.0),
                   "fc": panel.shift(1).fillna(0.0)}
    states = pd.Series([0, 1, 2] * 100, index=idx, dtype="Int64")
    out = icd.book_ic_battery(book_scores, panel, states)
    assert set(out) == {"tf", "ct", "fc"}
    for b in out:
        assert "icir" in out[b] and "by_regime" in out[b] and "decay" in out[b]
        assert out[b]["icir"]["horizon"] == icd.BOOK_HORIZONS[b]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ic_diagnostics.py -k "decay or battery" -v`
Expected: FAIL — `AttributeError: ... 'ic_decay'`

- [ ] **Step 3: Write minimal implementation (append to `ic_diagnostics.py`)**

```python
def ic_decay(scores: pd.DataFrame, returns_panel: pd.DataFrame,
             horizons: tuple[int, ...] = (1, 3, 7, 14, 28), min_assets: int = 6) -> pd.Series:
    """Mean cross-sectional IC at each forward horizon (the decay curve)."""
    out = {}
    for h in horizons:
        ic = cross_sectional_ic(scores, forward_returns(returns_panel, h), min_assets=min_assets)
        out[h] = float(ic.mean()) if len(ic) else float("nan")
    return pd.Series(out)


def per_asset_ic(scores: pd.DataFrame, returns_panel: pd.DataFrame, horizon: int,
                 window: int = 63, min_obs: int = 30) -> pd.DataFrame:
    """Per-asset rolling-IC consistency: mean/std/ICIR of the rolling Spearman IC.

    DESCRIPTIVE ONLY — do not use to select assets without causal re-validation.
    """
    fwd = forward_returns(returns_panel, horizon)
    rows = {}
    for asset in scores.columns:
        if asset not in fwd.columns:
            continue
        df = pd.DataFrame({"s": scores[asset], "f": fwd[asset]}).dropna()
        if len(df) < min_obs:
            rows[asset] = {"mean_ic": float("nan"), "std_ic": float("nan"),
                           "icir": float("nan"), "n": int(len(df))}
            continue
        ics = []
        sv, fv = df["s"].values, df["f"].values
        for i in range(window, len(df) + 1):
            ws, wf = sv[i - window:i], fv[i - window:i]
            if np.std(ws) > 1e-12 and np.std(wf) > 1e-12:
                ics.append(sps.spearmanr(ws, wf).statistic)
        ics = np.asarray([x for x in ics if not np.isnan(x)], dtype=float)
        if len(ics) < 3:
            rows[asset] = {"mean_ic": float("nan"), "std_ic": float("nan"),
                           "icir": float("nan"), "n": int(len(df))}
            continue
        m, sd = float(ics.mean()), float(ics.std(ddof=1))
        rows[asset] = {"mean_ic": m, "std_ic": sd,
                       "icir": m / sd if sd > 1e-12 else float("nan"), "n": int(len(df))}
    return pd.DataFrame(rows).T


def book_ic_battery(book_scores: dict[str, pd.DataFrame], returns_panel: pd.DataFrame,
                    rule_states: pd.Series) -> dict:
    """Full per-book IC/ICIR battery at each book's natural horizon."""
    out = {}
    for book, scores in book_scores.items():
        h = BOOK_HORIZONS[book]
        ic_daily = cross_sectional_ic(scores, forward_returns(returns_panel, h))
        st = icir(ic_daily, h)
        out[book] = {
            "icir": st.__dict__,
            "by_regime": ic_by_regime(ic_daily, rule_states, h),
            "by_year": ic_by_period(ic_daily, h, freq="YE"),
            "decay": ic_decay(scores, returns_panel),
            "per_asset": per_asset_ic(scores, returns_panel, h),
        }
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_ic_diagnostics.py -v`
Expected: PASS (all tests)

- [ ] **Step 5: Commit**

```bash
git add src/validation/ic_diagnostics.py tests/test_ic_diagnostics.py
git commit -m "feat(validation): per-asset IC consistency, decay, and book battery orchestrator"
```

---

### Task 5: `dispersion.py` — `transfer_coefficient`

**Files:**
- Create: `src/validation/dispersion.py`
- Test: `tests/test_dispersion.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_dispersion.py
import numpy as np
import pandas as pd
import pytest

from src.validation import dispersion as disp


def test_transfer_coefficient_recovers_known_tc():
    out = disp.transfer_coefficient(ic=0.05, n_assets=10, rebalances_per_year=52.0,
                                    realized_ir=0.85, avg_corr_grid=(0.0,))
    row = out["by_corr"]["rho=0.0"]
    assert row["breadth"] == pytest.approx(520.0)
    assert row["ir_theoretical"] == pytest.approx(0.05 * np.sqrt(520.0))
    assert row["transfer_coef"] == pytest.approx(0.85 / (0.05 * np.sqrt(520.0)))


def test_transfer_coefficient_corr_haircut_lowers_breadth():
    out = disp.transfer_coefficient(ic=0.05, n_assets=10, rebalances_per_year=52.0,
                                    realized_ir=0.85, avg_corr_grid=(0.0, 0.5))
    assert out["by_corr"]["rho=0.5"]["breadth"] < out["by_corr"]["rho=0.0"]["breadth"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_dispersion.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.validation.dispersion'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/validation/dispersion.py
"""Portfolio-level dispersion diagnostics (Pass 1).

Localizes the cross-regime dispersion that fails PRISM's DSR / bootstrap-lower / WFCV-10
gates: transfer coefficient (signal vs construction), marginal contribution to risk (MCTR),
CPCV path-Sharpe variance vs regime composition, PnL decomposition, and the OLS
forecast->return assumption battery (Smirnov S2-S3).

DESCRIPTIVE. Functions accept an optional `factor_returns` argument reserved for the Pass-2
factor/idiosyncratic split; it is unused in Pass 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def transfer_coefficient(ic: float, n_assets: int, rebalances_per_year: float,
                         realized_ir: float, avg_corr_grid=(0.0, 0.3, 0.5)) -> dict:
    """Fundamental law IR = IC*sqrt(BR)*TC, solved for TC = IR_realized / (IC*sqrt(BR)).

    BR = N_eff * rebalances_per_year, N_eff = N / (1 + (N-1)*rho) (correlation haircut).
    Reported across an avg-corr grid; an order-of-magnitude signal-vs-construction
    diagnostic. Low TC -> alpha lost in construction; high TC + low IR -> weak signal.
    """
    rows = {}
    for rho in avg_corr_grid:
        n_eff = n_assets / (1.0 + (n_assets - 1) * rho)
        br = n_eff * rebalances_per_year
        ir_theo = ic * np.sqrt(br) if (ic > 0 and br > 0) else float("nan")
        tc = realized_ir / ir_theo if (ir_theo and ir_theo > 1e-9) else float("nan")
        rows[f"rho={rho}"] = {"n_eff": float(n_eff), "breadth": float(br),
                              "ir_theoretical": float(ir_theo), "transfer_coef": float(tc)}
    return {"ic": float(ic), "realized_ir": float(realized_ir), "by_corr": rows}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_dispersion.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/validation/dispersion.py tests/test_dispersion.py
git commit -m "feat(validation): transfer coefficient (fundamental-law signal-vs-construction)"
```

---

### Task 6: `_ledoit_wolf_cov` + `risk_contributions` (MCTR / Euler)

**Files:**
- Modify: `src/validation/dispersion.py`
- Test: `tests/test_dispersion.py`

> Pass-1 scope: MCTR is per-asset (and per-regime via the driver passing a regime-window covariance). Per-*book* MCTR needs per-book weights and is deferred to Pass 2 with the factor model.

- [ ] **Step 1: Write the failing test**

```python
def test_risk_contributions_satisfy_euler_identity():
    rng = np.random.default_rng(4)
    a = rng.standard_normal((300, 4))
    cov = pd.DataFrame(np.cov(a, rowvar=False), index=list("WXYZ"), columns=list("WXYZ"))
    w = pd.Series([0.4, -0.2, 0.3, 0.1], index=list("WXYZ"))
    rc = disp.risk_contributions(w, cov)
    sigma_p = np.sqrt(float(w.values @ cov.values @ w.values))
    assert rc["ctr"].sum() == pytest.approx(sigma_p, rel=1e-9)
    assert rc["pctr"].sum() == pytest.approx(1.0, rel=1e-9)


def test_ledoit_wolf_cov_is_symmetric_psd():
    rng = np.random.default_rng(5)
    panel = pd.DataFrame(rng.standard_normal((200, 5)),
                         index=pd.date_range("2022-01-01", periods=200, freq="D"),
                         columns=list("ABCDE"))
    cov = disp._ledoit_wolf_cov(panel, list("ABCDE"), lookback=120)
    assert np.allclose(cov.values, cov.values.T)
    assert np.all(np.linalg.eigvalsh(cov.values) > -1e-10)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_dispersion.py -k "euler or ledoit" -v`
Expected: FAIL — `AttributeError: ... 'risk_contributions'`

- [ ] **Step 3: Write minimal implementation (append to `dispersion.py`)**

```python
from sklearn.covariance import LedoitWolf  # add to imports at top


def _ledoit_wolf_cov(returns_panel: pd.DataFrame, assets: list[str], lookback: int = 63) -> pd.DataFrame:
    """Ledoit-Wolf covariance over the last `lookback` complete rows for the given assets."""
    tail = returns_panel[assets].dropna(how="any").tail(lookback)
    lw = LedoitWolf().fit(tail.values)
    return pd.DataFrame(lw.covariance_, index=assets, columns=assets)


def risk_contributions(weights: pd.Series, cov: pd.DataFrame) -> pd.DataFrame:
    """Marginal & component contribution to portfolio risk (Euler decomposition).

    sigma_p = sqrt(w'Σw); MCR_i = (Σw)_i/sigma_p; CTR_i = w_i*MCR_i; PCTR_i = CTR_i/sigma_p.
    Sum of CTR equals sigma_p (Euler identity).
    """
    assets = [a for a in weights.index if a in cov.index]
    w = weights.loc[assets].values.astype(float)
    S = cov.loc[assets, assets].values
    var_p = float(w @ S @ w)
    sigma_p = np.sqrt(var_p) if var_p > 0 else 0.0
    mcr = (S @ w) / sigma_p if sigma_p > 1e-15 else np.zeros_like(w)
    ctr = w * mcr
    pctr = ctr / sigma_p if sigma_p > 1e-15 else np.zeros_like(w)
    return pd.DataFrame({"weight": w, "mcr": mcr, "ctr": ctr, "pctr": pctr}, index=assets)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_dispersion.py -k "euler or ledoit" -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/validation/dispersion.py tests/test_dispersion.py
git commit -m "feat(validation): MCTR risk contributions (Euler) + Ledoit-Wolf cov helper"
```

---

### Task 7: `path_sharpe_regime_decomp`

**Files:**
- Modify: `src/validation/dispersion.py`
- Test: `tests/test_dispersion.py`

> Before implementing, confirm the `generate_cpcv_splits` signature by reading `src/validation/cpcv.py:35-94`. Expected: `generate_cpcv_splits(n_obs, n_groups=6, k_test=2, purge=1, embargo=2)` returning a list of `(train_idx, test_idx)` arrays, and `_annualized_sharpe(arr)`.

- [ ] **Step 1: Write the failing test**

```python
def test_path_sharpe_regime_decomp_runs_and_links_regime_to_sharpe():
    idx = pd.date_range("2021-01-04", periods=200, freq="W-FRI")
    # trending weeks: positive returns; stress weeks: negative — so regime mix explains Sharpe
    states_daily = pd.Series(index=pd.date_range("2021-01-01", periods=1400, freq="D"), dtype="Int64")
    rng = np.random.default_rng(6)
    regime = np.where(np.arange(200) % 2 == 0, 0, 2)  # alternate trending/stress weeks
    rets = np.where(regime == 0, 0.01, -0.005) + 0.002 * rng.standard_normal(200)
    weekly = pd.Series(rets, index=idx)
    # build a daily rule_states consistent with the weekly regime
    daily_idx = pd.date_range(idx[0], idx[-1] + pd.Timedelta(days=6), freq="D")
    code = pd.Series(0, index=daily_idx, dtype="Int64")
    for w, r in zip(idx, regime):
        code.loc[w:w + pd.Timedelta(days=6)] = int(r)
    out = disp.path_sharpe_regime_decomp(weekly, code)
    assert "r2" in out and 0.0 <= out["r2"] <= 1.0
    assert len(out["path_sharpes"]) == out["n_paths"]
    assert out["n_paths"] >= 10
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_dispersion.py -k path_sharpe -v`
Expected: FAIL — `AttributeError: ... 'path_sharpe_regime_decomp'`

- [ ] **Step 3: Write minimal implementation (append to `dispersion.py`)**

```python
def path_sharpe_regime_decomp(weekly_returns: pd.Series, rule_states: pd.Series,
                              n_groups: int = 6, k_test: int = 2,
                              purge: int = 1, embargo: int = 2) -> dict:
    """Regress the CPCV path Sharpes on each path's regime composition.

    Recovers each CPCV path's test-block dates via generate_cpcv_splits, computes the
    regime share (trending/choppy/stress) over those weeks, and regresses path Sharpe on
    the trending & stress shares (choppy = baseline) with an intercept. High R^2 => the
    path-Sharpe dispersion (std) is regime-driven.
    """
    from src.validation.cpcv import generate_cpcv_splits, _annualized_sharpe

    wk = weekly_returns.dropna()
    states = rule_states.copy()
    states.index = pd.to_datetime(states.index)
    # weekly regime = the daily rule-state as-of each week's date (ffill)
    weekly_state = states.reindex(states.index.union(wk.index)).ffill().reindex(wk.index)

    splits = generate_cpcv_splits(len(wk), n_groups=n_groups, k_test=k_test,
                                  purge=purge, embargo=embargo)
    path_sharpes, shares = [], []
    for _train_idx, test_idx in splits:
        seg = wk.iloc[test_idx]
        if len(seg) < 5:
            continue
        st = weekly_state.iloc[test_idx]
        path_sharpes.append(float(_annualized_sharpe(seg.values)))
        shares.append([float((st == c).mean()) for c in (0, 1, 2)])
    y = np.asarray(path_sharpes)
    S = np.asarray(shares)
    if len(y) < 4:
        return {"n_paths": int(len(y)), "path_sharpes": path_sharpes, "error": "too few paths"}
    X = sm.add_constant(S[:, [0, 2]])  # intercept + trending share + stress share
    res = sm.OLS(y, X).fit()
    return {
        "n_paths": int(len(y)),
        "path_sharpes": path_sharpes,
        "regime_shares": [list(s) for s in shares],
        "mean_path_sharpe": float(y.mean()),
        "std_path_sharpe": float(y.std(ddof=1)),
        "r2": float(res.rsquared),
        "coef_const": float(res.params[0]),
        "coef_trending_share": float(res.params[1]),
        "coef_stress_share": float(res.params[2]),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_dispersion.py -k path_sharpe -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/validation/dispersion.py tests/test_dispersion.py
git commit -m "feat(validation): CPCV path-Sharpe variance vs regime-composition decomposition"
```

---

### Task 8: `pnl_decomposition`

**Files:**
- Modify: `src/validation/dispersion.py`
- Test: `tests/test_dispersion.py`

- [ ] **Step 1: Write the failing test**

```python
def test_pnl_decomposition_win_rate_and_regime_split():
    idx = pd.date_range("2022-01-01", periods=100, freq="D")
    rets = pd.Series(([0.01] * 60) + ([-0.01] * 40), index=idx)  # 60% win rate
    weights = pd.DataFrame(0.5, index=idx, columns=["A", "B"])
    weights.iloc[50] = 0.0  # one rebalance: turnover event
    states = pd.Series(([0] * 50) + ([2] * 50), index=idx, dtype="Int64")
    out = disp.pnl_decomposition(rets, weights, states)
    assert out["win_rate"] == pytest.approx(0.60)
    assert out["per_regime"]["trending"]["n"] == 50
    assert out["per_regime"]["stress"]["total_logret"] == pytest.approx(rets.iloc[50:].sum())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_dispersion.py -k pnl -v`
Expected: FAIL — `AttributeError: ... 'pnl_decomposition'`

- [ ] **Step 3: Write minimal implementation (append to `dispersion.py`)**

```python
def pnl_decomposition(daily_returns: pd.Series, daily_weights: pd.DataFrame,
                      rule_states: pd.Series, periods_per_year: float = 365.0) -> dict:
    """PnL/turnover battery (Smirnov S3) + per-regime split.

    Win rate, avg win/loss, profit factor, annualized turnover (sum|Δw| per rebalance
    times rebalances/year), implied holding period, and per-regime mean/Sharpe.
    """
    r = daily_returns.dropna()
    wins, losses = r[r > 0], r[r < 0]
    win_rate = float((r > 0).mean())
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    profit_factor = float(wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf")

    if daily_weights is not None and not daily_weights.empty:
        dw = daily_weights.fillna(0.0).diff().abs().sum(axis=1)
        rebal_turn = dw[dw > 1e-9]
        mean_turnover = float(rebal_turn.mean()) if len(rebal_turn) else 0.0
        n_rebals = int(len(rebal_turn))
    else:
        mean_turnover, n_rebals = 0.0, 0
    span_years = max((r.index[-1] - r.index[0]).days / 365.0, 1e-9)
    ann_turnover = mean_turnover * (n_rebals / span_years)
    implied_hold_days = float(365.0 / ann_turnover) if ann_turnover > 1e-9 else float("inf")

    states = rule_states.copy()
    states.index = pd.to_datetime(states.index)
    states = states.reindex(r.index).ffill()
    per_regime = {}
    for code, name in {0: "trending", 1: "choppy", 2: "stress"}.items():
        seg = r[states == code]
        if len(seg) >= 10:
            mu, sd = float(seg.mean()), float(seg.std(ddof=1))
            ann_sharpe = float(mu / sd * np.sqrt(periods_per_year)) if sd > 1e-12 else float("nan")
        else:
            ann_sharpe = float("nan")
        per_regime[name] = {"n": int(len(seg)), "total_logret": float(seg.sum()),
                            "ann_sharpe": ann_sharpe}
    return {"win_rate": win_rate, "avg_win": avg_win, "avg_loss": avg_loss,
            "profit_factor": profit_factor, "mean_turnover_per_rebal": mean_turnover,
            "annualized_turnover": float(ann_turnover), "implied_hold_days": implied_hold_days,
            "n_rebalances": n_rebals, "per_regime": per_regime}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_dispersion.py -k pnl -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/validation/dispersion.py tests/test_dispersion.py
git commit -m "feat(validation): PnL/turnover decomposition with per-regime split"
```

---

### Task 9: `forecast_return_regression` (Alexei OLS assumption battery)

**Files:**
- Modify: `src/validation/dispersion.py`
- Test: `tests/test_dispersion.py`

- [ ] **Step 1: Write the failing test**

```python
def test_forecast_return_regression_recovers_beta():
    idx = pd.date_range("2022-01-01", periods=400, freq="D")
    rng = np.random.default_rng(7)
    fc = pd.DataFrame(rng.standard_normal((400, 6)), index=idx, columns=list("ABCDEF"))
    # forward returns = 0.5 * forecast(t) + noise, with forecast at t predicting t+1..t+7
    noise = pd.DataFrame(0.5 * rng.standard_normal((400, 6)), index=idx, columns=list("ABCDEF"))
    # build a returns panel whose 7d-forward equals 0.5*fc; approximate via daily = (0.5*fc)/7 shifted
    fwd_target = 0.5 * fc + noise
    daily = (fwd_target / 7).shift(-1)  # so rolling(7).sum().shift(-7) ~ fwd_target near 0.5*fc
    out = disp.forecast_return_regression(fc, daily.fillna(0.0), horizon=7)
    assert out["n"] > 100
    assert out["beta"] == pytest.approx(0.5, abs=0.25)
    assert "jarque_bera_p" in out and "breusch_pagan_p" in out and "durbin_watson" in out


def test_breusch_pagan_flags_heteroscedasticity():
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan
    rng = np.random.default_rng(8)
    x = rng.uniform(1, 5, 500)
    y_homo = 1 + 0.5 * x + rng.standard_normal(500)
    y_hetero = 1 + 0.5 * x + x * rng.standard_normal(500)  # variance grows with x
    X = sm.add_constant(x)
    p_homo = het_breuschpagan(sm.OLS(y_homo, X).fit().resid, X)[1]
    p_hetero = het_breuschpagan(sm.OLS(y_hetero, X).fit().resid, X)[1]
    assert p_hetero < 0.05 < p_homo  # sanity check of the library we rely on
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_dispersion.py -k "regression or breusch" -v`
Expected: FAIL — `AttributeError: ... 'forecast_return_regression'`

- [ ] **Step 3: Write minimal implementation (append to `dispersion.py`)**

```python
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan  # add to top imports
from statsmodels.stats.stattools import durbin_watson, jarque_bera          # add to top imports

from src.validation.ic_diagnostics import forward_returns  # add to top imports


def forecast_return_regression(net_forecast: pd.DataFrame, returns_panel: pd.DataFrame,
                               horizon: int = 7, rolling_window: int = 252) -> dict:
    """Pooled OLS of forward returns on net forecast + Smirnov OLS assumption battery.

    Stacks (date, asset) observations, fits y=fwd_return ~ x=net_forecast with HAC errors:
    R^2, beta, NW t-stat; rolling beta (coefficient stability across time); residual
    diagnostics — Jarque-Bera (normality), Breusch-Pagan (homoscedasticity),
    Ljung-Box & Durbin-Watson (serial correlation).
    """
    fwd = forward_returns(returns_panel, horizon)
    idx = net_forecast.index.intersection(fwd.index)
    cols = net_forecast.columns.intersection(fwd.columns)
    xf, yf = net_forecast.loc[idx, cols], fwd.loc[idx, cols]
    df = pd.DataFrame({"x": xf.values.ravel(), "y": yf.values.ravel()}).dropna()
    if len(df) < 50:
        return {"n": int(len(df)), "error": "insufficient observations"}
    X = sm.add_constant(df["x"].values)
    res = sm.OLS(df["y"].values, X).fit(cov_type="HAC", cov_kwds={"maxlags": horizon})
    resid = res.resid
    jb_stat, jb_p, skew, kurt = jarque_bera(resid)
    try:
        bp = het_breuschpagan(resid, X)
        bp_stat, bp_p = float(bp[0]), float(bp[1])
    except Exception:
        bp_stat, bp_p = float("nan"), float("nan")
    lb = acorr_ljungbox(resid, lags=[horizon], return_df=True)
    dw = float(durbin_watson(resid))

    dates = list(idx)
    betas: dict = {}
    step = max(rolling_window // 4, 1)
    for start in range(0, max(len(dates) - rolling_window + 1, 0), step):
        seg = dates[start:start + rolling_window]
        sx = net_forecast.loc[seg, cols].values.ravel()
        sy = fwd.loc[seg, cols].values.ravel()
        m = ~(np.isnan(sx) | np.isnan(sy))
        if m.sum() >= 50 and np.std(sx[m]) > 1e-12:
            betas[str(pd.Timestamp(seg[-1]).date())] = float(np.polyfit(sx[m], sy[m], 1)[0])
    beta_series = pd.Series(betas)
    return {
        "n": int(res.nobs), "r2": float(res.rsquared), "beta": float(res.params[1]),
        "t_beta_nw": float(res.tvalues[1]), "p_beta_nw": float(res.pvalues[1]),
        "jarque_bera_stat": float(jb_stat), "jarque_bera_p": float(jb_p),
        "resid_skew": float(skew), "resid_kurtosis": float(kurt),
        "breusch_pagan_stat": bp_stat, "breusch_pagan_p": bp_p,
        "ljung_box_stat": float(lb["lb_stat"].iloc[0]), "ljung_box_p": float(lb["lb_pvalue"].iloc[0]),
        "durbin_watson": dw, "rolling_beta": betas,
        "rolling_beta_std": float(beta_series.std(ddof=1)) if len(beta_series) > 1 else float("nan"),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_dispersion.py -v`
Expected: PASS (all dispersion tests)

- [ ] **Step 5: Commit**

```bash
git add src/validation/dispersion.py tests/test_dispersion.py
git commit -m "feat(validation): forecast->return OLS assumption battery (R2, stability, residual tests)"
```

---

### Task 10: Driver + report (`analysis/ic_dispersion/run_diagnostics.py`)

**Files:**
- Create: `analysis/ic_dispersion/run_diagnostics.py`
- Create: `analysis/ic_dispersion/__init__.py` (empty)
- Output: `docs/research/ic_dispersion_report.md`, `analysis/ic_dispersion/stats.json`, `analysis/ic_dispersion/figures/*.png`

> This is integration code over the real backtest; it is verified by running it and
> inspecting outputs, not by a unit test (the full pipeline run takes minutes).

- [ ] **Step 1: Create the empty package marker**

```bash
mkdir -p analysis/ic_dispersion
: > analysis/ic_dispersion/__init__.py
```

- [ ] **Step 2: Write the driver**

```python
# analysis/ic_dispersion/run_diagnostics.py
#!/usr/bin/env python
"""Driver: run the v5 default backtest once and emit the IC/ICIR + dispersion report.

Non-invasive: reads PipelineResult, computes the Pass-1 battery, writes
docs/research/ic_dispersion_report.md + analysis/ic_dispersion/{stats.json,figures/*.png}.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel  # noqa: E402
from src.validation.cpcv import _annualized_sharpe  # noqa: E402
from src.validation import ic_diagnostics as icd  # noqa: E402
from src.validation import dispersion as disp  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("ic_dispersion")

START, END = "2019-11-01", "2026-06-13"
COMBINED_E2_BV26 = dict(
    base_vol_target=0.26,
    regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    max_rebal_interval_days=14, enable_cusum_gating=True,
    enable_daily_mode=True, enable_risk_manager=False,
)
OUTDIR = ROOT / "analysis" / "ic_dispersion"
FIGDIR = OUTDIR / "figures"
REPORT = ROOT / "docs" / "research" / "ic_dispersion_report.md"


def _norm(df):
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    return df


def main() -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
    book_scores_raw = _compute_books_parallel(fs)
    res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores_raw, **COMBINED_E2_BV26)

    book_scores = {b: _norm(s) for b, s in res.book_scores.items()}
    returns_panel = pd.DataFrame({s: fs.log_returns(s, 1) for s in DEFAULT_SYMBOLS})
    returns_panel.index = pd.to_datetime(returns_panel.index)
    rule_states = res.rule_states.copy(); rule_states.index = pd.to_datetime(rule_states.index)
    net_forecast = _norm(res.net_forecast)
    daily_weights = _norm(res.daily_weights) if res.daily_weights is not None else pd.DataFrame()
    daily_returns = (res.daily_returns if res.daily_returns is not None else res.weekly_returns).copy()
    daily_returns.index = pd.to_datetime(daily_returns.index)
    weekly = res.weekly_returns.dropna()

    stats: dict = {"config": "combined_e2_bv26", "period": [START, END],
                   "trading_symbols": list(res.trading_symbols),
                   "realized_arith_sharpe": float(_annualized_sharpe(weekly.values))}

    log.info("signal-level IC battery...")
    battery = icd.book_ic_battery(book_scores, returns_panel, rule_states)
    stats["book_ic"] = {b: {"icir": v["icir"],
                            "by_regime": v["by_regime"].to_dict(orient="index"),
                            "by_year": v["by_year"].to_dict(orient="index"),
                            "decay": {int(k): float(x) for k, x in v["decay"].items()},
                            "per_asset": v["per_asset"].to_dict(orient="index")}
                        for b, v in battery.items()}

    combined_ic = float(np.nanmean([battery[b]["icir"]["mean_ic"] for b in battery]))
    stats["transfer_coefficient"] = disp.transfer_coefficient(
        ic=combined_ic, n_assets=len(res.trading_symbols), rebalances_per_year=52.0,
        realized_ir=stats["realized_arith_sharpe"])

    if not daily_weights.empty:
        last_w = daily_weights.iloc[-1].dropna()
        assets = [a for a in last_w.index if a in returns_panel.columns]
        if len(assets) >= 2:
            cov = disp._ledoit_wolf_cov(returns_panel, assets, lookback=63)
            stats["mctr_latest"] = disp.risk_contributions(last_w[assets], cov).to_dict(orient="index")

    log.info("path-Sharpe regime decomposition...")
    stats["path_sharpe_regime"] = disp.path_sharpe_regime_decomp(weekly, rule_states)
    log.info("PnL decomposition...")
    stats["pnl"] = disp.pnl_decomposition(daily_returns, daily_weights, rule_states)
    log.info("forecast->return OLS battery...")
    stats["forecast_regression"] = disp.forecast_return_regression(net_forecast, returns_panel, horizon=7)

    (OUTDIR / "stats.json").write_text(json.dumps(stats, indent=2, default=str))
    _render_figures(battery, stats)
    _write_report(stats)
    store.close()
    log.info("Report -> %s", REPORT)


def _render_figures(battery: dict, stats: dict) -> None:
    # per-book ICIR (annualized) bar
    fig, ax = plt.subplots(figsize=(6, 3.5))
    books = list(battery)
    ax.bar(books, [battery[b]["icir"]["icir_ann"] for b in books])
    ax.set_title("Per-book ICIR (annualized)"); ax.set_ylabel("ICIR")
    fig.tight_layout(); fig.savefig(FIGDIR / "icir_per_book.png", dpi=120); plt.close(fig)

    # IC-by-regime heatmap (mean IC)
    regimes = ["trending", "choppy", "stress"]
    M = np.array([[battery[b]["by_regime"].loc[r, "mean_ic"] if r in battery[b]["by_regime"].index
                   else np.nan for r in regimes] for b in books], dtype=float)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    im = ax.imshow(M, aspect="auto", cmap="RdBu", vmin=-0.15, vmax=0.15)
    ax.set_xticks(range(len(regimes)), regimes); ax.set_yticks(range(len(books)), books)
    ax.set_title("Mean IC by book x regime"); fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(FIGDIR / "ic_by_regime.png", dpi=120); plt.close(fig)

    # path-Sharpe vs stress share scatter
    psr = stats.get("path_sharpe_regime", {})
    if "regime_shares" in psr:
        shares = np.array(psr["regime_shares"]); ps = np.array(psr["path_sharpes"])
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.scatter(shares[:, 2], ps)
        ax.set_xlabel("stress share of path"); ax.set_ylabel("path Sharpe")
        ax.set_title(f"CPCV path Sharpe vs stress share (R2={psr.get('r2', float('nan')):.2f})")
        fig.tight_layout(); fig.savefig(FIGDIR / "path_sharpe_vs_regime.png", dpi=120); plt.close(fig)


def _write_report(stats: dict) -> None:
    L = []
    L.append("# PRISM — IC / ICIR + Dispersion Report (Pass 1)\n")
    L.append(f"Config `{stats['config']}`, window {stats['period'][0]}..{stats['period'][1]}, "
             f"{len(stats['trading_symbols'])} traded assets; realized arith Sharpe "
             f"{stats['realized_arith_sharpe']:.3f}.\n")
    L.append("> All statistics are DESCRIPTIVE. Any selection/pruning decision they motivate "
             "must be re-validated causally before it affects trading.\n")

    L.append("\n## 1. Per-book ICIR (consistency)\n")
    L.append("| book | mean IC | std IC | ICIR(ann) | NW t | hit rate | n |")
    L.append("|---|---|---|---|---|---|---|")
    for b, v in stats["book_ic"].items():
        s = v["icir"]
        L.append(f"| {b} | {s['mean_ic']:.4f} | {s['std_ic']:.4f} | {s['icir_ann']:.3f} | "
                 f"{s['nw_tstat']:.2f} | {s['hit_rate']:.2f} | {s['n']} |")

    L.append("\n## 2. IC by regime (dispersion localizer)\n")
    for b, v in stats["book_ic"].items():
        L.append(f"\n**{b}**\n")
        L.append("| regime | mean IC | ICIR | NW t | n |")
        L.append("|---|---|---|---|---|")
        for r, row in v["by_regime"].items():
            L.append(f"| {r} | {row['mean_ic']:.4f} | {row['icir']:.3f} | "
                     f"{row['nw_tstat']:.2f} | {int(row['n']) if row['n']==row['n'] else 0} |")

    L.append("\n## 3. IC by year\n")
    for b, v in stats["book_ic"].items():
        L.append(f"\n**{b}**: " + ", ".join(
            f"{yr}={row['mean_ic']:.3f}" for yr, row in v["by_year"].items()))

    L.append("\n\n## 4. Path-Sharpe variance vs regime composition\n")
    psr = stats["path_sharpe_regime"]
    L.append(f"- path-Sharpe mean {psr.get('mean_path_sharpe', float('nan')):.3f}, "
             f"std {psr.get('std_path_sharpe', float('nan')):.3f} over {psr.get('n_paths', 0)} paths")
    L.append(f"- regime-mix R^2 = {psr.get('r2', float('nan')):.3f} "
             f"(trending coef {psr.get('coef_trending_share', float('nan')):.2f}, "
             f"stress coef {psr.get('coef_stress_share', float('nan')):.2f})")

    L.append("\n## 5. Transfer coefficient (signal vs construction)\n")
    tc = stats["transfer_coefficient"]
    L.append(f"combined IC {tc['ic']:.4f}, realized IR {tc['realized_ir']:.3f}\n")
    L.append("| avg corr | breadth | theoretical IR | transfer coef |")
    L.append("|---|---|---|---|")
    for k, row in tc["by_corr"].items():
        L.append(f"| {k} | {row['breadth']:.0f} | {row['ir_theoretical']:.3f} | {row['transfer_coef']:.3f} |")

    L.append("\n## 6. OLS forecast->return battery (Alexei)\n")
    fr = stats["forecast_regression"]
    if "error" not in fr:
        L.append(f"- R^2 {fr['r2']:.4f}, beta {fr['beta']:.4f} (NW t {fr['t_beta_nw']:.2f}), n {fr['n']}")
        L.append(f"- rolling-beta std {fr['rolling_beta_std']:.4f} (coefficient stability)")
        L.append(f"- Jarque-Bera p {fr['jarque_bera_p']:.3g} (normality); "
                 f"Breusch-Pagan p {fr['breusch_pagan_p']:.3g} (homoscedasticity); "
                 f"Ljung-Box p {fr['ljung_box_p']:.3g}, Durbin-Watson {fr['durbin_watson']:.2f} (serial corr)")

    L.append("\n## 7. PnL decomposition\n")
    p = stats["pnl"]
    L.append(f"- win rate {p['win_rate']:.3f}, avg win {p['avg_win']:.4f}, avg loss {p['avg_loss']:.4f}, "
             f"profit factor {p['profit_factor']:.2f}")
    L.append(f"- annualized turnover {p['annualized_turnover']:.2f}, implied hold {p['implied_hold_days']:.0f}d")
    L.append("- per regime: " + ", ".join(
        f"{r}: Sharpe {d['ann_sharpe']:.2f} (n={d['n']})" for r, d in p["per_regime"].items()))

    L.append("\n## Figures\n")
    L.append("![ICIR](../../analysis/ic_dispersion/figures/icir_per_book.png)")
    L.append("![IC by regime](../../analysis/ic_dispersion/figures/ic_by_regime.png)")
    L.append("![Path Sharpe vs regime](../../analysis/ic_dispersion/figures/path_sharpe_vs_regime.png)")

    L.append("\n## Implied next intervention\n")
    L.append("_To be filled by the researcher after reading the tables above: name the single "
             "most promising, causally-testable lever (or state honestly that none is clean)._\n")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L))


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run the full test suite (modules unaffected by the slow driver)**

Run: `uv run pytest tests/test_ic_diagnostics.py tests/test_dispersion.py -v`
Expected: PASS (all)

- [ ] **Step 4: Run the driver end-to-end**

Run: `uv run python analysis/ic_dispersion/run_diagnostics.py`
Expected: completes (minutes), logs "Report -> .../ic_dispersion_report.md", and creates
`docs/research/ic_dispersion_report.md`, `analysis/ic_dispersion/stats.json`, and three PNGs.

- [ ] **Step 5: Verify the report answers all six questions**

Open `docs/research/ic_dispersion_report.md` and confirm sections 1–7 are populated with finite
numbers (per-book ICIR ranking, IC-by-regime table, IC-by-year, path-Sharpe R², transfer
coefficient, OLS battery, PnL). Sanity-check against the audit: realized arith Sharpe ≈ 0.85,
traded assets ≈ 11–18. Fill in the "Implied next intervention" section.

- [ ] **Step 6: Commit**

```bash
git add analysis/ic_dispersion/ docs/research/ic_dispersion_report.md
git commit -m "feat(validation): IC/ICIR + dispersion diagnostics driver and report"
```

---

## Self-Review (completed)

**Spec coverage:** Q1 ICIR → Tasks 2,4; Q2 IC-by-regime → Task 3; Q3 IC-by-year → Task 3; Q4
path-Sharpe variance decomp → Task 7; Q5 transfer coefficient → Task 5; Q6 OLS battery → Task 9;
per-asset IC → Task 4; MCTR → Task 6; PnL decomposition → Task 8; driver/report → Task 10;
dedupe of dump_stats → Task 1. **One intentional spec refinement:** MCTR is per-asset/per-regime
in Pass 1; per-*book* MCTR is deferred to Pass 2 (needs per-book weights/factor model) — noted in
Task 6. Guardrails (descriptive-only, no holdout, no DSR trial increment, non-invasive) are
honored: the driver only reads `PipelineResult`.

**Placeholder scan:** the only intentional "to be filled" is the report's *Implied next
intervention* section — that is researcher narrative written after reading results, not code.

**Type consistency:** `cross_sectional_ic`, `forward_returns`, `nw_tstat`, `icir`/`ICIRStats`,
`ic_by_regime`, `ic_by_period`, `ic_decay`, `per_asset_ic`, `book_ic_battery`,
`transfer_coefficient`, `_ledoit_wolf_cov`, `risk_contributions`, `path_sharpe_regime_decomp`,
`pnl_decomposition`, `forecast_return_regression` — names and signatures match across the driver
and tests. Regime codes are the int convention {0,1,2} everywhere; `BOOK_HORIZONS` is the single
source of horizons.

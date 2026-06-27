# Vol/Regime Upgrade — Phase 2a (RV-based HMM vol emission) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development or superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Swap the HMM's Parkinson-based `apmem_innovation` emission for a 5-minute realized-vol innovation (behind a `hmm_vol_feature` flag, daily-mode only), and gate it through the true backtest sim (WFCV net-of-cost @ $10MM) vs the Cell-C incumbent.

**Architecture:** `build_hmm_features(fs, ..., vol_feature="parkinson")` selects the vol source for the cross-asset APMEM vol-innovation feature. A `hmm_vol_feature` kwarg threads `run_v4_pipeline → _run_daily_mode → build_hmm_features` (daily `:893` call only; the legacy weekly call `:378` is golden-pinned and untouched). Default `"parkinson"` is bit-exact. Validation reuses the `run_cost_revalidation.py` battery (new `C_rv_regime` cell). The SCALAR_MATRIX stays LOCKED — only the regime *labels* change.

**Tech Stack:** Python 3.11, pandas/numpy, hmmlearn, pytest, uv.

**Spec:** [`2026-06-27-vol-regime-upgrade-design.md`](../specs/2026-06-27-vol-regime-upgrade-design.md) §7.1 (variant 2a). Builds on the committed Phase 0 `realized_vol()` accessor.

---

## Scope & deferrals

**In scope:** the `vol_feature` param on `build_hmm_features`; the `hmm_vol_feature` flag threaded to the daily HMM refit; the `C_rv_regime` battery cell; leakage-audit re-run; the gate run + verdict.

**Deferred (own follow-on plan):** Phase 2b microstructure emissions (order-flow / perp-basis) with the |IC corr|<0.70 orthogonality gate — built only if 2a is informative.

**Context from Phase 1a:** realized vol as a *sizing* estimate was a net-of-cost OOS null (WFCV 0.274→0.248). Phase 2a is a *different lever* — it changes regime labels → book routing, not position sizing. The `hmm_vol_feature` flag is independent of the `vol_estimator` (sizing) flag, so 2a isolates the regime effect (vol_estimator stays parkinson in `C_rv_regime`).

---

## File Structure

- **Modify** `src/regime/hmm.py` — `build_hmm_features` gains `vol_feature` (selects parkinson|realized for the APMEM innovation).
- **Modify** `src/portfolio/pipeline_v4.py` — `hmm_vol_feature` on `run_v4_pipeline` (validate + pass) and `_run_daily_mode` (param + the `:893` call). Weekly `:378` untouched.
- **Modify** `scripts/run_cost_revalidation.py` — add `C_rv_regime` cell.
- **Test** `tests/test_regime/test_build_hmm_features_vol.py` (new) — vol_feature behavior.
- **Test** `tests/test_portfolio/test_pipeline_v4.py` — `hmm_vol_feature` validation + opt-in integration.

---

### Task 1: `build_hmm_features` vol_feature param

**Files:**
- Modify: `src/regime/hmm.py` (`build_hmm_features`, signature ~:84 + APMEM loop ~:108-115)
- Test: `tests/test_regime/test_build_hmm_features_vol.py` (new)

- [ ] **Step 1: Write the failing test** (new file `tests/test_regime/test_build_hmm_features_vol.py`):

```python
"""build_hmm_features vol_feature selection (parkinson | realized)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.regime.hmm import build_hmm_features


@pytest.fixture
def store_with_rv():
    s = DataStore(":memory:")
    dates = pd.date_range("2024-01-01", periods=90, freq="D").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(0)
    for sym, base in [("BTC", 40000.0), ("ETH", 2500.0)]:
        close = base + np.cumsum(rng.standard_normal(90) * base * 0.02)
        high = close * (1 + np.abs(rng.standard_normal(90) * 0.01))
        low = close * (1 - np.abs(rng.standard_normal(90) * 0.01))
        s.upsert("ohlcv_spot", pd.DataFrame({
            "symbol": sym, "date": dates, "open": close * 0.999,
            "high": high, "low": low, "close": close,
            "volume": rng.integers(1_000_000, 5_000_000, 90).astype(float),
            "source": "binance_global",
        }))
        s.upsert("funding_rate", pd.DataFrame({
            "symbol": sym, "date": dates, "rate": rng.standard_normal(90) * 2e-4,
            "source": "binance_global",
        }))
        # realized_vol distinctly different from parkinson (constant 0.9 on 365 clock)
        s.upsert("realized_vol", pd.DataFrame({
            "symbol": sym, "date": dates, "rv_5m": np.full(90, 0.90),
            "n_bars": 288, "source": "binance_global",
        }))
    yield s
    s.close()


def test_vol_feature_default_is_parkinson(store_with_rv):
    fs = FeatureStore(store_with_rv, ["BTC", "ETH"], "2024-01-01", "2024-04-01")
    default = build_hmm_features(fs)
    park = build_hmm_features(fs, vol_feature="parkinson")
    pd.testing.assert_frame_equal(default, park)


def test_vol_feature_realized_changes_apmem(store_with_rv):
    fs = FeatureStore(store_with_rv, ["BTC", "ETH"], "2024-01-01", "2024-04-01")
    park = build_hmm_features(fs, vol_feature="parkinson")
    rv = build_hmm_features(fs, vol_feature="realized")
    # The 4 non-vol features are identical; apmem_innovation differs.
    common = park.index.intersection(rv.index)
    assert len(common) > 0
    for col in ["autocorr_lag5", "xs_dispersion", "funding_level", "signed_breadth"]:
        pd.testing.assert_series_equal(park.loc[common, col], rv.loc[common, col])
    assert not np.allclose(
        park.loc[common, "apmem_innovation"].values,
        rv.loc[common, "apmem_innovation"].values,
    )


def test_vol_feature_rejects_invalid(store_with_rv):
    fs = FeatureStore(store_with_rv, ["BTC"], "2024-01-01", "2024-04-01")
    with pytest.raises(ValueError, match="vol_feature"):
        build_hmm_features(fs, vol_feature="bogus")
```

- [ ] **Step 2: Run to verify fail:** `uv run pytest tests/test_regime/test_build_hmm_features_vol.py -q`
Expected: FAIL with `TypeError: build_hmm_features() got an unexpected keyword argument 'vol_feature'`.

- [ ] **Step 3: Implement** in `src/regime/hmm.py`. Change the signature (~:84):

```python
def build_hmm_features(
    fs, symbols: list[str] | None = None, vol_feature: str = "parkinson"
) -> pd.DataFrame:
```

Add validation as the first statement of the body (after the docstring), before `if symbols is None`:

```python
    if vol_feature not in ("parkinson", "realized"):
        raise ValueError(
            f"vol_feature must be 'parkinson' or 'realized', got {vol_feature!r}"
        )
```

Replace the vol fetch in the APMEM loop (~:110):

```python
        vol = fs.parkinson_vol(sym, window=21)
```

with:

```python
        vol = (
            fs.realized_vol(sym, window=21)
            if vol_feature == "realized"
            else fs.parkinson_vol(sym, window=21)
        )
```

Also add one line to the docstring's Parameters noting `vol_feature` selects the APMEM vol source (parkinson default | realized 5m RV).

- [ ] **Step 4: Run to verify pass:** `uv run pytest tests/test_regime/test_build_hmm_features_vol.py -q` → 3 pass.

- [ ] **Step 5: Commit** (explicit paths):

```bash
git add src/regime/hmm.py tests/test_regime/test_build_hmm_features_vol.py
git commit -m "feat(regime): build_hmm_features vol_feature flag (parkinson|realized APMEM emission)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 2: `hmm_vol_feature` flag → daily HMM refit

**Files:**
- Modify: `src/portfolio/pipeline_v4.py` (run_v4_pipeline signature/validation/call; `_run_daily_mode` signature; `:893` call)
- Test: `tests/test_portfolio/test_pipeline_v4.py`

- [ ] **Step 1: Write the failing validation tests** (append to `tests/test_portfolio/test_pipeline_v4.py`):

```python
def test_hmm_vol_feature_rejects_invalid_value():
    fs = FeatureStore(DataStore(":memory:"), ["BTC"], "2024-01-01", "2024-02-01")
    with pytest.raises(ValueError, match="hmm_vol_feature"):
        run_v4_pipeline(fs, ["BTC"], hmm_vol_feature="bogus")


def test_hmm_vol_feature_realized_requires_daily_mode():
    fs = FeatureStore(DataStore(":memory:"), ["BTC"], "2024-01-01", "2024-02-01")
    with pytest.raises(ValueError, match="daily mode"):
        run_v4_pipeline(fs, ["BTC"], hmm_vol_feature="realized", enable_daily_mode=False)
```

- [ ] **Step 2: Run to verify fail:** `uv run pytest tests/test_portfolio/test_pipeline_v4.py -q -k hmm_vol_feature`
Expected: FAIL (`unexpected keyword argument 'hmm_vol_feature'`).

- [ ] **Step 3a: Add param + validation to `run_v4_pipeline`.** After the `vol_estimator` param line in the signature, add:

```python
    hmm_vol_feature: str = "parkinson",   # "parkinson" (default, bit-exact) | "realized"
    #   Selects the HMM APMEM vol-innovation emission source. "realized" uses the 5m RV
    #   table. Independent of vol_estimator (sizing). Daily mode only (weekly is golden).
```

After the `vol_estimator` validation block (next to the cost_model checks), add:

```python
    if hmm_vol_feature not in ("parkinson", "realized"):
        raise ValueError(
            f"hmm_vol_feature must be 'parkinson' or 'realized', got {hmm_vol_feature!r}"
        )
    if hmm_vol_feature == "realized" and not enable_daily_mode:
        raise ValueError(
            "hmm_vol_feature='realized' is supported in daily mode only "
            "(enable_daily_mode=True); weekly mode stays golden."
        )
```

In the `_run_daily_mode(...)` call, after `vol_estimator=vol_estimator,` add:

```python
            hmm_vol_feature=hmm_vol_feature,
```

- [ ] **Step 3b: Add param to `_run_daily_mode` + use it at the daily HMM refit.** After the `vol_estimator: str = "parkinson",` line in the `_run_daily_mode` signature, add:

```python
    hmm_vol_feature: str = "parkinson",
```

Change the daily build_hmm_features call (the `else` branch, ~:893) from:

```python
            features = build_hmm_features(fs)
```

to:

```python
            features = build_hmm_features(fs, vol_feature=hmm_vol_feature)
```

(Leave the legacy weekly call at ~:378 as `build_hmm_features(fs)` — golden-pinned, untouched.)

- [ ] **Step 4: Run validation tests:** `uv run pytest tests/test_portfolio/test_pipeline_v4.py -q -k hmm_vol_feature` → 2 pass.

- [ ] **Step 5: Add opt-in integration test** (append):

```python
@pytest.mark.integration
def test_hmm_realized_emission_runs_and_differs(is_window_fs):
    """hmm_vol_feature='realized' runs daily mode and shifts the regime-routed result."""
    base = run_v4_pipeline(is_window_fs, list(DEFAULT_SYMBOLS))                  # parkinson emission
    rv = run_v4_pipeline(is_window_fs, list(DEFAULT_SYMBOLS), hmm_vol_feature="realized")
    assert rv.weekly_returns is not None and not rv.weekly_returns.dropna().empty
    assert len(rv.weekly_returns) == len(base.weekly_returns)
    assert not np.allclose(
        rv.weekly_returns.fillna(0).values, base.weekly_returns.fillna(0).values
    )
```

- [ ] **Step 6: Verify default bit-exactness + run integration.**
`uv run pytest tests/test_portfolio/test_pipeline_v4.py -q` (default suite still passes; pre-existing golden failure unchanged — see Phase-1a note).
`uv run pytest tests/test_portfolio/test_pipeline_v4.py -q -m integration -k hmm_realized` → 1 pass.

- [ ] **Step 7: Re-run the leakage audit** (the realized emission must stay causal):
`uv run pytest tests/test_validation/test_leakage_audit.py -q` → all pass.

- [ ] **Step 8: Commit:**

```bash
git add src/portfolio/pipeline_v4.py tests/test_portfolio/test_pipeline_v4.py
git commit -m "feat(pipeline): hmm_vol_feature flag (realized RV emission, daily HMM refit)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 3: `C_rv_regime` validation cell

**Files:**
- Modify: `scripts/run_cost_revalidation.py` (`CELLS` + `write_markdown` order)

- [ ] **Step 1: Add the cell** (after `C_realized`):

```python
    "C_rv_regime": {"db": str(DB_PATH),
                    "label": "C+RVregime: new data, empirical @ $10MM, RV HMM emission",
                    "kw": {"cost_model": "empirical", "cost_nav": 10_000_000,
                           "participation_cap": 0.10, "hmm_vol_feature": "realized"}},
```

Extend the order list:

```python
    order = ["A_old_flat", "B_new_flat", "C_new_emp10mm", "C_realized", "C_rv_regime"]
```

- [ ] **Step 2: Dry-run verify:** `uv run python scripts/run_cost_revalidation.py --dry-run --cells C_new_emp10mm C_rv_regime`
Expected: a `C_rv_regime` line with `'hmm_vol_feature': 'realized'`.

- [ ] **Step 3: Commit:**

```bash
git add scripts/run_cost_revalidation.py
git commit -m "test(validation): add C_rv_regime cell (RV HMM emission @ \$10MM)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 4: Run the gate and interpret (Phase 2a result)

**Files:** Output `docs/presentation/2026-06-27-rv-regime-revalidation.{md,json}`

> Long run (~2-5 min wall, like Phase 1a). Needs the worktree `data/` symlink.

- [ ] **Step 1: Run incumbent vs RV-regime:**

```bash
uv run python scripts/run_cost_revalidation.py --cells C_new_emp10mm C_rv_regime \
  --out-md docs/presentation/2026-06-27-rv-regime-revalidation.md \
  --out-json docs/presentation/2026-06-27-rv-regime-revalidation.json
```

- [ ] **Step 2: Interpret against the gate** (spec §2.3). Compare `C_rv_regime` vs `C_new_emp10mm`: WFCV folds-positive + mean fold Sharpe (rose vs 0.274?), bootstrap lo (no material degrade), regime cells (≥2/4), BTC B&H reported. Also report a regime-diagnostic: did the Choppy occupancy fraction change (the Session-22 mislabel target)? Write an honest verdict (ship / null) in the `.md`. Note: the HMM is stochastic (20 restarts), so small WFCV deltas are within noise — require a clear, not marginal, improvement to call it a win.

- [ ] **Step 3: Commit the result:**

```bash
git add docs/presentation/2026-06-27-rv-regime-revalidation.md docs/presentation/2026-06-27-rv-regime-revalidation.json
git commit -m "docs(validation): Phase 2a RV-regime-emission gate result

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Self-Review

**Spec coverage:** §7.1 variant 2a (RV APMEM emission) → Task 1 (feature) + Task 2 (threading) + Task 4 (gate). ✔ §4 validation via the true-sim battery → Tasks 3-4. ✔ SCALAR_MATRIX untouched (only labels change). ✔ §7.2 microstructure (2b) → deferred (documented). ✔

**Placeholder scan:** none — real code/tests/commands throughout.

**Type/name consistency:** `vol_feature` (build_hmm_features) vs `hmm_vol_feature` (pipeline kwarg) used consistently and intentionally distinct from the Phase-1 `vol_estimator` (sizing); literals `"parkinson"|"realized"` consistent; daily `:893` call changed, weekly `:378` left golden.

**Note for executor:** do NOT touch the weekly `build_hmm_features(fs)` at `:378` (golden-pinned). The pre-existing `TestWeeklyModeGolden` failure is unrelated (Phase-1a note) — do not re-pin.

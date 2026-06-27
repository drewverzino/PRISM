# Vol/Regime Upgrade — Phase 2b (microstructure HMM emissions) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development or superpowers:executing-plans. Steps use checkbox (`- [ ]`).

**Goal:** Add two full-coverage, regime-state HMM emissions — `vol_of_vol` (regime instability, from 5m RV) and `order_flow_imbalance` (aggressive-flow regime, from order_flow taker ratio) — behind a `hmm_extra_features` flag (daily-mode only), verify orthogonality (|corr|<0.70) + HMM occupancy, and gate net-of-cost @ $10MM (WFCV) vs the Cell-C incumbent.

**Architecture:** `build_hmm_features(fs, ..., extra_features=())` appends cross-asset emission columns selected by name from `{"vol_of_vol","order_flow_imbalance"}`. A `hmm_extra_features` kwarg threads `run_v4_pipeline → _run_daily_mode → build_hmm_features` (daily `:893` only; weekly `:378` golden, untouched). Default `()` is bit-exact. A new `FeatureStore.order_flow()` accessor reads the `order_flow` table. SCALAR_MATRIX stays LOCKED.

**Tech Stack:** Python 3.11, pandas/numpy, hmmlearn, pytest, uv.

**Spec:** [`2026-06-27-vol-regime-upgrade-design.md`](../specs/2026-06-27-vol-regime-upgrade-design.md) §7.2; feature recipes from [`2026-06-27-new-data-feature-library.md`](../../research/2026-06-27-new-data-feature-library.md) (`vol_of_vol_regime`, `taker_flow_capitulation`). Builds on Phase 0 `realized_vol()`.

---

## Discipline (pre-registered; no dredging)

- **Coverage:** both features are full-18-asset, 2017–2020+ (won't truncate the HMM window). LSR/perp-basis/on-chain/book-depth/OI/liq are excluded (mid-window starts, staleness, or 11/18). Stablecoin/dominance/cvd-divergence excluded as documented **regime/epoch artifacts** (dangerous for a regime model).
- **Regime-state, not directional:** vol-of-vol (instability) and flow-imbalance (one-sidedness) describe the *state*, not a return forecast.
- **Parsimony:** add exactly these 2 (→7 emissions). No selection-by-gate-IC.
- **Gates:** |corr|<0.70 vs existing 5 + each other (orthogonality); each HMM state ≥5% occupancy; then net-of-cost WFCV vs Cell C, once. A null is an acceptable, honestly-reported outcome (prior is low after 1a/2a nulls).

**Deferred:** any further feature sets (LSR-window-restricted, perp-basis, etc.) only if this set is informative.

---

### Task 1: `FeatureStore.order_flow()` accessor

**Files:** Modify `src/data/features.py`; Test `tests/test_features.py`

- [ ] **Step 1: Failing test** (append to `tests/test_features.py`; the `store` fixture has no order_flow, so seed it):

```python
def test_order_flow_accessor(store):
    dates = pd.date_range("2024-01-01", periods=60, freq="D").strftime("%Y-%m-%d").tolist()
    store.upsert("order_flow", pd.DataFrame({
        "symbol": "BTC", "date": dates,
        "taker_buy_ratio": np.clip(0.5 + np.random.randn(60) * 0.05, 0, 1),
        "net_taker_base": np.random.randn(60) * 1000,
        "quote_volume": np.random.uniform(1e8, 5e8, 60),
        "n_trades": np.random.randint(1e5, 5e5, 60),
        "source": "binance_global",
    }))
    fs = FeatureStore(store, ["BTC", "ETH"], "2024-01-01", "2024-03-01")
    of = fs.order_flow("BTC")
    assert set(["taker_buy_ratio", "net_taker_base", "quote_volume"]).issubset(of.columns)
    assert not of.empty
    assert fs.order_flow("ETH").empty   # no ETH rows -> empty


- [ ] **Step 2:** `uv run pytest tests/test_features.py -q -k order_flow` → FAIL (no attribute).

- [ ] **Step 3: Implement** in `src/data/features.py` (mirror `liquidations`, after it):

```python
    def order_flow(self, symbol: str) -> pd.DataFrame:
        """Daily order-flow for *symbol* (taker_buy_ratio, net_taker_base, quote_volume).

        From the 5m-derived ``order_flow`` table. ``taker_buy_ratio`` in [0,1] is the
        daily aggressor balance; ``net_taker_base`` is the daily CVD increment.
        """
        key = f"order_flow_{symbol}"
        if key not in self._cache:
            df = self._store.query(
                "order_flow", symbol=symbol, start=self._start, end=self._end
            )
            cols = ["taker_buy_ratio", "net_taker_base", "quote_volume"]
            self._cache[key] = (
                df[cols] if not df.empty else pd.DataFrame(dtype=float, columns=cols)
            )
        return self._cache[key]  # type: ignore[return-value]
```

- [ ] **Step 4:** `uv run pytest tests/test_features.py -q -k order_flow` → PASS.
- [ ] **Step 5: Commit** `git add src/data/features.py tests/test_features.py` → `feat(features): order_flow accessor`.

---

### Task 2: `build_hmm_features` extra_features

**Files:** Modify `src/regime/hmm.py`; Test `tests/test_regime/test_build_hmm_features_vol.py`

- [ ] **Step 1: Failing tests** (append):

```python
def test_extra_features_default_empty_is_base(store_with_rv):
    fs = FeatureStore(store_with_rv, ["BTC", "ETH"], "2024-01-01", "2024-04-01")
    base = build_hmm_features(fs)
    explicit = build_hmm_features(fs, extra_features=())
    pd.testing.assert_frame_equal(base, explicit)
    assert list(base.columns) == ["apmem_innovation", "autocorr_lag5",
        "xs_dispersion", "funding_level", "signed_breadth"]


def test_extra_features_appends_columns(store_with_rv):
    # add order_flow rows so the imbalance feature is non-empty
    dates = pd.date_range("2024-01-01", periods=90, freq="D").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(1)
    for sym in ["BTC", "ETH"]:
        store_with_rv.upsert("order_flow", pd.DataFrame({
            "symbol": sym, "date": dates,
            "taker_buy_ratio": np.clip(0.5 + rng.standard_normal(90) * 0.05, 0, 1),
            "net_taker_base": rng.standard_normal(90) * 1000,
            "quote_volume": rng.uniform(1e8, 5e8, 90),
            "n_trades": rng.integers(1e5, 5e5, 90), "source": "binance_global",
        }))
    fs = FeatureStore(store_with_rv, ["BTC", "ETH"], "2024-01-01", "2024-04-01")
    out = build_hmm_features(fs, extra_features=("vol_of_vol", "order_flow_imbalance"))
    assert "vol_of_vol" in out.columns and "order_flow_imbalance" in out.columns
    assert len(out) > 0


def test_extra_features_rejects_unknown(store_with_rv):
    fs = FeatureStore(store_with_rv, ["BTC"], "2024-01-01", "2024-04-01")
    with pytest.raises(ValueError, match="extra_features"):
        build_hmm_features(fs, extra_features=("bogus",))
```

- [ ] **Step 2:** `uv run pytest tests/test_regime/test_build_hmm_features_vol.py -q -k extra` → FAIL.

- [ ] **Step 3: Implement** in `src/regime/hmm.py`. Add `extra_features: tuple[str, ...] = ()` to the signature (after `vol_feature`). Add a module constant near the top:

```python
_KNOWN_EXTRA_EMISSIONS = ("vol_of_vol", "order_flow_imbalance")
```

In the body, validate (next to the vol_feature check):

```python
    for _ef in extra_features:
        if _ef not in _KNOWN_EXTRA_EMISSIONS:
            raise ValueError(
                f"extra_features entries must be in {_KNOWN_EXTRA_EMISSIONS}, got {_ef!r}"
            )
```

Build the base 5-column dict into a local `cols = {...}` (replace the inline `return pd.DataFrame({...})`), then append extras before the final `.dropna()`:

```python
    cols = {
        "apmem_innovation": apmem_innovation,
        "autocorr_lag5": autocorr_lag5,
        "xs_dispersion": xs_dispersion,
        "funding_level": funding_level,
        "signed_breadth": signed_breadth,
    }

    if "vol_of_vol" in extra_features:
        # Regime instability: cross-asset mean coefficient-of-variation of 21d RV.
        # Causal (trailing windows). Orthogonal to apmem (vol LEVEL innovation).
        vov_cols = []
        for sym in symbols:
            rv = fs.realized_vol(sym, window=21)
            if rv.empty:
                continue
            roll = rv.rolling(21, min_periods=10)
            vov = (roll.std() / roll.mean().clip(lower=1e-6)).rename(sym)
            vov_cols.append(vov)
        cols["vol_of_vol"] = (
            pd.concat(vov_cols, axis=1).mean(axis=1) if vov_cols else pd.Series(dtype=float)
        )

    if "order_flow_imbalance" in extra_features:
        # Aggressive-flow regime: cross-asset mean ewm-smoothed signed taker imbalance.
        ofi_cols = []
        for sym in symbols:
            of = fs.order_flow(sym)
            if of.empty or "taker_buy_ratio" not in of.columns:
                continue
            imb = (of["taker_buy_ratio"] - 0.5).ewm(span=3, min_periods=2).mean().rename(sym)
            ofi_cols.append(imb)
        cols["order_flow_imbalance"] = (
            pd.concat(ofi_cols, axis=1).mean(axis=1) if ofi_cols else pd.Series(dtype=float)
        )

    return pd.DataFrame(cols).dropna()
```

Update the docstring Returns/Parameters to mention `extra_features` and the optional columns.

- [ ] **Step 4:** `uv run pytest tests/test_regime/test_build_hmm_features_vol.py -q` → all pass (existing + 3 new).
- [ ] **Step 5: Commit** `git add src/regime/hmm.py tests/test_regime/test_build_hmm_features_vol.py` → `feat(regime): build_hmm_features extra_features (vol_of_vol, order_flow_imbalance)`.

---

### Task 3: `hmm_extra_features` flag → daily HMM refit

**Files:** Modify `src/portfolio/pipeline_v4.py`; Test `tests/test_portfolio/test_pipeline_v4.py`

- [ ] **Step 1: Failing validation test** (append):

```python
def test_hmm_extra_features_rejects_unknown():
    fs = FeatureStore(DataStore(":memory:"), ["BTC"], "2024-01-01", "2024-02-01")
    with pytest.raises(ValueError, match="hmm_extra_features"):
        run_v4_pipeline(fs, ["BTC"], hmm_extra_features=("bogus",))
```

- [ ] **Step 2:** `uv run pytest tests/test_portfolio/test_pipeline_v4.py -q -k hmm_extra` → FAIL.

- [ ] **Step 3a:** In `run_v4_pipeline` signature, after the `hmm_vol_feature` block add:

```python
    hmm_extra_features: tuple[str, ...] = (),   # extra HMM emissions (Phase 2b)
    #   e.g. ("vol_of_vol","order_flow_imbalance"). Default () = bit-exact. Daily only.
```

After the `hmm_vol_feature` validation add:

```python
    from src.regime.hmm import _KNOWN_EXTRA_EMISSIONS as _KEE
    for _ef in hmm_extra_features:
        if _ef not in _KEE:
            raise ValueError(
                f"hmm_extra_features entries must be in {_KEE}, got {_ef!r}"
            )
    if hmm_extra_features and not enable_daily_mode:
        raise ValueError(
            "hmm_extra_features is supported in daily mode only (weekly is golden)."
        )
```

In the `_run_daily_mode(...)` call, after `hmm_vol_feature=hmm_vol_feature,` add `hmm_extra_features=hmm_extra_features,`.

- [ ] **Step 3b:** In `_run_daily_mode` signature, after `hmm_vol_feature: str = "parkinson",` add `hmm_extra_features: tuple[str, ...] = (),`. Change the daily call (`:893`) from `build_hmm_features(fs, vol_feature=hmm_vol_feature)` to:

```python
            features = build_hmm_features(
                fs, vol_feature=hmm_vol_feature, extra_features=hmm_extra_features
            )
```

- [ ] **Step 4:** `uv run pytest tests/test_portfolio/test_pipeline_v4.py -q -k hmm_extra` → PASS.

- [ ] **Step 5: Integration + orthogonality test** (append):

```python
@pytest.mark.integration
def test_hmm_extra_features_run_diff_and_orthogonal(is_window_fs):
    """Extra emissions run end-to-end, shift results, and pass |corr|<0.70 orthogonality."""
    from src.regime.hmm import build_hmm_features
    base = run_v4_pipeline(is_window_fs, list(DEFAULT_SYMBOLS))
    ext = run_v4_pipeline(is_window_fs, list(DEFAULT_SYMBOLS),
                          hmm_extra_features=("vol_of_vol", "order_flow_imbalance"))
    assert len(ext.weekly_returns) == len(base.weekly_returns)
    assert not np.allclose(ext.weekly_returns.fillna(0).values,
                           base.weekly_returns.fillna(0).values)
    # Orthogonality gate: each new emission |corr| < 0.70 vs the existing 5 (real data).
    feats = build_hmm_features(is_window_fs, extra_features=("vol_of_vol", "order_flow_imbalance"))
    corr = feats.corr().abs()
    base_cols = ["apmem_innovation", "autocorr_lag5", "xs_dispersion",
                 "funding_level", "signed_breadth"]
    for new in ["vol_of_vol", "order_flow_imbalance"]:
        assert corr.loc[new, base_cols].max() < 0.70, (
            f"{new} fails orthogonality: max|corr|={corr.loc[new, base_cols].max():.3f}"
        )
    assert corr.loc["vol_of_vol", "order_flow_imbalance"] < 0.70
```

- [ ] **Step 6:** `uv run pytest tests/test_portfolio/test_pipeline_v4.py -q` (default suite; pre-existing golden failure only). Then `uv run pytest tests/test_portfolio/test_pipeline_v4.py -q -m integration -k hmm_extra` → PASS (runs, differs, orthogonal). Then `uv run pytest tests/test_validation/test_leakage_audit.py -q` → PASS.
- [ ] **Step 7: Commit** `git add src/portfolio/pipeline_v4.py tests/test_portfolio/test_pipeline_v4.py` → `feat(pipeline): hmm_extra_features flag (microstructure HMM emissions)`.

---

### Task 4: `C_micro_regime` cell + gate + interpret

**Files:** Modify `scripts/run_cost_revalidation.py`; Output `docs/presentation/2026-06-27-micro-regime-revalidation.{md,json}`

- [ ] **Step 1:** Add cell (after `C_rv_regime`):

```python
    "C_micro_regime": {"db": str(DB_PATH),
                       "label": "C+micro: empirical @ $10MM, vol_of_vol+order_flow HMM emissions",
                       "kw": {"cost_model": "empirical", "cost_nav": 10_000_000,
                              "participation_cap": 0.10,
                              "hmm_extra_features": ("vol_of_vol", "order_flow_imbalance")}},
```

Extend the `order` list with `"C_micro_regime"`.

- [ ] **Step 2:** Dry-run: `uv run python scripts/run_cost_revalidation.py --dry-run --cells C_new_emp10mm C_micro_regime` → cell shows the extra-features tuple.
- [ ] **Step 3: Commit** the cell → `test(validation): add C_micro_regime cell`.

- [ ] **Step 4: Run the gate:**

```bash
uv run python scripts/run_cost_revalidation.py --cells C_new_emp10mm C_micro_regime \
  --out-md docs/presentation/2026-06-27-micro-regime-revalidation.md \
  --out-json docs/presentation/2026-06-27-micro-regime-revalidation.json
```

- [ ] **Step 5: Interpret** vs Cell C (WFCV fold dist, bootstrap, regime cells; orthogonality already asserted in Step 5 test; require a clear non-marginal WFCV improvement given HMM stochasticity). Write an honest verdict (ship/null) in the `.md`. Commit the result.

---

## Self-Review

**Spec coverage:** §7.2 (microstructure emissions, orthogonality gate, occupancy) → Tasks 1-4; SCALAR_MATRIX untouched. ✔ Coverage/epoch discipline encoded (only full-coverage, non-artifact features). ✔
**Placeholder scan:** none.
**Type/name consistency:** `extra_features` (build_hmm_features) ↔ `hmm_extra_features` (pipeline) ↔ `_KNOWN_EXTRA_EMISSIONS`; literals `"vol_of_vol"`,`"order_flow_imbalance"` consistent; daily `:893` changed, weekly `:378` golden.
**Executor note:** do NOT touch weekly `:378`; the pre-existing `TestWeeklyModeGolden` failure is unrelated (do not re-pin).

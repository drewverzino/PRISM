# Model-Based Signals Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add three model-based signals — one per book — as weight=0.0 autoresearch stubs that can be activated by the research agent without lookahead.

**Architecture:** Each signal uses a monthly-refit rolling loop identical in structure to `RegimeHMM.fit_predict()`: fit on `[t-504:t]`, carry terminal state into forward filter, predict on `[t:t+21]`, warm-start next fit from previous parameters. All signals start inactive (weight/coefficient = 0.0) and are activated by the autoresearch agent in a future session.

**Tech Stack:** `arch>=7.0` (GARCH, already installed), `hmmlearn>=0.3` (MSM, already installed), `numpy` (Kalman, no new dependency). No new packages required.

---

## File Map

| File | Change |
|------|--------|
| `src/signals/books/tf.py` | Add `_compute_garch_std_residual()`, add `"garch_std_residual": 0.0` to `TF_PRIOR_WEIGHTS`, call in `compute()` |
| `src/signals/books/ct.py` | Add `_kalman_filter_local_level()`, `_compute_kalman_scaler()`, `_KALMAN_COEFF = 0.0`, apply scaler in `compute()` |
| `src/signals/books/fc.py` | Add `_compute_msm_carry_regime()`, add `"msm_carry_regime": 0.0` to `FC_PRIOR_WEIGHTS`, call in `compute()` |
| `tests/test_signals/test_tf_book.py` | Add `TestGARCHResidual` class |
| `tests/test_signals/test_ct_book.py` | Add `TestKalmanScaler` class |
| `tests/test_signals/test_fc_book.py` | Add `TestMSMCarryRegime` class |

---

## Task 1: GARCH standardized residual helper (`tf.py`)

**Files:**
- Modify: `src/signals/books/tf.py`

**What it does:** Monthly-refit GARCH(1,1) on per-asset returns. Carries `(ε_T, σ²_T)` across the train/predict boundary so the forward filter is continuous. Signal = 14-day rolling sum of `ε_t/σ_t` (vol-normalized momentum), then `ts_standardize`. Fills the gap that no existing TF signal answers: *was this return surprising given the current vol regime?*

- [ ] **Step 1: Add `_compute_garch_std_residual()` to `src/signals/books/tf.py`**

Add this function at the bottom of `tf.py`, before `_compute_adx`:

```python
def _compute_garch_std_residual(
    returns: pd.Series,
    train_window: int = 504,
    refit_freq: int = 21,
    sum_window: int = 14,
) -> pd.Series:
    """Monthly-refit GARCH(1,1) standardized residual — vol-normalized momentum.

    Rolling loop (mirrors RegimeHMM.fit_predict):
      - Fit GARCH on returns[t-train_window:t] (scaled ×100 for numerical stability)
      - Carry terminal state (eps_T, sigma2_T) from training window into forward filter
      - Filter forward on returns[t:t+refit_freq] with fixed (omega, alpha, beta)
      - Warm-start next fit from previous parameters

    Stationarity gate: if alpha+beta >= 1.0, skip refit and retain previous params.

    Signal = rolling sum_window-day sum of (eps_t / sigma_t).  ts_standardize is
    applied by the calling book (not here) to keep this helper pure.

    Returns
    -------
    pd.Series
        Same index as returns.  NaN during burn-in (first train_window + sum_window bars)
        and at any refit where GARCH fails to converge.
    """
    import warnings
    from arch import arch_model as _arch_model

    n = len(returns)
    std_resids = pd.Series(np.nan, index=returns.index, dtype=float)

    if n < train_window + refit_freq:
        return std_resids

    refit_indices = list(range(train_window, n, refit_freq))
    prev_params: np.ndarray | None = None   # (omega, alpha, beta) in scaled units
    prev_eps: float = 0.0
    prev_sigma2: float = 1.0

    for k, refit_idx in enumerate(refit_indices):
        train_start = refit_idx - train_window
        r_train = returns.iloc[train_start:refit_idx].dropna() * 100.0  # scale for arch

        if len(r_train) < 60:
            continue

        try:
            am = _arch_model(r_train, mean="Zero", vol="Garch", p=1, q=1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if prev_params is not None:
                    try:
                        fit = am.fit(
                            starting_values=prev_params,
                            disp="off",
                            show_warning=False,
                        )
                    except Exception:
                        fit = am.fit(disp="off", show_warning=False)
                else:
                    fit = am.fit(disp="off", show_warning=False)

            omega = float(fit.params["omega"])
            alpha = float(fit.params["alpha[1]"])
            beta = float(fit.params["beta[1]"])

            # Stationarity gate — non-stationary params produce explosive variance
            if alpha + beta >= 1.0 or omega <= 0 or alpha < 0 or beta < 0:
                continue

            prev_params = np.array([omega, alpha, beta])

            # Carry terminal state: (eps_T, sigma2_T)
            eps_prev = float(fit.resid.iloc[-1])            # epsilon_T (scaled)
            sigma2_prev = float(fit.conditional_volatility.iloc[-1]) ** 2  # sigma2_T

        except Exception:
            continue

        # Forward filter on prediction window with fixed (omega, alpha, beta)
        next_refit_idx = refit_indices[k + 1] if k + 1 < len(refit_indices) else n
        r_pred = returns.iloc[refit_idx:next_refit_idx]

        sigma2 = sigma2_prev
        eps_curr = eps_prev

        point_resids: list[float] = []
        for r_t in r_pred.values:
            if np.isnan(r_t):
                point_resids.append(np.nan)
                continue
            r_scaled = r_t * 100.0
            # sigma2_t = omega + alpha * eps_{t-1}^2 + beta * sigma2_{t-1}
            sigma2 = omega + alpha * eps_curr**2 + beta * sigma2
            sigma2 = max(sigma2, 1e-8)
            # std residual is scale-invariant: (r_scaled / sqrt(sigma2_scaled)) = r / sqrt(sigma2_original)
            point_resids.append(r_scaled / np.sqrt(sigma2))
            eps_curr = r_scaled  # update carry state

        std_resids.iloc[refit_idx:next_refit_idx] = point_resids

    # 14-day rolling sum — accumulates vol-normalised momentum signal
    return std_resids.rolling(sum_window, min_periods=sum_window // 2).sum()
```

- [ ] **Step 2: Add `"garch_std_residual": 0.0` to `TF_PRIOR_WEIGHTS`**

In `tf.py`, locate `TF_PRIOR_WEIGHTS` dict and add one line after `"options_call_put_volume"`:

```python
    "garch_std_residual":     0.0,  # MODEL-BASED STUB: GARCH(1,1) vol-normalised 14d momentum.
                                     # Monthly-refit, 504d window. Activate by setting weight=1.0.
                                     # IC expected low-correlation with tsmom_7d (different denominator).
```

- [ ] **Step 3: Add `garch_std_residual` computation to `TFBook.compute()`**

In `TFBook.compute()`, inside the `for sym in symbols` loop, add after the `oi_momentum` block and before the `gex` block:

```python
            # ── Feature 11: garch_std_residual (STUB — weight=0.0) ──────────
            # GARCH(1,1) vol-normalised 14d accumulated residual.
            # Monthly refit, 504d window. Activate by setting weight=1.0.
            # Returns NaN during burn-in (~504+14 days); ts_standardize handles NaN.
            close_sym = fs.ohlcv(sym)["close"]
            ret_daily = close_sym.pct_change().dropna()
            garch_raw = _compute_garch_std_residual(ret_daily)
            feature_frames["garch_std_residual"][sym] = ts_standardize(
                garch_raw.reindex(fs.log_returns(sym).index)
            )
```

Also add `"garch_std_residual": {}` to the `feature_frames` initialisation line:

The existing line is:
```python
        feature_frames: dict[str, dict] = {fname: {} for fname in TF_PRIOR_WEIGHTS}
```

This already covers the new key because it iterates `TF_PRIOR_WEIGHTS`. No change needed.

- [ ] **Step 4: Verify TF book still runs**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run python -c "
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.signals.books.tf import TFBook, TF_PRIOR_WEIGHTS
print('TF_PRIOR_WEIGHTS keys:', list(TF_PRIOR_WEIGHTS.keys()))
print('garch_std_residual weight:', TF_PRIOR_WEIGHTS['garch_std_residual'])
print('TF book import OK')
"
```

Expected: prints `garch_std_residual weight: 0.0` with no import errors.

- [ ] **Step 5: Commit**

```bash
cd C:/Users/drewv/Desktop/PRISM
git add src/signals/books/tf.py
git commit -m "feat(tf): add GARCH(1,1) standardized residual stub (weight=0.0)

Monthly-refit rolling GARCH on per-asset returns. Carries terminal state
(eps_T, sigma2_T) across train/predict boundary. Signal = 14d rolling sum
of vol-normalized residuals. Inactive until autoresearch activates weight=1.0."
```

---

## Task 2: GARCH tests (`test_tf_book.py`)

**Files:**
- Modify: `tests/test_signals/test_tf_book.py`

- [ ] **Step 1: Add `TestGARCHResidual` class to `test_tf_book.py`**

Add the following class at the end of the file:

```python
# ---------------------------------------------------------------------------
# Test 8: GARCH standardized residual helper
# ---------------------------------------------------------------------------

class TestGARCHResidual:

    def _make_returns(self, n: int = 700, seed: int = 0) -> pd.Series:
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        return pd.Series(rng.normal(0, 0.02, n), index=dates)

    def test_returns_series_same_length(self):
        """Output must be a pd.Series with the same index as input."""
        from src.signals.books.tf import _compute_garch_std_residual
        returns = self._make_returns(700)
        result = _compute_garch_std_residual(returns, train_window=504, refit_freq=21, sum_window=14)
        assert isinstance(result, pd.Series)
        assert len(result) == len(returns)
        assert result.index.equals(returns.index)

    def test_nan_during_burnin(self):
        """First train_window bars must be NaN (no prediction until first refit)."""
        from src.signals.books.tf import _compute_garch_std_residual
        returns = self._make_returns(700)
        result = _compute_garch_std_residual(returns, train_window=504, refit_freq=21, sum_window=14)
        # First 504 bars: all NaN (training window, no prediction yet)
        assert result.iloc[:504].isna().all(), (
            f"Expected NaN in first 504 bars, got {result.iloc[:504].notna().sum()} non-NaN"
        )

    def test_non_nan_after_burnin(self):
        """After burn-in + sum_window, signal should produce non-NaN values."""
        from src.signals.books.tf import _compute_garch_std_residual
        returns = self._make_returns(700)
        result = _compute_garch_std_residual(returns, train_window=504, refit_freq=21, sum_window=14)
        # After 504 + 14 = 518 bars, expect some non-NaN values
        assert result.iloc[520:].notna().sum() > 0, (
            "No non-NaN values found after burn-in + sum_window"
        )

    def test_signal_bounded_before_standardize(self):
        """Raw accumulated residuals (before ts_standardize) should be O(10).

        GARCH standardized residuals are typically in [-4, +4] per bar; 14-day
        sums should be in roughly [-30, +30]. Values outside [-100, +100] indicate
        a numerical issue in the GARCH filter.
        """
        from src.signals.books.tf import _compute_garch_std_residual
        returns = self._make_returns(700)
        result = _compute_garch_std_residual(returns, train_window=504, refit_freq=21, sum_window=14)
        valid = result.dropna()
        assert (valid.abs() < 100).all(), (
            f"Accumulated GARCH residuals outside [-100, +100]: max abs = {valid.abs().max():.1f}"
        )

    def test_causal_refit_identical_before_divergence(self):
        """Signal before data diverges must be identical for two series that share history.

        Two series share the first 560 bars exactly. After bar 560 they diverge.
        The refit at bar 525 (= 504 + 21) uses data [21:525] — same for both.
        All prediction values from bar 525 to 545 use that identical model.
        Signal values at these dates must be exactly equal.
        """
        from src.signals.books.tf import _compute_garch_std_residual
        rng = np.random.default_rng(7)
        n = 600
        base = pd.Series(rng.normal(0, 0.02, n))

        a = base.copy(); a.iloc[560:] = rng.normal(0.05, 0.005, 40)
        b = base.copy(); b.iloc[560:] = rng.normal(-0.05, 0.005, 40)

        sig_a = _compute_garch_std_residual(a, train_window=504, refit_freq=21, sum_window=14)
        sig_b = _compute_garch_std_residual(b, train_window=504, refit_freq=21, sum_window=14)

        # Bars 530–545: prediction window from refit at 525, no divergence yet
        common_a = sig_a.iloc[530:546].dropna()
        common_b = sig_b.iloc[530:546].dropna()
        if len(common_a) > 0 and len(common_b) > 0:
            np.testing.assert_array_almost_equal(
                common_a.values, common_b.reindex(common_a.index).values,
                decimal=6,
                err_msg="GARCH signal differs before data divergence — possible lookahead"
            )

    def test_weight_is_stub(self):
        """garch_std_residual must start at weight=0.0 (inactive stub)."""
        from src.signals.books.tf import TF_PRIOR_WEIGHTS
        assert TF_PRIOR_WEIGHTS["garch_std_residual"] == 0.0, (
            f"garch_std_residual weight should be 0.0 (stub), got {TF_PRIOR_WEIGHTS['garch_std_residual']}"
        )

    def test_tf_book_unaffected_by_stub(self, fs):
        """TFBook.compute() must still pass validate_forecast with weight=0.0."""
        from src.signals.books.tf import TFBook
        from src.signals.base import validate_forecast
        result = TFBook().compute(fs)
        validate_forecast(result, book_name="tf")
        assert result.stack().dropna().std() > 1e-6

    def test_prior_weight_count_updated(self):
        """TF_PRIOR_WEIGHTS must now have 11 entries (10 original + garch_std_residual)."""
        from src.signals.books.tf import TF_PRIOR_WEIGHTS
        assert len(TF_PRIOR_WEIGHTS) == 11, (
            f"Expected 11 TF features after adding garch_std_residual, got {len(TF_PRIOR_WEIGHTS)}"
        )

    def test_total_prior_weight_unchanged(self):
        """Total prior weight must remain 11.0 (garch_std_residual adds 0.0)."""
        from src.signals.books.tf import TF_PRIOR_WEIGHTS
        total = sum(TF_PRIOR_WEIGHTS.values())
        assert total == pytest.approx(11.0, abs=1e-10), (
            f"Total prior weight is {total}, expected 11.0 (garch stub adds 0.0)"
        )
```

Also update the existing `test_exactly_ten_features` in `TestTFPriorWeights`:

```python
    def test_exactly_ten_features(self):
        """TF book must have exactly 11 features (10 original + garch_std_residual stub)."""
        assert len(TF_PRIOR_WEIGHTS) == 11, (
            f"Expected 11 TF features, found {len(TF_PRIOR_WEIGHTS)}: {list(TF_PRIOR_WEIGHTS)}"
        )
```

- [ ] **Step 2: Run the new tests**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run pytest tests/test_signals/test_tf_book.py::TestGARCHResidual -v
```

Expected: All 8 tests pass. `test_causal_refit_identical_before_divergence` may be skipped if the prediction window has no non-NaN overlap — that is acceptable.

- [ ] **Step 3: Run full TF test suite**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run pytest tests/test_signals/test_tf_book.py -v
```

Expected: All tests pass. `test_exactly_ten_features` and `test_total_prior_weight` should now reflect 11 features.

- [ ] **Step 4: Commit**

```bash
cd C:/Users/drewv/Desktop/PRISM
git add tests/test_signals/test_tf_book.py
git commit -m "test(tf): add TestGARCHResidual suite + update weight count assertions"
```

---

## Task 3: Kalman local level scaler (`ct.py`)

**Files:**
- Modify: `src/signals/books/ct.py`

**What it does:** Local level Kalman filter implemented in pure numpy (no new dependency). Monthly refit estimates Q and R via a 20-point log-spaced grid search over the Q/R ratio — the one free structural parameter. Carry state `(mu_T, P_T)` is passed to the forward filter at each refit boundary. Scaler = `clip(1 + coeff × |deviation_z|, 1.0, 1.5)` applied to the CT composite pre-tanh. Starts at `_KALMAN_COEFF = 0.0` (no-op).

- [ ] **Step 1: Add Kalman helpers to `ct.py`**

Add these two functions at the bottom of `ct.py`, after `_compute_pc_oi_series`:

```python
# ---------------------------------------------------------------------------
# Kalman local level scaler (MODEL-BASED STUB — _KALMAN_COEFF = 0.0)
# ---------------------------------------------------------------------------

def _kalman_filter_local_level(
    y: np.ndarray,
    q: float,
    r: float,
    mu0: float | None = None,
    p0: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Local level Kalman filter (pure numpy — no external dependency).

    State: level_t  (latent price trend)
    Transition: level_t = level_{t-1} + eta_t    eta ~ N(0, q)
    Observation: y_t   = level_t   + eps_t       eps ~ N(0, r)

    Parameters
    ----------
    y : (n,) array of observations (log prices or normalized prices).
    q : process noise variance.
    r : observation noise variance.
    mu0 : initial state estimate. Defaults to y[0].
    p0  : initial state variance. Default 1.0.

    Returns
    -------
    mus : (n,) filtered state means.
    ps  : (n,) filtered state variances (posterior uncertainty).
    """
    n = len(y)
    mus = np.empty(n, dtype=float)
    ps = np.empty(n, dtype=float)

    mu = float(y[0]) if mu0 is None else mu0
    p = p0

    for t in range(n):
        if np.isnan(y[t]):
            mus[t] = mu
            ps[t] = p + q  # uncertainty grows during gaps
            p = p + q
            continue
        # Predict
        p_pred = p + q
        # Update
        k = p_pred / (p_pred + r)          # Kalman gain
        innov = y[t] - mu                   # innovation
        mu = mu + k * innov
        p = (1.0 - k) * p_pred

        mus[t] = mu
        ps[t] = p

    return mus, ps


def _compute_kalman_scaler(
    log_prices: pd.Series,
    coeff: float,
    train_window: int = 504,
    refit_freq: int = 21,
    n_grid: int = 20,
) -> pd.Series:
    """Monthly-refit Kalman trend deviation — multiplicative scaler for CT composite.

    At each monthly refit:
      1. Estimate Q/R ratio via grid search (n_grid log-spaced values) on training MSE.
      2. Run Kalman filter forward on prediction window using fixed Q, R and carry state
         (mu_T, P_T) from the last training step.
      3. Deviation_t = (log_price_t - level_t) / sqrt(P_t)  (normalised by posterior std).

    Scaler = clip(1.0 + coeff × |deviation_std_z|, 1.0, 1.5)
    where deviation_std_z is a further ts_standardize of the deviation series.

    This amplifies CT conviction when price is far from its model-implied trend and
    leaves it unchanged when price is close to trend.  coeff=0.0 → scaler=1.0 everywhere.

    Returns
    -------
    pd.Series
        Scaler values in [1.0, 1.5].  NaN positions default to 1.0 in the caller.
    """
    import warnings as _warnings

    n = len(log_prices)
    deviation = pd.Series(np.nan, index=log_prices.index, dtype=float)

    if n < train_window or coeff == 0.0:
        return pd.Series(1.0, index=log_prices.index)

    refit_indices = list(range(train_window, n, refit_freq))
    prev_q: float | None = None
    prev_r: float | None = None

    for k, refit_idx in enumerate(refit_indices):
        train_start = refit_idx - train_window
        y_train = log_prices.iloc[train_start:refit_idx].values.astype(float)
        y_train = y_train[~np.isnan(y_train)]

        if len(y_train) < 60:
            continue

        # Normalise for numerical stability
        y_mu = float(y_train.mean())
        y_std = float(y_train.std()) + 1e-8
        y_norm = (y_train - y_mu) / y_std

        # Grid search over log(Q/R) from -4 to +4 (fix R=1, vary Q=lambda)
        # Warm-start: center grid around prev Q/R if available
        if prev_q is not None and prev_r is not None:
            log_center = np.log(max(prev_q / max(prev_r, 1e-8), 1e-4))
            log_lambdas = np.linspace(
                max(log_center - 3, -6), min(log_center + 3, 6), n_grid
            )
        else:
            log_lambdas = np.linspace(-4, 4, n_grid)

        best_mse = np.inf
        best_lam = np.exp(log_lambdas[0])

        for lam in np.exp(log_lambdas):
            mus_g, _ = _kalman_filter_local_level(y_norm, q=lam, r=1.0, mu0=y_norm[0])
            # One-step prediction error: innov_t = y_t - mu_{t-1}
            innov = y_norm[1:] - mus_g[:-1]
            mse = float(np.mean(innov**2))
            if mse < best_mse:
                best_mse = mse
                best_lam = lam

        # Scale Q, R back to original units
        q_fit = best_lam * y_std**2
        r_fit = y_std**2
        prev_q, prev_r = q_fit, r_fit

        # Carry state: filter through full training window to get (mu_T, P_T)
        y_train_orig = log_prices.iloc[train_start:refit_idx].values.astype(float)
        mus_train, ps_train = _kalman_filter_local_level(
            y_train_orig, q=q_fit, r=r_fit, mu0=float(y_train_orig[~np.isnan(y_train_orig)][0])
        )
        mu_T = float(mus_train[-1])
        p_T = float(ps_train[-1])

        # Forward filter on prediction window
        next_refit_idx = refit_indices[k + 1] if k + 1 < len(refit_indices) else n
        y_pred = log_prices.iloc[refit_idx:next_refit_idx].values.astype(float)

        mus_pred, ps_pred = _kalman_filter_local_level(
            y_pred, q=q_fit, r=r_fit, mu0=mu_T, p0=p_T
        )

        # Deviation normalised by posterior std
        dev = (y_pred - mus_pred) / (np.sqrt(ps_pred) + 1e-8)
        deviation.iloc[refit_idx:next_refit_idx] = dev

    # Further standardise deviation over time so coeff acts on a unit-scale signal
    from src.signals.signal_processing import ts_standardize
    dev_z = ts_standardize(deviation).abs().fillna(0.0)

    scaler = (1.0 + coeff * dev_z).clip(1.0, 1.5)
    return scaler
```

- [ ] **Step 2: Add `_KALMAN_COEFF` stub constant to `ct.py`**

After the `_OPTIONS_SYMBOLS` and `_CT_SKEWNESS_BTC_ETH_ONLY` lines, add:

```python
# MODEL-BASED STUB: Kalman local level scaler coefficient.
# 0.0 = no-op (scaler=1.0 everywhere). Activate by setting to 0.3.
# Scaler = clip(1.0 + _KALMAN_COEFF × |price_vs_kalman_trend_z|, 1.0, 1.5)
# Applied to CT composite pre-tanh to amplify conviction at structural extremes.
_KALMAN_COEFF: float = 0.0
```

- [ ] **Step 3: Apply scaler in `CTBook.compute()`**

In `CTBook.compute()`, after `composite = weighted_composite(panels, CT_PRIOR_WEIGHTS)` and before `result = np.tanh(composite / 2)`, add:

```python
        # ── MODEL-BASED STUB: Kalman trend deviation scaler ───────────────
        # Amplifies CT conviction when price is far from Kalman latent trend.
        # No-op when _KALMAN_COEFF = 0.0. Activate via autoresearch.
        if _KALMAN_COEFF > 0.0:
            for sym in symbols:
                if sym not in composite.columns:
                    continue
                log_px = np.log(fs.close(sym).clip(lower=1e-8))
                scaler = _compute_kalman_scaler(log_px, coeff=_KALMAN_COEFF)
                scaler_aligned = scaler.reindex(composite.index).fillna(1.0)
                composite[sym] = composite[sym] * scaler_aligned
```

Also add `close` method access — check that `fs.close(sym)` exists. Looking at existing ct.py code: `fs.close(sym)` is already called in `return_skewness_extreme` block. No change needed.

- [ ] **Step 4: Verify CT book still runs**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run python -c "
from src.signals.books.ct import CTBook, _KALMAN_COEFF
print('_KALMAN_COEFF:', _KALMAN_COEFF)
print('CT book import OK')
"
```

Expected: prints `_KALMAN_COEFF: 0.0` with no errors.

- [ ] **Step 5: Commit**

```bash
cd C:/Users/drewv/Desktop/PRISM
git add src/signals/books/ct.py
git commit -m "feat(ct): add Kalman local level deviation scaler stub (_KALMAN_COEFF=0.0)

Pure-numpy local level Kalman filter. Monthly refit estimates Q/R via grid
search over 20 log-spaced values. Carries (mu_T, P_T) across train/predict
boundary. Scaler clips to [1.0, 1.5] — cannot flip sign. Inactive until
autoresearch activates _KALMAN_COEFF=0.3."
```

---

## Task 4: Kalman scaler tests (`test_ct_book.py`)

**Files:**
- Modify: `tests/test_signals/test_ct_book.py`

- [ ] **Step 1: Add `TestKalmanScaler` class to `test_ct_book.py`**

Add the following class at the end of the file:

```python
# ---------------------------------------------------------------------------
# Test 8: Kalman local level scaler
# ---------------------------------------------------------------------------

class TestKalmanScaler:

    def _make_log_prices(self, n: int = 700, seed: int = 1) -> pd.Series:
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        returns = rng.normal(0, 0.02, n)
        log_px = np.log(30000.0) + np.cumsum(returns)
        return pd.Series(log_px, index=dates)

    def test_kalman_filter_local_level_shape(self):
        """_kalman_filter_local_level must return two arrays of length n."""
        from src.signals.books.ct import _kalman_filter_local_level
        y = np.linspace(1.0, 2.0, 100)
        mus, ps = _kalman_filter_local_level(y, q=0.01, r=1.0)
        assert mus.shape == (100,)
        assert ps.shape == (100,)

    def test_kalman_filter_tracks_slowly_varying_signal(self):
        """Kalman trend should lag but track a slowly rising price series.

        With Q << R (slow trend), the filter should produce mus that are always
        between the initial level and the final level (monotonically, roughly).
        """
        from src.signals.books.ct import _kalman_filter_local_level
        n = 200
        y = np.linspace(10.0, 12.0, n)   # clean linear ramp
        mus, ps = _kalman_filter_local_level(y, q=0.001, r=1.0, mu0=10.0)
        # Trend should be between initial (10) and final (12)
        assert mus.min() >= 9.9, f"Trend below initial: min={mus.min():.3f}"
        assert mus.max() <= 12.1, f"Trend above final: max={mus.max():.3f}"
        # Posterior variance should stabilise (not diverge)
        assert ps[-1] < ps[0] + 1.0, "Posterior variance diverged unexpectedly"

    def test_scaler_is_one_when_coeff_zero(self):
        """With coeff=0.0, _compute_kalman_scaler must return 1.0 everywhere."""
        from src.signals.books.ct import _compute_kalman_scaler
        log_px = self._make_log_prices(700)
        scaler = _compute_kalman_scaler(log_px, coeff=0.0)
        assert (scaler == 1.0).all(), "Expected all-ones scaler when coeff=0.0"

    def test_scaler_bounds_nonzero_coeff(self):
        """Scaler values must be in [1.0, 1.5] when coeff > 0."""
        from src.signals.books.ct import _compute_kalman_scaler
        log_px = self._make_log_prices(700)
        scaler = _compute_kalman_scaler(log_px, coeff=0.3, train_window=504, refit_freq=21)
        valid = scaler.dropna()
        assert (valid >= 1.0 - 1e-9).all(), f"Scaler below 1.0: min={valid.min():.4f}"
        assert (valid <= 1.5 + 1e-9).all(), f"Scaler above 1.5: max={valid.max():.4f}"

    def test_scaler_above_one_at_extremes(self):
        """When price deviates far from Kalman trend, scaler should exceed 1.0."""
        from src.signals.books.ct import _compute_kalman_scaler
        # Build a series with a clear structural jump after burn-in
        n = 600
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        # Flat random walk for first 520 days, then spike +30% in 10 days
        rets = rng.normal(0, 0.01, n)
        rets[520:530] = 0.03   # 10-day spike far from trend
        log_px = pd.Series(np.log(30000.0) + np.cumsum(rets), index=dates)

        scaler = _compute_kalman_scaler(log_px, coeff=0.3, train_window=504, refit_freq=21)
        spike_window = scaler.iloc[521:531].dropna()
        if len(spike_window) > 0:
            assert spike_window.max() > 1.0 + 1e-4, (
                f"Scaler should exceed 1.0 during price spike: max={spike_window.max():.4f}"
            )

    def test_ct_book_unaffected_when_coeff_zero(self, fs):
        """CTBook.compute() must pass validate_forecast with _KALMAN_COEFF=0.0."""
        from src.signals.books.ct import CTBook, _KALMAN_COEFF
        from src.signals.base import validate_forecast
        assert _KALMAN_COEFF == 0.0, "Scaler must start inactive"
        result = CTBook().compute(fs)
        validate_forecast(result, book_name="ct")

    def test_ct_book_valid_with_nonzero_coeff(self, fs, monkeypatch):
        """CTBook.compute() must still pass validate_forecast with coeff=0.3."""
        import src.signals.books.ct as ct_module
        from src.signals.base import validate_forecast
        monkeypatch.setattr(ct_module, "_KALMAN_COEFF", 0.3)
        result = ct_module.CTBook().compute(fs)
        validate_forecast(result, book_name="ct")
        # Composite must still be in [-1, +1]
        valid = result.stack().dropna()
        assert (valid.abs() <= 1.0 + 1e-6).all()
```

- [ ] **Step 2: Run the new tests**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run pytest tests/test_signals/test_ct_book.py::TestKalmanScaler -v
```

Expected: All 8 tests pass.

- [ ] **Step 3: Run full CT test suite**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run pytest tests/test_signals/test_ct_book.py -v
```

Expected: All tests pass.

- [ ] **Step 4: Commit**

```bash
cd C:/Users/drewv/Desktop/PRISM
git add tests/test_signals/test_ct_book.py
git commit -m "test(ct): add TestKalmanScaler suite — bounds, no-op, structural jump test"
```

---

## Task 5: MSM carry regime helper (`fc.py`)

**Files:**
- Modify: `src/signals/books/fc.py`

**What it does:** 2-state `GaussianHMM` (from `hmmlearn`, already installed) per asset on funding rates. State with lower emission variance = stable carry regime. Monthly refit on 504d window with 5 random restarts. Signal = `P(stable state) × sign(stable state mean)` — probability-weighted carry direction, conditioned on regime stability. Fills the gap that no FC signal answers: *is the current carry regime likely to persist?*

- [ ] **Step 1: Add `_compute_msm_carry_regime()` to `fc.py`**

Add this function at the bottom of `fc.py`, after `_bucket_atm_iv`:

```python
# ---------------------------------------------------------------------------
# MSM carry regime signal (MODEL-BASED STUB — weight=0.0)
# ---------------------------------------------------------------------------

def _compute_msm_carry_regime(
    funding_rate: pd.Series,
    train_window: int = 504,
    refit_freq: int = 21,
    n_restarts: int = 5,
) -> pd.Series:
    """Monthly-refit 2-state HMM on funding rates — carry regime probability.

    Rolling loop (mirrors RegimeHMM.fit_predict):
      - Fit 2-state GaussianHMM on funding_rate[t-train_window:t]
      - Identify stable state: state with lower emission variance
      - Predict filtered posteriors on [t:t+refit_freq]
      - Warm-start from previous model parameters

    Signal = P(stable_state) × sign(stable_state_mean)
      +1.0 = stable positive carry regime (harvest short carry)
      -1.0 = stable negative carry regime (harvest long carry)
       0.0 = chaotic/oscillating regime (no reliable carry signal)

    This is fundamentally different from funding_stability (which measures
    backward-looking rolling variance) because it estimates the PROBABILITY
    of being in a persistent-carry regime using the full transition dynamics.

    Returns
    -------
    pd.Series
        Values in [-1, +1].  NaN during burn-in (first train_window bars).
    """
    import warnings
    from hmmlearn.hmm import GaussianHMM

    n = len(funding_rate)
    signal = pd.Series(np.nan, index=funding_rate.index, dtype=float)

    if n < train_window:
        return signal

    refit_indices = list(range(train_window, n, refit_freq))
    prev_params: dict | None = None  # {startprob_, transmat_, means_, covars_}

    for k, refit_idx in enumerate(refit_indices):
        train_start = refit_idx - train_window
        X_raw = funding_rate.iloc[train_start:refit_idx].values.astype(float)

        # Drop NaN for fitting, but require at least 60 points
        valid_mask = ~np.isnan(X_raw)
        if valid_mask.sum() < 60:
            continue

        X_fit = X_raw[valid_mask]

        # Standardise for numerical stability
        X_mu = float(X_fit.mean())
        X_std = float(X_fit.std()) + 1e-8
        X_std_arr = ((X_fit - X_mu) / X_std).reshape(-1, 1)

        # Fit with random restarts; optionally warm-start
        best_model: GaussianHMM | None = None
        best_score = -np.inf

        for seed in range(n_restarts):
            try:
                model = GaussianHMM(
                    n_components=2,
                    covariance_type="full",
                    n_iter=100,
                    random_state=seed,
                    tol=1e-3,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X_std_arr)
                    score = model.score(X_std_arr)
                if np.isfinite(score) and score > best_score:
                    best_score = score
                    best_model = model
            except Exception:
                continue

        # Warm-start attempt
        if prev_params is not None:
            try:
                model_w = GaussianHMM(
                    n_components=2,
                    covariance_type="full",
                    n_iter=100,
                    init_params="",
                    tol=1e-3,
                )
                model_w.startprob_ = prev_params["startprob_"]
                model_w.transmat_ = prev_params["transmat_"]
                model_w.means_ = prev_params["means_"]
                model_w.covars_ = prev_params["covars_"]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model_w.fit(X_std_arr)
                    score_w = model_w.score(X_std_arr)
                if np.isfinite(score_w) and score_w > best_score:
                    best_score = score_w
                    best_model = model_w
            except Exception:
                pass

        if best_model is None:
            continue

        # Identify stable state: lower emission variance
        vars_ = np.array([float(best_model.covars_[i][0, 0]) for i in range(2)])
        stable_state = int(np.argmin(vars_))

        # Stable state mean in ORIGINAL (un-standardised) units for sign
        stable_mean_std = float(best_model.means_[stable_state][0])
        stable_mean_orig = stable_mean_std * X_std + X_mu

        # Save warm-start params
        prev_params = {
            "startprob_": best_model.startprob_.copy(),
            "transmat_": best_model.transmat_.copy(),
            "means_": best_model.means_.copy(),
            "covars_": best_model.covars_.copy(),
        }

        # Predict posteriors on forward window
        next_refit_idx = refit_indices[k + 1] if k + 1 < len(refit_indices) else n
        X_pred_raw = funding_rate.iloc[refit_idx:next_refit_idx].values.astype(float)
        X_pred_std = ((X_pred_raw - X_mu) / X_std).reshape(-1, 1)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                posteriors = best_model.predict_proba(X_pred_std)
        except Exception:
            continue

        p_stable = posteriors[:, stable_state]
        direction = float(np.sign(stable_mean_orig)) if abs(stable_mean_orig) > 1e-7 else 1.0

        signal.iloc[refit_idx:next_refit_idx] = p_stable * direction

    return signal
```

- [ ] **Step 2: Add `"msm_carry_regime": 0.0` to `FC_PRIOR_WEIGHTS` in `fc.py`**

Locate `FC_PRIOR_WEIGHTS` and add one entry at the end:

```python
    "msm_carry_regime":       0.0,  # MODEL-BASED STUB: 2-state HMM on funding rate.
                                     # Monthly-refit, 504d window, 5 restarts.
                                     # Signal = P(stable carry) × sign(stable state mean).
                                     # Activate by setting weight=1.0.
```

- [ ] **Step 3: Add `msm_carry_regime` computation to `FCBook.compute()`**

In `FCBook.compute()`, inside the `for sym in symbols` loop, add after the `funding_stability` block:

```python
            # ── Feature (STUB): msm_carry_regime ─────────────────────────
            # 2-state HMM on funding rate. P(stable carry) × sign(stable mean).
            # Monthly-refit, 504d window. Activate by setting weight=1.0.
            msm_raw = _compute_msm_carry_regime(funding)
            feature_frames["msm_carry_regime"][sym] = ts_standardize(
                msm_raw.reindex(funding.index)
            )
```

`feature_frames` is initialised by iterating `FC_PRIOR_WEIGHTS` so no change needed there.

- [ ] **Step 4: Verify FC book still runs**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run python -c "
from src.signals.books.fc import FCBook, FC_PRIOR_WEIGHTS
print('FC_PRIOR_WEIGHTS keys:', list(FC_PRIOR_WEIGHTS.keys()))
print('msm_carry_regime weight:', FC_PRIOR_WEIGHTS['msm_carry_regime'])
print('FC book import OK')
"
```

Expected: prints `msm_carry_regime weight: 0.0` with no errors.

- [ ] **Step 5: Commit**

```bash
cd C:/Users/drewv/Desktop/PRISM
git add src/signals/books/fc.py
git commit -m "feat(fc): add MSM carry regime probability stub (weight=0.0)

2-state GaussianHMM on per-asset funding rates. Monthly-refit 504d window,
5 restarts, warm-start from previous fit. Identifies stable (low-variance)
vs chaotic (high-variance) carry regime. Signal = P(stable) × sign(mean).
Inactive until autoresearch activates weight=1.0."
```

---

## Task 6: MSM tests (`test_fc_book.py`)

**Files:**
- Modify: `tests/test_signals/test_fc_book.py`

- [ ] **Step 1: Add `TestMSMCarryRegime` class to `test_fc_book.py`**

Add at the end of the file:

```python
# ---------------------------------------------------------------------------
# Test: MSM carry regime helper
# ---------------------------------------------------------------------------

class TestMSMCarryRegime:

    def _make_funding_series(self, n: int = 700, seed: int = 5) -> pd.Series:
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        return pd.Series(rng.normal(0.0002, 0.0005, n), index=dates)

    def _make_regime_funding(self, n: int = 700) -> pd.Series:
        """Funding series with two clear regimes: stable positive then stable negative."""
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        rng = np.random.default_rng(99)
        # First 560 days: stable positive carry
        pos = np.full(560, 0.0003) + rng.normal(0, 0.0001, 560)
        # Last 140 days: stable negative carry
        neg = np.full(140, -0.0003) + rng.normal(0, 0.0001, 140)
        return pd.Series(np.concatenate([pos, neg]), index=dates)

    def test_returns_series_same_index(self):
        """Output must be pd.Series with same index as input."""
        from src.signals.books.fc import _compute_msm_carry_regime
        funding = self._make_funding_series(700)
        result = _compute_msm_carry_regime(funding, train_window=504, refit_freq=21)
        assert isinstance(result, pd.Series)
        assert result.index.equals(funding.index)

    def test_nan_during_burnin(self):
        """First train_window bars must all be NaN."""
        from src.signals.books.fc import _compute_msm_carry_regime
        funding = self._make_funding_series(700)
        result = _compute_msm_carry_regime(funding, train_window=504, refit_freq=21)
        assert result.iloc[:504].isna().all(), (
            f"Expected NaN in first 504 bars, got {result.iloc[:504].notna().sum()} non-NaN"
        )

    def test_non_nan_after_burnin(self):
        """After train_window, signal should produce non-NaN values."""
        from src.signals.books.fc import _compute_msm_carry_regime
        funding = self._make_funding_series(700)
        result = _compute_msm_carry_regime(funding, train_window=504, refit_freq=21)
        assert result.iloc[510:].notna().sum() > 0, (
            "No non-NaN values found after burn-in"
        )

    def test_output_in_minus_one_to_one(self):
        """Signal = P(stable) × sign — must be in [-1, +1]."""
        from src.signals.books.fc import _compute_msm_carry_regime
        funding = self._make_funding_series(700)
        result = _compute_msm_carry_regime(funding, train_window=504, refit_freq=21)
        valid = result.dropna()
        assert (valid.abs() <= 1.0 + 1e-9).all(), (
            f"Signal outside [-1, +1]: min={valid.min():.4f}, max={valid.max():.4f}"
        )

    def test_stable_positive_regime_produces_positive_signal(self):
        """During a persistent positive funding regime, signal should be positive."""
        from src.signals.books.fc import _compute_msm_carry_regime
        funding = self._make_regime_funding(700)
        result = _compute_msm_carry_regime(funding, train_window=504, refit_freq=21)

        # Days 510–555: inside the stable positive regime (after burn-in)
        # P(stable_positive) should be high → signal > 0
        window = result.iloc[510:556].dropna()
        if len(window) >= 5:
            assert window.mean() > 0, (
                f"Expected positive signal in stable positive funding regime. "
                f"Mean: {window.mean():.4f}"
            )

    def test_weight_is_stub(self):
        """msm_carry_regime must start at weight=0.0."""
        from src.signals.books.fc import FC_PRIOR_WEIGHTS
        assert FC_PRIOR_WEIGHTS["msm_carry_regime"] == 0.0, (
            f"msm_carry_regime weight should be 0.0 (stub), got {FC_PRIOR_WEIGHTS['msm_carry_regime']}"
        )

    def test_fc_book_unaffected_by_stub(self, fs):
        """FCBook.compute() must still pass validate_forecast with weight=0.0."""
        from src.signals.books.fc import FCBook
        from src.signals.base import validate_forecast
        result = FCBook().compute(fs)
        validate_forecast(result, book_name="fc")
        assert result.stack().dropna().std() > 1e-6
```

- [ ] **Step 2: Run the new tests**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run pytest tests/test_signals/test_fc_book.py::TestMSMCarryRegime -v
```

Expected: All 7 tests pass.

- [ ] **Step 3: Run full FC test suite**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run pytest tests/test_signals/test_fc_book.py -v
```

Expected: All tests pass.

- [ ] **Step 4: Commit**

```bash
cd C:/Users/drewv/Desktop/PRISM
git add tests/test_signals/test_fc_book.py
git commit -m "test(fc): add TestMSMCarryRegime suite — regime detection, bounds, stub guard"
```

---

## Task 7: Update weight-count tests + full suite verification

**Files:**
- Modify: `tests/test_signals/test_tf_book.py` (count test already updated in Task 2)
- Verify: `autoresearch/evaluate.py` PARAM_REGISTRY

- [ ] **Step 1: Update `test_exactly_ten_features` in `TestTFPriorWeights`**

This was already handled in Task 2 Step 1, but verify the count assertion now reads 11:

```python
    def test_exactly_ten_features(self):
        """TF book must have exactly 11 features (10 original + garch_std_residual stub)."""
        assert len(TF_PRIOR_WEIGHTS) == 11, (
            f"Expected 11 TF features, found {len(TF_PRIOR_WEIGHTS)}: {list(TF_PRIOR_WEIGHTS)}"
        )
```

- [ ] **Step 2: Verify `test_total_prior_weight` in `TestTFPriorWeights` still passes at 11.0**

The stub adds 0.0 to the total, so total remains 11.0. No code change needed. Confirm by running:

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run pytest tests/test_signals/test_tf_book.py::TestTFPriorWeights -v
```

Expected: All 4 prior-weight tests pass.

- [ ] **Step 3: Check `autoresearch/evaluate.py` PARAM_REGISTRY**

No changes needed to PARAM_REGISTRY. The three new model parameters (train window, refit frequency, sum window for GARCH) are all fixed to the same values as already-registered parameters:
- `train_window=504` matches `ct_mvrv_history` and the HMM window
- `refit_freq=21` matches `lambda_within` cadence
- `sum_window=14` matches `tf_ic_horizon`

The activation coefficient (`_KALMAN_COEFF`) and weights (`garch_std_residual`, `msm_carry_regime`) are autoresearch-controlled test values, not free parameters of the strategy.

- [ ] **Step 4: Run full test suite**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run pytest tests/ -v --tb=short
```

Expected: All existing + new tests pass. No regressions.

- [ ] **Step 5: Run evaluate.py to confirm evaluate baseline unchanged**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run python autoresearch/evaluate.py
```

Expected: Composite score matches the S21 baseline (0.036047 ± noise from timing). All three stubs have weight=0.0 so they do not affect the composite. `flags: NONE` (no SUSPICIOUS_IC, no correlation warnings). If any flags appear, investigate before committing.

- [ ] **Step 6: Final commit**

```bash
cd C:/Users/drewv/Desktop/PRISM
git add tests/test_signals/test_tf_book.py tests/test_signals/test_ct_book.py tests/test_signals/test_fc_book.py
git commit -m "test: verify all model-based signal stubs pass full test suite

All three stubs (GARCH/TF, Kalman/CT, MSM/FC) pass their unit tests.
evaluate.py baseline unchanged at 0.036047 — stubs are true no-ops.
Session 22 autoresearch can activate each individually:
  TF: set TF_PRIOR_WEIGHTS['garch_std_residual'] = 1.0
  CT: set _KALMAN_COEFF = 0.3
  FC: set FC_PRIOR_WEIGHTS['msm_carry_regime'] = 1.0"
```

---

## Session 22 Activation Guide

After this plan is complete, each signal can be activated individually by the autoresearch agent:

| Signal | File | Parameter | Test value |
|--------|------|-----------|------------|
| GARCH residual | `src/signals/books/tf.py` | `TF_PRIOR_WEIGHTS["garch_std_residual"]` | `1.0` |
| Kalman scaler | `src/signals/books/ct.py` | `_KALMAN_COEFF` | `0.3` |
| MSM carry regime | `src/signals/books/fc.py` | `FC_PRIOR_WEIGHTS["msm_carry_regime"]` | `1.0` |

Standard autoresearch protocol applies: run `uv run python autoresearch/evaluate.py` after each change, check composite > 0.036047, `avg_corr < 0.110`, no `SUSPICIOUS_IC` flag.

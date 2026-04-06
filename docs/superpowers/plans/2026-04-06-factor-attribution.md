# Factor Attribution Analysis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Determine whether PRISM's weekly alpha is genuinely idiosyncratic or loading on known crypto factors (momentum, carry, volatility, market, size) via single-factor, multi-factor, and rolling-window OLS regressions.

**Architecture:** One standalone script (`analysis/factor_attribution/run_attribution.py`) calls `_run_pipeline()` from `src/cli.py` to get PRISM weekly returns, constructs five factor return series from the same FeatureStore data, runs all regressions using statsmodels HAC-OLS (available as transitive dep via `arch`), and saves charts + CSV summaries to `analysis/factor_attribution/`.

**Tech Stack:** Python 3.10+, pandas, numpy, statsmodels (via arch transitive dep), matplotlib, scipy, src.cli._run_pipeline, src.data.{store,features}

---

## File Structure

| File | Purpose |
|---|---|
| `analysis/factor_attribution/run_attribution.py` | Main analysis script — all logic lives here |
| `analysis/factor_attribution/` (output dir) | Generated charts and CSVs written here at runtime |

No new `src/` files are created. `run_attribution.py` imports from the project's existing `src/` package.

---

## Factor Definitions

All factors are constructed on the same `rebal_dates` index as the PRISM return series (no date misalignment possible). At each rebalance date `t`, the factor **signal** is formed from data available at `t`; the factor **return** is the subsequent-week (t → t+1) performance of the resulting long/short portfolio.

| Factor | Long leg | Short leg | Signal date `t` |
|---|---|---|---|
| `btc_mkt` | BTC next-week simple return | — | — |
| `momentum` | Top-2 assets by trailing 28d return | Bottom-2 assets | trailing 28d return ending at `t` |
| `carry` | Top-2 assets by annualised funding rate | Bottom-2 assets | funding_rate at `t` |
| `vol` | Bottom-2 assets by Parkinson vol (21d) | Top-2 assets | parkinson_vol(21) at `t` |
| `size` | BTC + ETH equally weighted | SOL + AVAX + LINK equally weighted | static (fixed allocation) |

> **Why top-2 / bottom-2 rather than top-3 / bottom-3?**  With only 5 assets, "top-3 vs bottom-3" creates a 1-asset overlap at rank 3 — the portfolio would net to zero on that asset and the long/short weights would be inconsistent. Using top-40% / bottom-40% (2 assets each) is the standard convention for small-N cross-sectional factors (see Fama-French methodology for portfolios with N<10). The middle asset (rank 3) is neutral — excluded from both legs.

---

## Task 1: Verify statsmodels availability

**Files:**
- No file created — verification only

- [ ] **Step 1: Check statsmodels is importable**

Run in the project venv:
```bash
cd C:\Users\drewv\Desktop\PRISM\.claude\worktrees\interesting-northcutt
uv run python -c "import statsmodels.api as sm; print(sm.__version__)"
```
Expected output: a version string like `0.14.x`

If `ModuleNotFoundError` is raised, add `statsmodels>=0.14` to `pyproject.toml` under `dependencies` and run `uv pip install -e ".[dev]"` before continuing.

---

## Task 2: Create the analysis directory and script scaffold

**Files:**
- Create: `analysis/factor_attribution/run_attribution.py`

- [ ] **Step 1: Create directory**

```bash
mkdir -p analysis/factor_attribution
```

- [ ] **Step 2: Write the script header, imports, and `__main__` entry point**

Create `analysis/factor_attribution/run_attribution.py` with this exact content:

```python
"""Factor attribution analysis for PRISM weekly returns.

Answers: Is PRISM's alpha idiosyncratic, or is it loading on known
crypto factors (momentum, carry, volatility, market beta, size)?

Usage
-----
    uv run python analysis/factor_attribution/run_attribution.py

Outputs (all written to analysis/factor_attribution/)
------------------------------------------------------
    single_factor_summary.csv   — alpha, beta, t-stats, R² per factor
    multi_factor_summary.csv    — multi-factor regression table
    factor_neutral_returns.csv  — weekly residual (factor-stripped) returns
    factor_regressions.png      — scatter plots: PRISM vs each factor
    rolling_betas.png           — rolling 26-week factor betas
    alpha_decomp.png            — bar chart: factor contributions to total return
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for scripts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

# ── project root on path ───────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.cli import _run_pipeline, _compute_cusum_events

OUT_DIR = Path(__file__).parent
SYMBOLS = DEFAULT_SYMBOLS  # BTC ETH SOL AVAX LINK
START = "2022-01-01"
END = "2026-01-01"

# ── helpers ────────────────────────────────────────────────────────────────

def _align(series_dict: dict[str, pd.Series], index: pd.DatetimeIndex) -> pd.DataFrame:
    """Reindex all series to `index`, forward-fill up to 3 periods, drop leading NaN."""
    df = pd.DataFrame(series_dict).reindex(index).ffill(limit=3)
    return df.dropna(how="all")


def _ols_hac(y: pd.Series, X: pd.DataFrame, maxlags: int = 4) -> sm.regression.linear_model.RegressionResultsWrapper:
    """OLS with Newey-West HAC standard errors (handles serial correlation in weekly returns)."""
    X_const = sm.add_constant(X)
    return sm.OLS(y, X_const).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})


def _rolling_beta(y: pd.Series, x: pd.Series, window: int = 26) -> pd.Series:
    """Rolling OLS beta of y on x, no constant, window=26 weeks."""
    betas = {}
    for i in range(window, len(y) + 1):
        y_w = y.iloc[i - window : i]
        x_w = x.iloc[i - window : i]
        if x_w.std() < 1e-12:
            betas[y.index[i - 1]] = np.nan
            continue
        b = np.cov(y_w, x_w)[0, 1] / np.var(x_w)
        betas[y.index[i - 1]] = b
    return pd.Series(betas, name=x.name)


if __name__ == "__main__":
    main()
```

> **Note:** `main()` is not defined yet — the script will fail intentionally until Task 3 adds it. This is the scaffold.

- [ ] **Step 3: Verify the script fails with a clear NameError (not an import error)**

```bash
cd C:\Users\drewv\Desktop\PRISM\.claude\worktrees\interesting-northcutt
uv run python analysis/factor_attribution/run_attribution.py 2>&1 | tail -5
```
Expected output ends with: `NameError: name 'main' is not defined`

---

## Task 3: Extract PRISM weekly returns

**Files:**
- Modify: `analysis/factor_attribution/run_attribution.py` — add `extract_prism_returns()`

- [ ] **Step 1: Add the return-extraction function above `if __name__ == "__main__":`**

```python
def extract_prism_returns() -> tuple[pd.Series, FeatureStore]:
    """Run the full PRISM pipeline and return (weekly_returns, feature_store).

    Returns
    -------
    weekly_rets : pd.Series
        Index = rebalance dates (weekly), values = net-of-cost simple returns.
        Same series produced by `portfolio backtest` CLI command.
    fs : FeatureStore
        Reused for factor construction — avoids double DB query.
    """
    store = DataStore(DB_PATH)
    fs = FeatureStore(store, SYMBOLS, START, END)
    print("Running PRISM pipeline (this takes ~60-90 seconds)...")
    weekly_rets, rule_states, fs = _run_pipeline(fs, SYMBOLS)
    print(f"  PRISM returns: {len(weekly_rets)} weekly observations")
    print(f"  Period: {weekly_rets.index[0].date()} → {weekly_rets.index[-1].date()}")
    return weekly_rets, fs
```

- [ ] **Step 2: Add stub `main()` that calls `extract_prism_returns()` and prints basic stats**

```python
def main() -> None:
    weekly_rets, fs = extract_prism_returns()
    ann_sharpe = weekly_rets.mean() / weekly_rets.std() * np.sqrt(52)
    print(f"\n  PRISM annualized Sharpe (gross of factor adjustment): {ann_sharpe:.3f}")
    print("  (factor attribution not yet computed — tasks incomplete)")
```

- [ ] **Step 3: Run and verify pipeline completes**

```bash
cd C:\Users\drewv\Desktop\PRISM\.claude\worktrees\interesting-northcutt
uv run python analysis/factor_attribution/run_attribution.py 2>&1 | grep -E "(PRISM|Sharpe|Error)"
```
Expected output (values will differ slightly):
```
Running PRISM pipeline (this takes ~60-90 seconds)...
  PRISM returns: ~194 weekly observations
  Period: 2022-xx-xx → 2025-xx-xx
  PRISM annualized Sharpe (gross of factor adjustment): ~1.25
```

If `KeyError` or `AttributeError` is raised, the most likely cause is that `_run_pipeline` from cli.py requires the `RiskManager` — check that `src.portfolio.risk` imports cleanly by running `uv run python -c "from src.portfolio.risk import RiskManager; print('ok')"`.

---

## Task 4: Build factor return series

**Files:**
- Modify: `analysis/factor_attribution/run_attribution.py` — add `build_factors()`

- [ ] **Step 1: Add `build_factors()` directly above `extract_prism_returns()`**

```python
def build_factors(
    fs: FeatureStore,
    rebal_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Construct five factor return series aligned to PRISM rebalance dates.

    Factor return at row t = return of the long/short portfolio between
    rebal_dates[t] and rebal_dates[t+1], formed using only information
    available at rebal_dates[t].  No lookahead bias possible: signal is
    lagged by one period relative to return.

    Returns
    -------
    pd.DataFrame with columns: btc_mkt, momentum, carry, vol_factor, size
    Index matches rebal_dates[:-1] (we lose the final date — no next return).
    """
    close_panel = pd.DataFrame({s: fs.close(s) for s in SYMBOLS})
    # Weekly simple returns: pct_change over 7-calendar-day windows
    # Computed by mapping each rebal date to its one-period-ahead return
    weekly_ret_panel: dict[pd.Timestamp, dict[str, float]] = {}
    for i in range(len(rebal_dates) - 1):
        t = rebal_dates[i]
        t1 = rebal_dates[i + 1]
        # Slice close prices in the window (t, t1]
        window = close_panel.loc[(close_panel.index > t) & (close_panel.index <= t1)]
        if window.empty:
            weekly_ret_panel[t] = {s: np.nan for s in SYMBOLS}
            continue
        # Simple return = (last price - first price entering the window) / first price
        # "first price" = last close at or before t (i.e., the price we bought at)
        prev = close_panel.loc[close_panel.index <= t]
        if prev.empty:
            weekly_ret_panel[t] = {s: np.nan for s in SYMBOLS}
            continue
        entry = prev.iloc[-1]
        exit_ = window.iloc[-1]
        weekly_ret_panel[t] = ((exit_ - entry) / entry.replace(0, np.nan)).to_dict()

    ret_df = pd.DataFrame(weekly_ret_panel).T  # shape: (n_periods, n_assets)
    ret_df.index = pd.DatetimeIndex(ret_df.index)

    # ── 1. BTC market factor ───────────────────────────────────────────────
    btc_mkt = ret_df["BTC"].rename("btc_mkt")

    # ── 2. Momentum factor (top-2 long / bottom-2 short, 28d trailing) ────
    # Signal: trailing 28d log return for each asset, computed at each t
    mom_signal: dict[pd.Timestamp, dict[str, float]] = {}
    for t in rebal_dates[:-1]:
        prior = close_panel.loc[close_panel.index <= t]
        if len(prior) < 29:
            mom_signal[t] = {s: np.nan for s in SYMBOLS}
            continue
        log_ret_28 = np.log(prior.iloc[-1] / prior.iloc[-29])  # 28 trading days back
        mom_signal[t] = log_ret_28.to_dict()

    mom_df = pd.DataFrame(mom_signal).T
    mom_df.index = pd.DatetimeIndex(mom_df.index)

    momentum_rets = []
    for t in rebal_dates[:-1]:
        if t not in mom_df.index or mom_df.loc[t].isna().any():
            momentum_rets.append(np.nan)
            continue
        ranked = mom_df.loc[t].rank(ascending=False)  # rank 1 = best momentum
        long_assets = ranked[ranked <= 2].index.tolist()   # top-2
        short_assets = ranked[ranked >= 4].index.tolist()  # bottom-2
        if t not in ret_df.index:
            momentum_rets.append(np.nan)
            continue
        long_ret = ret_df.loc[t, long_assets].mean()
        short_ret = ret_df.loc[t, short_assets].mean()
        momentum_rets.append(float(long_ret - short_ret))

    momentum = pd.Series(momentum_rets, index=rebal_dates[:-1], name="momentum")

    # ── 3. Carry factor (top-2 high-funding long / bottom-2 short) ────────
    # Signal: annualised funding rate at each t (8h rate * 3 * 365)
    carry_signal: dict[pd.Timestamp, dict[str, float]] = {}
    for t in rebal_dates[:-1]:
        row: dict[str, float] = {}
        for s in SYMBOLS:
            fr = fs.funding_rate(s)
            prior = fr.loc[fr.index <= t]
            row[s] = float(prior.iloc[-1] * 3 * 365) if len(prior) > 0 else np.nan
        carry_signal[t] = row

    carry_df = pd.DataFrame(carry_signal).T
    carry_df.index = pd.DatetimeIndex(carry_df.index)

    carry_rets = []
    for t in rebal_dates[:-1]:
        if t not in carry_df.index or carry_df.loc[t].isna().all():
            carry_rets.append(np.nan)
            continue
        ranked = carry_df.loc[t].rank(ascending=False)  # rank 1 = highest carry
        long_assets = ranked[ranked <= 2].index.tolist()
        short_assets = ranked[ranked >= 4].index.tolist()
        if t not in ret_df.index:
            carry_rets.append(np.nan)
            continue
        long_ret = ret_df.loc[t, long_assets].mean()
        short_ret = ret_df.loc[t, short_assets].mean()
        carry_rets.append(float(long_ret - short_ret))

    carry = pd.Series(carry_rets, index=rebal_dates[:-1], name="carry")

    # ── 4. Volatility factor (long low-vol / short high-vol) ──────────────
    # Signal: Parkinson vol (21d) at each t — low vol is the "safe" long
    vol_signal: dict[pd.Timestamp, dict[str, float]] = {}
    for t in rebal_dates[:-1]:
        row: dict[str, float] = {}
        for s in SYMBOLS:
            pv = fs.parkinson_vol(s, 21)
            prior = pv.loc[pv.index <= t]
            row[s] = float(prior.iloc[-1]) if len(prior) > 0 else np.nan
        vol_signal[t] = row

    vol_df = pd.DataFrame(vol_signal).T
    vol_df.index = pd.DatetimeIndex(vol_df.index)

    vol_rets = []
    for t in rebal_dates[:-1]:
        if t not in vol_df.index or vol_df.loc[t].isna().all():
            vol_rets.append(np.nan)
            continue
        ranked = vol_df.loc[t].rank(ascending=True)  # rank 1 = lowest vol
        long_assets = ranked[ranked <= 2].index.tolist()   # low vol = long
        short_assets = ranked[ranked >= 4].index.tolist()  # high vol = short
        if t not in ret_df.index:
            vol_rets.append(np.nan)
            continue
        long_ret = ret_df.loc[t, long_assets].mean()
        short_ret = ret_df.loc[t, short_assets].mean()
        vol_rets.append(float(long_ret - short_ret))

    vol_factor = pd.Series(vol_rets, index=rebal_dates[:-1], name="vol_factor")

    # ── 5. Size factor (large-cap long / small-cap short) ─────────────────
    # BTC + ETH = large cap (equal weight), SOL + AVAX + LINK = small cap
    size_rets = []
    for t in rebal_dates[:-1]:
        if t not in ret_df.index:
            size_rets.append(np.nan)
            continue
        large = ret_df.loc[t, ["BTC", "ETH"]].mean()
        small = ret_df.loc[t, ["SOL", "AVAX", "LINK"]].mean()
        size_rets.append(float(large - small))

    size = pd.Series(size_rets, index=rebal_dates[:-1], name="size")

    # ── Assemble and align ─────────────────────────────────────────────────
    factors = pd.concat([btc_mkt, momentum, carry, vol_factor, size], axis=1)
    factors.index = pd.DatetimeIndex(factors.index)
    return factors
```

- [ ] **Step 2: Update `main()` to call `build_factors()` and print factor summary stats**

Replace the existing `main()` stub:
```python
def main() -> None:
    weekly_rets, fs = extract_prism_returns()

    print("\nBuilding factor returns...")
    factors = build_factors(fs, weekly_rets.index)
    print(f"  Factors shape: {factors.shape}  (should be ~{len(weekly_rets)} rows × 5 cols)")
    print("\nFactor descriptive stats (weekly):")
    print(factors.describe().round(4).to_string())

    # ── Align factors to PRISM return index ───────────────────────────────
    # Inner-join: use only dates where both PRISM and all factors are available
    combined = pd.concat([weekly_rets.rename("prism"), factors], axis=1).dropna()
    y = combined["prism"]
    F = combined.drop(columns="prism")
    print(f"\n  Final aligned dataset: {len(y)} observations")
    print("  (regression and charts not yet computed — tasks incomplete)")
```

- [ ] **Step 3: Run and verify factor construction completes without NaN-all columns**

```bash
uv run python analysis/factor_attribution/run_attribution.py 2>&1 | grep -E "(Factor|shape|Error|NaN)"
```
Expected output:
```
Building factor returns...
  Factors shape: (193, 5)
Factor descriptive stats (weekly):
     btc_mkt  momentum     carry  vol_factor      size
count     193       193       ...
```
If a factor column is all-NaN, the most likely cause is a date alignment issue — check that `rebal_dates[:-1]` matches `weekly_rets.index` with `pd.testing.assert_index_equal(rebal_dates[:-1], weekly_rets.index)` before the `build_factors` call.

---

## Task 5: Single-factor regressions

**Files:**
- Modify: `analysis/factor_attribution/run_attribution.py` — add `run_single_factor_regressions()`

- [ ] **Step 1: Add the function directly above `main()`**

```python
def run_single_factor_regressions(
    y: pd.Series,
    F: pd.DataFrame,
) -> pd.DataFrame:
    """Run OLS regression of PRISM returns on each factor individually.

    Uses Newey-West HAC standard errors with 4 lags (appropriate for
    weekly returns with moderate autocorrelation).

    Returns
    -------
    pd.DataFrame with columns:
        alpha_weekly, alpha_annualized, beta, t_alpha, t_beta,
        p_alpha, p_beta, r_squared, adj_r_squared
    One row per factor.
    """
    rows = []
    for factor_name in F.columns:
        x = F[[factor_name]]
        res = _ols_hac(y, x)
        alpha_w = res.params["const"]
        beta = res.params[factor_name]
        t_alpha = res.tvalues["const"]
        t_beta = res.tvalues[factor_name]
        p_alpha = res.pvalues["const"]
        p_beta = res.pvalues[factor_name]
        rows.append({
            "factor": factor_name,
            "alpha_weekly": round(alpha_w, 6),
            "alpha_annualized": round(alpha_w * 52, 4),
            "beta": round(beta, 4),
            "t_alpha": round(t_alpha, 3),
            "t_beta": round(t_beta, 3),
            "p_alpha": round(p_alpha, 4),
            "p_beta": round(p_beta, 4),
            "r_squared": round(res.rsquared, 4),
            "adj_r_squared": round(res.rsquared_adj, 4),
        })
    return pd.DataFrame(rows).set_index("factor")
```

- [ ] **Step 2: Call it from `main()` and print results**

Add after `print("  (regression..."...)` line — replace the incomplete print:

```python
    # ── Single-factor regressions ──────────────────────────────────────────
    print("\n=== Single-Factor Regression Results ===")
    print("(Newey-West HAC std errors, maxlags=4)\n")
    sf = run_single_factor_regressions(y, F)
    print(sf.to_string())

    # Save to CSV
    sf_path = OUT_DIR / "single_factor_summary.csv"
    sf.to_csv(sf_path)
    print(f"\n  Saved: {sf_path}")
```

- [ ] **Step 3: Run and visually inspect output**

```bash
uv run python analysis/factor_attribution/run_attribution.py 2>&1 | grep -A 20 "Single-Factor"
```
Expected: a table with 5 rows (one per factor). Check:
- `alpha_annualized` should be in the range 0.0–0.25 (PRISM spec targets 8–25% CAGR)
- If `alpha_annualized` > 0.50, flag as suspicious — may indicate a data alignment bug in the factor panel
- `r_squared` for `btc_mkt` should be positive (PRISM has some long-crypto bias)
- `r_squared` for `momentum` should be positive (TFL is a momentum book)

---

## Task 6: Multi-factor regression

**Files:**
- Modify: `analysis/factor_attribution/run_attribution.py` — add `run_multi_factor_regression()`

- [ ] **Step 1: Add function above `main()`**

```python
def run_multi_factor_regression(
    y: pd.Series,
    F: pd.DataFrame,
) -> tuple[sm.regression.linear_model.RegressionResultsWrapper, pd.DataFrame]:
    """Multi-factor OLS regression of PRISM returns on all 5 factors simultaneously.

    Returns
    -------
    res : statsmodels RegressionResults object (full model)
    summary_df : tidy DataFrame with alpha, each factor beta, t-stats,
                 p-values, plus model-level R² and adj-R²
    """
    res = _ols_hac(y, F)

    rows = []
    for param in res.params.index:
        display_name = "alpha" if param == "const" else param
        rows.append({
            "parameter": display_name,
            "coefficient": round(res.params[param], 6),
            "annualized": round(res.params[param] * 52, 4) if param == "const" else "—",
            "t_stat": round(res.tvalues[param], 3),
            "p_value": round(res.pvalues[param], 4),
            "significant_5pct": res.pvalues[param] < 0.05,
        })

    summary_df = pd.DataFrame(rows).set_index("parameter")
    summary_df.loc["---model---", :] = "—"
    summary_df.loc["r_squared", "coefficient"] = round(res.rsquared, 4)
    summary_df.loc["adj_r_squared", "coefficient"] = round(res.rsquared_adj, 4)
    summary_df.loc["n_obs", "coefficient"] = len(y)

    return res, summary_df
```

- [ ] **Step 2: Add call to `main()` after the single-factor block**

```python
    # ── Multi-factor regression ────────────────────────────────────────────
    print("\n=== Multi-Factor Regression Results ===")
    print("(All 5 factors simultaneously, Newey-West HAC std errors)\n")
    mf_res, mf_df = run_multi_factor_regression(y, F)
    print(mf_df.to_string())

    mf_path = OUT_DIR / "multi_factor_summary.csv"
    mf_df.to_csv(mf_path)
    print(f"\n  Saved: {mf_path}")
```

- [ ] **Step 3: Run and verify**

```bash
uv run python analysis/factor_attribution/run_attribution.py 2>&1 | grep -A 15 "Multi-Factor"
```
Sanity checks:
- Multi-factor R² should be ≥ any single-factor R² (adding factors never reduces R²)
- Adjusted R² may fall if factors are redundant — that's fine, it's a model-quality signal
- If any factor has |t_stat| > 5 in the multi-factor model, note it — unusually strong loading

---

## Task 7: Rolling factor exposures

**Files:**
- Modify: `analysis/factor_attribution/run_attribution.py` — add `compute_rolling_betas()`

- [ ] **Step 1: Add function above `main()`**

```python
def compute_rolling_betas(
    y: pd.Series,
    F: pd.DataFrame,
    window: int = 26,
) -> pd.DataFrame:
    """Rolling 26-week OLS beta of PRISM returns on each factor (no constant).

    Uses `_rolling_beta()` helper defined at module level.
    Returns a DataFrame of shape (n_dates - window + 1, n_factors).

    Why no constant? Rolling-window intercepts are noisy at 26 obs.
    We're interested in whether the *direction* (beta) shifts over time,
    not whether the level shifts. The multi-factor regression reports
    the full-sample alpha.
    """
    beta_series = {col: _rolling_beta(y, F[col], window=window) for col in F.columns}
    return pd.DataFrame(beta_series)
```

- [ ] **Step 2: Add call to `main()`**

```python
    # ── Rolling factor betas ───────────────────────────────────────────────
    print(f"\nComputing rolling {26}-week factor betas...")
    rolling_betas = compute_rolling_betas(y, F, window=26)
    print(f"  Rolling betas shape: {rolling_betas.shape}")
    print("\nRolling beta summary (mean ± std across time):")
    summary = pd.DataFrame({
        "mean_beta": rolling_betas.mean().round(4),
        "std_beta": rolling_betas.std().round(4),
        "min_beta": rolling_betas.min().round(4),
        "max_beta": rolling_betas.max().round(4),
    })
    print(summary.to_string())
```

---

## Task 8: Alpha decomposition and factor-neutral Sharpe

**Files:**
- Modify: `analysis/factor_attribution/run_attribution.py` — add `compute_alpha_decomposition()`

- [ ] **Step 1: Add function above `main()`**

```python
def compute_alpha_decomposition(
    y: pd.Series,
    F: pd.DataFrame,
    mf_res: sm.regression.linear_model.RegressionResultsWrapper,
) -> dict:
    """Decompose PRISM total return into factor contributions and residual alpha.

    Method
    ------
    For the multi-factor model:
        E[prism] = alpha + sum_i(beta_i * E[factor_i])

    Factor contribution_i = beta_i * E[factor_i] (annualised)
    Residual alpha = alpha (annualised) — this is the model intercept
    Total explained = sum_i(factor_contribution_i)
    Idiosyncratic fraction = residual_alpha / E[prism_annualised]

    Factor-neutral returns
    ----------------------
    factor_neutral_rets = prism - sum_i(beta_i * factor_i)
    These retain the alpha but strip out all factor exposures.
    Factor-neutral Sharpe = mean(fn_rets) / std(fn_rets) * sqrt(52)

    Returns
    -------
    dict with keys:
        total_ann_return, residual_alpha_ann, factor_contributions (dict),
        pct_explained_by_factors, factor_neutral_sharpe,
        factor_neutral_rets (pd.Series)
    """
    # Factor contributions to annualised expected return
    factor_contribs = {}
    fitted_factor_component = pd.Series(0.0, index=y.index)
    for col in F.columns:
        b = mf_res.params[col]
        mean_f = F[col].mean()
        factor_contribs[col] = b * mean_f * 52  # annualised contribution
        fitted_factor_component += b * F[col]

    alpha_ann = mf_res.params["const"] * 52
    total_ann = y.mean() * 52

    explained_ann = sum(factor_contribs.values())
    pct_explained = explained_ann / total_ann if abs(total_ann) > 1e-6 else np.nan

    # Factor-neutral returns (alpha + residual, factor loadings subtracted)
    fn_rets = y - fitted_factor_component  # = alpha + epsilon
    fn_sharpe = fn_rets.mean() / (fn_rets.std() + 1e-10) * np.sqrt(52)

    return {
        "total_ann_return": total_ann,
        "residual_alpha_ann": alpha_ann,
        "factor_contributions": factor_contribs,
        "pct_explained_by_factors": pct_explained,
        "factor_neutral_sharpe": fn_sharpe,
        "factor_neutral_rets": fn_rets,
    }
```

- [ ] **Step 2: Add call to `main()`**

```python
    # ── Alpha decomposition ────────────────────────────────────────────────
    print("\n=== Alpha Decomposition ===")
    decomp = compute_alpha_decomposition(y, F, mf_res)

    print(f"  Total annualised return (IS):   {decomp['total_ann_return']:+.2%}")
    print(f"  Residual alpha (annualised):     {decomp['residual_alpha_ann']:+.2%}")
    print(f"  % of return explained by factors:{decomp['pct_explained_by_factors']:+.1%}")
    print(f"  Factor-neutral Sharpe:           {decomp['factor_neutral_sharpe']:.3f}")
    print(f"\n  Factor contributions (annualised):")
    for k, v in decomp["factor_contributions"].items():
        print(f"    {k:<15}: {v:+.4f}")

    # Save factor-neutral return series
    fn_path = OUT_DIR / "factor_neutral_returns.csv"
    decomp["factor_neutral_rets"].rename("factor_neutral_return").to_frame().to_csv(fn_path)
    print(f"\n  Saved: {fn_path}")
```

---

## Task 9: Generate all charts

**Files:**
- Modify: `analysis/factor_attribution/run_attribution.py` — add `plot_all()`

- [ ] **Step 1: Add `plot_all()` function above `main()`**

```python
def plot_all(
    y: pd.Series,
    F: pd.DataFrame,
    sf: pd.DataFrame,
    rolling_betas: pd.DataFrame,
    decomp: dict,
) -> None:
    """Generate and save all factor attribution charts.

    Charts
    ------
    1. factor_regressions.png  — 2×3 grid of scatter plots (PRISM vs each factor)
                                  Annotated with OLS line, alpha, beta, R²
    2. rolling_betas.png       — Time series of rolling 26-week betas per factor
    3. alpha_decomp.png        — Horizontal bar chart of factor contributions
                                  plus residual alpha, vs total return
    """
    plt.rcParams.update({
        "figure.dpi": 150,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
    })

    # ── Chart 1: Factor regression scatter plots ───────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes_flat = axes.flatten()

    for idx, factor_name in enumerate(F.columns):
        ax = axes_flat[idx]
        x_vals = F[factor_name].values
        y_vals = y.values
        ax.scatter(x_vals, y_vals, alpha=0.4, s=18, color="steelblue", edgecolors="none")

        # Fit line for display (simple OLS — visual only, stats from HAC model)
        m, b_ = np.polyfit(x_vals, y_vals, 1)
        x_range = np.linspace(x_vals.min(), x_vals.max(), 100)
        ax.plot(x_range, m * x_range + b_, "r-", linewidth=1.5, alpha=0.8)

        row = sf.loc[factor_name]
        ax.set_title(
            f"{factor_name}\nβ={row['beta']:.3f}  α_ann={row['alpha_annualized']:.2%}  "
            f"R²={row['r_squared']:.3f}  t_β={row['t_beta']:.2f}",
            fontsize=9,
        )
        ax.set_xlabel(f"{factor_name} weekly return")
        ax.set_ylabel("PRISM weekly return")
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")

    # Hide unused 6th panel (2×3 grid with 5 factors)
    axes_flat[5].set_visible(False)

    fig.suptitle(
        "PRISM Weekly Returns vs Crypto Factors (Single-Factor OLS, HAC SEs)",
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout()
    path1 = OUT_DIR / "factor_regressions.png"
    fig.savefig(path1, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path1}")

    # ── Chart 2: Rolling factor betas ─────────────────────────────────────
    fig, axes = plt.subplots(len(F.columns), 1, figsize=(12, 3 * len(F.columns)), sharex=True)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    for idx, (factor_name, col_color) in enumerate(zip(F.columns, colors)):
        ax = axes[idx]
        rb = rolling_betas[factor_name].dropna()
        ax.plot(rb.index, rb.values, color=col_color, linewidth=1.5)
        ax.axhline(0, color="black", linewidth=0.6, linestyle="--", alpha=0.5)
        ax.fill_between(rb.index, rb.values, 0, alpha=0.15, color=col_color)
        ax.set_ylabel(f"β ({factor_name})", fontsize=8)
        ax.set_title(
            f"Rolling 26-Week Beta: {factor_name}  "
            f"[mean={rb.mean():.3f}, std={rb.std():.3f}]",
            fontsize=9,
        )

    axes[-1].set_xlabel("Date")
    fig.suptitle(
        "PRISM Rolling Factor Betas (26-Week Window, No Constant)",
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout()
    path2 = OUT_DIR / "rolling_betas.png"
    fig.savefig(path2, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path2}")

    # ── Chart 3: Alpha decomposition bar chart ─────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))

    labels = list(decomp["factor_contributions"].keys()) + ["residual_alpha"]
    values = list(decomp["factor_contributions"].values()) + [decomp["residual_alpha_ann"]]
    bar_colors = [
        "#2196F3" if v >= 0 else "#F44336"
        for v in values[:-1]
    ] + ["#4CAF50" if values[-1] >= 0 else "#F44336"]

    bars = ax.barh(labels, values, color=bar_colors, edgecolor="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.axvline(decomp["total_ann_return"], color="purple", linewidth=1.5,
               linestyle="--", label=f"Total return {decomp['total_ann_return']:+.2%}")

    for bar, val in zip(bars, values):
        ax.text(
            val + 0.001 if val >= 0 else val - 0.001,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.2%}",
            ha="left" if val >= 0 else "right",
            va="center",
            fontsize=8,
        )

    ax.set_xlabel("Annualised return contribution")
    ax.set_title(
        f"PRISM Return Decomposition (Multi-Factor Model)\n"
        f"Total annualised return = {decomp['total_ann_return']:+.2%}  |  "
        f"Factor-neutral Sharpe = {decomp['factor_neutral_sharpe']:.3f}",
        fontsize=10,
    )
    ax.legend(fontsize=9)
    fig.tight_layout()
    path3 = OUT_DIR / "alpha_decomp.png"
    fig.savefig(path3, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path3}")
```

- [ ] **Step 2: Add the `plot_all()` call to `main()` (after the decomposition block)**

```python
    # ── Generate charts ────────────────────────────────────────────────────
    print("\nGenerating charts...")
    plot_all(y, F, sf, rolling_betas, decomp)
    print("\nDone. All outputs saved to:", OUT_DIR)
```

- [ ] **Step 3: Final end-to-end run**

```bash
cd C:\Users\drewv\Desktop\PRISM\.claude\worktrees\interesting-northcutt
uv run python analysis/factor_attribution/run_attribution.py 2>&1 | tail -20
```
Expected final output block:
```
=== Alpha Decomposition ===
  Total annualised return (IS):   +0.XX%
  Residual alpha (annualised):    +0.XX%
  % of return explained by factors:+XX.X%
  Factor-neutral Sharpe:           X.XXX
  ...
Generating charts...
  Saved: analysis/factor_attribution/factor_regressions.png
  Saved: analysis/factor_attribution/rolling_betas.png
  Saved: analysis/factor_attribution/alpha_decomp.png

Done. All outputs saved to: analysis/factor_attribution
```

Verify files exist:
```bash
ls -la analysis/factor_attribution/
```
Expected: 6 files — `run_attribution.py`, `single_factor_summary.csv`, `multi_factor_summary.csv`, `factor_neutral_returns.csv`, `factor_regressions.png`, `rolling_betas.png`, `alpha_decomp.png`

---

## Task 10: Interpret and validate results

This task is done by the human, not the agent. The agent should print the following interpretation checklist after running the script.

- [ ] **Step 1: Add interpretation print to `main()` at the end**

```python
    # ── Interpretation checklist ───────────────────────────────────────────
    print("\n" + "=" * 65)
    print("INTERPRETATION CHECKLIST — review before drawing conclusions")
    print("=" * 65)
    fn_sharpe = decomp["factor_neutral_sharpe"]
    gross_sharpe = y.mean() / y.std() * np.sqrt(52)
    pct_exp = decomp["pct_explained_by_factors"]
    alpha_ann = decomp["residual_alpha_ann"]

    print(f"\n  1. Gross PRISM Sharpe:          {gross_sharpe:.3f}")
    print(f"     Factor-neutral Sharpe:        {fn_sharpe:.3f}")
    shrinkage = (gross_sharpe - fn_sharpe) / gross_sharpe * 100
    print(f"     Sharpe shrinkage from factors: {shrinkage:.1f}%")

    if fn_sharpe > 0.8:
        print("     STATUS: Strong idiosyncratic alpha (factor-neutral Sharpe > 0.8)")
    elif fn_sharpe > 0.4:
        print("     STATUS: Moderate idiosyncratic alpha — some factor loading present")
    else:
        print("     ⚠ STATUS: Most PRISM performance may be factor-explained")

    print(f"\n  2. % of return explained by factors: {pct_exp:.1%}")
    if abs(pct_exp) > 0.75:
        print("     ⚠ WARNING: High factor attribution — review which factors dominate")
    elif abs(pct_exp) < 0.0:
        print("     NOTE: Negative factor attribution = PRISM moves against factors")
    else:
        print("     STATUS: Moderate factor exposure — typical for managed portfolios")

    print(f"\n  3. Residual alpha (annualised): {alpha_ann:+.2%}")
    mf_alpha_tstat = mf_res.tvalues["const"]
    mf_alpha_pval = mf_res.pvalues["const"]
    print(f"     t-stat: {mf_alpha_tstat:.3f}   p-value: {mf_alpha_pval:.4f}")
    if mf_alpha_pval < 0.05:
        print("     STATUS: Alpha statistically significant at 5% after factor adjustment")
    elif mf_alpha_pval < 0.10:
        print("     STATUS: Alpha marginally significant (p<10%) — interpret with caution")
    else:
        print("     ⚠ STATUS: Alpha NOT statistically significant after factor adjustment")
        print("       (This is common with 190-200 weekly obs — statistical power is low)")
        print("       Refer to CPCV and PBO results as the primary overfitting tests.")

    print(f"\n  4. Rolling beta stability: check rolling_betas.png")
    print(f"     Stable betas = consistent factor exposure")
    print(f"     Drifting betas = regime-conditional factor loading (expected for PRISM)")

    print("\n  CAVEAT: This is IS analysis. Factor exposures may differ OOS.")
    print("  The factor attribution should be read alongside CPCV (PBO=0.250, 100% paths).")
    print("=" * 65)
```

---

## Self-Review Checklist

### Spec coverage

| Requirement | Task |
|---|---|
| Single-factor regressions (5 factors) | Task 5 |
| Multi-factor regression with alpha, betas, t-stats, R², adj-R² | Task 6 |
| Rolling 26-week factor exposures | Task 7 |
| Alpha decomposition: % explained vs residual | Task 8 |
| Factor-neutral Sharpe | Task 8 |
| Scatter plots | Task 9 |
| Rolling beta time series | Task 9 |
| Alpha decomposition bar chart | Task 9 |
| Save to analysis/factor_attribution/ | Tasks 5, 8, 9 |

All requirements covered. ✓

### Lookahead bias check

- Factor signals at date `t` use `close_panel.loc[<= t]` and `fs.parkinson_vol(s, 21)` up to `t` — no future data
- Factor returns use `close_panel.loc[(> t) & (<= t1)]` — strictly forward
- The `weekly_ret_panel` construction uses `entry = prev.iloc[-1]` (price at t) vs `exit_ = window.iloc[-1]` (price at t1) — correct ✓

### Placeholder scan

No "TBD", "TODO", or vague steps. All code blocks show complete implementations. ✓

### Type consistency

- `_rolling_beta(y, F[col], window)` → matches helper signature `(pd.Series, pd.Series, int)`
- `run_single_factor_regressions(y, F)` returns `pd.DataFrame` indexed by factor name — `sf.loc[factor_name]` in `plot_all` is valid ✓
- `mf_res` is a `statsmodels.RegressionResults` — `.params["const"]`, `.tvalues["const"]` are valid attributes ✓

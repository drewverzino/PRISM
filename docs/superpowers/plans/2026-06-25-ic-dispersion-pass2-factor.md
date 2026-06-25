# IC / Dispersion Diagnostics — Pass 2 (Factor Decomposition) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development. Steps use `- [ ]`.

**Goal:** Build the Pass-2 factor layer that decomposes PRISM's returns into a common crypto-market factor vs idiosyncratic, **per regime**, to test the decisive hypothesis from Pass 1: *is the cross-regime dispersion (the stress loss) a time-varying market beta?* Plus idiosyncratic cross-sectional IC (does stripping the market change the books' weak IC?).

**Architecture:** One new module `src/validation/factor_model.py` (PCA market/style factors + EW market proxy + factor/idiosyncratic attribution + per-regime attribution + residualization) and one driver `analysis/ic_dispersion/run_factor_diagnostics.py` that re-runs the v5 backtest and emits a Pass-2 report. Non-invasive (reads `PipelineResult` + the daily return panel). Spec §9: `docs/superpowers/specs/2026-06-25-ic-dispersion-diagnostics-design.md`.

**Tech Stack:** NumPy, pandas, statsmodels (HAC OLS), scikit-learn (PCA); pytest.

**Scope note (deliberate):** the decisive test is the **per-regime market-beta attribution**, computed by regressing strategy returns on an equal-weight crypto-market factor (full-period, robust to staggered listings) within each regime. The PCA model is built as descriptive structure (confirm PC1≈market, report explained variance/loadings). The loadings-based per-factor MCTR / factor-risk split from spec §5.2 is **deferred** — PCA on standardized returns introduces a unit-consistency subtlety for risk attribution; the regression **factor R²** (fraction of strategy variance explained by the market factor) serves as the factor-variance fraction, unit-consistent and decisive. Idiosyncratic *risk* is therefore reported via factor R², not a loadings decomposition.

**Note on commits:** `feat(...)`/`test(...)` convention; on the feature branch.

---

### Task 1: `factor_model.py` + tests

**Files:**
- Create: `src/validation/factor_model.py`
- Test: `tests/test_factor_model.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_factor_model.py
import numpy as np
import pandas as pd
import pytest

from src.validation import factor_model as fmod


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2022-01-01", periods=n, freq="D")


def test_market_factor_is_cross_sectional_mean():
    idx = _dates(5)
    panel = pd.DataFrame({"A": [0.01, 0.02, np.nan, 0.0, 0.03],
                          "B": [0.03, 0.0, 0.01, np.nan, 0.01]}, index=idx)
    mf = fmod.market_factor(panel, min_assets=1)
    assert mf.name == "MKT"
    assert mf.iloc[0] == pytest.approx(0.02)   # mean(0.01, 0.03)
    assert mf.iloc[2] == pytest.approx(0.01)   # only B available


def test_build_factor_model_recovers_market_factor():
    rng = np.random.default_rng(0)
    n = 600
    idx = _dates(n)
    market = rng.standard_normal(n) * 0.03
    betas = np.array([1.0, 1.2, 0.8, 1.1, 0.9, 1.0])
    idio = rng.standard_normal((n, 6)) * 0.01
    panel = pd.DataFrame(market[:, None] * betas[None, :] + idio, index=idx, columns=list("ABCDEF"))
    fm = fmod.build_factor_model(panel, n_factors=3)
    assert fm.explained_variance_ratio[0] > 0.6                 # PC1 dominates
    assert (fm.loadings["PC1"] > 0).all()                       # market factor: all same sign
    assert abs(np.corrcoef(fm.factor_returns["PC1"].values, market)[0, 1]) > 0.9


def test_factor_attribution_recovers_beta():
    rng = np.random.default_rng(1)
    n = 800
    idx = _dates(n)
    mkt = pd.Series(rng.standard_normal(n) * 0.03, index=idx, name="MKT")
    strat = 0.7 * mkt + pd.Series(rng.standard_normal(n) * 0.01, index=idx)
    att = fmod.factor_attribution(strat, mkt)
    assert att["betas"]["MKT"] == pytest.approx(0.7, abs=0.05)
    assert att["factor_r2"] > 0.7
    assert "idio_sharpe" in att and "total_sharpe" in att


def test_attribution_by_regime_recovers_conditional_beta():
    rng = np.random.default_rng(2)
    n = 900
    idx = _dates(n)
    mkt = pd.Series(rng.standard_normal(n) * 0.03, index=idx, name="MKT")
    states = pd.Series(np.arange(n) % 3, index=idx, dtype="Int64")  # 0,1,2 cycling
    beta_map = {0: 1.5, 1: 0.0, 2: -1.0}
    strat = pd.Series([beta_map[int(s)] * m for s, m in zip(states.values, mkt.values)], index=idx) \
        + pd.Series(rng.standard_normal(n) * 0.005, index=idx)
    out = fmod.attribution_by_regime(strat, mkt, states)
    assert set(out) == {"trending", "choppy", "stress"}
    assert out["trending"]["betas"]["MKT"] == pytest.approx(1.5, abs=0.12)
    assert out["stress"]["betas"]["MKT"] == pytest.approx(-1.0, abs=0.12)


def test_residualize_panel_removes_factor():
    rng = np.random.default_rng(3)
    n = 500
    idx = _dates(n)
    mkt = pd.DataFrame({"MKT": rng.standard_normal(n) * 0.03}, index=idx)
    panel = pd.DataFrame({a: 1.0 * mkt["MKT"].values + rng.standard_normal(n) * 0.01
                          for a in list("ABC")}, index=idx)
    resid = fmod.residualize_panel(panel, mkt)
    for a in panel.columns:
        common = resid[a].dropna().index
        r = np.corrcoef(resid[a].dropna().values, mkt["MKT"].reindex(common).values)[0, 1]
        assert abs(r) < 0.1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_factor_model.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.validation.factor_model'`

- [ ] **Step 3: Write the implementation**

```python
# src/validation/factor_model.py
"""PCA crypto factor model + factor/idiosyncratic attribution (Pass-2).

Builds a statistical factor model on the asset return panel (Avellaneda-Lee style): PC1 ≈ the
crypto market factor (all-positive loadings), PC2..k ≈ style. Plus a robust full-period
equal-weight market proxy, and OLS attribution of any return series into a common-factor part
and an idiosyncratic part (Paleologo, *Advanced Portfolio Management*).

Decisive use: regress strategy returns on the market factor WITHIN each regime to test whether
the cross-regime dispersion is a time-varying market beta. All statistics are DESCRIPTIVE.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import PCA

_PPY = 365.0
_REGIMES = {0: "trending", 1: "choppy", 2: "stress"}


@dataclass
class FactorModel:
    factor_returns: pd.DataFrame          # dates × [PC1..PCk] (standardized PCA scores)
    loadings: pd.DataFrame                # assets × [PC1..PCk]
    explained_variance_ratio: np.ndarray  # length k
    n_factors: int
    window: tuple[str, str]               # (start, end) of the common-history window used


def build_factor_model(returns_panel: pd.DataFrame, n_factors: int = 3,
                       min_obs: int = 252) -> FactorModel:
    """Full-sample PCA on the standardized daily return panel (common-history window).

    Restricts to dates where ALL assets have data (PCA needs a complete matrix); standardizes
    each asset to unit variance so high-vol alts don't dominate PC1; fixes PC1's sign so its
    average loading is positive ("market"). DESCRIPTIVE / in-sample.
    """
    panel = returns_panel.dropna(how="any")
    if len(panel) < min_obs:
        raise ValueError(f"need >= {min_obs} complete rows, got {len(panel)}")
    sd = panel.std(ddof=1).replace(0.0, 1.0)
    Z = (panel - panel.mean()) / sd
    pca = PCA(n_components=n_factors)
    scores = pca.fit_transform(Z.values)
    cols = [f"PC{i + 1}" for i in range(n_factors)]
    factor_returns = pd.DataFrame(scores, index=panel.index, columns=cols)
    loadings = pd.DataFrame(pca.components_.T, index=panel.columns, columns=cols)
    if loadings["PC1"].mean() < 0:                # sign convention: PC1 = market (positive)
        loadings["PC1"] *= -1.0
        factor_returns["PC1"] *= -1.0
    return FactorModel(factor_returns=factor_returns, loadings=loadings,
                       explained_variance_ratio=pca.explained_variance_ratio_,
                       n_factors=n_factors,
                       window=(str(panel.index[0].date()), str(panel.index[-1].date())))


def market_factor(returns_panel: pd.DataFrame, min_assets: int = 3) -> pd.Series:
    """Equal-weight crypto market factor: cross-sectional mean daily return across available
    assets each date. Full-period, robust to staggered listings (~ PC1 in crypto)."""
    valid = returns_panel.count(axis=1) >= min_assets
    return returns_panel.mean(axis=1).where(valid).dropna().rename("MKT")


def _ann_sharpe(s: pd.Series) -> float:
    s = s.dropna()
    sd = s.std(ddof=1)
    return float(s.mean() / sd * np.sqrt(_PPY)) if sd > 1e-12 else float("nan")


def factor_attribution(target_returns: pd.Series, factors: pd.DataFrame | pd.Series,
                       hac_lags: int = 5) -> dict:
    """OLS of a return series on one or more factor return series (HAC errors).

    Returns per-factor betas + NW t-stats, factor R^2 (fraction of target variance explained),
    daily alpha, the idiosyncratic (residual) Sharpe, and the total Sharpe. The idiosyncratic
    series = alpha + residual = what remains after removing factor exposure.
    """
    F = factors.to_frame() if isinstance(factors, pd.Series) else factors
    df = pd.concat([target_returns.rename("y"), F], axis=1).dropna()
    if len(df) < 30:
        return {"n": int(len(df)), "error": "insufficient observations"}
    y = df["y"].values
    X = sm.add_constant(df[F.columns].values)
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    resid = pd.Series(res.resid, index=df.index)
    betas = {name: float(b) for name, b in zip(F.columns, res.params[1:])}
    tstats = {name: float(t) for name, t in zip(F.columns, res.tvalues[1:])}
    return {"n": int(res.nobs), "alpha_daily": float(res.params[0]), "betas": betas,
            "beta_tstats_nw": tstats, "factor_r2": float(res.rsquared),
            "idio_sharpe": _ann_sharpe(resid + res.params[0]), "total_sharpe": _ann_sharpe(df["y"]),
            "idio_mean_daily": float(resid.mean() + res.params[0])}


def attribution_by_regime(target_returns: pd.Series, market: pd.Series,
                          rule_states: pd.Series) -> dict:
    """Per-regime market-factor attribution: regress strategy returns on the single market factor
    within each regime {trending, choppy, stress}. Reveals whether the strategy's market beta is
    large / sign-flipping across regimes (the conditional-beta hypothesis for the dispersion)."""
    states = rule_states.copy()
    states.index = pd.to_datetime(states.index)
    mkt = market.rename("MKT")
    out = {}
    for code, name in _REGIMES.items():
        idx = states[states == code].index
        seg_y = target_returns.reindex(idx).dropna()
        out[name] = factor_attribution(seg_y, mkt.reindex(seg_y.index))
    return out


def residualize_panel(returns_panel: pd.DataFrame, factors: pd.DataFrame,
                      min_obs: int = 30) -> pd.DataFrame:
    """Regress each asset's returns on the factor panel; return the residual (idiosyncratic)
    return panel. Used to recompute cross-sectional IC on idiosyncratic returns."""
    out = {}
    for asset in returns_panel.columns:
        df = pd.concat([returns_panel[asset].rename("y"), factors], axis=1).dropna()
        if len(df) < min_obs:
            out[asset] = pd.Series(dtype=float)
            continue
        X = sm.add_constant(df[factors.columns].values)
        res = sm.OLS(df["y"].values, X).fit()
        out[asset] = pd.Series(res.resid, index=df.index)
    return pd.DataFrame(out)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_factor_model.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add src/validation/factor_model.py tests/test_factor_model.py
git commit -m "feat(validation): PCA crypto factor model + per-regime market-beta attribution"
```

---

### Task 2: Pass-2 driver + report

**Files:**
- Create: `analysis/ic_dispersion/run_factor_diagnostics.py`
- Output: `docs/research/ic_dispersion_pass2_report.md`, `analysis/ic_dispersion/factor_stats.json`, figures

> Integration code over the real backtest; verified by running it and inspecting outputs (not a unit test). Reuses the Pass-1 run pattern.

- [ ] **Step 1: Write the driver**

```python
# analysis/ic_dispersion/run_factor_diagnostics.py
#!/usr/bin/env python
"""Pass-2 driver: factor/idiosyncratic decomposition of PRISM.

Runs the v5 backtest once, builds the crypto factor model, attributes strategy returns to the
market factor overall and PER REGIME (the decisive conditional-beta test), and recomputes the
books' cross-sectional IC on idiosyncratic (market-residualized) returns. Writes
docs/research/ic_dispersion_pass2_report.md + analysis/ic_dispersion/{factor_stats.json,figures}.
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
from src.validation import factor_model as fmod  # noqa: E402
from src.validation import ic_diagnostics as icd  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("factor_diag")

START, END = "2019-11-01", "2026-06-13"
COMBINED_E2_BV26 = dict(
    base_vol_target=0.26,
    regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    max_rebal_interval_days=14, enable_cusum_gating=True,
    enable_daily_mode=True, enable_risk_manager=False,
)
OUTDIR = ROOT / "analysis" / "ic_dispersion"
FIGDIR = OUTDIR / "figures"
REPORT = ROOT / "docs" / "research" / "ic_dispersion_pass2_report.md"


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

    returns_panel = pd.DataFrame({s: fs.log_returns(s, 1) for s in DEFAULT_SYMBOLS})
    returns_panel.index = pd.to_datetime(returns_panel.index)
    book_scores = {b: _norm(s) for b, s in res.book_scores.items()}
    rule_states = res.rule_states.copy(); rule_states.index = pd.to_datetime(rule_states.index)
    daily_returns = (res.daily_returns if res.daily_returns is not None else res.weekly_returns).copy()
    daily_returns.index = pd.to_datetime(daily_returns.index)

    stats: dict = {"config": "combined_e2_bv26", "period": [START, END]}

    # --- factor model (PCA, descriptive structure) ---
    log.info("building PCA factor model...")
    fm = fmod.build_factor_model(returns_panel, n_factors=3)
    stats["pca"] = {
        "window": list(fm.window),
        "explained_variance_ratio": [float(x) for x in fm.explained_variance_ratio],
        "pc1_loadings": {a: float(v) for a, v in fm.loadings["PC1"].items()},
        "pc1_all_positive": bool((fm.loadings["PC1"] > 0).all()),
    }

    # --- market factor (EW, full period) + overall attribution ---
    market = fmod.market_factor(returns_panel)
    stats["overall_attribution"] = fmod.factor_attribution(daily_returns, market)

    # --- DECISIVE: per-regime market-beta attribution ---
    log.info("per-regime market-beta attribution...")
    stats["by_regime"] = fmod.attribution_by_regime(daily_returns, market, rule_states)

    # --- idiosyncratic IC: book cross-sectional IC on market-residualized returns ---
    log.info("idiosyncratic cross-sectional IC...")
    resid_panel = fmod.residualize_panel(returns_panel, market.to_frame())
    idio_ic = {}
    for book, scores in book_scores.items():
        h = icd.BOOK_HORIZONS[book]
        raw = icd.cross_sectional_ic(scores, icd.forward_returns(returns_panel, h))
        ido = icd.cross_sectional_ic(scores, icd.forward_returns(resid_panel, h))
        idio_ic[book] = {"raw_mean_ic": float(raw.mean()), "idio_mean_ic": float(ido.mean()),
                         "delta": float(ido.mean() - raw.mean())}
    stats["idiosyncratic_ic"] = idio_ic

    (OUTDIR / "factor_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    _figures(stats)
    _report(stats)
    store.close()
    log.info("Report -> %s", REPORT)


def _figures(stats: dict) -> None:
    br = stats["by_regime"]
    regimes = ["trending", "choppy", "stress"]
    betas = [br[r].get("betas", {}).get("MKT", float("nan")) for r in regimes]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(regimes, betas, color=["#2c7", "#79c", "#c55"])
    ax.axhline(0, color="k", lw=0.8); ax.set_title("Strategy market-beta by regime"); ax.set_ylabel("beta to MKT")
    fig.tight_layout(); fig.savefig(FIGDIR / "beta_by_regime.png", dpi=120); plt.close(fig)


def _report(stats: dict) -> None:
    L = ["# PRISM — Factor / Idiosyncratic Decomposition (Pass 2)\n"]
    L.append(f"Config `{stats['config']}`, window {stats['period'][0]}..{stats['period'][1]}.\n")
    L.append("> DESCRIPTIVE / in-sample. The PCA model uses the common-history window "
             f"{stats['pca']['window']}; the market-beta attribution uses the full-period "
             "equal-weight market factor.\n")

    p = stats["pca"]
    L.append("\n## 1. PCA factor structure\n")
    L.append(f"- explained variance ratio: {[round(x, 3) for x in p['explained_variance_ratio']]}")
    L.append(f"- PC1 loadings all positive (market factor): {p['pc1_all_positive']}")

    o = stats["overall_attribution"]
    L.append("\n## 2. Overall market attribution\n")
    if "error" not in o:
        L.append(f"- market beta {o['betas']['MKT']:.3f} (NW t {o['beta_tstats_nw']['MKT']:.2f}), "
                 f"factor R^2 {o['factor_r2']:.3f}")
        L.append(f"- total Sharpe {o['total_sharpe']:.2f} vs idiosyncratic Sharpe {o['idio_sharpe']:.2f}")

    L.append("\n## 3. Market-beta by regime (the decisive test)\n")
    L.append("| regime | market beta | NW t | factor R^2 | total Sharpe | idio Sharpe | n |")
    L.append("|---|---|---|---|---|---|---|")
    for r, a in stats["by_regime"].items():
        if "error" in a:
            L.append(f"| {r} | n/a | n/a | n/a | n/a | n/a | {a.get('n', 0)} |"); continue
        L.append(f"| {r} | {a['betas']['MKT']:.3f} | {a['beta_tstats_nw']['MKT']:.2f} | "
                 f"{a['factor_r2']:.3f} | {a['total_sharpe']:.2f} | {a['idio_sharpe']:.2f} | {a['n']} |")

    L.append("\n## 4. Idiosyncratic cross-sectional IC (market stripped)\n")
    L.append("| book | raw mean IC | idiosyncratic mean IC | delta |")
    L.append("|---|---|---|---|")
    for b, d in stats["idiosyncratic_ic"].items():
        L.append(f"| {b} | {d['raw_mean_ic']:.4f} | {d['idio_mean_ic']:.4f} | {d['delta']:+.4f} |")

    L.append("\n![beta by regime](../../analysis/ic_dispersion/figures/beta_by_regime.png)")
    L.append("\n## Interpretation\n")
    L.append("_Filled by the researcher: is the stress loss a conditional market beta (→ factor-"
             "neutralize in stress), or idiosyncratic (→ different lever)? Does stripping the market "
             "change the books' cross-sectional IC?_\n")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the full test suite (modules)**

Run: `uv run pytest tests/test_factor_model.py tests/test_ic_diagnostics.py tests/test_dispersion.py -v`
Expected: PASS (all)

- [ ] **Step 3: Run the driver end-to-end**

Run: `uv run python analysis/ic_dispersion/run_factor_diagnostics.py` (uses a long timeout; full backtest takes a few minutes).
Expected: creates `docs/research/ic_dispersion_pass2_report.md`, `analysis/ic_dispersion/factor_stats.json`, and `figures/beta_by_regime.png`.

- [ ] **Step 4: Verify outputs**

Confirm: PCA explained-variance ratio (PC1 should dominate, likely >0.5), PC1 loadings all positive (market factor confirmed); the per-regime market-beta table is populated with finite numbers; idiosyncratic-IC table populated. Sanity: overall market beta should be small (audit notes ~−0.08 unconditional).

- [ ] **Step 5: Commit**

```bash
git add analysis/ic_dispersion/run_factor_diagnostics.py docs/research/ic_dispersion_pass2_report.md
git commit -m "feat(validation): Pass-2 factor/idiosyncratic decomposition driver and report"
```

---

## Self-Review (completed)

**Spec (§9) coverage:** PCA factor model (PC1=market, style PCs) → Task 1 `build_factor_model`; factor-vs-idiosyncratic attribution → `factor_attribution`; the conditional-beta hypothesis test → `attribution_by_regime` (the decisive deliverable); idiosyncratic IC → driver via `residualize_panel` + `cross_sectional_ic`. **Deliberately deferred from §5.2:** loadings-based per-factor MCTR / factor-risk split (unit-consistency subtlety with standardized-PCA risk attribution) — the regression factor R² serves as the factor-variance fraction. Documented in the plan header.

**Placeholder scan:** the report's "Interpretation" section is researcher narrative written after the run (filled in the Pass-2 summary doc), not code.

**Type consistency:** `FactorModel`, `build_factor_model`, `market_factor` (returns Series named "MKT"), `factor_attribution` (betas keyed by factor column name), `attribution_by_regime` (keys trending/choppy/stress), `residualize_panel` — names/signatures consistent between driver and tests. Regime codes {0,1,2}; `icd.BOOK_HORIZONS` reused for the idiosyncratic-IC horizons.

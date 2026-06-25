# Dispersion Diagnostics — Pass 3 (Causal Beta-Hedge Validation) Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development. Steps use `- [ ]`.

**Goal:** Test, *causally*, whether neutralizing the strategy's market beta moves the failing gates. Pass 2
showed (in-sample, full-sample β) that a beta hedge compresses the cross-regime Sharpe dispersion and flips
the stress drag positive. Pass 3 estimates β with a **causal trailing window** (lagged — the hedge entering
period t uses only data through t−1), applies the hedge to the realized return stream, and re-runs
**CPCV / PBO / bootstrap-lower / DSR** plus per-regime Sharpe on **hedged vs unhedged**. The honest question:
how much of the idealized benefit survives causality?

**Architecture:** One small module `src/validation/beta_hedge.py` (causal rolling β + hedge application) and
one driver `analysis/ic_dispersion/run_beta_hedge_validation.py` that runs the v5 backtest, hedges the daily
return stream causally, aggregates to weekly, and tabulates the gate comparison. Non-invasive (post-hoc
overlay on realized returns). Simple returns throughout (deck convention).

**Tech Stack:** NumPy, pandas, SciPy; reuses `src/validation/{cpcv,pbo,bootstrap_ci,dsr}.py`; pytest.

**Honesty notes baked in:** (1) the causal rolling β will capture *less* of the stress beta than the
full-sample idealization, so expect a smaller benefit than Pass 2 — that gap IS the finding. (2) Hedge
trading cost is not modeled in the core run; we note that a short-market hedge in crypto *receives* funding
~90% of days (partially self-funding) and flag full hedge-cost modeling as follow-up. (3) WFCV-hedged
(re-running the pipeline per fold with the hedge) is a follow-up; the CPCV-on-hedged path-Sharpe std is the
decisive DSR test here.

---

### Task 1: `beta_hedge.py` + tests

**Files:**
- Create: `src/validation/beta_hedge.py`
- Test: `tests/test_beta_hedge.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_beta_hedge.py
import numpy as np
import pandas as pd
import pytest

from src.validation import beta_hedge as bh


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2022-01-01", periods=n, freq="D")


def test_causal_beta_recovers_constant_beta_and_is_causal():
    rng = np.random.default_rng(0)
    n = 400
    idx = _dates(n)
    mkt = pd.Series(rng.standard_normal(n) * 0.03, index=idx)
    strat = 0.5 * mkt + pd.Series(rng.standard_normal(n) * 0.004, index=idx)
    b = bh.causal_beta(strat, mkt, window=90, min_obs=60, lag=1)
    assert b.dropna().mean() == pytest.approx(0.5, abs=0.1)
    # causal: no beta until at least min_obs+lag observations exist
    assert b.iloc[:61].isna().all()


def test_apply_beta_hedge_reduces_market_correlation():
    rng = np.random.default_rng(1)
    n = 500
    idx = _dates(n)
    mkt = pd.Series(rng.standard_normal(n) * 0.03, index=idx)
    strat = 0.8 * mkt + pd.Series(rng.standard_normal(n) * 0.004, index=idx)
    b = bh.causal_beta(strat, mkt, window=90, min_obs=60, lag=1)
    h = bh.apply_beta_hedge(strat, mkt, b)
    common = h.dropna().index.intersection(mkt.index)
    raw = abs(np.corrcoef(strat.reindex(common), mkt.reindex(common))[0, 1])
    hedged = abs(np.corrcoef(h.reindex(common), mkt.reindex(common))[0, 1])
    assert hedged < raw
    assert hedged < 0.25


def test_apply_beta_hedge_falls_back_to_unhedged_when_beta_nan():
    idx = _dates(5)
    strat = pd.Series([0.01, 0.02, -0.01, 0.0, 0.03], index=idx)
    mkt = pd.Series([0.02, 0.01, -0.02, 0.01, 0.0], index=idx)
    beta = pd.Series([np.nan, np.nan, 1.0, 1.0, 1.0], index=idx)
    h = bh.apply_beta_hedge(strat, mkt, beta)
    # first two dates: beta NaN -> unhedged (equal to strat)
    assert h.iloc[0] == pytest.approx(strat.iloc[0])
    assert h.iloc[2] == pytest.approx(strat.iloc[2] - 1.0 * mkt.iloc[2])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_beta_hedge.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.validation.beta_hedge'`

- [ ] **Step 3: Write the implementation**

```python
# src/validation/beta_hedge.py
"""Causal market-beta hedge overlay (Pass 3).

Estimates the strategy's market beta with a CAUSAL trailing window — lagged so the hedge sized for
period t uses only information through t-1 — and removes that exposure. This is the *tradeable*
version of the Pass-2 factor neutralization; it measures how much of the in-sample beta-hedge
benefit survives causality. Post-hoc overlay on realized returns; does not touch the pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def causal_beta(strat: pd.Series, market: pd.Series, window: int = 90,
                min_obs: int = 60, lag: int = 1) -> pd.Series:
    """Rolling causal market beta aligned to `strat`.

    At each date the beta is cov(strat, market) / var(market) over the trailing `window`
    observations (min `min_obs`), then shifted by `lag` so the hedge entering period t uses only
    data through t-lag (no contemporaneous information). Returns NaN until enough history exists.
    """
    df = pd.concat([strat.rename("s"), market.rename("m")], axis=1).dropna()
    cov = df["s"].rolling(window, min_periods=min_obs).cov(df["m"])
    var = df["m"].rolling(window, min_periods=min_obs).var().replace(0.0, np.nan)
    beta = (cov / var).shift(lag)
    return beta.reindex(strat.index)


def apply_beta_hedge(strat: pd.Series, market: pd.Series, beta: pd.Series) -> pd.Series:
    """Hedged return = strat_t - beta_t * market_t.

    `beta_t` is the causal estimate; `market_t` is the realized market return over period t (the
    hedge PnL). Dates with no valid causal beta fall back to the unhedged return (beta treated 0).
    """
    df = pd.concat([strat.rename("s"), market.rename("m"), beta.rename("b")], axis=1)
    df = df.dropna(subset=["s", "m"])
    df["b"] = df["b"].fillna(0.0)
    return (df["s"] - df["b"] * df["m"]).rename("hedged")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_beta_hedge.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add src/validation/beta_hedge.py tests/test_beta_hedge.py
git commit -m "feat(validation): causal rolling market-beta hedge overlay"
```

---

### Task 2: Validation driver + report

**Files:**
- Create: `analysis/ic_dispersion/run_beta_hedge_validation.py`
- Output: `docs/research/ic_dispersion_pass3_report.md`, `analysis/ic_dispersion/beta_hedge_stats.json`, figure

> Integration over the real backtest; verified by running it and inspecting outputs. Reuses the
> simple-returns conversion from the Pass-1/Pass-2 drivers.

- [ ] **Step 1: Write the driver**

```python
# analysis/ic_dispersion/run_beta_hedge_validation.py
#!/usr/bin/env python
"""Pass-3 driver: causal market-beta hedge -> re-run the failing gates.

Hedges the realized daily strategy returns with a CAUSAL rolling beta, aggregates to weekly, and
compares CPCV / PBO / bootstrap-lower / DSR and per-regime Sharpe for unhedged vs hedged. Simple
returns throughout. Writes docs/research/ic_dispersion_pass3_report.md + beta_hedge_stats.json.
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
from scipy import stats as sps  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel  # noqa: E402
from src.validation.cpcv import run_cpcv, _annualized_sharpe  # noqa: E402
from src.validation.pbo import compute_pbo  # noqa: E402
from src.validation.bootstrap_ci import sharpe_bootstrap_ci  # noqa: E402
from src.validation.dsr import deflated_sharpe_ratio  # noqa: E402
from src.validation import beta_hedge as bh  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("beta_hedge")

START, END = "2019-11-01", "2026-06-13"
COMBINED_E2_BV26 = dict(
    base_vol_target=0.26,
    regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    max_rebal_interval_days=14, enable_cusum_gating=True,
    enable_daily_mode=True, enable_risk_manager=False,
)
OUTDIR = ROOT / "analysis" / "ic_dispersion"
FIGDIR = OUTDIR / "figures"
REPORT = ROOT / "docs" / "research" / "ic_dispersion_pass3_report.md"
N_TRIALS = 200  # documented DSR trial-count ceiling (CLAUDE.md)


def _weekly_simple(daily_simple: pd.Series) -> pd.Series:
    """Compound daily simple returns to weekly (W-FRI)."""
    return ((1.0 + daily_simple).resample("W-FRI").prod() - 1.0).dropna()


def _gate_panel(weekly: pd.Series) -> dict:
    w = weekly.dropna()
    sr = float(_annualized_sharpe(w.values))
    cpcv = run_cpcv(w, cost_per_period=0.0)
    pbo = compute_pbo(cpcv["path_sharpes"])
    boot = sharpe_bootstrap_ci(w, n_reps=10_000, block_length=6)
    dsr = deflated_sharpe_ratio(sr, n_trials=N_TRIALS, n_obs=len(w),
                                sharpe_std=float(cpcv["std_sharpe"]),
                                skewness=float(sps.skew(w.values)),
                                kurtosis=float(sps.kurtosis(w.values, fisher=False)))
    return {"sharpe": sr, "cpcv_mean": float(cpcv["mean_sharpe"]), "cpcv_std": float(cpcv["std_sharpe"]),
            "cpcv_pos": f"{cpcv['positive_paths']}/{cpcv['total_paths']}", "pbo": float(pbo["pbo"]),
            "boot_lower": float(boot["ci_lower"]), "boot_upper": float(boot["ci_upper"]),
            "dsr_p": float(dsr["p_value"]), "dsr_pass": bool(dsr["passed"]),
            "dsr_emax": float(dsr["expected_max_sharpe"])}


def _regime_sharpe(daily: pd.Series, rule_states: pd.Series, ppy: float = 365.0) -> dict:
    st = rule_states.copy(); st.index = pd.to_datetime(st.index)
    st = st.reindex(daily.index).ffill()
    out = {}
    for c, name in {0: "trending", 1: "choppy", 2: "stress"}.items():
        seg = daily[st == c].dropna()
        sd = seg.std(ddof=1)
        out[name] = float(seg.mean() / sd * np.sqrt(ppy)) if sd > 1e-12 else float("nan")
    return out


def main() -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
    book_scores_raw = _compute_books_parallel(fs)
    res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores_raw, **COMBINED_E2_BV26)

    log_panel = pd.DataFrame({s: fs.log_returns(s, 1) for s in DEFAULT_SYMBOLS})
    log_panel.index = pd.to_datetime(log_panel.index)
    simple_panel = np.exp(log_panel) - 1.0
    market = simple_panel.mean(axis=1).rename("MKT")          # EW market, daily simple
    rule_states = res.rule_states.copy(); rule_states.index = pd.to_datetime(rule_states.index)

    _daily_log = (res.daily_returns if res.daily_returns is not None else res.weekly_returns).copy()
    _daily_log.index = pd.to_datetime(_daily_log.index)
    daily_unhedged = np.exp(_daily_log) - 1.0                 # simple daily strategy returns

    beta = bh.causal_beta(daily_unhedged, market, window=90, min_obs=60, lag=1)
    daily_hedged = bh.apply_beta_hedge(daily_unhedged, market, beta)

    weekly_unhedged = _weekly_simple(daily_unhedged)
    weekly_hedged = _weekly_simple(daily_hedged)

    stats = {
        "config": "combined_e2_bv26", "return_convention": "simple", "n_assets": len(DEFAULT_SYMBOLS),
        "beta": {"mean": float(beta.dropna().mean()), "std": float(beta.dropna().std()),
                 "min": float(beta.dropna().min()), "max": float(beta.dropna().max())},
        "unhedged": {"gates": _gate_panel(weekly_unhedged),
                     "regime_sharpe": _regime_sharpe(daily_unhedged, rule_states)},
        "hedged": {"gates": _gate_panel(weekly_hedged),
                   "regime_sharpe": _regime_sharpe(daily_hedged, rule_states)},
    }
    (OUTDIR / "beta_hedge_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    _figure(beta, rule_states)
    _report(stats)
    store.close()
    log.info("Report -> %s", REPORT)


def _figure(beta: pd.Series, rule_states: pd.Series) -> None:
    b = beta.dropna()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(b.index, b.values, lw=0.8, color="#1A56DB")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title("Causal rolling market beta (90d, lagged)"); ax.set_ylabel("beta to MKT")
    fig.tight_layout(); fig.savefig(FIGDIR / "causal_beta.png", dpi=120); plt.close(fig)


def _report(stats: dict) -> None:
    u, h = stats["unhedged"], stats["hedged"]
    L = ["# PRISM — Causal Beta-Hedge Validation (Pass 3)\n"]
    L.append(f"Config `{stats['config']}`, {stats['n_assets']} assets, SIMPLE returns. Causal rolling "
             "market beta (90d window, 1-period lag).\n")
    L.append(f"> Causal β: mean {stats['beta']['mean']:.3f}, range [{stats['beta']['min']:.2f}, "
             f"{stats['beta']['max']:.2f}]. The hedge uses only past data; this is the tradeable test of the "
             "Pass-2 idealization. **Hedge trading cost is not modeled** (a short-market crypto hedge largely "
             "self-funds via received funding); full cost modeling is follow-up.\n")

    L.append("\n## Gate comparison — unhedged vs causally hedged\n")
    L.append("| gate | unhedged | hedged | target |")
    L.append("|---|---|---|---|")
    L.append(f"| Realized Sharpe (wk) | {u['gates']['sharpe']:.3f} | {h['gates']['sharpe']:.3f} | — |")
    L.append(f"| CPCV mean Sharpe | {u['gates']['cpcv_mean']:.3f} | {h['gates']['cpcv_mean']:.3f} | — |")
    L.append(f"| **CPCV path-Sharpe std** | {u['gates']['cpcv_std']:.3f} | {h['gates']['cpcv_std']:.3f} | lower is better |")
    L.append(f"| CPCV % positive | {u['gates']['cpcv_pos']} | {h['gates']['cpcv_pos']} | 15/15 |")
    L.append(f"| PBO | {u['gates']['pbo']:.3f} | {h['gates']['pbo']:.3f} | < 0.30 |")
    L.append(f"| **Bootstrap CI lower** | {u['gates']['boot_lower']:.3f} | {h['gates']['boot_lower']:.3f} | > 0.40 |")
    L.append(f"| **DSR p-value** | {u['gates']['dsr_p']:.3f} | {h['gates']['dsr_p']:.3f} | < 0.05 |")

    L.append("\n## Per-regime Sharpe (daily) — does the hedge remove the stress drag?\n")
    L.append("| regime | unhedged | hedged |")
    L.append("|---|---|---|")
    for r in ("trending", "choppy", "stress"):
        L.append(f"| {r} | {u['regime_sharpe'][r]:.2f} | {h['regime_sharpe'][r]:.2f} |")

    L.append("\n![causal beta](../../analysis/ic_dispersion/figures/causal_beta.png)")
    L.append("\n## Interpretation\n")
    L.append("_Filled by the researcher: did the causal hedge move bootstrap-lower / DSR (via a lower CPCV "
             "path-Sharpe std)? How much of the Pass-2 idealized benefit survived causality?_\n")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify gate function signatures**

Before running, confirm these exist as used (read the files if unsure): `run_cpcv(weekly, cost_per_period=...) -> dict` with keys `path_sharpes/positive_paths/total_paths/mean_sharpe/std_sharpe`; `compute_pbo(path_sharpes) -> {"pbo",...}`; `sharpe_bootstrap_ci(weekly, n_reps, block_length) -> {"ci_lower","ci_upper"}`; `deflated_sharpe_ratio(sr, n_trials, n_obs, sharpe_std, skewness, kurtosis) -> {"p_value","passed","expected_max_sharpe"}`. (All are used by `scripts/presentation/audit_repro.py` with these signatures.) If any differs, adapt the call minimally and note it.

- [ ] **Step 3: Run module tests + driver**

Run: `uv run pytest tests/test_beta_hedge.py -v` (PASS), then
`uv run python analysis/ic_dispersion/run_beta_hedge_validation.py` (few minutes — long Bash timeout).
Expected: writes `docs/research/ic_dispersion_pass3_report.md`, `analysis/ic_dispersion/beta_hedge_stats.json`, `figures/causal_beta.png`.

- [ ] **Step 4: Verify + report numbers**

Confirm the gate table and per-regime table populate with finite numbers. Report the key comparison:
unhedged vs hedged for CPCV path-Sharpe std, bootstrap-lower, DSR p, and stress Sharpe. Sanity: unhedged
should reproduce the known marginal gates (bootstrap-lower ~0.37, DSR fail); the causal β mean should be
small (~−0.05 to 0).

- [ ] **Step 5: Commit**

```bash
git add analysis/ic_dispersion/run_beta_hedge_validation.py docs/research/ic_dispersion_pass3_report.md
git commit -m "feat(validation): Pass-3 causal beta-hedge gate-revalidation driver and report"
```

---

## Self-Review (completed)

**Coverage:** causal β (lagged, no lookahead) → `causal_beta`; hedge overlay → `apply_beta_hedge`; the
decisive DSR test (CPCV path-Sharpe std on hedged returns) + bootstrap-lower + PBO + per-regime Sharpe →
driver `_gate_panel`/`_regime_sharpe`. WFCV-hedged is explicitly deferred (needs per-fold pipeline re-run);
noted in the plan header. **Placeholder:** the report's Interpretation is researcher narrative (filled in the
Pass-3 summary). **Type consistency:** `causal_beta`/`apply_beta_hedge` signatures match between tests and
driver; simple-returns conversion matches the Pass-1/2 drivers; gate functions called with the audit_repro
signatures.

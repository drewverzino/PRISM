# Autoresearch v4 Migration Design

**Date:** 2026-04-07  
**Branch:** `feat/v4-architecture`  
**Approach:** In-place swap (Approach A)  
**Spec reference:** `PRISM_v4_implementation_spec.md` Section 12 (Parameter Budget), Sections 4–5 (Books, Regime)

---

## Problem

All five autoresearch files evaluate the **v3 4-book architecture** (`TFLBook, TFSBook, CTLBook, CTSBook`). The live pipeline in `src/cli.py` is already wired to the **v4 3-book architecture** (`TFBook, CTBook, FCBook` + `blend_v4()` + `compute_net_forecast_v4()` + BOCPD + IC weighting). The harnesses and pipeline are misaligned — any v4 experiment is scored by v3 infrastructure, making the composite score meaningless.

Sessions 9+10 already produced the v3→v4 IS backtest comparison in the wiki. There is no need to maintain v3 as a comparison path within autoresearch.

---

## Scope

Five files, in-place replacement of all v3 references:

| File | Role | Change magnitude |
|------|------|-----------------|
| `autoresearch/evaluate.py` | Tier 1 immutable harness | Medium — book imports, IC horizons, PARAM_REGISTRY, PARAM_BUDGET |
| `autoresearch/evaluate_robustness.py` | Tier 2 immutable harness | Small — book imports, IC horizons, SHORT_ONLY_BOOKS removal |
| `autoresearch/_pipeline.py` | Shared pipeline runner | Large — full pipeline swap including blend_v4, BOCPD, IC weights |
| `autoresearch/evaluate_portfolio.py` | Tier 3 immutable harness | Medium — `_run_pipeline()` private copy updated to match `_pipeline.py` |
| `autoresearch/program.md` | Agent operating manual | Small — IC horizon table, Track 1/2 book targets |

`diagnose.py` is out of scope for this migration.

---

## Architecture: v3 → v4 Pipeline

```
v3:  TFLBook + TFSBook + CTLBook + CTSBook
       → blend(rule_states, hmm_posteriors)
         → columns: [tfl, tfs, ctl, cts, exposure_scalar]
           → compute_net_forecast(book_scores, regime_weights)
             → net_forecast

v4:  TFBook + CTBook + FCBook
       → blend_v4(rule_states, hmm_posteriors)
         → columns: [p_trending, p_choppy, p_stress, exposure_scalar]
           → compute_book_weights(fs, book_scores) → ic_book_weights {tf, ct, fc}
             → BOCPD.fit_predict(btc_log_returns) → pi_t
               → compute_net_forecast_v4(book_scores, blended_posterior,
                                         bocpd_pi_t, ic_book_weights)
                 → net_forecast
```

---

## File-by-File Change Specification

### 1. `evaluate.py` (Tier 1)

#### Imports
```python
# REMOVE
from src.signals.books.tfl import TFLBook
from src.signals.books.tfs import TFSBook
from src.signals.books.ctl import CTLBook
from src.signals.books.cts import CTSBook

# ADD
from src.signals.books.tf import TFBook
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
```

#### Constants

```python
# REMOVE
IC_HORIZON = 7  # default/fallback
BOOK_IC_HORIZONS = {"tfl": 7, "tfs": 3, "ctl": 7, "cts": 28}
PARAM_BUDGET = 15
SHORT_ONLY_BOOKS = {"tfs", "cts"}  # (in evaluate() body)

# ADD / REPLACE
BOOK_IC_HORIZONS = {"tf": 5, "ct": 21, "fc": 7}   # from spec Section 12
PARAM_BUDGET = 25                                    # spec Section 12 counts 28 total params
# SHORT_ONLY_BOOKS: dropped entirely — v4 books apply to all assets.
# BTC/ETH-only features (gex, options_cpv, dvol, iv_skew, vrp, cme_basis)
# return NaN for alts; IC weighting renormalizes over available features automatically.
```

#### PARAM_REGISTRY

Replace the v3 registry with the v4 parameter set (locked from spec/literature):

```python
PARAM_REGISTRY: dict[str, str] = {
    # TF book
    "tsmom_7d_window":          "TF TSMOM 7d momentum window (prior weight 2×)",
    "tsmom_21d_window":         "TF TSMOM 21d momentum window (prior weight 2×)",
    "tsmom_63d_window":         "TF TSMOM 63d momentum window (prior weight 2×)",
    "oi_momentum_window":       "TF OI momentum 14d window (prior weight 2×)",
    "xsmom_window":             "TF XS momentum 21d cross-sectional lookback",
    "btc_leadlag_window":       "TF BTC lead-lag 7d lookback",
    "tf_estimation_window":     "TF adaptive IC estimation window W=63d",
    "tf_ic_horizon":            "TF book IC horizon h=5d (fixed from theory)",
    # CT book
    "ct_mvrv_history":          "CT MVRV history window 504d (2-year cycle)",
    "ct_funding_window":        "CT funding trailing avg 14d",
    "ct_liquidation_window":    "CT liquidation cascade 7d",
    "ct_estimation_window":     "CT adaptive IC estimation window W=84d",
    "ct_ic_horizon":            "CT book IC horizon h=21d (fixed from theory)",
    # FC book
    "fc_funding_carry_window":  "FC funding carry 14d avg",
    "fc_persistence_window":    "FC funding persistence 21d",
    "fc_estimation_window":     "FC adaptive IC estimation window W=70d",
    "fc_ic_horizon":            "FC book IC horizon h=7d (fixed from theory)",
    # IC weighting (locked — never tune on backtest results)
    "lambda_within":            "JS shrinkage within-book λ=0.30",
    "lambda_cross":             "JS shrinkage cross-book λ=0.20",
    "feature_floor_delta":      "IC weight floor δ=0.05",
    # BOCPD (locked from theory)
    "bocpd_hazard_rate":        "BOCPD constant hazard 1/252 (1-year expected run)",
    "bocpd_pi_star":            "BOCPD alarm threshold π*=0.80",
    # Global
    "ts_standardization_window":"TS z-score normalization window 252d",
    "cusum_threshold":          "CUSUM symmetric filter threshold 0.05",
    "vol_target":               "Portfolio vol target σ=0.15",
}
```

#### `evaluate()` body — books dict

```python
# REMOVE
books = {
    "tfl": TFLBook(),
    "tfs": TFSBook(),
    "ctl": CTLBook(),
    "cts": CTSBook(),
}

# ADD
books = {
    "tf": TFBook(),
    "ct": CTBook(),
    "fc": FCBook(),
}
```

#### `evaluate()` body — validate loop

Remove the `SHORT_ONLY_BOOKS` branch. All books use the same `validate_forecast(scores, name)` call with the full symbol set (NaN handling is internal to IC weighting).

#### Output print block

```python
# REMOVE
for name in ["tfl", "tfs", "ctl", "cts"]:
    h = BOOK_IC_HORIZONS[name]
    print(f"{name}_ic ({h}d): {book_ics.get(name, 0.0):.6f}")

# ADD
for name in ["tf", "ct", "fc"]:
    h = BOOK_IC_HORIZONS[name]
    print(f"{name}_ic ({h}d): {book_ics.get(name, 0.0):.6f}")
```

---

### 2. `evaluate_robustness.py` (Tier 2)

#### Imports
Same swap as Section 1: `TFLBook/TFSBook/CTLBook/CTSBook` → `TFBook/CTBook/FCBook`.

#### Constants

```python
# REMOVE
SHORT_ONLY_BOOKS = {"tfs", "cts"}
IC_HORIZONS = [1, 3, 7, 14, 28]  # unchanged — still used for decay curve

# REMOVE (key names change)
# books dict: {"tfl": ..., "tfs": ..., "ctl": ..., "cts": ...}

# ADD
# books dict: {"tf": TFBook(), "ct": CTBook(), "fc": FCBook()}
# SHORT_ONLY_BOOKS: dropped
```

The IC decay computation (`_compute_ic_at_horizon`, `_compute_rolling_ic_stats`, `_compute_signal_turnover`) is **unchanged** — all book-name-agnostic.

#### Output print loop

```python
# REMOVE
for name in ("tfl", "tfs", "ctl", "cts"):

# ADD
for name in ("tf", "ct", "fc"):
```

---

### 3. `_pipeline.py` (Shared runner)

This is the largest change. The `run_backtest_pipeline()` function rebuilds the inner pipeline.

#### New imports

```python
# REMOVE
from src.signals.books.tfl import TFLBook
from src.signals.books.tfs import TFSBook
from src.signals.books.ctl import CTLBook
from src.signals.books.cts import CTSBook
from src.portfolio.combiner import compute_net_forecast

# ADD
from src.signals.books.tf import TFBook
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
from src.portfolio.combiner import compute_net_forecast_v4
from src.regime.bocpd import compute_bocpd          # function, not class
from src.signals.ic_weighting import compute_book_weights, compute_pooled_ic
```

#### Book computation block

```python
# REMOVE
if book_scores is None:
    book_scores = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }

# ADD
if book_scores is None:
    book_scores = {
        "tf": TFBook().compute(fs),
        "ct": CTBook().compute(fs),
        "fc": FCBook().compute(fs),
    }
```

#### CUSUM block

Unchanged — `symmetric_cusum_filter` on BTC log returns is still used. However, the CUSUM gating of CTL/CTS no longer applies (no CTL/CTS books in v4). Remove `cusum_events` from the `compute_net_forecast_v4` call signature — v4 does not gate books via CUSUM; BOCPD replaces that role.

#### Regime block

```python
# REMOVE
regime_weights_df = RegimeBlender().blend(
    rule_states, hmm_post.reindex(rule_states.index)
)
book_cols = ["tfl", "tfs", "ctl", "cts"]
_regime_book_weights = regime_weights_df[book_cols]
regime_labels = _regime_book_weights.idxmax(axis=1).rename("regime_label")

# ADD
blended_posterior = RegimeBlender().blend_v4(
    rule_states, hmm_post.reindex(rule_states.index)
)
# Dominant regime label: argmax of the three posterior columns
regime_labels = (
    blended_posterior[["p_trending", "p_choppy", "p_stress"]]
    .idxmax(axis=1)
    .str.replace("p_", "")   # "p_trending" → "trending"
    .rename("regime_label")
)
```

#### IC weights + BOCPD

```python
# ADD (between regime block and net forecast block)

# Per-book aggregate IC (Spearman, pooled across symbols at each book's h)
# compute_pooled_ic takes (scores_df, close_panel, horizon) → float
close_panel = fs.price_panel()
per_book_ic = {
    "tf": compute_pooled_ic(book_scores["tf"], close_panel, horizon=5),
    "ct": compute_pooled_ic(book_scores["ct"], close_panel, horizon=21),
    "fc": compute_pooled_ic(book_scores["fc"], close_panel, horizon=7),
}

# IC book weights: JS-shrunk cross-book weights from per-book IC
ic_book_weights = compute_book_weights(per_book_ic)

# BOCPD changepoint posterior — compute_bocpd() is a function, not a class
btc_returns = fs.log_returns("BTC", 1)
pi_t = compute_bocpd(btc_returns, hazard_lambda=1.0 / 252)
```

#### Net forecast block

```python
# REMOVE
net_forecast = compute_net_forecast(
    book_scores, regime_weights_df, cusum_events=cusum_events
)
conviction = compute_conviction(net_forecast, regime_weights_df, fs)

# ADD
net_forecast = compute_net_forecast_v4(
    book_scores,
    blended_posterior,
    bocpd_pi_t=pi_t,
    ic_book_weights=ic_book_weights,
)
conviction = compute_conviction(net_forecast, blended_posterior, fs)
```

#### Rebalance loop — exposure scalar

The exposure scalar column is present in both `regime_weights_df` (v3) and `blended_posterior` (v4) under the same key `"exposure_scalar"`. No change needed in the loop.

#### `PipelineResult` — field updates

`regime_weights_df` is renamed to `blended_posterior` in the dataclass for clarity, and `cusum_events` is replaced with `bocpd_pi_t`. `ic_book_weights` is added as a new diagnostic field:

```python
# In PipelineResult dataclass:
# REMOVE fields:
#   regime_weights_df: pd.DataFrame
#   cusum_events: pd.Index
# ADD fields:
#   blended_posterior: pd.DataFrame    # [p_trending, p_choppy, p_stress, exposure_scalar]
#   bocpd_pi_t: pd.Series             # changepoint posterior per daily bar
#   ic_book_weights: dict[str, float] # JS-shrunk cross-book weights {tf, ct, fc}
```

Note: `compute_conviction(net_forecast, blended_posterior, fs)` is compatible with the v4 blender output without changes — it only reads `blended_posterior["exposure_scalar"]`, which is present in both v3 and v4 blender outputs.

---

### 4. `evaluate_portfolio.py` (Tier 3)

The private `_run_pipeline()` in this file duplicates the logic from `_pipeline.py`. Apply the same book swap, `blend_v4`, BOCPD, and `compute_net_forecast_v4` changes as in Section 3.

Additionally, `check_veto_gates()` references `book_ics` keyed by book name. Update the caller to pass `{"tf": ic_tf, "ct": ic_ct, "fc": ic_fc}` — the veto logic itself (no negative ICs) is **unchanged**.

---

### 5. `program.md` (Agent manual)

#### Level 1 IC horizons table

```
# REMOVE
Book-specific IC horizons: {tfl: 7d, tfs: 3d, ctl: 7d, cts: 28d}

# ADD
Book-specific IC horizons: {tf: 5d, ct: 21d, fc: 7d}
```

#### Track 1 targets

```
# REMOVE
- TFL: TSMOM lookback blend, OI confirmation logic, breadth signal
- TFS: Funding rate decline detection, breadth deterioration sensitivity
- CTL: MVRV/NUPL cycle detection, liquidation cascade identification
- CTS: Google Trends FOMO detection, leverage crowding sensitivity

# ADD
- TF: TSMOM window blend (7/21/63d), OI momentum confirmation, XS momentum,
      BTC lead-lag, gex/options signal weighting
- CT: MVRV cycle detection, liquidation cascade timing, DVOL fear threshold,
      IV skew sensitivity, OI percentile window
- FC: Funding carry persistence, relative funding XS ranking,
      CME basis signal, VRP computation window
```

#### Track 2 orthogonality gate

Unchanged — `|rolling 63d IC corr| < 0.70` applies equally to v4 feature families.

---

## Parameter Budget Summary

Total parameters in registry: 25. Budget: 25. Autoresearch agent may add at most 0 net new parameters without human approval. This is intentional — the v4 architecture is fully specified; the agent's job is to tune existing components and test orthogonal signal expansions, not add architectural parameters.

---

## Validation

After implementation, the following must pass before any autoresearch session runs:

1. `uv run pytest tests/ -v` — all tests green (currently 67 passing)
2. `uv run python autoresearch/evaluate.py` — must exit without `BOOK_ERROR` flags
3. `uv run python autoresearch/evaluate_robustness.py` — must exit without `BOOK_ERROR` flags
4. `uv run python autoresearch/_pipeline.py` (if runnable standalone) — `PipelineResult` fields populated
5. `uv run python autoresearch/evaluate_portfolio.py` — must produce a `portfolio_score` > 0

---

## Out of Scope

- `diagnose.py` — excluded by user decision
- `autoresearch/notes/` — morning reports, understanding.md, checkpoint.md need human updates post-migration (not code)
- `results.tsv` / `results_detail.jsonl` — existing v3 rows remain; new v4 rows will have different book key names in output; no migration of historical data

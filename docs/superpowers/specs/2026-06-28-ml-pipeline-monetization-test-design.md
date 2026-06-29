# ML Forecast — Faithful Net-of-Cost Monetization Test + Vol-Scaled Target — Design

**Date:** 2026-06-28
**Status:** Approved design — pending implementation plan
**Author:** Drew + Claude (brainstorming session)
**Branch:** `claude/ml-pipeline-monetization-test`

## 1. Motivation

The daily-mode pooled ML harness ([[prism-daily-mode-pooled-ml-null]]) returned net Sharpe
≈ −7. A code audit found that number comes from a **simplified** monetization that diverges
from PRISM's production path in four ways:

1. **Target** (`target.py`) is a raw demeaned next-day *log* return — not risk-normalized, so
   the objective over-weights high-vol names (the documented rank-IC≠PnL / low-vol-tilt failure).
2. **Monetization** (`daily_harness/metrics.py::long_short_weights`/`book_pnl`) rebalances 100%
   to a signal-proportional book **every day** — no no-trade band, turnover ≈ 1.27/day; cost on
   that churn is what drives net Sharpe to −7. It cannot separate "over-trading" from "wrong
   direction."
3. **Optimization layer** is bypassed entirely — the harness never calls the production
   constructor `compute_target_weights` (vol-targeting 15% + conviction + Ledoit-Wolf
   correlation adjustment + caps).
4. **Idle cash** — no risk-free carry; production adds `idle_cash.add_idle_cash` (real FRED DFF).

This spec makes the test **faithful**: route the ML forecast through the real pipeline
monetization and compare apples-to-apples against the production books, and add a vol-scaled
target. The point is to learn **whether churn or signal direction is the killer** — not to
rescue a result. (Honest prior: gross IC is weak — linear 0.017, GBT gross negative — so
expectations are tempered; better monetization may not overcome a near-noise gross signal.)

## 2. Confirmed decisions

| # | Decision | Choice |
|---|----------|--------|
| D1 | Prediction → forecast mapping | Per date, **cross-sectional z-score → tanh** to [−1,+1] (mirrors the books' `z_score→tanh`; preserves conviction; bounded). |
| D2 | Comparison set | **Full matrix + books baseline:** {books} + {linear, gbt} × {raw target, vol-scaled target}, all monetized through the real pipeline + idle cash over the same OOS window. |
| D3 | Integration seam | Add a `net_forecast_override` parameter to `run_v4_pipeline`/`_run_daily_mode` (post-combiner). When `None`, bit-exact. |
| D4 | Target normalization vol | Causal **Parkinson 21d** (`fs.parkinson_vol_panel(21)`), matching the constructor's default vol estimator. |
| D5 | Idle cash | Downstream overlay `idle_cash.add_idle_cash(daily_weights, daily_returns, rf_series)` with `rf_series = fs.risk_free_rate()`, applied identically to ML and books. |
| D6 | Validation | Reuse the existing **5-fold purged/embargoed walk-forward** OOS prediction panels; run the pipeline over the OOS-covered window. |

## 3. Components

### 3.1 `net_forecast_override` (modify `src/portfolio/pipeline_v4.py`)
- New param `net_forecast_override: Optional[pd.DataFrame] = None` on `run_v4_pipeline`, threaded to `_run_daily_mode`.
- After `net_forecast = compute_net_forecast_v4(...)` (~line 1015): if provided, `net_forecast = net_forecast_override.reindex(index=dates, columns=symbols)`. **NaN handling (as implemented):** NaN forecasts are NOT filled — they flow through `eligible_panel = net_forecast.notna()` so per-date `eligible_t` drops NaN names and `forecasts_t` never carries NaN into the constructor (cleaner than a 0.0 fill; pre-OOS all-NaN rows ⇒ empty book = cash).
- **Eligibility:** when the override is set, **bypass book-IC curation** — eligibility = data-availability (sizing vol present) ∧ non-NaN forecast, gated by `min_active_assets`. Book-IC curation (`ic_curation_threshold`) is a book mechanism and must not gate the ML alpha.
- **Bit-exactness:** `net_forecast_override=None` leaves all paths unchanged. A golden regression test (weekly + daily) asserts identical NAV to pre-change.
- Conviction, vol-targeting, correlation, caps, CUSUM/no-trade-band gating, and costs are untouched — they run as in production.

### 3.2 Vol-scaled target (modify `src/signals/ml/target.py`)
```
vol_scaled_demeaned_forward_return(returns_panel, vol_panel, h=1):
    fwd = forward_returns(returns_panel, h)         # t+1..t+h, causal
    risk_adj = fwd / vol_panel                        # vol as-of-t (causal), per asset
    return risk_adj.sub(risk_adj.mean(axis=1), axis=0)  # cross-sectional demean
```
Winsorized train-only by the caller (as today). `vol_panel` = `fs.parkinson_vol_panel(21)` aligned to the returns index. Guard vol≤0 / NaN → NaN (no fill).

### 3.3 Target selector (modify `src/signals/ml/daily_harness/dataset.py` + `runner.py`)
- `build_pooled_dataset(library, returns_panel, h=1, target="demeaned", vol_panel=None)`: `target="vol_scaled"` requires `vol_panel` and uses `vol_scaled_demeaned_forward_return`; default unchanged (bit-exact).
- `run_daily_harness(..., target="demeaned")` passes through; when `"vol_scaled"`, supplies `fs.parkinson_vol_panel(21)`.

### 3.4 Pipeline-monetized evaluation (new `src/signals/ml/daily_harness/pipeline_eval.py`)
- `predictions_to_forecast(pred_panel) -> pd.DataFrame`: per-date cross-sectional z-score → `tanh`, in [−1,+1].
- `evaluate_via_pipeline(fs, symbols, pred_panel, **pipeline_kwargs) -> dict`:
  1. `forecast = predictions_to_forecast(pred_panel)`. The pipeline runs over the **full** `fs`
     window (it needs the pre-OOS history for its own vol/regime warm-up); the injected
     `forecast` is non-zero only on OOS-covered dates (NaN→0 elsewhere = neutral / cash).
  2. `result = run_v4_pipeline(fs, symbols, enable_daily_mode=True, net_forecast_override=forecast, ...)`.
  3. `econ = idle_cash.add_idle_cash(result.daily_weights, result.daily_returns, rf_series=fs.risk_free_rate())`.
  4. **Restrict `econ` and turnover to the OOS sub-window** `[first_oos_date, end]` before
     metrics, so the score reflects only the period the model actually traded.
  5. Metrics over that sub-window: net Sharpe (+ bootstrap CI), mean turnover (from
     `result.turnover_per_rebal`), CAGR, MaxDD (reuse `walk_forward` helpers), simple/total-economic basis.
- `evaluate_books_baseline(fs, symbols, oos_start, **kwargs) -> dict`: same `run_v4_pipeline`
  with **no override** over the full window + same idle-cash overlay, metrics restricted to the
  **same** `[oos_start, end]` sub-window → identical metric dict shape. Apples-to-apples.

### 3.5 Matrix runner (new `scripts/run_daily_harness_matrix.py`)
- For each {model ∈ linear,gbt} × {target ∈ demeaned,vol_scaled}: build OOS predictions (reusing `oos_predictions` with the chosen target) → `evaluate_via_pipeline`.
- Plus `evaluate_books_baseline` over the same OOS window.
- Emit a markdown table: rows = {books, 4 ML cells}; cols = net Sharpe (+CI), turnover, CAGR, MaxDD; plus a reference row with the naive-book ML numbers (−7). Write to `docs/research/2026-06-28-ml-monetization-matrix-results.md`.

## 4. Data flow

```
feature library ─▶ build_pooled_dataset(target) ─▶ oos_predictions (5-fold purged WF)
       │                                                   │ OOS pred panel (dates×assets)
       │                                                   ▼
       │                                   predictions_to_forecast (z→tanh, [-1,1])
       │                                                   ▼
       └──────────────▶ run_v4_pipeline(net_forecast_override=forecast)  ◀── books baseline (no override)
                                                           ▼  daily_returns + daily_weights
                                          idle_cash.add_idle_cash (rf = FRED DFF)
                                                           ▼
                                   net Sharpe / turnover / CAGR / MaxDD  ─▶ matrix table
```

## 5. Guardrails

- **Causality:** OOS predictions are WF-causal; `vol_panel` is as-of-t; forecast mapping is per-date; idle-cash rf is ffilled-causal.
- **Bit-exactness:** `net_forecast_override=None` and `target="demeaned"` reproduce current behavior (golden tests).
- **Apples-to-apples:** identical window, idle-cash, and cost model for ML and books.
- **Locked (project rules):** no template-weight or book-logic changes; holdout untouched; no live wiring.
- **Honesty:** report as a measurement with CIs; explicitly state whether the no-trade band rescues net (churn) or not (direction). Weak gross IC ⇒ temper expectations.

## 6. Non-goals (YAGNI)

- No blending of ML with the regime/book routing (override replaces the final forecast outright).
- No new ML features beyond the vol-scaled target.
- No holdout run; no production/live integration; no changes to the books or templates.
- No re-folding inside the pipeline (single OOS path per cell, reported with bootstrap CI).

## 7. Open questions / follow-ups

- The integrated run is a single OOS path per cell; bootstrap CI on daily returns is the
  uncertainty measure. A full nested re-fold through the pipeline is a heavier follow-up.
- If vol-scaled target materially changes gross IC, consider a small horizon sweep (h=1 only
  here) as a separate follow-up.

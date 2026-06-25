# IC / ICIR + Dispersion Diagnostics (Pass 1) — Design

**Date:** 2026-06-25
**Status:** Proposed (awaiting review)
**Author:** research session (Claude + Drew)

---

## 1. Context & problem statement

The 2026-06-24 audit (`docs/presentation/audit_interview_prep.md`) established the honest
post-remediation state of `combined_e2_bv26` on current data (n≈330 weekly):

- IS Sharpe **~0.85 arith / 0.70 geo** — *inside* the realistic 0.6–1.2 band. The mean is fine.
- **CPCV 15/15 positive ✅, PBO 0.25 ✅.**
- **Bootstrap lower bound 0.275 ❌, DSR p≈1.0 ❌, WFCV-10 1/3 ❌.**

All three failing gates fail for the **same** reason — *dispersion*, not a low mean:

- DSR: `E[max] = σ_SR·√(2 ln N) ≈ 0.571·3.32 ≈ 1.89 > 1.36` because the CPCV path-Sharpe
  **std is 0.571 against a mean of 1.358**. It is a variance-of-Sharpe problem.
- Bootstrap lower bound is dragged down by that same path dispersion.
- WFCV-10 fails on **one fold** (2024 = −0.09) while 2022/2023/2025 are positive.

**Therefore the objective is not "raise the Sharpe" but "localize and (later) compress the
cross-regime/cross-fold dispersion of returns."** This is the Information-Ratio-of-IC (**ICIR**,
= mean IC / std IC) lens, and it is Alexei Smirnov's own stated criterion *"coefficients
produced should be relatively consistent across time"* (Session 3, Level-3 models) expressed in
IC vocabulary.

We cannot intervene intelligently until we know **where** the dispersion lives — which book,
which regime, which fold, which assets. No clean decomposition exists on *remediated* data:
the one prior decomposition (`autoresearch/notes/diagnostic.md`) runs on stale pre-remediation
lookahead data, and it *conflicts* with the working hypothesis (it ranks TF the largest
contributor to mean Sharpe and CT a drag; the working note calls TF noise and FC the only
consistent book — those are different axes, never reconciled on clean data).

This spec covers **Pass 1**: a non-invasive diagnostic battery that localizes the dispersion
and produces a presentable report. **Pass 2** (a PCA factor model for factor-vs-idiosyncratic
attribution, à la Paleologo) is explicitly deferred (§9).

## 2. Objective & success criteria

Build a tested, reproducible diagnostic that **decisively answers six questions** and writes a
single report. "Done" = the driver runs end-to-end, tests pass, and the report answers:

1. **Per-book ICIR ranking** — which book carries a *consistent* edge vs a *high-mean-but-noisy* one.
2. **IC by regime** — where each book's edge lives across {trending, choppy, stress}; is TF
   trending-only (a dispersion source)? does CT have any consistent regime? is FC all-weather?
3. **IC by fold/year** — which book/regime drives the 2024 WFCV-10 negative fold.
4. **Path-Sharpe variance decomposition** — does regime composition *statistically explain* the
   0.571 CPCV path-Sharpe std (regress path Sharpe on regime mix, report R²)?
5. **Transfer coefficient** (`IR = IC·√BR·TC`) — is the edge being lost in *construction*
   (low TC → fix the constructor) or is the *signal* weak (high TC, low IR → fix the signal)?
6. **Alexei OLS battery** — R², coefficient stability across time, and residual diagnostics
   (normality, homoscedasticity, serial correlation) on the forecast→return relationship.

Plus per-asset IC consistency (informs the causal universe/pruning question) and a Paleologo-
flavored PnL decomposition (factor/idio split deferred to Pass 2; book/regime split in Pass 1).

**Acceptable honest outcome:** the battery may show the edge is marginal and the dispersion is
*idiosyncratic* (no clean factor lever). That is a decisive, valuable result, not a failure.

## 3. Non-goals / out of scope

- **No PCA factor model** (Pass 2). No factor-vs-idiosyncratic attribution, per-factor MCTR,
  idiosyncratic IC, or selection/sizing/timing decomposition in this pass.
- **No trading-code changes.** The diagnostic only *reads* `PipelineResult`; it does not modify
  the pipeline, constructor, or any book.
- **No parameter search / optimization.** This is diagnosis. It does not add to the DSR trial
  count and does not touch the holdout.
- **No automated `validate` gate wiring yet.** Built as a module + driver; standing-gate
  integration is a later decision once the report shape is validated.

## 4. Governing principles

- **Diagnostic, not causal.** Full-sample IC / regime / per-asset statistics are *descriptive* —
  they tell us where to look. **Any decision they motivate (pruning CT, selecting assets) MUST be
  re-validated causally**, or we re-introduce the exact universe-selection lookahead the audit
  caught (`pipeline_v4.py:699-701`). The report states this in bold.
- **Non-invasive.** Everything reads from `PipelineResult` (verified exposed, §6) plus one call
  to `generate_cpcv_splits()`.
- **Serial-correlation honest.** IC at horizon `h` sampled daily is `~h`-overlapping → all
  significance uses **Newey-West** t-stats, and the headline ICIR also reports a **non-overlapping**
  variant. (Alexei flags serial correlation explicitly; the existing `dump_stats.py` annualizes
  daily IC by √365, which overstates IR under overlap — the canonical module fixes this.)

## 5. The diagnostic battery (formulas)

### 5.1 Signal level — `src/validation/ic_diagnostics.py`

Cross-sectional IC at date `t`, horizon `h`: `IC_t = spearman_i(score_{t,i}, r_{t→t+h, i})`,
with `r` the forward log return `returns.rolling(h).sum().shift(-h)` (no overlap with the signal
at `t`). Book horizons are locked: **TF h=14, CT h=21, FC h=7** (`autoresearch/evaluate.py:59`).

- **ICIR** (per book): on the daily IC series `{IC_t}`:
  - `mean_ic`, `std_ic`, `hit_rate = mean(IC_t > 0)`
  - `ICIR_overlap = mean_ic / std_ic` with **NW(h) t-stat** for significance
  - `ICIR_ann = (mean_ic / std_ic) · √(365/h)` computed on a **non-overlapping** IC series
    (sample every `h` days) — the honest annualized consistency number
  - `IC_decay` at horizons {1,3,7,14,28} (reuse `_compute_ic_at_horizon`)
- **IC by regime**: partition `{IC_t}` by `rule_states ∈ {0=trending,1=choppy,2=stress}`; report
  `mean_ic, std_ic, ICIR, NW-t, hit_rate, n` per (book, regime). *This is the dispersion localizer.*
- **IC by period**: same stats grouped by calendar year (2022–2025).
- **Per-asset IC consistency**: per asset, rolling-window IC → `mean, std, ICIR`. Descriptive only.

### 5.2 Portfolio level — `src/validation/dispersion.py`

- **Transfer coefficient (Grinold–Kahn fundamental law; discussed in Paleologo).**
  `IR_theoretical = IC · √BR`, `TC = IR_realized / IR_theoretical`, with `IR_realized` the
  annualized active Sharpe and `BR` the breadth. Breadth is **stated explicitly with a
  correlation haircut**: `BR = N_eff · f`, `N_eff = N / (1 + (N−1)·ρ̄)`, `f` = rebalances/yr.
  Reported across a small grid of `ρ̄` so the reader sees the sensitivity; treated as an
  **order-of-magnitude** signal-vs-construction diagnostic, not a precise number. (Generalized
  Clarke–de Silva–Thorley TC is noted as a Pass-2 refinement.)
- **Risk contributions (MCTR).** With `Σ` the Ledoit-Wolf covariance (reconstructed from the
  daily returns panel exactly as `constructor.ledoit_wolf_correlation_adjust` does) and `w` the
  per-date weights: `σ_p = √(wᵀΣw)`, marginal `MCR_i = (Σw)_i/σ_p`, component
  `CTR_i = w_i·MCR_i`, percent `PCTR_i = CTR_i/σ_p`. **Euler identity `Σ_i CTR_i = σ_p`** is a
  unit test. Aggregate by book and by regime.
- **Path-Sharpe variance decomposition.** Recover the 15 CPCV test-block date ranges via
  `generate_cpcv_splits(len(weekly_returns), 6, 2, purge=1, embargo=2)` → map indices to dates →
  compute each path's regime share `(s_trend, s_chop, s_stress)` from `rule_states`. Regress
  `path_sharpe ~ regime_shares` (no-intercept, shares sum to 1); report **R²** and coefficients.
  High R² ⇒ the path dispersion (std 0.571) is regime-driven — confirming the mechanism.
- **PnL decomposition (Alexei battery + Paleologo book/regime split).** From `daily_returns`,
  `daily_weights`: win rate, avg win / avg loss, profit factor, annualized turnover
  `mean(Σ_i|Δw_i|)·f`, implied holding period `1/turnover`. **PnL by book** via linear
  forecast-share attribution (per-book contribution to `net_forecast` from
  `combiner.compute_net_forecast_v4`), with leave-one-out (`book_scores_override` zeroing one
  book, 3 reruns) as an optional cross-check. **PnL by regime** via grouping daily returns on
  `rule_states`.
- **Forecast→return OLS battery (Alexei "can your data be used in OLS?").** Pooled OLS of
  forward returns on `net_forecast` over `(date, asset)`: **R²**, slope β, NW-robust t-stat;
  **rolling β** (1-yr window) for coefficient-stability-across-time; residual **Jarque–Bera**
  (normality), **Breusch–Pagan** (homoscedasticity), **Ljung–Box / Durbin–Watson** (serial
  correlation). All via `statsmodels`.

## 6. Interfaces consumed (verified)

All from `PipelineResult` (`src/portfolio/pipeline_v4.py:74-97`, `run_v4_pipeline:100-135`):

| Need | Source | Verified |
|---|---|---|
| Per-book scores TF/CT/FC | `PipelineResult.book_scores: dict[str,DataFrame]` | ✅ exposed |
| Net forecast | `PipelineResult.net_forecast: DataFrame` | ✅ |
| Per-asset weights over time | `PipelineResult.daily_weights: DataFrame` | ✅ (daily mode) |
| Daily / weekly returns | `PipelineResult.daily_returns / weekly_returns` | ✅ |
| Regime labels | `PipelineResult.rule_states: Series` (Int64 0/1/2) | ✅ |
| Blended posterior | `PipelineResult.blended_posterior: DataFrame` | ✅ |
| Trading universe | `PipelineResult.trading_symbols: list[str]` | ✅ |
| CPCV path Sharpes | `run_cpcv(...)["path_sharpes"]` (15 floats) | ✅ |
| CPCV per-path test dates | `generate_cpcv_splits(...)` → index→date map | ⚠️ derive (one call) |
| Ledoit-Wolf covariance | reconstruct from daily returns (constructor logic) | ⚠️ recompute |

No pipeline modification required.

## 7. Module design, reuse & dedupe

- **`src/validation/ic_diagnostics.py`** (new) — canonical home for `cross_sectional_ic`,
  `nw_tstat`, `forward_returns` (**promoted** from `scripts/presentation/dump_stats.py:61-87`;
  `dump_stats.py` re-imports them so there is one implementation), plus `icir`, `ic_by_regime`,
  `ic_by_period`, `ic_decay`, `per_asset_ic`, and a `book_ic_battery` orchestrator.
- **`src/validation/dispersion.py`** (new) — `transfer_coefficient`, `risk_contributions`
  (+ book/regime aggregation), `path_sharpe_regime_decomp`, `pnl_decomposition`,
  `forecast_return_regression`.
- **`analysis/ic_dispersion/run_diagnostics.py`** (new) — driver: build `FeatureStore`, run
  `run_v4_pipeline` at the `combined_e2_bv26` defaults, call both modules, render
  `docs/research/ic_dispersion_report.md` + figures (`analysis/ic_dispersion/figures/`) + a
  `stats.json` dump.
- Reuse `_compute_ic_at_horizon` / `_compute_rolling_ic_stats` (`evaluate_robustness.py:102,144`)
  for decay and rolling stats.

## 8. Tests

- **`tests/test_ic_diagnostics.py`** — synthetic panels with *known* IC (scores = future return
  + calibrated noise ⇒ IC≈target); ICIR with known mean/std; regime partition is exhaustive and
  disjoint; NW t-stat matches `statsmodels` reference; non-overlapping ICIR_ann scaling correct.
  Property tests (hypothesis): IC ∈ [−1,1]; ICIR scale-invariant under score affine transforms.
- **`tests/test_dispersion.py`** — **Euler identity `Σ CTR_i = σ_p`** to 1e-10; transfer
  coefficient recovers a known TC from constructed IC/BR/IR; Breusch–Pagan fires on constructed
  heteroscedastic residuals and not on homoscedastic; Jarque–Bera fires on non-normal; pooled OLS
  recovers a known β; path-Sharpe regression recovers a known regime→Sharpe relationship.

## 9. Pass-2 boundary (the deferred Paleologo factor layer)

Pass 1 functions are designed so Pass 2 slots in without rework:

- `forecast_return_regression` and the PnL/IC functions accept an **optional `factor_returns`
  argument** (None in Pass 1). When Pass 2 adds `src/validation/factor_model.py` (PCA on the
  18-asset daily return panel: PC1≈crypto-market, PC2..k≈style), these functions gain
  factor-vs-idiosyncratic splits, idiosyncratic IC (residualized scores), per-factor MCTR, and
  factor/idio PnL + selection/sizing/timing — **without changing their Pass-1 signatures.**
- Pass 2 tests the hypothesis that the regime dispersion is *factor-exposure* driven (a
  time-varying market beta that averages to the ~−0.08 a prior full-period decomposition found,
  but swings sign across regimes). If conditional betas are small, Pass 2 concludes the
  dispersion is idiosyncratic — cheaply and decisively.

## 10. Deliverable — report structure

`docs/research/ic_dispersion_report.md`, generated, with: an executive summary that answers
*"where is the dispersion"* in three sentences; one section per question (§2.1–§2.6) with tables
and figures (per-book ICIR bars; IC-by-regime heatmap; IC-by-year lines; path-Sharpe vs
regime-share scatter with R²; transfer-coefficient table; rolling-β and residual-diagnostic
plots); and a closing "**implied next intervention**" that names the single most promising,
*causally testable* lever the evidence supports — or states honestly that none is clean.

## 11. References

- Audit: `docs/presentation/audit_interview_prep.md`. Prior (stale) decomposition:
  `autoresearch/notes/diagnostic.md`.
- Grinold & Kahn, *Active Portfolio Management* — fundamental law `IR = IC·√BR·TC`.
- Paleologo, *Advanced Portfolio Management* (2021) & *The Elements of Quantitative Investing*
  (2025) — factor/idiosyncratic risk decomposition, MCTR, attribution (Pass 2 spine).
- Smirnov, *Fundamentals of Alpha Research* — Sessions 2–4 (point-in-time, PnL decomposition,
  OLS assumption battery, the complexity ladder, residualization).
- Carver, *Systematic Trading*; Ilmanen, *Expected Returns* — diversification/risk-scaling and
  cross-regime premium harvesting (motivation for the dispersion framing).

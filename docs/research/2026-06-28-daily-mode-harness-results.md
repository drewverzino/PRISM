# Daily-Mode Pooled Feature Harness — First Honest Measurement

**Date:** 2026-06-28
**Status:** In-sample / OOS via purged walk-forward. **Holdout NOT touched** (Rule 7).
**Spec:** `docs/superpowers/specs/2026-06-28-daily-mode-feature-library-design.md`
**Plan:** `docs/superpowers/plans/2026-06-28-daily-mode-feature-library.md`

This is a **measurement**, not a strategy proposal (per the ML pivot — measurement, not
rescue). The deliverable (a causal, net-of-cost-honest daily feature library + harness)
works and returns a clean, trustworthy answer.

---

## Setup

- **Universe:** 18 assets (`config.DEFAULT_SYMBOLS`).
- **Window:** 2020-09-01 → 2026-06-26 (perp-metrics start). Covers the 2021 bull, the
  **2022 bear (BTC −77%)**, and the 2023–25 recovery — good regime coverage.
- **Target:** cross-sectionally **demeaned next-day log return** (h=1), causally winsorized.
- **Features:** 82 daily recipes — the new intraday-from-5m families (realized
  skew/kurtosis/jump/semivariance, intraday path, microstructure, flow, session, perp
  positioning) + short-horizon (1/2/3/5d) momentum/reversal/funding/OI + cross-asset
  BTC beta/corr. Intraday cache: 44,042 (symbol, date) rows.
- **Pooled obs:** 37,820 (date, asset) rows (~2,100 trading days × ~18 assets).
- **Eval:** 5-fold **purged, embargoed expanding walk-forward** (OOS). Scalers/winsor fit
  train-only. Predictions are out-of-sample.
- **Net-of-cost basis:** PRISM canonical `DEFAULT_COST_BPS` (round-trip bps applied to
  one-way turnover `Σ|Δw|`), identical to `compute_tiered_cost` — so these numbers are
  comparable to the pipeline's net-of-cost results.
- **PnL aggregation:** simple-return basis `Σ wᵢ·(exp(ℓᵢ)−1)` per the project returns
  convention (the per-asset panel is log; PnL is aggregated on the simple basis). Rank-IC
  and the prediction target stay on log returns (rank-IC is monotone-invariant).

## Results

| Model | gross rank-IC | IC IR (daily) | gross Sharpe | **net Sharpe** | net 95% CI | mean daily turnover |
|-------|--------------:|--------------:|-------------:|---------------:|-----------:|--------------------:|
| Linear (Ridge) | 0.0172 | 0.064 | 0.418 | **−7.08** | [−8.15, −6.12] | 1.27 |
| GBT (HistGB)   | 0.0090 | 0.033 | −0.832 | **−6.66** | [−6.74, −4.40] | 1.41 |

(All annualized on the 365-day crypto clock.)

## Interpretation — backtest checklist (Rule 3)

1. **Lookahead — PASS (with one caveat).** Causal recipes (`ts_standardize` lags the
   normalization baseline; truncation-invariance gate passes for the 18 price/funding/OI
   recipes), purged + embargoed CV, train-only winsorization, OOS predictions only.
   *Caveat:* the causal unit-gate is **vacuous for the 64 intraday recipes** (the synthetic
   test fixture has no intraday lake). Structurally low risk — intraday recipes slice a
   fixed precomputed parquet by date and reuse the same gated standardizers — but it is not
   unit-proven. (Top follow-up: seed a synthetic intraday lake in the fixture.)
2. **Survivorship — PARTIAL (known PRISM caveat).** The 18-asset universe was selected by
   prior end-of-sample IC screening (flagged in the 2026-06-24 audit). This is the fixed
   standard universe; it is not re-curated here.
3. **Overfitting red flags — NONE in the "too good" direction.** The opposite: gross IC is
   **weak** (0.01–0.017), and GBT is **worse** than linear (negative gross Sharpe, lower
   IC) — no nonlinear/interaction lift, i.e. GBT fit noise. Nothing looks suspiciously good.
4. **Cost realism — PASS (if anything optimistic).** Net-of-cost is the headline, on the
   canonical cost basis. Funding carry on the short legs is **not** separately charged, so
   the true net would be marginally worse, not better.
5. **Sample size — marginal gross signal.** ~2,100 independent days. Daily IC IR ≈ 0.06 ⇒
   annualized ICIR ≈ 1.0 — at the edge of detectability; the gross signal is not clearly
   distinguishable from noise. The net Sharpe CI excludes zero but is deeply negative.
6. **Regime coverage — GOOD** (bull / bear / recovery all present).

## Conclusion

**The daily pooled model has no net-of-cost edge.** Net Sharpe ≈ **−7**, driven by
**~125–140%/day turnover** against a weak gross signal (rank-IC ~0.01–0.017). A daily-
rebalanced cross-sectional book churns its entire gross exposure roughly every day; even
the modest positive gross Sharpe of the linear model (0.42) is annihilated by cost. GBT
adds nothing (negative gross), arguing the ceiling is **signal/data, not model capacity**.

This is consistent with — and, because the daily horizon amplifies turnover, stronger
than — every prior PRISM ML result (net-of-cost NULL). The new intraday features did not
change that verdict at the portfolio level.

## What this does and does not measure

- It is the **naive-daily-rebalance** case: an upper bound on turnover / lower bound on
  net. Turnover control (no-trade bands, signal smoothing, longer holding, cost-aware
  sizing) is the obvious next lever — **but** prior PRISM work found turnover control made
  things *worse* at the weekly horizon (the problem was signal direction, not churn), so it
  is not a clear rescue here either. Worth one controlled test, not optimism.
- A **per-family gross-IC ablation** (intraday-only vs short-horizon-only vs cross-asset)
  would isolate whether the *intraday* features carry any standalone gross IC. Useful for
  the research record, but it will not overturn the net-of-cost reality at this turnover.

## Known issues / follow-ups (from this run)

- **Data hygiene (FIXED):** 21 zero-OI cells produced `log(0)` in the `oi_chg_*d` recipes
  (→ −inf, absorbed to NaN, but a RuntimeWarning). Now guarded (`oi.where(oi > 0)`);
  harness output is pristine. Did not affect the conclusion.
- Causal unit-gate vacuity for intraday recipes (see check 1) — **top follow-up:** seed a
  synthetic intraday lake in the test fixture so the causal gate bites on the 64 intraday
  recipes.
- `perp_basis`-derived inputs end 2026-05-31 (not in this feature set; noted for any
  future basis recipe).

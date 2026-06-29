# Faithful Net-of-Cost Matrix — ML Forecast Through the Real Pipeline vs Books

**Date:** 2026-06-28
**Status:** OOS (5-fold purged walk-forward predictions → real pipeline). Single path per cell + bootstrap CI. **Holdout untouched** (Rule 7).
**Spec:** `docs/superpowers/specs/2026-06-28-ml-pipeline-monetization-test-design.md`
**Branch:** `claude/ml-pipeline-monetization-test`

## Why this run

The naive daily harness reported net Sharpe ≈ −7 from a simplified monetization (signal-proportional, daily full rebalance, no vol-targeting, no idle cash). This run routes the **same OOS ML forecast** through PRISM's **real** pipeline — vol-targeting + Ledoit-Wolf correlation + caps + CUSUM/no-trade-band gating + canonical costs + idle-cash yield — and compares apples-to-apples against the production books over the **same OOS window**. Two targets are tested: the original demeaned next-day return and a vol-scaled (risk-adjusted) variant.

## Results (2020-09 → 2026-06, 18 assets, OOS window ~1,771 days)

| config | net Sharpe | net 95% CI | mean turnover (per-rebal) | CAGR | MaxDD |
|---|--:|--:|--:|--:|--:|
| **books (baseline)** | **0.554** | [−0.34, 1.40] | 0.547 | 10.3% | −26.4% |
| linear / demeaned | −1.151 | [−2.04, −0.25] | 1.642 | −26.2% | −80.1% |
| gbt / demeaned | −1.318 | [−2.20, −0.46] | 1.154 | −25.6% | −82.8% |
| linear / vol_scaled | −0.658 | [−1.58, 0.26] | 1.611 | −17.0% | −61.2% |
| gbt / vol_scaled | −0.841 | [−1.75, 0.01] | 1.286 | −17.7% | −65.7% |

All ML cells: OOS prediction → cross-sectional z-score→tanh → `net_forecast_override` → real pipeline + idle cash. Net Sharpe on the 365-day clock, total-economic basis.

## What we learned (the churn-vs-direction question)

1. **Churn was a large part of the −7.** Faithful monetization lifted the linear/demeaned ML cell from **−7.08 (naive) to −1.15** — the no-trade-band gating + vol-targeting cut most of the catastrophic cost bleed. So the naive harness's −7 was substantially a *monetization artifact*, as suspected.

2. **But direction is also wrong — the signal is not rescued.** Even properly monetized, **every ML cell is net-negative** (−0.66 to −1.32) and **loses decisively to the books (+0.554)** over the same window. Lower turnover did not produce positive net return; the cross-sectional signal itself does not carry net-of-cost edge. This is the same verdict as every prior PRISM ML effort: rank-IC ≠ PnL; the books win net-of-cost.

3. **The vol-scaled target helped, materially but not enough.** Risk-normalizing the target improved both models (linear −1.15→−0.66; gbt −1.32→−0.84) and roughly halved the drawdowns — confirming the rank-IC≠PnL / low-vol-tilt critique had real substance. The vol-scaled CIs reach ≈0 at the upper bound ([−1.58, 0.26] and [−1.75, 0.01]), i.e. **not distinguishable from break-even**, but still centered negative and clearly below the books.

4. **GBT < linear** in every pairing (more negative net Sharpe), again arguing the ceiling is **signal/data, not model capacity**.

## Backtest checklist (Rule 3/4)

1. **Lookahead — PASS.** OOS predictions are 5-fold purged/embargoed walk-forward; the `net_forecast_override` path is causal (per-date forecast, as-of-t vol for the target); `net_forecast_override=None` is bit-exact (golden tests pass). Same `predictions_to_forecast` mapping for all cells.
2. **Cost realism — PASS (and now faithful).** Real pipeline costs (canonical `DEFAULT_COST_BPS`) + idle-cash yield (FRED DFF) applied identically to ML and books.
3. **Overfitting red flags — none in the "too good" direction.** Everything is weak-to-negative; nothing suspiciously good.
4. **Sample size — single OOS path per cell.** Report the bootstrap CIs (above), not point estimates. The books CI [−0.34, 1.40] is wide — even the +0.55 baseline is not strongly separated from zero on this window, so read the ML-vs-books gap as the signal, not the absolute levels.
5. **Regime coverage — GOOD** (2021 bull, 2022 bear, 2023–25 recovery).
6. **Apples-to-apples — YES.** Identical window, monetization, costs, and idle-cash for ML and books; books restricted to the same OOS sub-window.

## Conclusion

**Faithful monetization fixed the *measurement* but not the *signal*.** Churn explained the bulk of the −7→−1 improvement, so the naive harness overstated the loss — but even with vol-targeting, the no-trade band, idle cash, and a vol-scaled target, the pooled daily ML forecast is **net-negative and loses to the books** (+0.55) over the same OOS window. The vol-scaled target is the one genuine improvement (≈+0.5 Sharpe vs the raw target, halved drawdown) and is worth keeping as the harness default, but it does not flip the sign. **Verdict: not rescued — consistent with all prior PRISM ML results (net-of-cost NULL); ship the books.**

## Notes / caveats

- Pipeline turnover is **per-rebalance** (Σ|Δw| at gated rebalances), not per-day — not directly comparable to the naive harness's 1.27/day. The net Sharpe (−7→−1) is the apples-to-apples churn-impact measure.
- The `RegimeHMM sanity FAIL … retaining previous model` log lines are normal pipeline behavior (graceful HMM-refit fallback), not introduced here.
- Single OOS path per cell; a nested re-fold through the pipeline is a heavier follow-up. The bootstrap CI is the uncertainty measure.

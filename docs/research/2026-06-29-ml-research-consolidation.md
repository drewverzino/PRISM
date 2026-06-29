# ML Research Consolidation — daily pooled ML vs the books (2026-06-29)

Single consolidated record of the daily-pooled-ML investigation (branch
`claude/ml-pipeline-monetization-test`). Detailed logs: `2026-06-29-overnight-ml-program.md`
(per-experiment running log) and `2026-06-29-afml-techniques-results.md` (AFML/de-Prado).
All numbers: $25K retail scale, cvx sizer, empirical cost model, idle-cash overlay, nested
walk-forward OOS (1764 days from 2021-08-28). Holdout UNTOUCHED.

## Question
Can a daily, single-pooled-asset ML signal (next-day cross-sectional return) match or beat the
production "books" strategy net-of-cost — and can it be made to do so by being smart about
feature creation, selection, model, target, and sizing/holding?

## The numbers that matter (honest, like-for-like)

| config | pooled net Sharpe | BTC-up | BTC-down | folds positive | character |
|---|--:|--:|--:|--:|---|
| **books (production)** | **0.742** | ~0.85–1.01 | **+0.34–0.60** | **4/5** | **all-weather, robust** |
| ML sleeve (best config) | 0.642 | ~1.46 | **−0.55** | 3/5 | fair-weather (momentum crash) |
| books + ML blend (inv-vol) | ~1.1 | ~1.9 | ~−0.1 to −0.3 | 3/5 | fair-weather (books carry bear) |

"Best ML config" = regime-augmented features + per-fold ICIR feature filter + ridge, monetized
through the real pipeline. It was the product of the whole sweep below.

## What was tried (ground-up) and the verdict at each stage

- **Data** — audited the rich existing pool (OHLCV, funding, OI, liq, L/S, MVRV/NUPL, DVOL, VIX,
  DXY, credit spread, 5m intraday lake). No new external data added (options/IV deferred — needs keys).
- **Feature selection** — per-fold ICIR top-K filter was the single biggest win (un-filtered 0.264
  → filtered 0.642). MDA (Ch.8) diagnostic: the signal is **diffuse** (no small feature set carries
  it; explains why sparsity hurt) and the fold-consistent carriers are **intraday microstructure +
  funding** under regime conditioning.
- **Model selection** — ridge > gbt (0.41) > elastic-net (0.30). Simpler wins; model class is not the lever.
- **Target** — vol-scaled demeaned forward return > demeaned > triple-barrier (NULL, clean+fair re-run).
- **Model design** — meta-labeling (Ch.3/10): weak, real (AUC 0.54 > placebo 0.516) but NOT robust.
- **Sizing / optimization** — dynamic/regime blend weighting: NULL (loses to placebos; fixed inv-vol
  wins). Crash-gating the momentum sleeve (E10): the crash IS predictable (E10a) but NOT tradeable —
  forecast-gate blocked by the no-trade band (E10b); overlay-gate gain was a cost mirage (E10d, gates
  whipsaw ~20×/yr); crash signal in the cost-aware cvx optimizer has **no timing skill** (E10e — loses
  to a 4-draw placebo distribution, and doesn't even fix the down-market).
- **Adversarial lookahead audit** — meta-labeling / dynamic-blend / MDA causally clean; fixed one real
  leak (C-1 triple-barrier embargo) + a latent guard (H-1). The leak had *inflated* the (already-null)
  triple-barrier result, so fixing it strengthened the null.

## Verdict

**Net of realistic cost, the ML does not beat or robustly improve the books, and cannot be
crash-managed into doing so.** The ML has *real fair-weather alpha* (BTC-up ~1.46) but is a
cross-sectional momentum strategy that crashes in BTC downtrends, and that crash survives every
cost-honest fix. The de-Prado / AFML toolkit did not move the result — four independent diagnostics
(diffuse signal, model-invariance, target-invariance, crash-untradeability) point to an
**information/data ceiling, not a technique gap.**

The robust, deployable artifact is the **books alone**: all-weather (positive in both BTC regimes),
4/5 folds positive, no fragile dependence on a single sub-period.

## On "highest Sharpe" (decision guidance)

By **pooled** Sharpe: blend (~1.1) > books (0.742) > ML-standalone (0.642).
By **robust** Sharpe (fold-consistent + both-regime + net-of-cost): **books first**; the blend and
ML are fair-weather (3/5 folds, ML crashes in bear). The **ML standalone underperforms the books**
on every measure. The blend's pooled edge is real *diversification* but it depends on the books and
is concentrated in the 2023–2026 up-trend — a sophisticated audience that runs the per-fold/regime
decomposition (as done here) will find it fair-weather.

**Recommendation:** lead with the books (the defensible, all-weather alpha); present the ML/blend as
a *research extension / diversifying overlay* with the honest fair-weather caveat — not as the lead.
The only lever that could change this is **new information (options/IV)**; everything extractable
from the current data has been exhausted.

## Deliverables (all on the branch, merged to local master)
- Harness: `src/signals/ml/daily_harness/` (meta_label, triple_barrier, dynamic_blend, mda,
  nested_wf, pipeline_eval, regime_features, …) + `src/signals/ml/feature_pool/`,
  `src/signals/ml/target.py`. Pipeline seams: `net_forecast_override`, `crash_exposure_override`
  (both bit-exact when unused; 38 pipeline tests pass).
- Experiment runners: `scripts/exp_*.py` (E2–E10). Research docs: the three `2026-06-29-*` files.
- Tests: 21 hermetic ML-harness tests green; golden/pipeline regression intact.

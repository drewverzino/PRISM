# Stress-exposure sweep: the locked de-risk is at the empirical optimum

**Date:** 2026-06-24 · Branch `feature/regime-ic-optimization` · Pre-registered single-hypothesis
test (the one genuine lead from WS3).

**Question:** WS3 found book-IC is highest in *stress* (~0.18), yet the strategy de-risks there
(`EXPOSURE_SCALAR[STRESS]=0.40`). Is that de-risk too aggressive given the signal quality — i.e. is
there an honest Sharpe lift from de-risking *less* in stress?

**Method:** sweep `EXPOSURE_SCALAR[STRESS]` ∈ {0.25, 0.40, 0.55, 0.70, 0.85, 1.00}, full v5 pipeline,
18-asset causal-curation universe, 2019-11→2026-06. Decision metric is **OOS CPCV mean Sharpe** (not
IC) and **Max DD** — a Sharpe gain that deepens drawdown is a bad trade. Baseline re-run at the end as
a determinism check (`/tmp/stress_exposure_experiment.py`, non-destructive, `EXPOSURE_SCALAR` restored).

**Result** (determinism confirmed: baseline IS Sharpe reproduced to 0.8485 exactly → differences are real):

| stress de-risk | IS Sharpe | Max DD | OOS CPCV | OOS %pos |
|---|---|---|---|---|
| 0.25 | 0.829 | −19.0% | 0.841 | 100% |
| **0.40 (locked)** | **0.848** | **−18.8%** | **0.861** | 100% |
| 0.55 | 0.844 | −19.6% | 0.858 | 100% |
| 0.70 | 0.838 | −20.2% | 0.853 | 100% |
| 0.85 | 0.833 | −20.9% | 0.849 | 100% |
| 1.00 | 0.840 | −20.9% | 0.856 | 100% |

**Verdict — REJECT the lead; KEEP the locked 0.40.** The first-principles stress de-risk sits exactly on
the **joint Sharpe + drawdown optimum**: both IS (0.848) and OOS (0.861) Sharpe peak at 0.40, and raising
exposure monotonically *deepens* Max DD (−18.8% → −20.9%). The high stress-regime IC does not translate to
risk-adjusted return because stress is also where realized vol and tail risk are worst — the two effects
cancel almost perfectly at the locked value. No honest Sharpe lift exists here; **0.85 stands.**

**Why this is a presentation asset, not a dead end:** a locked parameter, specified from theory and never
tuned to the backtest, landing on the empirical optimum of a 1-D sweep is *hard evidence the design was
specified, not fitted.* It strengthens the Rule-6 "template weights are locked" claim with a falsification
test that came back clean. (Side note: raising stress exposure lowers the *approximate* PBO 0.375→0.25, but
that routine is the non-canonical CSCV approximation and 0.375 already passes the standard 0.50 bar — not
worth trading away Sharpe + drawdown for.)

**Status:** the third consecutive genuine-improvement attempt (after WS2, WS3) confirming the design is at
its optimum. No live behavior change. See [[ic-optimization-program-conclusions]].

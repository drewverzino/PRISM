# Implementation Session 14 — Autoresearch v4 Migration
**Type:** experiments  **Updated:** 2026-04-07  
**Tags:** #session #v4 #autoresearch #migration #infrastructure

## Summary

Infrastructure session: migrated all autoresearch evaluation harnesses from the v3 4-book
architecture to the v4 3-book architecture. No experiments run — this session was entirely
code migration to keep the scoring function aligned with the live pipeline.

**Branch:** `feat/v4-architecture`  
**Commits:** `876c3ca` (design spec), `237f0df` (implementation)  
**Tests:** 855 passing (unchanged from session 13), 3 skipped.

---

## What Changed

### Files Updated

| File | Change |
|------|--------|
| `autoresearch/evaluate.py` | v3 books → v4 books; `BOOK_IC_HORIZONS` {tfl:7,tfs:3,ctl:7,cts:28} → {tf:5,ct:21,fc:7}; `PARAM_BUDGET` 15→25; `PARAM_REGISTRY` rebuilt for v4 (25 entries); `SHORT_ONLY_BOOKS` removed |
| `autoresearch/evaluate_robustness.py` | Same book swap; `SHORT_ONLY_BOOKS` removed |
| `autoresearch/_pipeline.py` | Full v4 pipeline: `blend_v4()`, `compute_bocpd()`, `compute_book_weights()`, `compute_net_forecast_v4()`; `PipelineResult` fields updated (`blended_posterior`, `bocpd_pi_t`, `ic_book_weights` replace `regime_weights_df`, `cusum_events`) |
| `autoresearch/evaluate_portfolio.py` | Same v4 pipeline swap in `_run_pipeline()` private copy |
| `autoresearch/program.md` | IC horizon table updated; Track 1/2 book targets updated to TF/CT/FC; wiki integration section added (Phase 0 protocol, wiki structure, update protocol) |
| `tests/test_autoresearch/test_evaluate.py` | `BOOK_IC_HORIZONS` assertion updated to v4 |
| `tests/test_autoresearch/test_pipeline.py` | `PipelineResult` field assertions updated |
| `tests/test_autoresearch/test_evaluate_portfolio.py` | `check_veto_gates` book_ics keys updated to v4 |

### Design Spec
`docs/superpowers/specs/2026-04-07-autoresearch-v4-migration-design.md`

---

## Architecture Delta

### v3 Pipeline (retired from harnesses)
```
TFLBook + TFSBook + CTLBook + CTSBook
  → RegimeBlender.blend()                         # hard book weights
    → compute_net_forecast(cusum_events=...)       # 4-book weighted sum
```

### v4 Pipeline (now in all harnesses)
```
TFBook + CTBook + FCBook
  → RegimeBlender.blend_v4()                      # soft posteriors [p_trending, p_choppy, p_stress]
    → compute_book_weights(per_book_ic)            # JS-shrunk cross-book IC weights
      → compute_bocpd(btc_returns)                 # changepoint posterior π_t
        → compute_net_forecast_v4(bocpd_pi_t, ic_book_weights)
```

### Key interface corrections found during implementation
- `compute_book_weights` takes `dict[str, float]` (pre-computed IC), not `(fs, book_scores)` — requires a `_full_period_ic()` helper
- BOCPD is a function `compute_bocpd(returns, hazard_lambda=1/252)`, not a class
- `compute_conviction()` is v3/v4 compatible — only reads `exposure_scalar` column present in both blender outputs
- `SHORT_ONLY_BOOKS` is dropped: v4 books apply to all assets; BTC/ETH-only features return NaN for alts, handled by IC weighting renormalization

---

## Current Autoresearch Baseline

From session 13 IS comparison (v4 day-0, uniform IC weights):

| Metric | v3 (last validated) | v4 day-0 |
|--------|---------------------|----------|
| IS Sharpe | 1.421 | 0.329 |
| Status | Final v3 config | Day-0 baseline only |

**Important:** The v4 day-0 Sharpe of 0.329 is NOT an architectural regression. It is
the expected gap from:
1. Uniform IC weights (1/3 each) instead of learned per-book IC weights
2. Full-period IC computation (not monthly refit) in the autoresearch harness
3. New books with untuned signal components
4. No autoresearch experiments yet run on v4

The v3 IS Sharpe of 1.421 was the result of 66+ experiments across 7 sessions.
v4 starts fresh — the research cycle begins from session 15.

---

## v4 PARAM_REGISTRY (25 entries, budget = 25)

| Parameter | Value | Component |
|-----------|-------|-----------|
| tsmom_7d_window | 7d | TF book (prior weight 2×) |
| tsmom_21d_window | 21d | TF book (prior weight 2×) |
| tsmom_63d_window | 63d | TF book (prior weight 2×) |
| oi_momentum_window | 14d | TF book (prior weight 2×) |
| xsmom_window | 21d | TF book |
| btc_leadlag_window | 7d | TF book |
| tf_estimation_window | W=63d | TF adaptive IC window |
| tf_ic_horizon | h=5d | TF book IC horizon |
| ct_mvrv_history | 504d | CT book (2yr MVRV cycle) |
| ct_funding_window | 14d | CT book |
| ct_liquidation_window | 7d | CT book |
| ct_estimation_window | W=84d | CT adaptive IC window |
| ct_ic_horizon | h=21d | CT book IC horizon |
| fc_funding_carry_window | 14d | FC book |
| fc_persistence_window | 21d | FC book |
| fc_estimation_window | W=70d | FC adaptive IC window |
| fc_ic_horizon | h=7d | FC book IC horizon |
| lambda_within | 0.30 | JS shrinkage within-book |
| lambda_cross | 0.20 | JS shrinkage cross-book |
| feature_floor_delta | 0.05 | IC weight floor |
| bocpd_hazard_rate | 1/252 | BOCPD (1yr expected run) |
| bocpd_pi_star | 0.80 | BOCPD alarm threshold |
| ts_standardization_window | 252d | TS z-score normalization |
| cusum_threshold | 0.05 | CUSUM filter |
| vol_target | 0.15 | Portfolio vol target |

Parameter budget is FULLY SATURATED at 25/25. Agent may NOT add new parameters without human approval.

---

## Next Steps

Session 15 begins the first v4 autoresearch cycle. Priority items:
1. Run `evaluate.py` to establish v4 Tier 1 baseline with the corrected harness
2. Run Diagnostic 1 from the mid-session note (IC weight vector at a few refit dates)
3. Run Diagnostic 3 (mean IC per book at natural horizon)
4. Begin Phase 0 orient using wiki — see `program.md` wiki protocol

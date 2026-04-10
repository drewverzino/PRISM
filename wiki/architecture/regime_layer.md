# Regime Layer Architecture
**Type:** architecture  **Updated:** 2026-04-07  
**Tags:** #regime #hmm #rule-based #templates #blender

## Summary
3-state regime classifier combining a rule-based gate (ADX + vol ratio + breadth) with a 3-state diagonal Gaussian HMM. States: Trending (~42%), Choppy (~36%), Stress (~21%) — measured on 10-asset IS period after S22 feature redesign. Regime-conditional book weights are fixed templates derived from first principles — never optimized.

## Findings

### Rule-Based Classifier (`src/regime/rule_based.py`)
- **Trending:** ADX(14) > 28, breadth > 0.55, vol_ratio(30d/90d) < 1.3
- **Stress:** vol_ratio > 1.3 OR extreme funding
- **Choppy:** everything else
- 2-period persistence filter prevents rapid state switching

### HMM (`src/regime/hmm.py`) — updated S22
- 3-state diagonal Gaussian HMM on 5 **cross-sectional** features (not BTC-only):
  1. `apmem_innovation` — log(Parkinson_vol / EWM(vol, 21)), cross-asset mean (unexpected vol)
  2. `autocorr_lag5` — 20d rolling lag-5 autocorr, cross-asset mean (weekly momentum persistence)
  3. `xs_dispersion` — std of daily returns across all assets (regime disagreement)
  4. `funding_level` — mean funding rate across all assets (leverage/crowding level)
  5. `signed_breadth` — fraction of assets with positive 14d return, rescaled [-1,+1]
- Monthly refit on 2-year rolling window. 20 random restarts.
- Warm-start from previous parameters.
- **Observation thinning:** EM fits every 5th day (~101 obs) to reduce autocorrelation;
  prediction uses full daily sequence. Standardization statistics from full 504d window.
- **State labeling — hierarchical (`_label_states_by_means`):**
  1. STRESS = state with highest `apmem_innovation` emission mean (unambiguous vol-shock signature)
  2. TRENDING = of the two remaining states, the one with higher `autocorr_lag5` mean
  3. CHOPPY = residual state
  APMEM and autocorr orderings are guaranteed by construction. Output is reordered to
  canonical indices: TRENDING=0, CHOPPY=1, STRESS=2.
- **Post-refit sanity check:** occupancy only — each state must occupy ≥ 5% of thinned
  training sequence. If check fails and a prior accepted model exists, retain prior model
  (no prediction gap). First refit always accepted.
- **Fallback:** `_sort_states_by_variance` retained for feature_names=None calls (backward compat).
- **Prior features (v1 — S1–S21):** [daily_return, vol_30d, autocorr_20d] — BTC-only.
  Produced ~81% Choppy classification — insufficient discriminating power.
- **Sanity check rejection rate (S22 IS):** 4/63 refits (6%), all genuine degenerate occupancy.

### Blender (`src/regime/blender.py`)
- Blends rule-based (hard) and HMM (soft posterior) outputs
- Falls back to rule-based when primary HMM state disagrees with rule-based state
- Outputs full regime weights DataFrame including `exposure_scalar` column

### Template Weights (`src/regime/templates.py`) — LOCKED
| Regime | TFL | TFS | CTL | CTS | Exposure scalar |
|--------|-----|-----|-----|-----|-----------------|
| Trending | 0.55 | 0.20 | 0.15 | 0.10 | 1.00 |
| Choppy | 0.15 | 0.08 | 0.45 | 0.32 | 0.80 |
| Stress | 0.20 | 0.05 | 0.55 | 0.20 | 0.40 |

Template weights are fixed from first principles — never optimize based on IS results.

### v4 additions
- Choppy exposure scalar increased 0.70 → 0.80 (session 5)
- Exposure scalar v4: BOCPD-informed (tried and kept neutral; exposure stays 0.80 for Choppy)
- Transition probability weighting: implemented in v4, neutral impact

## Cross-references
- [[architecture/signal_books]]
- [[architecture/portfolio_layer]]
- [[performance/v4_current]]
- [[experiments/sessions/session_05]]

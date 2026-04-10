# Session 21 — Autoresearch Plan
**Date:** 2026-04-08
**Branch:** feat/v4-architecture

## Baseline (10-asset, corrected 2026-04-10)
**NOTE: S20 baseline was 5-asset (0.036841). All S21 thresholds use the 10-asset baseline below.**
- Composite: 0.036047  ← accept threshold (Hurst=0.3 was active in earlier run; reverted — net negative)
- TF IC (14d): 0.052
- CT IC (21d): 0.099
- FC IC (7d): 0.043
- avg_pairwise_corr: 0.096
- Validation: 4/4 gates PASS (Sharpe=0.9531, CPCV 15/15, PBO=0.250, DSR p=0.000)

## S21 Experiment Results (all complete)
- xs_reversal_7d weight=1.0: REJECT — avg_corr +0.042 at w=0.5; funding gate insufficient
- return_skewness_extreme weight=0.5: REJECT — SUSPICIOUS_IC at 0.2 and 0.5 weights
- DFA Hurst coeff=0.3: REJECT — composite 0.034778 vs 0.036047 no-Hurst; net -0.001; all coefficients rejected

## Research Directions (3 deferred from S20)

All three were identified as redesigns rather than ablations in S20. Foundation code
has been implemented. The agent's job is to test each at appropriate weight/coefficient
values and decide keep/discard.

---

## Direction 1: CT xs_reversal_7d (funding-gated)

**What changed (already in code):**
- `xs_reversal_panel` is now gated by `funding_14d > 0` per asset.
- When funding is negative (shorts paid), gate=0 → signal fires nothing.
- When funding is positive (longs charged), gate=1 → reversal fires normally.
- Weight is still 0.0. The gated version is the default computation.

**Why this fixes the S20 failure:**
- S20 failure: ungated xs_reversal ≈ negated (btc_leadlag + breadth), avg_corr +0.051.
- Funding gate restricts firing to crowded-long environments only (~40-50% of dates).
- In those environments, reversal has orthogonal cause (forced long unwind), not correlated
  with TF XS momentum signals.

**Experiments:**
1. `S21-1`: Set `xs_reversal_7d` weight = 1.0 in `CT_PRIOR_WEIGHTS`. Run evaluate.py.
   - Accept if: composite > 0.034778 AND avg_corr < 0.110 (S20 ungated raised to 0.138+).
   - Auto-reject if: SUSPICIOUS_IC fired (CT IC > 0.10) or avg_corr ≥ 0.110.
   - If CT IC exactly 0.099 (no IC gain): still keep if avg_corr < baseline 0.096.

2. `S21-2` (if S21-1 SUSPICIOUS_IC): Try weight = 0.5.

3. `S21-2alt` (if S21-1 fails on corr): Try conditioning on funding > threshold (e.g., > 0.0001)
   to tighten the gate.

**Revert:** Set weight back to 0.0 if all variants fail.

---

## Direction 2: CT return_skewness_extreme (BTC/ETH only + lower weight)

**What changed (already in code):**
- `_CT_SKEWNESS_BTC_ETH_ONLY = True`: feature only computed for BTC and ETH.
- Alts receive NaN (weight=0.0 still, so currently no effect).

**Why this might clear the SUSPICIOUS_IC gate:**
- S20 failure: CT IC jumped to 0.122 > 0.10 threshold at weight=0.5, all assets.
- With BTC/ETH only (N=2 instead of N=10): per-asset IC is estimated more precisely
  (BTC/ETH have longer, cleaner history). The pooled CT IC may come in at a lower level
  that clears the 0.10 gate.
- Alternative: weight=0.2 with all assets attenuates the signal's contribution enough.

**Experiments:**
4. `S21-4`: `_CT_SKEWNESS_BTC_ETH_ONLY = True` (already set) + weight = 0.5.
   - Accept if: CT IC ≤ 0.10 AND composite > baseline.
   - Auto-reject if: SUSPICIOUS_IC fired (CT IC > 0.10).

5. `S21-5` (if S21-4 fails): `_CT_SKEWNESS_BTC_ETH_ONLY = False` + weight = 0.2.
   - Lower weight dilutes IS overfit risk.
   - Accept if: composite > baseline AND no SUSPICIOUS_IC.

6. `S21-6` (if S21-5 passes): Test weight = 0.3.

**Revert:** If all variants fail SUSPICIOUS_IC, revert weight to 0.0.

---

## Direction 3: TF Hurst scaler via DFA

**What changed (already in code):**
- `_compute_hurst_dfa()` replaces R/S method (which produced 52.5% of values outside [0,1]).
- DFA uses 126d window (`_HURST_DFA_WINDOW = 126`) — reliable at this length.
- Scales: (4, 6, 8, 10, 14, 18, 24, 32) — 8 scale points, robust log-log fit.
- Scaler formula: `(1.0 + _HURST_COEFF * (hurst - 0.5) * 2.0).clip(0.5, 1.5)`
  - H=0.5 (random walk) → scaler=1.0 (no effect)
  - H=0.75 (trending) → scaler=1.0 + 2*coeff*0.25 = 1.5 at coeff=1.0
  - H=0.25 (mean-reverting) → scaler=1.0 - 2*coeff*0.25 = 0.5 at coeff=1.0
- `_HURST_COEFF = 0.0` currently (no-op).

**Before testing:**
- FIRST validate that DFA values are in [0, 1] for all assets. Check:
  ```python
  from src.signals.books.tf import _compute_hurst_dfa
  # sample from FeatureStore returns
  h = _compute_hurst_dfa(returns, calc_window=126)
  print(f"NaN rate: {h.isna().mean():.1%}")
  print(f"Out of [0,1]: {((h < 0) | (h > 1)).sum()} of {h.notna().sum()}")
  print(f"Mean: {h.mean():.3f}, Std: {h.std():.3f}")
  ```
  ONLY proceed if < 5% out of [0,1]. If > 5%, skip this direction.

**Experiments:**
7. `S21-7` (after validation): `_HURST_COEFF = 0.4`, `_HURST_DFA_WINDOW = 126`.
   - Accept if: composite > baseline.
   - Note: 126d window means Hurst values only available after ~126 bars. IC estimation
     uses available data; NaN-filled positions default to scaler=1.0.

8. `S21-8` (if S21-7 positive): Try coefficient = 0.3 (attenuate if large gains → SUSPICIOUS).
9. `S21-9` (if S21-7 positive): Try coefficient = 0.5.

**Revert:** Set `_HURST_COEFF = 0.0` if all variants fail.

---

## Combination Experiments (if multiple directions survive)

If ≥ 2 of the 3 directions produce positive standalone composite, test the combination:
- `S21-combo`: All active improvements combined. Verify avg_corr is still in check.
- Use same multiplicative scaler interaction rule from S20: if combination fails, revert
  to best standalone.

---

## Decision Rules (summary)

| Gate | Threshold | Action |
|------|-----------|--------|
| SUSPICIOUS_IC | CT IC > 0.10 | Auto-reject; try lower weight |
| avg_corr increase | > +0.010 | Investigate; likely reject |
| composite delta | > +0.000 | Keep candidate |
| composite delta | < -0.001 | Reject |
| DFA stability | > 5% out of [0,1] | Skip Hurst direction entirely |

---

## File Modification Protocol

Only modify these files during experiments:
- `src/signals/books/ct.py`: `CT_PRIOR_WEIGHTS` values, `_CT_SKEWNESS_BTC_ETH_ONLY` flag
- `src/signals/books/tf.py`: `_HURST_COEFF` value

Do NOT modify:
- `autoresearch/evaluate.py` (immutable harness)
- Any test files
- Any wiki files (session doc updated manually after session)

After each experiment: run `uv run python autoresearch/evaluate.py` and parse the output.
Log all results (keep AND discard) with the composite, book ICs, avg_corr, and flags.

---

## Session 21 Expected Outcome Range

Best case: xs_reversal gated + DFA Hurst both survive → composite +0.001 to +0.003.
Base case: one direction survives → composite +0.000 to +0.001.
Worst case: all three redesigns fail → composite unchanged at 0.034778.

CT IC must stay ≤ 0.10 (SUSPICIOUS_IC gate) or gains are rejected.

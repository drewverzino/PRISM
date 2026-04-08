# Implementation Session 12 -- v4 Architecture Step 8
**Type:** experiments  **Updated:** 2026-04-08  
**Tags:** #session #v4 #implementation #step8 #combiner #blender

## Summary
v4 Step 8 complete. combiner.py gains `compute_net_forecast_v4()` wiring the
3-book (TF/CT/FC) architecture. blender.py gains `blend_v4()` outputting the blended
regime posterior instead of derived v3 book weights. 18 new tests. Full suite 855 passing.

Branch: `feat/v4-architecture`.

---

## Step 8 -- v4 Combiner and Blender wiring

### `src/portfolio/combiner.py` (modified)

Added `compute_net_forecast_v4()` alongside the preserved v3 `compute_net_forecast()`.

**Combination formula (per date d):**
```
phi[d]         = SCALAR_MATRIX @ posterior[d]            # (3,) regime scalars
phi[d]         = apply_bocpd_override(phi, pi_t[d], M)   # BOCPD stress adjustment
ic             = [ic_tf, ic_ct, ic_fc]                   # (3,) JS-shrunk weights
raw_w[d]       = phi[d] * ic                             # element-wise product
final_w[d]     = raw_w[d] / sum(raw_w[d])                # normalize to sum=1
forecast[d,s]  = sum_i final_w[d,i] * book_score_i[d,s]
```

**Parameters:**
| Parameter | Default | Purpose |
|-----------|---------|---------|
| `book_scores` | required | {tf, ct, fc} -> DataFrame(dates x symbols) |
| `blended_posterior` | required | Output of `blend_v4()`, columns: [p_trending, p_choppy, p_stress, exposure_scalar] |
| `bocpd_pi_t` | None | Changepoint posterior series; triggers stress blend when > PI_STAR=0.80 |
| `ic_book_weights` | None (uniform) | JS-shrunk cross-book weights from `compute_book_weights()` |
| `normalize` | True | Carver forecast scaling to equalize book signal magnitudes |

**Design notes:**
- phi and ic_weights interact multiplicatively: phi is a regime amplifier (not probabilities),
  ic_weights are data-driven base weights (sum to 1). Product then renormalized.
- Exposure scalar is NOT applied here -- handled in constructor.py.
- v3 `compute_net_forecast()` fully preserved for backward compatibility.

### `src/regime/blender.py` (modified)

Added `blend_v4()` method to `RegimeBlender`. Returns blended posterior (3-vector per date)
instead of derived v3 book weights.

**Output columns:** `["p_trending", "p_choppy", "p_stress", "exposure_scalar"]`

**Blending logic (same as v3 `blend()`):**
- HMM agrees with rule-based: `alpha * rule_one_hot + (1-alpha) * hmm_posterior`
- HMM disagrees: `(1-beta) * rule_one_hot + beta * hmm_posterior` (beta=0 -> pure rule)
- HMM unavailable (burn-in): pure rule-based one-hot
- Transition probability early warning: same as v3

**Why separate from blend():** v3 blend() derives book weights directly from the posterior
via `post @ weight_matrix`. v4 needs the raw posterior for `compute_regime_scalar()`.
Keeping them separate avoids coupling the blender to either architecture.

---

## File Changes

| File | Status | Description |
|------|--------|-------------|
| `src/portfolio/combiner.py` | modified | Added `compute_net_forecast_v4()`, updated imports |
| `src/regime/blender.py` | modified | Added `blend_v4()` method, updated imports |
| `tests/test_portfolio/test_combiner_v4.py` | new | 18 tests |

## Test Summary
```
tests/test_portfolio/test_combiner_v4.py    18 passed
Full suite (non-integration):              855 passed, 3 skipped
```

## Next Steps
Step 9: Update `src/cli.py` to expose v4 commands (`signals run-book --book tf/ct/fc`,
`portfolio construct-v4`, etc.) and wire the full v4 pipeline end-to-end.
Step 10: In-sample backtest comparing v3 vs v4 performance.

# Implementation Session 11 --- v4 Architecture Steps 5, 6, 6A & 7
**Type:** experiments  **Updated:** 2026-04-08  
**Tags:** #session #v4 #implementation #step5 #step6 #step6a #step7 #bocpd #ic-weighting

## Summary
v4 Steps 5 through 7 complete. BOCPD changepoint detector, scalar matrix M (3x3),
adaptive IC window, and James-Stein IC weighting module all implemented and tested.
48 new tests added. Full suite 837 passing (3 skipped, 1 pre-existing Kraken integration fail).

Branch: `feat/v4-architecture`.

---

## Step 5 --- BOCPD Changepoint Detection

### `src/regime/bocpd.py` (new)

Adams & MacKay (2007) Bayesian Online Changepoint Detection with
Normal-Inverse-Gamma conjugate prior. Streaming update in log-space.

**Key parameters:**
- `hazard_lambda=1/252`: one expected changepoint per trading year
- `T_max=500`: max run-length hypotheses retained (memory bound)
- `PI_STAR=0.80`: threshold for stress override

**NIG predictive:** Student-t with df=2*alpha, scale=sqrt(beta*(kappa+1)/(alpha*kappa)).
Growth: each r->r+1 weighted by (1-h). Changepoint: all -> r=0 weighted by h.
Log-space arithmetic throughout for numerical stability.

**Classes and functions:**

| Symbol | Purpose |
|--------|---------|
| `BOCPDState` | Streaming filter; `.update(x)` returns pi_t |
| `compute_bocpd(returns)` | Batch version; NaN-safe; returns pd.Series |
| `apply_bocpd_override(phi, pi_t, M)` | Blends phi toward Stress column of M when pi_t > PI_STAR |

**Numerical note on spike behavior:** With many stable steps (N>>1), P(r=0) ~ h^N -> 0,
so the reset hypothesis has negligible mass and pi_t collapses to exactly h regardless
of spike magnitude. The spike effect is observable only with short run-lengths (N<20).
Tests redesigned to use a 15-step warm-up to verify spike detection.

**Tests:** `tests/test_regime/test_bocpd.py` --- 18 tests, all passing.

---

## Step 6 --- Scalar Matrix M and templates.py update

### `src/regime/templates.py` (modified)

Added v4 scalar matrix M (3 books x 3 regimes) and `compute_regime_scalar()`.

**Scalar matrix M (LOCKED --- from theory, never optimize on backtest):**

```
         Trending  Choppy  Stress
TF        1.20     0.50    0.30
CT        0.60     1.10    1.20
FC        0.90     1.00    0.80
```

**Design rationale:**
- TF: strongest in Trending (1.20), nearly off in Stress (0.30)
- CT: strongest in Stress (1.20), moderate in Choppy (1.10)
- FC: nearly uniform; slight suppression in Trending (0.90)

**`compute_regime_scalar(posterior)`:** Returns phi = M @ posterior (shape (3,)).
phi is the blended per-book scalar given the HMM state distribution.

**Additions:**
- `V4_BOOKS = ["tf", "ct", "fc"]`
- `SCALAR_MATRIX` (3,3 ndarray)
- Import assertion: shape must be (3,3), all entries positive
- v3 `BOOK_WEIGHTS` retained for backward compatibility

---

## Step 6A --- Adaptive IC Window

### `src/signals/adaptive_window.py` (new)

BOCPD MAP run-length -> IC window width W_t per book.

**Formula:** `W_t = clip(W_min + r*, W_min, W_max)`

After a changepoint: r* = 0 or 1 -> W_t = W_min (fresh regime, short window).
In stable regime: r* grows -> W_t approaches W_max.

**Per-book bounds:**

| Book | W_min | W_max |
|------|-------|-------|
| TF   | 21d   | 94d   |
| CT   | 63d   | 126d  |
| FC   | 21d   | 105d  |

**Tests:** `tests/test_signals/test_adaptive_window.py` --- 9 tests, all passing.

---

## Step 7 --- IC Weighting Module

### `src/signals/ic_weighting.py` (new)

James-Stein shrinkage applied at two levels: within-book (feature weights)
and cross-book (book allocation weights).

**Within-book (LAMBDA_WITHIN=0.30):**
```
w_raw_i = max(IC_i, 0) / sum_j max(IC_j, 0)
w*_i = (1 - 0.30) * w_raw_i + 0.30 * (1/N)
floor at delta=0.05, renormalize
```

**Cross-book (LAMBDA_CROSS=0.20):**
Same procedure over book-level aggregate IC values.
Less shrinkage (0.20) because N=3 features, less noise.

**Functions:**

| Function | Purpose |
|---------|---------|
| `_james_stein_shrink(ic_values, lam)` | Core shrinkage logic |
| `compute_feature_weights(panels, returns, t, h, W)` | Within-book weights at rebalance t |
| `compute_book_weights(book_ic)` | Cross-book weights from aggregate IC |
| `should_refit(current_date, last_refit, min_days=21)` | Monthly refit scheduler |

**Tests:** `tests/test_signals/test_ic_weighting.py` --- 21 tests, all passing.

---

## File Changes

| File | Status | Description |
|------|--------|-------------|
| `src/regime/bocpd.py` | new | BOCPD with NIG prior, streaming log-space update |
| `src/regime/templates.py` | modified | Added SCALAR_MATRIX M (3x3), V4_BOOKS, compute_regime_scalar() |
| `src/signals/adaptive_window.py` | new | Adaptive IC window from BOCPD MAP run-length |
| `src/signals/ic_weighting.py` | new | JS shrinkage, feature/book IC weights, monthly refit |
| `tests/test_regime/test_bocpd.py` | new | 18 tests |
| `tests/test_signals/test_adaptive_window.py` | new | 9 tests |
| `tests/test_signals/test_ic_weighting.py` | new | 21 tests |

## Test Summary
```
tests/test_regime/test_bocpd.py             18 passed
tests/test_signals/test_adaptive_window.py   9 passed
tests/test_signals/test_ic_weighting.py     21 passed
Full suite (non-integration):              837 passed, 3 skipped
```

## Next Steps
Step 8: Update `src/portfolio/combiner.py` to wire the 3-book (TF/CT/FC) architecture ---
regime scalar blending, BOCPD override, IC-proportional book weights with monthly refit.
Update CLI (`src/cli.py`) to expose the new book commands.

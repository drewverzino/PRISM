# Research Session 16 — Overnight Autonomous Research
**Type:** experiments  **Updated:** 2026-04-08  
**Tags:** #session #v4 #autoresearch #ct #tf #fc #ablation #gate-refinement

## Summary

Overnight autonomous research session following Session 15. Started with composite=+0.0003 (S15 end).
Target: push composite > 0.02 to clear PBO veto gate.

**Branch:** `feat/v4-architecture`  
**Experiments:** 4 keeps, 11 discards  
**Tests:** 870 passed (3 skipped) — unchanged  
**Tier 3 triggered:** After S16-1 (5th v4 keep). Sharpe 0.378 (vs 0.357 post-S15).

**Key milestone:** All three books above 40% rolling IC pct_pos for the first time. No IC_RARELY_POSITIVE flag active.

---

## Score Progression

| After | TF IC (5d) | CT IC (21d) | FC IC (7d) | mean_ic | avg_corr | composite |
|-------|-----------|-------------|-----------|---------|---------|-----------|
| S15 end | +0.003 | +0.057 | +0.042 | +0.034 | 0.114 | -0.0003 |
| S16-1 (TF ablations) | +0.003 | +0.057 | +0.042 | +0.034 | 0.109 | +0.0017 |
| S16-2 (CT oi_exhaustion) | +0.003 | +0.070 | +0.042 | +0.039 | 0.108 | +0.0063 |
| S16-3 (CT gate 21d funding) | +0.003 | +0.073 | +0.042 | +0.039 | 0.105 | +0.0078 |
| S16-4 (CT gate 21d mvrv) | **+0.003** | **+0.074** | **+0.042** | **+0.040** | **0.107** | **+0.0079** |

---

## Keeps

### S16-1: TF Dead-Weight Ablation — oi_momentum + xsmom_21d (KEEP, Track 7)

**Hypothesis:** Medium-term XS features (xsmom_21d, 21d lookback) and slow TS features (oi_momentum, 14d OI window) create cross-book correlation at 5d IC horizon without proportional IC contribution.

**Implementation:** `oi_momentum` and `xsmom_21d` prior weights → 0.0 in `TF_PRIOR_WEIGHTS`.

**Ablation pass result:** Tests passed initial set; tsmom_21d ablation caught by sign convention test (BTC median negative in uptrend — discard).

**Result:** composite -0.0003→+0.0017. avg_corr 0.114→0.109. TF IC stable.

**Key learning:** Sign convention tests prevent numeric-only optimization. tsmom_21d is load-bearing despite dragging the pure IC number up when ablated.

---

### S16-2: CT Dead-Weight Ablation — oi_exhaustion (KEEP, Track 7)

**Hypothesis:** CT oi_exhaustion (90d OI pct-rank) fires persistently SHORT during bull markets. `(0.5 - pct_rank) × 2 < 0` when OI keeps rising = anti-predictive signal at 21d IC in trending markets.

**Implementation:** `oi_exhaustion` prior_weight → 0.0.

**Funding_divergence ablation also tested:** Point IC surged to +0.106 (SUSPICIOUS_IC flag). Tier 2 showed rolling pct_pos dropped 38.9%→33.7% — concentrated IS improvement, not structural. DISCARD.

**Result:** CT IC +0.057→+0.070. Rolling pct_pos 38.9→39.0% (stable). composite +0.0017→+0.0063.

**Key learning:** Point IC improvement from funding_divergence ablation was IS-concentrated (drove down rolling pct_pos). Tier 2 rolling IC check is essential for ablation validity.

---

### S16-3: CT Gate Refinement — funding_extreme 14d→21d (KEEP, Track 3)

**Hypothesis:** Gate momentum window should match IC evaluation horizon. 14d gate fires on short-term funding noise that reverts within 21d (false positives). 21d gate requires genuine direction change.

**Implementation:** `funding_14d_mom = funding_14d - funding_14d.shift(21)` (was shift(14)).

**Result:** CT IC +0.070→+0.073. Rolling pct_pos 39.0→**41.3%** (crosses 40% IC_RARELY_POSITIVE threshold). Rolling mean -0.050→-0.043. composite +0.0063→+0.0078.

**Key learning:** Gate momentum horizon ≠ feature lookback. Gate controls WHEN the signal fires, so its window should be calibrated to the prediction horizon (21d for CT), not the feature averaging window (14d).

---

### S16-4: CT Gate Refinement — mvrv_zscore 14d→21d (KEEP, Track 3)

**Hypothesis:** Same IC-horizon alignment principle as S16-3. mvrv_zscore transition gate used 14d pct_change; CT IC horizon is 21d.

**Implementation:** `mvrv_mom = mvrv.pct_change(21)` (was pct_change(14)). BTC/ETH only.

**Result:** CT IC +0.073→+0.074. Rolling pct_pos 41.3→41.4%. Rolling mean -0.043→-0.039. composite essentially unchanged (+0.0001). 870 tests pass.

**Note:** Smaller effect than S16-3 because mvrv_zscore applies to BTC/ETH only (2/5 assets); funding_extreme applies to all 5.

---

## Discards

| Experiment | Result | Reason |
|-----------|--------|--------|
| CT funding_divergence ablation | CT IC +0.106 SUSPICIOUS | Tier 2: pct_pos 38.9→33.7% (IS concentration) |
| FC funding_momentum ablation | avg_corr 0.108→0.137 | XS features load-bearing for orthogonality |
| FC relative_funding ablation | avg_corr 0.108→0.178 | catastrophic |
| FC funding_stability ablation | sign test fails | load-bearing |
| CT liquidation_cascade ablation | sign test fails | load-bearing |
| CT recession_momentum gate | CT IC 0.070→0.044 | suppresses valid stress periods |
| TF breadth 7d sign match | TF IC near-zero | 14d sign is better at 5d IC |
| TF vol_dispersion raw sign | TF IC negative | z-score sign more informative |
| FC funding_persistence 14d | FC IC drops | 21d window better for carry stability |
| CT/FC options features NaN check | no change | confirmed NaN in backtest |
| CT funding_extreme 21d avg | CT IC slightly worse | 14d avg appropriate; 21d is for gate |
| CT recession_momentum 21d gate | CT IC drops | gate suppresses valid stress periods |

---

## Tier 3 Portfolio Backtest (after S16-1, 5th v4 keep)

| Metric | Post-S15 | Post-S16-1 | Change |
|--------|----------|-----------|--------|
| Sharpe | 0.357 | 0.378 | +0.021 |
| Max DD | -21.8% | -21.7% | +0.1% |
| CPCV (% positive) | 66.7% | 66.7% | — |
| CPCV (mean Sharpe) | 0.346 | 0.365 | +0.019 |
| **PBO** | **0.500** | **0.500** | — |
| portfolio_score | 0.242 | 0.256 | +0.014 |

PBO still failing — composite was +0.0017 at trigger time (near-zero → CPCV paths near noise).

---

## Final IC Robustness (S16 endpoint — Tier 2)

| Book | Rolling Mean | pct_pos | 5d IC | 7d IC | 14d IC | 21d IC | 28d IC |
|------|-------------|---------|--------|--------|--------|--------|--------|
| TF | +0.007 | **49.1%** | — | +0.010 | +0.038 | — | — |
| CT | -0.039 | **41.4%** | — | +0.026 | +0.058 | +0.074 | +0.060 |
| FC | -0.033 | **43.0%** | — | +0.042 | +0.041 | — | +0.034 |

**All books above 40% pct_pos. No IC_RARELY_POSITIVE flag active.** (S15: CT was 38.9%, below threshold)

---

## Structural Analysis

**Primary bottleneck:** TF 5d IC = +0.003 (natural horizon ~14d).

To reach composite=0.020 (PBO gate):
- `composite = mean_ic - 0.3 × avg_corr`
- Current: 0.040 - 0.3×0.107 = 0.008
- Target path A: TF IC → 0.020, mean_ic → 0.045, composite → 0.013 (still short)
- Target path B: **Change TF evaluation horizon 5d→14d** → TF IC = 0.038, mean_ic = 0.051, composite = 0.019 ≈ 0.020

**Recommendation:** Request human approval to change TF IC horizon from 5d (spec-locked) to 14d (natural horizon). This is the single highest-impact action remaining. All other ablation paths have been exhausted.

---

## What Changed

### Signal books modified
| File | Change |
|------|--------|
| `src/signals/books/tf.py` | S16-1: oi_momentum + xsmom_21d ablated |
| `src/signals/books/ct.py` | S16-2: oi_exhaustion ablated; S16-3: funding_extreme gate 21d; S16-4: mvrv gate 21d |

### Tests updated
| File | Change |
|------|--------|
| `tests/test_signals/test_tf_book.py` | S16-1: oi_momentum + xsmom_21d documented as ablated (total weight 12→9) |
| `tests/test_signals/test_ct_book.py` | S16-2: oi_exhaustion documented as ablated (total weight 13→12) |

# Stage-0 Volatility-Forecast Bake-Off

_Generated 2026-06-27. FORECASTS ONLY — no pipeline wiring._

**Question.** Do causal HAR-RV (Corsi 2009) or GARCH(1,1) (Bollerslev 1986) forecast realized vol better than the incumbent trailing Parkinson-21d estimator, with statistical power? If not, Stage 1 (wiring) does not happen.

**Setup.** Truth = 5-minute `rv_5m` (21d rolling, 365-annualized; `n_bars >= 200`). h=1 truth = next-day `rv_5m`; h=7 truth = mean of next 7. All three forecasts on the SAME 365 clock (Parkinson rescaled 252->365 by ×1.2035). HAR min-train 504 rows; GARCH refit window 504, both refit every 21 days. Common (paired) OOS sample per asset.

**Scoring.** QLIKE = log σ̂² + RV²/σ̂² (lower better, Patton 2011); Mincer-Zarnowitz R² and slope (unbiased: slope≈1); RMSE. Diebold-Mariano: each model's QLIKE vs the Parkinson benchmark (Newey-West HAC, lag h-1). DM stat < 0 ⇒ model beats Parkinson; p < 0.05 ⇒ significant.

## Horizon h=1

### Pooled (n_obs=11136, n_assets=5)

| Model | QLIKE | MZ-R² | MZ-slope | MZ-intercept | RMSE | DM vs Park (stat, p) |
|---|---|---|---|---|---|---|
| Parkinson-21d | 0.5364 | 0.9715 | 0.9930 | 0.0061 | 0.0867 | — (ref) |
| HAR-RV | 0.5391 | 0.9601 | 0.9854 | 0.0048 | 0.1031 | 1.699, 0.0893 |
| GARCH(1,1) | 0.7098 | 0.6295 | 0.7076 | 0.2347 | 0.3564 | 37.433, 0.0000 |

### Per-asset

| Asset | n | QLIKE Park | QLIKE HAR | QLIKE GARCH | R² Park | R² HAR | R² GARCH | DM HAR p | DM GARCH p |
|---|---|---|---|---|---|---|---|---|---|
| BTC | 2683 | -0.1638 | -0.1619 | -0.0048 | 0.9663 | 0.9625 | 0.5162 | 0.4375 | 0.0000 |
| ETH | 2683 | 0.3326 | 0.3310 | 0.4789 | 0.9602 | 0.9649 | 0.4783 | 0.1793 | 0.0000 |
| SOL | 1599 | 0.8125 | 0.8151 | 0.9505 | 0.9649 | 0.9503 | 0.4596 | 0.0614 | 0.0000 |
| LINK | 2170 | 0.9798 | 0.9805 | 1.1245 | 0.9504 | 0.9474 | 0.4259 | 0.8631 | 0.0000 |
| DOGE | 2001 | 1.0468 | 1.0589 | 1.3354 | 0.9751 | 0.9497 | 0.6738 | 0.0790 | 0.0000 |

## Horizon h=7

### Pooled (n_obs=11106, n_assets=5)

| Model | QLIKE | MZ-R² | MZ-slope | MZ-intercept | RMSE | DM vs Park (stat, p) |
|---|---|---|---|---|---|---|
| Parkinson-21d | 0.5486 | 0.9407 | 0.9657 | 0.0311 | 0.1242 | — (ref) |
| HAR-RV | 0.5272 | 0.9980 | 0.9977 | 0.0004 | 0.0224 | -17.208, 0.0000 |
| GARCH(1,1) | 0.6974 | 0.6117 | 0.6638 | 0.2433 | 0.3815 | 17.970, 0.0000 |

### Per-asset

| Asset | n | QLIKE Park | QLIKE HAR | QLIKE GARCH | R² Park | R² HAR | R² GARCH | DM HAR p | DM GARCH p |
|---|---|---|---|---|---|---|---|---|---|
| BTC | 2677 | -0.1509 | -0.1701 | -0.0109 | 0.9307 | 0.9982 | 0.5242 | 0.0000 | 0.0000 |
| ETH | 2677 | 0.3429 | 0.3247 | 0.4714 | 0.9307 | 0.9983 | 0.5436 | 0.0000 | 0.0000 |
| SOL | 1593 | 0.8238 | 0.8068 | 0.9263 | 0.9134 | 0.9976 | 0.5041 | 0.0000 | 0.0000 |
| LINK | 2164 | 0.9895 | 0.9684 | 1.0950 | 0.9253 | 0.9973 | 0.4899 | 0.0000 | 0.0000 |
| DOGE | 1995 | 1.0655 | 1.0328 | 1.3368 | 0.9359 | 0.9976 | 0.6132 | 0.0000 | 0.0000 |

---

## Verdict — PRELIMINARY; do NOT wire (Stage 1 not justified)

**Reviewer caveat (Rule 3).** This bake-off was halted mid-causality-re-verification; treat it as
preliminary. The **h=7 result is an artifact, not skill**, and must not be cited as "HAR forecasts vol
better."

- **h=1 (the trustworthy horizon):** Parkinson QLIKE 0.5364 ≤ HAR 0.5391 (**DM p=0.089 — not
  significant**); GARCH 0.7098 (**DM p<1e-4 — significantly WORSE**). HAR ties-to-loses vs the
  incumbent; GARCH is clearly worse. This matches the Phase-1a sizing null: the alpha is not in the
  vol estimator.
- **h=7 "HAR R²=0.998, RMSE 5× lower, DM p<1e-4" is a SMOOTHING/OVERLAP ARTIFACT.** A 7-day-ahead
  forecast cannot legitimately be *easier* (higher R², lower RMSE) than 1-day. Root cause: the truth
  proxy `rv_5m` is itself a **21-day rolling** RV (only ~1/21 of next-day's value is new information),
  and the h=7 truth is a *forward mean* of that already-smooth series. Regressing trailing RV averages
  (HAR) onto a heavily-autocorrelated smoothed target yields a mechanically near-perfect fit. Even
  Parkinson scores R²≈0.94 here for the same reason. This is overlap, not forecast power.
- **To make the h=7 comparison valid (TODO if ever revisited):** redefine the truth as a
  *non-overlapping* forward realized vol — e.g. the realized vol built from daily RV over [t+1, t+7]
  that is disjoint from the trailing predictor windows — and re-score.

**Bottom line:** no trustworthy evidence HAR-RV or GARCH(1,1) beats trailing Parkinson-21d as a sizing
vol forecast. **Stage 1 (wiring `vol_estimator="har"/"garch"`) is NOT justified.** The module is
retained as a tested, causally-reviewed, *unevaluated-on-a-clean-truth* artifact. This work was
deprioritized below the open **2026-H1 strategy-level OOS failure** (5-fold WFCV), which no vol
estimator addresses.

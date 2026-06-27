# PRISM Cost Re-Validation — Before/After (the deferred re-validation gate)

_Generated 2026-06-27 by `scripts/run_cost_revalidation.py` (data table) + analysis. Net-of-cost
throughout. Backtest period **2020-02-09 → 2026-06-14, n = 332 weekly observations** (daily-mode
pipeline, W-FRI weekly aggregation). In-sample unless a row is marked OOS._

> **One-line truth:** The strategy's apparent edge was **substantially a property of the old
> data**. On the rebuilt Binance-sourced lake, net of realistic $10MM transaction costs, the
> in-sample Sharpe falls **0.85 → 0.53 (data swap) → 0.38 (empirical cost)**. The trusted gate —
> nested **walk-forward OOS** — stays *positive in every fold (3/3, 2022/23/24)* but is **weak
> (mean Sharpe 0.27)** and **below BTC buy-and-hold (0.77)**. This is a disciplined near-null
> diagnostic, not a tradeable result.

**Validation philosophy (per `validation-no-dsr-pbo`, 2026-06-27):** the trust anchor is the
**nested walk-forward OOS** (per-fold window, purge + embargo). **DSR and PBO are not used** — DSR
was mis-specified and PBO sat at a structural floor; both were uninformative. **CPCV is reported as
a subsample-stability *descriptor*, not a gate.** Bootstrap CI and regime coverage are supporting
evidence.

---

## The three feasible cells

| Metric | A: old data, flat | B: new data, flat | C: new data, **empirical @ $10MM + 10%-ADV cap** |
|---|--:|--:|--:|
| IS ann. Sharpe | 0.854 | 0.531 | **0.377** |
| CAGR | +17.6% | +10.9% | **+6.0%** |
| Max drawdown | −18.8% | −27.5% | **−30.1%** |
| Calmar | 0.94 | 0.40 | **0.20** |
| **BTC buy-and-hold Sharpe** (same window) | 0.782 | 0.768 | **0.768** |
| **WFCV OOS folds positive** (trust anchor) | 3/3 | 3/3 | **3/3** |
| **WFCV OOS mean fold Sharpe** | 0.979 | 0.416 | **0.274** |
| WFCV per-fold (2022 / 2023 / 2024) | 1.11 / 1.11 / 0.72 | 0.47 / 0.34 / 0.44 | 0.14 / 0.30 / 0.38 |
| Bootstrap 95% Sharpe lower | +0.255 | −0.297 | **−0.462** |
| Regime-stability cells + (≥3/4) | 4/4 ✅ | 2/4 ❌ | **2/4 ❌** |
| CPCV mean Sharpe *(descriptor)* | 0.868 | 0.455 | 0.343 |
| CPCV % positive *(descriptor)* | 100% | 73% | 67% |

**Δ(B − A) = pure data-swap effect.** **Δ(C − B) = empirical-cost effect** (can only lower
returns — by construction; a non-negative delta would be a bug).

**Missing cell — old data × empirical = N/A.** The frozen `prism.db.pre_lake_baseline` predates
the lake and has no `realized_vol` / `order_flow` / `spread_estimate` tables, so the empirical
model would silently degrade to fee-only there. Three feasible cells, not four.

---

## What each comparison says

### Harness trust check — cell A reproduces the documented number
Cell A runs the *current* (causal-curation) code on the *old* baseline DB and returns IS Sharpe
**0.854**, matching the documented post-2026-06-24-audit old-data figure (~0.85). The harness is
measuring the right thing; the differences below are real, not artifacts.

### The data swap (A → B) roughly halves the edge
IS Sharpe **0.854 → 0.531**; **WFCV OOS mean 0.98 → 0.42**; bootstrap 95% lower **+0.255 → −0.297**;
regime-stability **4/4 → 2/4**; max drawdown **−18.8% → −27.5%**. The price source moved
yfinance → Binance-global and ~3 years of deep funding/OI were added; **the same signals carry
materially less edge on the cleaner, deeper data.** A large part of the old Sharpe lived in the old
data, not in the strategy.

### Realistic $10MM costs (B → C) take another ~0.15 Sharpe
IS Sharpe **0.531 → 0.377**; CAGR **10.9% → 6.0%**; WFCV OOS mean **0.42 → 0.27**. The empirical
model charges per-trade fee + ½-spread + size-aware Almgren impact (recomputed at the actual
per-trade notional `Q = $10MM·|Δw|`) and applies a 10%-of-ADV participation cap; funding carry is
accrued separately on the perp legs (unchanged). The drag is alt-driven — majors ~12–13 bps,
illiquid alts (RUNE/ICP/INJ) 40–105 bps at this size — consistent with
`2026-06-27-cost-capacity-10MM.md`.

### The "true" institutional backtest (cell C) is a near-null result
Net of $10MM costs the strategy returns **IS Sharpe 0.38 / CAGR 6.0% / MaxDD −30%**, **below BTC
buy-and-hold (0.77)** over the identical window. On the trusted gate it is **positive in every
walk-forward fold (3/3: 2022 = 0.14, 2023 = 0.30, 2024 = 0.38)** — a genuine if modest signal —
but the **mean OOS Sharpe is only 0.27**, the in-sample **bootstrap 95% CI includes zero/negative
(−0.46)**, and **regime-stability is 2/4**. At n = 332 / Sharpe ~0.4 this is statistically
indistinguishable from noise (Rule 9).

---

## CLAUDE.md Rule 3 checklist (run before concluding)

| Check | Verdict |
|---|---|
| **Lookahead** | Pass — causal point-in-time IC curation (2026-06-24 audit fix intact), causal expanding-window IC weights, cost inputs sliced `≤ trade date`. |
| **Survivorship** | Unchanged — fixed 18-asset point-in-time universe. |
| **Overfitting red flags** | None — Sharpes are *modest*, not inflated; new data shows a *weaker* edge, the opposite of an overfit signature. |
| **Cost realism** | Pass — cell C is net of fee + ½spread + size-aware impact @ $10MM + participation cap + funding. |
| **Sample size (Rule 9)** | 332 weekly obs. At Sharpe ~0.4 indistinguishable from noise; negative bootstrap lower bounds for B and C confirm the IS edge is not distinguishable from zero. |
| **Regime coverage** | Pass — window spans the 2022 bear (BTC −77%) and recovery; WFCV tests 2022/23/24 OOS explicitly. |

## Honest caveats on the cost estimate (independent review, 2026-06-27)

- **½-spread is mildly understated.** `spread_estimate.ar_spread_bps` stores genuine `0.0` on
  ~25–30% of asset-days (an upstream OHLC-estimator limitation), so the half-spread term is 0 on
  those rebalances. Cost is therefore a touch **optimistic** there → returns marginally overstated.
  This is **second-order** (the 10 bps fee + 10–50 bps alt impact dominate the ~1–3 bps spread), and
  the near-null conclusion is robust to it — but cell C's cost is a floor, not a ceiling.
- **The participation cap binds on the least-liquid-by-spot-ADV names (AAVE-class), not RUNE.** ADV
  here is **spot-only** `order_flow.quote_volume` (conservative vs the capacity doc's spot+perp), so
  the tightest cap is ~0.11 (AAVE) and it binds on only a handful of dates. It is **direction-safe**
  (the cap can only *shrink* positions → only *lower* returns), so it cannot inflate the result.
- **ADV is spot-only** (matches the calibration, conservative); adding perp ADV would lower impact
  and raise capacity — a future refinement, not a correction.

## Statistical context (Rule 4 framing for any number quoted from this table)
Any Sharpe here is: *over 2020-02→2026-06, n = 332 weekly obs, net-of-cost, **in-sample** unless the
row says WFCV/OOS, vs BTC buy-and-hold Sharpe 0.77 over the same window.* Cite the WFCV per-fold
distribution and the bootstrap CI, not a bare in-sample point estimate.

---

## Bottom line for the presentation
- Lead with the **methodology**, not a headline Sharpe: PRISM was re-validated on institutional-grade
  intraday-sourced data with a calibrated, size-aware $10MM cost model and a nested walk-forward OOS
  protocol — and the honest finding is that **the previously-reported edge does not survive the data
  rebuild and realistic costs.**
- **Do not present cell C (Sharpe 0.38) as a winning strategy.** It underperforms BTC buy-and-hold,
  its in-sample 95% CI includes zero, and it is statistically indistinguishable from noise. The one
  genuine positive is that walk-forward OOS is consistently positive (3/3 folds), but weak (0.27).
- The defensible claim is a **disciplined near-null result**: on clean data and real costs at scale,
  this signal set is not a statistically distinguishable alpha. That is a credible, honest research
  outcome — exactly what the validation framework exists to surface before capital is risked.

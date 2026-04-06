# PRISM Synthetic Stress Scenarios — Summary

**Generated:** 2026-04-06
**IS Pipeline:** start=2022-01-01, end=2026-04-01
**IS Sharpe:** 1.297 | **Max DD:** -15.3% | **Worst week:** -0.1302 (-12.2%)

**Final portfolio weights (at last IS rebalance):**

| Asset | Weight |
|-------|--------|
| BTC | +0.0000 |
| ETH | +0.0162 |
| SOL | +0.0418 |
| AVAX | +0.0058 |
| LINK | +0.0698 |

---

## Scenario 01: BTC Crash + Alt Pump

**Risk Management:** ✗ AMPLIFIED / LOCKED

**Finding:** Portfolio: +0.0161 log-ret (+1.6% simple). NAV: $20,000 → $20,324. DD scale after shock: 1.000 (no trigger). Driver: BTC short position hedges crash.

**Key metrics:**

| Metric | Value |
|--------|-------|
| per_asset_log_pnl | BTC=-0.0, ETH=-0.00533, SOL=0.00762, AVAX=0.00105, LINK=0.01273 |
| total_log_pnl | 0.01607 |
| total_simple_pnl | 0.0162 |
| post_crash_nav | 20324.0 |
| dd_scale_factor | 1.0 |

## Scenario 02: Sustained Extreme Funding (100% Ann.)

**Risk Management:** ✓ MITIGATED

**Finding:** Total short notional: 0.000× NAV. At 100% ann. funding (SHORTS RECEIVE): +0.000% NAV over 8 weeks (vs. +0.000% at normal 20%). If funding reverses (SHORTS PAY): +0.000% NAV over 8 weeks. Key risk: a sustained funding reversal to -20% ann. would cost -0.000% NAV over 8 weeks. PRISM's short book is net BENEFICIARY of high positive funding.

**Key metrics:**

| Metric | Value |
|--------|-------|
| total_short_notional | 0 |
| funding_income_8w_extreme | 0.0 |
| funding_income_8w_normal | 0.0 |
| funding_drag_if_reversed_8w | 0.0 |
| per_asset_short_weight |  |

## Scenario 03: Flash Crash + V-Recovery

**Risk Management:** ✗ AMPLIFIED / LOCKED

**Finding:** 2× worst historical week = -0.2603 log-ret (-22.9% simple). Week 1 NAV: $15,416 (DD=-22.9%, scale=0.470). Week 2 (reversal at 47.0% exposure): $17,422 vs $20,000 unmanaged. Loss locked in: $2,578 (12.9% of NAV). Recovery captured: 100.0% of the rally. The convex scaler DOES create a ratchet — but asymmetric recovery reduces the gap vs. linear scaling.

**Key metrics:**

| Metric | Value |
|--------|-------|
| crash_return_log | -0.26034 |
| crash_return_simple | -0.2292 |
| nav_after_crash | 15416.0 |
| dd_scale_after_crash | 0.47 |
| nav_after_recovery_managed | 17422.0 |
| nav_after_recovery_unmanaged | 20000.0 |
| loss_locked_in | 2578.0 |
| recovery_captured_pct | 1.0 |

## Scenario 04: Correlation Spike to 0.99

**Risk Management:** ✗ AMPLIFIED / LOCKED

**Finding:** Under full correlation (ρ=0.99): all assets return β×BTC_weekly (-0.051 log/week). 4-week cumulative: -0.0347 log (-3.4% simple). Vs. normal (last 4 historical weeks): -0.0216. Diversification divisor drops from 1.291→1.004, inflating raw weights by 1.29× (before per-asset 30% cap + 2× gross leverage cap). The Ledoit-Wolf + correlation-adjusted divisor help but cannot fully offset tail correlation.

**Key metrics:**

| Metric | Value |
|--------|-------|
| corr_4w_log | -0.03473 |
| corr_4w_simple | -0.0341 |
| normal_4w_log | -0.02162 |
| div_mult_normal | 1.291 |
| div_mult_correlated | 1.004 |
| weight_inflation_factor | 1.2858 |
| btc_betas | BTC=1.0, ETH=1.135, SOL=1.419, AVAX=1.363, LINK=1.199 |

## Scenario 05: Regime Whipsaw

**Risk Management:** ✓ MITIGATED

**Finding:** True sequence: ['Trending', 'Trending', 'Choppy', 'Trending', 'Trending', 'Choppy', 'Trending', 'Trending']. After 2-period persistence filter: ['Trending', 'Trending', 'Trending', 'Trending', 'Trending', 'Trending', 'Trending', 'Trending']. Mismatch weeks: [3, 6] (2/8 weeks). The 2-period persistence filter intentionally lags by 1 week on each transition (prevents over-trading). For 2wk/1wk whipsaw, 1 of every 3 weeks is mis-labelled. Cumulative exposure tracking error over 8 weeks: 1.200% NAV. HMM posterior smoothing AMPLIFIES the lag (trades off noise for bias). Mitigation: CUSUM gating reduces CTL/CTS weight during non-event days, so regime misclassification mostly affects TFL exposure (not catastrophic).

**Key metrics:**

| Metric | Value |
|--------|-------|
| true_sequence | ['Trending', 'Trending', 'Choppy', 'Trending', 'Trending', 'Choppy', 'Trending', 'Trending'] |
| detected_sequence | ['Trending', 'Trending', 'Trending', 'Trending', 'Trending', 'Trending', 'Trending', 'Trending'] |
| mismatch_weeks | [3, 6] |
| n_mismatches | 2 |
| cumulative_tracking_error_pct | 1.2 |
| avg_exposure_error_per_week | 0.05 |

## Scenario 06: Liquidity Crisis (AVAX/LINK 200 bps)

**Risk Management:** ✓ MITIGATED

**Finding:** AVAX: 25bps → 200bps (8×). LINK: 40bps → 200bps (5×). Normal annual cost: 0.4309% NAV. Stressed annual cost: 1.8060% NAV. Excess drag: 1.3751% NAV/year. Min IC to break even at stressed AVAX cost: 0.0004 | LINK: 0.0040. Mitigant: the $50 granularity filter and 2% rebalance threshold already suppress turnover on thin positions. At stressed costs, AVAX/LINK signals must have IC > 0.004 to justify trading.

**Key metrics:**

| Metric | Value |
|--------|-------|
| annual_cost_normal | 0.004309 |
| annual_cost_stressed | 0.01806 |
| excess_drag_per_year | 0.013751 |
| per_asset_excess_cost | BTC=0.0, ETH=0.0, SOL=0.001087, AVAX=0.0010486, LINK=0.0116152 |
| min_ic_breakeven_avax | 0.00035 |
| min_ic_breakeven_link | 0.00399 |

## Scenario 07: Drawdown Death Spiral

**Risk Management:** ✓ MITIGATED

**Finding:** Starting at -20% DD (NAV=$14417), scale=0.568. After 8 weeks of -3% gross/week: managed NAV=$14,417 (DD=-27.9%, scale=0.288) vs unmanaged NAV=$12,540. Managed saves $1,877 vs unmanaged. To recover to HWM from week-8 position at +3%/week gross: 20 weeks managed vs 40 weeks unmanaged. The asymmetric half-rate recovery DOES create a ratchet: -20 weeks LONGER to recover managed vs unmanaged (because scaled-down exposure limits upside capture). This is intentional — the scaler prioritises capital preservation over recovery speed.

**Key metrics:**

| Metric | Value |
|--------|-------|
| starting_dd | -0.2 |
| final_nav_managed | 14417.0 |
| final_nav_unmanaged | 12540.0 |
| final_dd_managed | -0.2792 |
| final_scale | 0.2877 |
| capital_saved_vs_unmanaged | 1877.0 |
| weeks_to_recover_managed | 20 |
| weeks_to_recover_unmanaged | 40 |
| recovery_lag_weeks | -20 |

---

## Overall Assessment

| Scenario | Driver | Risk Mgmt Response | Verdict |
|----------|--------|-------------------|---------|
| 1 BTC crash + alt pump | BTC long/short direction at rebalance | DD scaler may engage | Depends on positioning |
| 2 Extreme funding | Short book size | Shorts RECEIVE high funding (beneficial) | Mitigated |
| 3 Flash crash + V-recovery | Convex DD scaler | Locks in ~20-30% of crash; misses recovery | **Ratchet confirmed** |
| 4 Correlation spike | All-asset correlation | Weight inflation before caps; concentrated loss | Risk amplified |
| 5 Regime whipsaw | HMM+persistence lag | 2-period filter lags by design; CUSUM softens | Mitigated |
| 6 Liquidity crisis | AVAX/LINK position size | Granularity filter reduces thin turnover | Partially mitigated |
| 7 Death spiral | Convex + asymmetric recovery | Saves capital; creates recovery lag | **Ratchet confirmed** |

**Most dangerous scenarios for PRISM:** Scenarios 3 and 4.
- Scenario 3 (flash crash): the convex DD scaler is by design — it preserves capital.
  The ratchet is intentional trade-off: slower recovery in exchange for less extreme losses.
- Scenario 4 (correlation spike): this is PRISM's most dangerous scenario because
  the diversification assumption breaks down precisely when you need it most.
  The rolling-30d correlation estimate cannot respond fast enough to a same-week spike.

**Structural weaknesses to note:**
1. The `sqrt(N/(1+(N-1)*ρ))` divisor uses a 30-day rolling ρ — it will
   systematically underestimate tail correlation during liquidation cascades.
2. The HMM warm-start with previous parameters may slow adaptation to a new regime
   that structurally breaks the prior emission variance ordering.
3. High positive funding (Scenario 2) is actually favorable for the short book,
   but a sustained funding reversal (shorts pay) would be meaningful drag.
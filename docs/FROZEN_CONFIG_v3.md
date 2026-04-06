# PRISM Frozen Configuration v3 — 2026-04-05

**This document captures the exact configuration that passed all validation gates.**
**No parameter in this file may be changed without re-running the full validation suite.**
**If holdout has been evaluated, changing any parameter invalidates the holdout result.**

**v3 changes from v2 (2026-04-04):** Phase 1 "honest-numbers" recalibrations from
two deep research reports. Tiered per-asset transaction costs, funding rate carry
on short perp leg, convex drawdown scaling (DDmax -35%, exponent 1.5, 10% floor),
CPCV embargo increased to 2 weeks, stationary bootstrap CI added as supplementary
diagnostic. Zero optimized parameters added. All values from literature/market data.

**v2 is preserved in `docs/FROZEN_CONFIG.md` for cross-reference.**

---

## Validation Results at Freeze

| Gate | Result | Threshold |
|------|--------|-----------|
| CPCV | 15/15 positive (100%), mean Sharpe 1.365 +/- 0.625 | >=60% |
| PBO | 0.250 | < 0.30 |
| DSR | p ~ 0.000 (1 trial) | p < 0.05 |
| Regime stability | 4/4 cells positive (range 1.23–2.87) | >=3/4 |
| Bootstrap CI | Point 1.294, 95% CI [0.390, 2.187] | supplementary (excludes zero) |

Full pipeline IS backtest: Sharpe 1.25, CAGR 23.3%, MaxDD -15.6%, 194 weeks, $20K→$43.5K.

### Comparison to v2 freeze

| Metric | v2 (pre-Phase-1) | v3 (post-Phase-1) | Cause |
|--------|------------------|-------------------|-------|
| CPCV mean Sharpe | 1.420 | 1.365 | Embargo 1→2 weeks |
| PBO | 0.250 | 0.250 | Stable |
| IS Sharpe | 0.96 | 1.25 | Session 6 + tiered costs + funding |
| IS MaxDD | -14.0% | -15.6% | Convex DD (intentional) |
| Bootstrap CI | N/A | [0.39, 2.19] | New diagnostic |

---

## 1. Universe

```
DEFAULT_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
```

- Short-eligible (CFM nano perps): BTC, ETH, SOL, LINK
- AVAX: long-only (insufficient funding rate data for short signals — 90 days only)
- Data period: 2022-01-01 to 2026-01-01 (backfilled, 41K rows)
- Database: `data/prism.db` (SQLite)

---

## 2. Signal Books

**UNCHANGED from v2.** All 4 books (TFL, TFS, CTL, CTS) with identical signal
components, weights, activation gates, and multi-confirm logic. See v2 for full
signal specification.

Session 6 improvements (already in v2): CTS gate relaxation 3/4→2/4, TFL breadth
scaling, TFS autocorr scaling, CTL vol TS inversion, signal-agreement modulation.

---

## 3. Signal Normalization

**UNCHANGED from v2.** Carver forecast scaling, target_scale=0.50, cap=5.0x.

---

## 4. CUSUM Filter

**UNCHANGED from v2.** Symmetric, threshold=0.05, 14-day linear decay,
weight redistribution active.

---

## 5. Regime Classification

**UNCHANGED from v2.** Rule-based + 3-state diagonal HMM + blender (alpha=0.5).
Template weights LOCKED (same as v2).

---

## 6. Portfolio Construction

### 6.1 Conviction Scorer
**UNCHANGED from v2.** vol_stability^0.2 only.

### 6.2 Carver Position Sizing
**UNCHANGED from v2.** vol_target=0.15, max_per_asset=0.30, max_gross=2.0x.

### 6.3 Correlation Adjustment
**UNCHANGED from v2.** Ledoit-Wolf, 30d window, cap at 0.85.

### 6.4 Granularity Filter
**UNCHANGED from v2.** $50 minimum position notional.

### 6.5 Risk Management — CHANGED

| Control | Parameter | v2 Value | v3 Value |
|---------|-----------|----------|----------|
| Drawdown formula | formula | linear: `1.0 - DD/0.30` | convex: `1 - (DD/0.35)^1.5` |
| Drawdown DDmax | dd_full_exit | -30% | **-35%** |
| Drawdown convexity | exponent | 1.0 (linear) | **1.5** |
| Drawdown floor | floor | 0.0 (no floor) | **0.10 (10%)** |
| Drawdown recovery | asymmetric | Half rate | Half rate (unchanged) |
| Full liquidation | threshold | NAV < 50% initial | Unchanged |
| Vol spike | trigger/duration | 2x 60d vol, 5 days | Unchanged |
| Single-asset loss | threshold | -15% | Unchanged |

**Rationale:** Linear scaling at -25% DD gave only 17% exposure — practically cash
during routine crypto corrections. Convex delevering preserves 40% at -25% DD.
The 10% floor prevents permanent cash-lock that forfeits V-recovery capture.
Literature: Chassang (2019, NYU MinMax DD Control), Nystrup et al. (2019, Stanford).

### 6.6 Transaction Costs — CHANGED

**v2:** Flat 12 bps on `sum(|weights|)/2` (total gross as proxy for turnover).

**v3:** Per-asset tiered costs on actual weight deltas, tracking `prev_weights`:

| Asset | Round-trip cost (decimal) | Source |
|-------|--------------------------|--------|
| BTC | 0.0010 (10 bps) | CFM maker + slippage estimate |
| ETH | 0.0010 (10 bps) | CFM maker + slippage estimate |
| SOL | 0.0025 (25 bps) | Offshore venue spread + slippage |
| AVAX | 0.0025 (25 bps) | Offshore venue spread + slippage |
| LINK | 0.0040 (40 bps) | Thinnest liquidity in universe |

```python
# Per-rebalance cost:
cost = sum(|new_weight[i] - prev_weight[i]| * cost_bps[i]) for all assets
# First rebalance: prev_weights = 0 (entry from cash)
```

Implementation: `src/portfolio/costs.py :: compute_tiered_cost()`

### 6.7 Funding Rate Carry — NEW

Funding rate P&L on held SHORT positions (perps only):

```python
# Per-rebalance funding P&L:
funding_pnl = sum(|short_weight[i]| * funding_rate_ann[i] / 52) for short positions
# funding_rate_ann = daily_8h_rate * 3 * 365
# Positive funding (90% of time): shorts RECEIVE → income
# Negative funding: shorts PAY → cost
# Long positions (spot): no funding applies
```

Implementation: `src/portfolio/costs.py :: compute_funding_carry()`

Data source: Gate.io funding rates in `funding_rate` table (BTC, ETH, SOL, LINK:
4 years daily data; AVAX: 90 days only).

---

## 7. Validation Framework — CHANGED

### 7.1 CPCV
**Embargo changed:** 1 week → **2 weeks** (per López de Prado heuristic h ≈ 0.01T).
Purge unchanged at 1 week. N=6, k=2, 15 paths.

### 7.2 PBO
**UNCHANGED.** CSCV with S=8. Pass: PBO < 0.30.

### 7.3 DSR
**UNCHANGED.** Pass: p < 0.05. Trial count caveat: passes at 1, fails at >=2.

### 7.4 Regime Stability
**UNCHANGED.** 2×2 grid, pass: >=3/4 cells positive.

### 7.5 Bootstrap CI — NEW

Stationary bootstrap (Politis & Romano 1994) via `arch` package.
10,000 replications, 6-week expected block length.
Supplementary diagnostic — not a formal gate.

Implementation: `src/validation/bootstrap_ci.py :: sharpe_bootstrap_ci()`
CLI: `uv run python -m src validate bootstrap-ci`

---

## 8. Data Sources

**UNCHANGED from v2.**

---

## 9. Execution Parameters

**UNCHANGED from v2 except cost assumption:**

| Parameter | v2 Value | v3 Value |
|-----------|----------|----------|
| Backtest cost | 12 bps flat | Tiered (see §6.6) |
| Funding carry | Not modeled | Modeled (see §6.7) |
| All other params | Same | Same |

---

## 10. Parameter Budget

**UNCHANGED:** 13/25 hard cap. Phase 1 added zero optimized parameters.
All new values (cost tiers, DD exponent/floor/DDmax, embargo, block length)
are from literature or market microstructure, not from backtesting.

---

## 11. Holdout Discipline

**Pass criterion UPDATED for v3 CPCV mean:**
holdout Sharpe >= 70% of IS CPCV mean Sharpe = 0.70 × 1.365 = **0.956**.

**Prerequisites (status as of 2026-04-05 v3 freeze):**
1. CPCV pass (15/15, 100%) — DONE
2. PBO < 0.30 (0.250) — DONE
3. DSR p < 0.05 (p ~ 0) — DONE
4. Template weights frozen (this document) — DONE
5. Paper trading >= 4 weeks — NOT YET STARTED

---

## 12. New Files Added in Phase 1

| File | Purpose |
|------|---------|
| `src/portfolio/costs.py` | Tiered costs + funding carry functions |
| `src/validation/bootstrap_ci.py` | Stationary bootstrap CI for Sharpe |
| `tests/test_portfolio/test_costs.py` | 16 tests for cost/funding |
| `tests/test_validation/test_bootstrap_ci.py` | 7 tests for bootstrap CI |

**Total test count:** 479 passing (up from 449 in v2).

---

**This document is the v3 freeze point. Any modification to any parameter listed
above requires re-running `uv run python -m src validate full` and updating
the validation results table at the top of this file.**

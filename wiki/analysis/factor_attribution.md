# Factor Attribution Analysis
**Type:** analysis  **Updated:** 2026-04-07  
**Tags:** #factor #attribution #alpha #beta

## Summary
Jensen alpha, factor regressions, rolling betas vs BTC/ETH/SPY.

## Data (CSV excerpt)

```
parameter,coefficient,annualized,t_stat,p_value,significant_5pct
alpha,0.003135,0.163,1.963,0.0497,True
btc_mkt,-0.001575,,-0.035,0.9723,False
momentum,0.092829,,2.878,0.004,True
carry,-0.034215,,-1.745,0.0809,False
vol_factor,-0.053991,,-1.01,0.3127,False
size,0.018753,,0.262,0.7931,False
r_squared,0.1135,,,,
adj_r_squared,0.0871,,,,
n_obs,174.0,,,,

```

## Cross-references
- [[performance/v4_current]]
- [[architecture/validation_framework]]
## From: project_portfolio_allocation.md

Empirical allocation analysis run 2026-04-06 via `scripts/portfolio_weight_analysis.py`.
194 weekly rebalances, $20K NAV. Charts + CSV saved to `docs/portfolio_analysis/`.

**Why:** First full measurement of what the portfolio actually does vs. what the design
intends. Separates design parameters (template weights) from observed outputs (time-weighted
book authority, realized gross leverage, net exposure bias).

**How to apply:** Use these numbers as baseline for paper trading monitoring. If observed
regime distribution shifts materially (e.g. Trending > 30%), revisit signal calibration.
If gross leverage drops below 0.20x sustained, investigate CUSUM/DD scaling compression.

## Regime distribution (weekly rebalance dates)

| Regime | Weeks | % |
|--------|------:|--:|
| Choppy | 147 | 75.8% |
| Trending | 42 | 21.6% |
| Stress | 5 | 2.6% |

Consistent with spec design assumptions. Stress at 2.6% is low — consistent with 2022-2025
being mostly bull/recovery, not a prolonged bear.

## Time-weighted average book authority

(Observed; NOT design targets. Design targets locked in templates.py.)

| Book | Avg weight |
|------|----------:|
| CTL | 38.8% |
| CTS | 26.9% |
| TFL | 23.7% |
| TFS | 10.5% |

CTL dominates because Choppy = 76% of time × CTL 45% Choppy weight. This is intended
architecture — PRISM is fundamentally a mean-reversion strategy in its time-averaged form.

## Net exposure (market neutrality)

- Mean: +6.3% (near-neutral)
- 52% long / 48% short weeks
- Signal-agreement modulation is working — no systematic long bias despite 5 BTC/ETH-heavy assets

## Gross leverage

- Mean: 0.29x | Max: 1.04x
- Well below 2.0x hard cap
- Dominant compressors: CUSUM gating > convex DD scaling > granularity filter
- Realized vol: ~12-13% vs. 15% target (structural compression — not a bug)

## Asset directional bias

| Asset | Mean weight | Long % | Short % | Notes |
|-------|------------|-------:|--------:|-------|
| BTC | +2.95% | 60% | 38% | TFL lead-lag amplification |
| ETH | +2.11% | 56% | 42% | |
| SOL | -0.23% | 45% | 51% | TFS/CTS expansion → net short |
| AVAX | +1.39% | 49% | 46% | Excluded TFS/CTS; effectively long-only |
| LINK | +0.11% | 42% | 53% | TFS/CTS expansion → net short |

BTC/ETH are net long; SOL/LINK are net short. AVAX effectively long-only due to
TFS/CTS exclusion (insufficient funding rate history).

## Concentration

- Mean HHI: 0.309 (~3.2 effective assets vs. equal-weight 1/N = 0.20)
- Max HHI: 0.634 (stress periods when alts zeroed by granularity filter)
- 30% per-asset cap not binding in sustained way across 194 rebalances

## Monitoring implications

- If gross leverage drops below 0.20x for 8+ consecutive weeks: investigate compression chain
- If BTC % long drops below 50% sustained: check TFL signal integrity
- If Choppy rises above 85%: consider whether regime classifier needs recalibration
- If AVAX HHI contribution grows (after funding backfill): re-validate before including in TFS/CTS

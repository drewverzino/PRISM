# Monte Carlo Simulation
**Type:** analysis  **Updated:** 2026-04-07  
**Tags:** #monte-carlo #bootstrap #fan-chart

## Summary
Block bootstrap fan chart, metric distributions, drawdown/return probabilities. Key metrics: metadata={'n_sims': 5000, 'block_length_weeks': 6, 'periods_per_year': 52.0, 'warning': 'ALL RESULTS ARE IN-SAMPLE. Bootstrapped from the IS backtest return series. Not predictive of future performance. See CLAUDE.md §Rule 3.'}, observed={'sharpe': 1.2936410261499143, 'cagr': 0.2526747364001607, 'max_drawdown': -0.16200392880869985, 'calmar': 1.5596827697834923, 'sortino': 1.5619283459563091}, block_bootstrap_percentiles={'sharpe': {'p5': 0.5234851521087726, 'p10': 0.7043627132659884, 'p25': 0.9962035483262913, 'p50': 1.3117075570419643, 'p75': 1.6316987041179627, 'p90': 1.9154100848916769, 'p95': 2.055871468289892}, 'cagr': {'p5': 0.08442603453239553, 'p10': 0.12229463748857719, 'p25': 0.18208081949649263, 'p50': 0.25206934071257603, 'p75': 0.32855761781391823, 'p90': 0.398172309821979, 'p95': 0.44143196407752955}, 'max_drawdown': {'p5': -0.2636772069448266, 'p10': -0.23293971527901516, 'p25': -0.186560276092982, 'p50': -0.1506464031999729, 'p75': -0.1301717366784556, 'p90': -0.10970500142592836, 'p95': -0.08413545572767489}, 'calmar': {'p5': 0.3751123578340866, 'p10': 0.5915843972630387, 'p25': 1.0251709309734158, 'p50': 1.667825607809569, 'p75': 2.5067022754655572, 'p90': 3.5284412904779665, 'p95': 4.4378173097921065}, 'sortino': {'p5': 0.5074128247337338, 'p10': 0.713384178123294, 'p25': 1.0904631458473164, 'p50': 1.6132064865260647, 'p75': 2.3014138403462185, 'p90': 3.2376497699622804, 'p95': 3.976650689511059}}, iid_bootstrap_percentiles={'sharpe': {'p5': 0.4746184868172115, 'p10': 0.6532906747611531, 'p25': 0.9717674926560216, 'p50': 1.3226043516452375, 'p75': 1.6644314077804558, 'p90': 1.963321973176208, 'p95': 2.1505658945697297}, 'cagr': {'p5': 0.07127107047796007, 'p10': 0.10859701368185584, 'p25': 0.1755747812092472, 'p50': 0.25391823308628403, 'p75': 0.334477429469011, 'p90': 0.41107437660812046, 'p95': 0.4645142819814248}, 'max_drawdown': {'p5': -0.3105420702709375, 'p10': -0.2738134059795109, 'p25': -0.21908814839595758, 'p50': -0.16946338322921922, 'p75': -0.13857165271228575, 'p90': -0.10701329279733131, 'p95': -0.08040478486289716}, 'calmar': {'p5': 0.27095441178672364, 'p10': 0.442216361795673, 'p25': 0.8585765084256854, 'p50': 1.4672277743087556, 'p75': 2.3311451359737028, 'p90': 3.5047806541303284, 'p95': 4.769314268827369}, 'sortino': {'p5': 0.6658058200188853, 'p10': 0.987518846760751, 'p25': 1.5837473217080291, 'p50': 2.433436461765685, 'p75': 3.5143148701260634, 'p90': 4.991773371976853, 'p95': 6.100369535826491}}

## Key Metrics

```json
{
  "metadata": {
    "n_sims": 5000,
    "block_length_weeks": 6,
    "periods_per_year": 52.0,
    "warning": "ALL RESULTS ARE IN-SAMPLE. Bootstrapped from the IS backtest return series. Not predictive of future performance. See CLAUDE.md \u00a7Rule 3."
  },
  "observed": {
    "sharpe": 1.2936410261499143,
    "cagr": 0.2526747364001607,
    "max_drawdown": -0.16200392880869985,
    "calmar": 1.5596827697834923,
    "sortino": 1.5619283459563091
  },
  "block_bootstrap_percentiles": {
    "sharpe": {
      "p5": 0.5234851521087726,
      "p10": 0.7043627132659884,
      "p25": 0.9962035483262913,
      "p50": 1.3117075570419643,
      "p75": 1.6316987041179627,
      "p90": 1.9154100848916769,
      "p95": 2.055871468289892
    },
    "cagr": {
      "p5": 0.08442603453239553,
      "p10": 0.12229463748857719,
      "p25": 0.18208081949649263,
      "p50": 0.25206934071257603,
      "p75": 0.32855761781391823,
      "p90": 0.398172309821979,
      "p95": 0.44143196407752955
    },
    "max_drawdown": {
      "p5": -0.2636772069448266,
      "p10": -0.23293971527901516,
      "p25": -0.186560276092982,
      "p50": -0.1506464031999729,
      "p75": -0.1301717366784556,
      "p90": -0.10970500142592836,
      "p95": -0.08413545572767489
    },
    "calmar": {
      "p5": 0.3751123578340866,
      "p10": 0.5915843972630387,
      "p25": 1.0251709309734158,
      "p50": 1.667825607809569,
      "p75": 2.5067022754655572,
      "p90": 3.5284412904779665,
      "p95": 4.4378173097921065
    },
    "sortino": {
      "p5": 0.5074128247337338,
      "p10": 0.713384178123294,
      "p25": 1.0904631458473164,
      "p50": 1.6132064865260647,
      "p75": 2.3014138403462185,
      "p90": 3.2376497699622804,
      "p95": 3.976650689511059
    }
  },
  "iid_bootstrap_percentiles": {
    "sharpe": {
      "p5": 0.4746184868172115,
      "p10": 0.6532906747611531,
      "p25": 0.9717674926560216,
      "p50": 1.3226043516452375,
      "p75": 1.6644314077804558,
      "p90": 1.
```

## Cross-references
- [[performance/v4_current]]
- [[architecture/validation_framework]]
## From: project_monte_carlo.md

Monte Carlo simulation run 2026-04-06. N=194 weekly IS returns, 5000 IID + 5000 stationary block bootstrap (block=6w).
Script: `scripts/monte_carlo_simulation.py`. Outputs: `analysis/monte_carlo/`.
Fast re-run: `--returns-file analysis/monte_carlo/weekly_returns.csv` (skips pipeline).

**Why:** Assessed whether the IS Sharpe of 1.25-1.29 could be noise. Block p5 Sharpe = 0.52 > 0 confirms it is not.

**How to apply:** When interpreting any new backtest result, compare against these CIs. A Sharpe below 0.52 (the block p5) should be treated as potential degradation. A Sharpe above 2.06 (block p95) should be treated as suspicious.

## Observed metrics this run
Sharpe 1.29, CAGR 25.3%, MaxDD -16.2%, Calmar 1.56, Sortino 1.56.
Note: Observed Sharpe varies ~0.04 across pipeline runs due to HMM non-determinism (5 random restarts).

## Block bootstrap percentiles (p5/p25/p50/p75/p95)

| Metric     | p5    | p25   | p50   | p75   | p95   |
|------------|-------|-------|-------|-------|-------|
| Sharpe     | 0.52  | 1.00  | 1.31  | 1.63  | 2.06  |
| CAGR (%)   | 8.4   | 18.2  | 25.2  | 32.9  | 44.1  |
| MaxDD (%)  | -26.4 | -18.7 | -15.1 | -13.0 | -8.4  |
| Calmar     | 0.38  | 1.03  | 1.67  | 2.51  | 4.44  |
| Sortino    | 0.51  | 1.09  | 1.61  | 2.30  | 3.98  |

## Drawdown risk (IID bootstrap)
P(MaxDD > 10%) = 91.0%
P(MaxDD > 15%) = 65.5%
P(MaxDD > 20%) = 31.9%  — ~1-in-3 chance over 3.7yr IS period
P(MaxDD > 30%) = 5.9%   — manageable tail
P(MaxDD > 40%) = 0.6%   — rare

## Return probability (IID, ~3.7yr horizon)
P(CAGR > 8%)  = ~90%
P(CAGR > 15%) = ~80%
P(CAGR > 20%) = ~70%
P(CAGR > 30%) = ~47%

## Methodological notes
- IID bootstrap: draws weeks with replacement. Breaks autocorrelation (understates Sortino, overstates MaxDD tails).
- Block bootstrap: Politis-Romano stationary bootstrap, block=6w. Preserves regime autocorrelation. Use for CIs.
- IID good for: equity-curve fan charts (visual), return-probability horizons.
- Block good for: Sharpe/CAGR/Calmar CIs reported in any formal context.
- IID Sortino p50=2.43 vs block p50=1.61: IID intermixes loss weeks, understating left-tail severity.
- Block MaxDD p5=-26% tighter than IID p5=-31%: IID can cluster bad weeks by chance worse than regime structure does.

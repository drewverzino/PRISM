# Portfolio Layer Architecture
**Type:** architecture  **Updated:** 2026-04-11 (v5 pipeline refactor, Phase 2)
**Tags:** #portfolio #vol-target #kelly #cusum #conviction #granularity #pipeline-v4

## Summary
Portfolio combination pipeline: net forecast → conviction → vol-targeting → Kelly sizing → Ledoit-Wolf correlation → granularity filter → drawdown scaling. Target vol 15% annualized. Realized vol ~15-16% post-v5 unification (was ~12-13% pre-v5 under the simpler evaluate_portfolio.py pipeline).

## v5 Unified Pipeline (2026-04-11, Phase 2 complete)

**Single source of truth:** `src/portfolio/pipeline_v4.py::run_v4_pipeline` — all
three prior callers (`cli.py`, `autoresearch/evaluate_portfolio.py`,
`autoresearch/_pipeline.py`) are thin wrappers.

**Why unified:** Pre-v5 had three parallel v4 pipelines giving different numbers
for the same signal state:

| Pipeline | Pre-v5 Sharpe | Post-v5 Sharpe |
|----------|---------------|----------------|
| `cli.py._run_pipeline_v4` (production) | 1.246 | **1.246** |
| `evaluate_portfolio.py._run_pipeline` (Tier 2 harness) | 0.894 | **1.246** |
| `diagnose.py` via `_pipeline.py` | 0.875 | **1.246** |

Session 27 (autoresearch) discovered this divergence and session 28 (this refactor)
resolved it. See [[experiments/sessions/session_27_signal_saturation]] and
[[experiments/sessions/session_28_v5_pipeline_refactor]].

**Config surface** (keyword args to `run_v4_pipeline`):
- `nav_start=20_000`
- `rebal_threshold=0.02` (rebalance skip if max weight change < 2%)
- `cusum_threshold=0.05` (Phase 3+)
- `max_rebal_interval_days=14` (Phase 3+)
- `dd_full_exit=-0.35`, `dd_exponent=1.5`, `dd_floor=0.10` (Phase 3+)
- `base_vol_target=0.30` (scaled by N_full/N_trade)
- `ic_curation_threshold=0.08` (asset inclusion threshold)
- `enable_daily_mode`, `enable_risk_manager`, `enable_cusum_gating` (all False
  during Phase 2/3; flipped to True in Phase 4)

**Golden regression test:** `tests/test_portfolio/test_pipeline_v4.py::
TestWeeklyModeGolden::test_legacy_weekly_mode_matches_cli_baseline` pins
Sharpe 1.246381, CAGR 0.216656, Max DD -0.175639, n_weeks 247 to 1e-5 tolerance
(values from `autoresearch/notes/pre_v5_baselines.md`).

## Findings

### Combiner (`src/portfolio/combiner.py`)
- Computes net forecast per asset: weighted sum of 4 book scores using blended regime weights
- **Signal-agreement modulation** (session 5): CTS and TFS suppressed to 40% when opposing net direction of other 3 books. Full weight when agreeing.
- Weight redistribution: when CUSUM zeros CTL/CTS, weight redistributes to active books

### Conviction (`src/portfolio/conviction.py`)
- `conviction = |net_forecast|^0.5 × vol_stability^0.2`
- Scales position size, not signal direction
- `vol_stability` = inverse of rolling vol-of-vol (higher stability → higher conviction)

### Constructor (`src/portfolio/constructor.py`)
- **Vol targeting**: 15% annualized target vol
- **Adaptive vol scalar** (Level 5, v3): aggregate portfolio IC vs 252d mean → [0.5, 1.5] scalar, EWMA span=4
- **Position sizing**: `raw_weight = forecast × conviction × vol_target / (instrument_vol × sqrt(N_assets))`
- **Ledoit-Wolf shrinkage**: fitted on 30-day rolling window (sklearn), high shrinkage intensity (0.4-0.7) expected for N=5, T=30
- **Correlation-adjusted divisor**: `sqrt(N / (1 + (N-1) × rho))` using rolling 30d average pairwise correlation
- Hard caps: 30% gross notional per asset, 2.0× gross leverage
- **Granularity filter**: only take positions where `|weight| × NAV ≥ $50`. Only rebalance if `|target - current| ≥ 0.02`

### CUSUM Filter (`src/portfolio/cusum.py`)
- **Active**: `symmetric_cusum_filter(btc_daily_returns, threshold=0.05)` — fires ~71 events/year (measured 2021–2026; ~57/yr at the production 0.06 threshold, n=315 — the old "~15-25/yr" estimate was ~3× low, corrected 2026-07-03)
- CTL/CTS signals zeroed on non-event days (contrarian books only fire on significant BTC moves)
- **Inactive**: `adaptive_cusum_filter(k=2.5)` — tried and reverted (too restrictive at k=2.5)

### Risk Manager (`src/portfolio/risk.py`)
- **Drawdown scaling**: convex `scale = max(0.10, 1 - (DD/0.35)^1.5)`, floor=10%
  - At -15% DD → 72% exposure; at -25% DD → 40%; at -35% → 10% floor
  - Scale back up at half rate: +2% from trough → +1% scale
- **Circuit breakers**: correlation cap (avg pairwise > 0.85 → reduce 50%)
- **Funding cost gate**: on CFM nano perp short leg

### Transaction Costs
- Tiered per-asset: BTC/ETH 10bps, SOL/AVAX 25bps, LINK 40bps (round-trip)
- Funding carry modeled as P&L on short perp leg (positive funding = income for shorts)

### Parkinson Vol Estimator
- `σ²_daily = (1/(4×ln(2))) × (ln(H/L))²`, rolled over 21 days, annualized × sqrt(252)
- 5× more efficient than close-to-close for 24/7 crypto

## Cross-references
- [[architecture/signal_books]]
- [[architecture/regime_layer]]
- [[architecture/validation_framework]]
- [[performance/v4_current]]

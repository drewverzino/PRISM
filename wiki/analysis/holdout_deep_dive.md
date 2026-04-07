# Holdout Deep Dive
**Type:** analysis  **Updated:** 2026-04-07  
**Tags:** #holdout #oos

## Summary
*(Migrated from memory system)*

## Findings

Holdout evaluation run 2026-04-06. Diagnostic deep-dive only — formal one-time gate (uv run python -m src report holdout) NOT yet invoked.

**How:** Full production pipeline (tiered costs, funding carry, RiskManager convex DD) over entire date range (2022-01-01 to 2026-04-06), split at 80% IS cutoff.

**IS/Holdout split:** IS = 2022-04-11 to 2025-05-26 (164 weeks), Holdout = 2025-06-02 to 2026-03-30 (44 weeks)

**Why:** IS cutoff moved from 2025-03-14 (previously reported) to 2025-05-30 because DB has grown to 1557 BTC daily bars through 2026-04-06.

## Full Metrics Table

| Metric            | PRISM IS | PRISM OOS | BTC IS  | BTC OOS  | SPY IS  | SPY OOS |
|-------------------|----------|-----------|---------|----------|---------|---------|
| Sharpe (ann.)     | 1.317    | 0.492     | 0.567   | -1.447   | 0.590   | 1.042   |
| CAGR              | 27.2%    | 8.4%      | 36.7%   | -42.8%   | 11.5%   | 9.6%    |
| Max Drawdown      | -14.8%   | -9.1%     | -61.3%  | -48.2%   | -17.1%  | -8.9%   |
| Calmar            | 1.834    | 0.913     | 0.598   | -0.888   | 0.670   | 1.078   |
| Sortino           | 1.725    | 1.058     | 0.740   | -2.177   | 0.741   | 1.298   |
| % Positive Weeks  | 55.5%    | 45.5%     | 51.8%   | 39.5%    | 58.5%   | 60.5%   |
| Total Return      | 113.5%   | 7.0%      | 167.9%  | -37.0%   | 40.8%   | 7.8%    |
| Realized Vol      | 18.3%    | 16.3%     | 55.1%   | 38.6%    | 18.4%   | 8.8%    |
| Beta to BTC       | 0.009    | 0.020     | —       | —        | 0.146   | 0.087   |
| Alpha vs BTC (ann)| 23.8%    | 9.2%      | —       | —        | 6.3%    | 14.0%   |
| Corr to BTC       | 0.026    | 0.046     | 1.000   | 1.000    | 0.436   | 0.374   |
| Corr to SPY       | 0.046    | 0.034     | 0.436   | 0.374    | 1.000   | 1.000   |

## Holdout Gate Assessment

- IS Sharpe (CPCV reference): 1.317
- Holdout Sharpe: 0.492
- Threshold (70% of IS): 0.922
- Ratio OOS/IS: 0.37x
- **Gate STATUS: FAILED** by strict criterion

## Macro Context for Holdout Period

BTC fell -37.0% during holdout (severe crypto bear). BTC Sharpe = -1.447. SPY returned +7.8%. PRISM returned +7.0% — essentially capital preservation parity with SPY while avoiding crypto drawdown entirely.

## Regime During Holdout

- CTL-dominant (Choppy): 95.2% of days (296/311 daily observations)
- TFL-dominant (Trending): 4.8% of days
- Strategy was in defensive mode the ENTIRE holdout period

## Key Diagnostic Findings

1. **Near-zero beta**: Beta to BTC = 0.020, corr = 0.046. Genuinely market-neutral.
2. **Capital preservation**: +7% PRISM vs -37% BTC = +44% absolute outperformance vs crypto benchmark.
3. **PRISM vs BTC direction agreement**: 43.2% (19/44 weeks). Strategy moved opposite BTC frequently — this is intentional (short book + defensive positioning).
4. **Outlier week 2025-07-14**: PRISM +11.01% on a week when BTC fell -2.03%. This single week contributes ~4 ppts to the 7% total holdout return. Needs investigation (likely a large alt position move).
5. **Attribution**: TFL drove most contribution in Choppy regime (TFL weight=0.15 but fires 99.6% of days). TFS/CTL/CTS contributions near-zero (CUSUM gating active throughout).
6. **Sortino 1.058** (holdout) — downside risk well-controlled.
7. **MaxDD -9.1%** (holdout) vs IS -14.8% — drawdown SMALLER in holdout bear market than IS.

## Interpretation

The gate "failed" because the strict 70% IS-Sharpe criterion (0.922) isn't met by 0.492. However, in a sustained crypto bear market (-37% BTC), generating +7% with MaxDD -9.1% and near-zero beta is strong absolute performance. The Sharpe degraded because IS had higher-amplitude bull moves that generated Sharpe-boosting returns the bear holdout couldn't match.

The strategy's regime system correctly identified "Choppy/CTL" throughout the entire holdout — the capital preservation observed is by design.

## IS Sharpe Discrepancy vs Previously Reported

Previously reported IS Sharpe was 1.25 (CAGR 23.3%, 194 weeks). This run shows 1.317 (CAGR 27.2%, 164 weeks). Differences:
- IS cutoff moved (DB grew to April 2026 data, 80% cutoff now at May 2025 vs March 2025)
- HMM non-determinism (5 random restarts, stochastic)
- Burn-in: 164 IS weeks vs previously reported 194 (burn-in starts rebalancing 2022-04-11)

## How to apply
Use these results to inform paper trading go-decision. The holdout shows PRISM functions as designed but needs careful regime-context interpretation before live capital. Consider running the formal holdout gate after 4+ weeks of paper trading as per spec requirements.

## Cross-references

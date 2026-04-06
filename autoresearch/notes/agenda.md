# Research Agenda — Session 6
**Date:** 2026-04-04
**Diagnostic reference:** notes/diagnostic.md
**Evaluation function:** v2 (book-specific IC horizons, portfolio_score = geo_mean(sharpe,sortino,calmar) x cpcv_pct)

## Priority 1: TFS negative marginal Sharpe (-0.035) despite positive IC (0.048 at 3d)
- Source: Diagnostic Section 4 (marginal Sharpe) + Section 6 (dead weight: INVESTIGATE)
- Finding: TFS hurts the portfolio by -0.035 Sharpe despite correctly predicting 3d returns
- Signal-agreement modulation is already active — residual drag from:
  1. TFL|TFS correlation 0.152 (both trend signals, overlap in Trending regime 0.167)
  2. TFS may be systematically late vs TFL (TFL picks up trend first, TFS confirms too late)
  3. 3d IC peak vs 7d rebalance cadence — signal decays before execution
- Tracks: 12 (signal interaction — TFS timing vs TFL), 1 (signal improvement), 7 (ablation)
- Permission tier: A
- Estimated impact: HIGH — fixing -0.035 drag or removing TFS safely could add 0.02-0.04 Sharpe
- NOTE: Full TFS ablation needs PBO check (CTS ablation raised PBO 0.250->0.500)

## Priority 2: CTL is sole drawdown source (all 3 DDs >5% attributed to CTL)
- Source: Diagnostic Section 2 (drawdown attribution)
- Finding: Despite +0.214 marginal Sharpe, CTL causes all major drawdowns
- CUSUM zeroes CTL 92.3% of days — when it fires, it's high-conviction high-impact
- The -14.8% DD (2023-02-2023-10, 35 weeks) is the longest and deepest
- Tracks: 13 (stress testing), 10 (risk management), 1 (CTL signal improvement)
- Permission tier: A (analysis) / B (fixes)
- Estimated impact: medium — improving Calmar by reducing CTL DD peaks

## Priority 3: Vol over-utilization (130% — realized 19.6% vs target 15.0%)
- Source: Diagnostic Section 1
- Trending regime at 24.7% vol — significantly above 15% target
- Choppy at 17.5% — also above target
- Stress at 0.0% (no stress days classified in IS period)
- Tracks: 4 (portfolio construction — target_scale), 5 (regime parameters)
- Permission tier: B
- Estimated impact: medium — risk discipline, may improve MaxDD

## Priority 4: Unused data sources (Tier A research agenda items)
- Source: Research agenda 1.1, 1.2, 1.6, 2.3
- F&G asymmetric gating (1,461 rows, full coverage) — gate CTL/CTS activation
- DVOL VRP (2,924 rows BTC/ETH) — crypto-native fear metric for CTL-4
- Breadth as TFL confirmation — fs.breadth() exists, never called
- TFS autocorrelation scaling — proven pattern on TFL and CTS
- Tracks: 2 (signal expansion), 3 (data sources), 1 (signal improvement)
- Permission tier: A
- Estimated impact: variable

## Priority 5: TFL|TFS correlation 0.152 (above threshold, 0.167 in Trending)
- Source: Diagnostic Section 7
- Both are trend-following signals — overlap in the most important regime
- Reducing this would improve composite score via correlation penalty
- Tracks: 12 (signal interaction), 1 (signal improvement)
- Permission tier: A
- Estimated impact: low-medium

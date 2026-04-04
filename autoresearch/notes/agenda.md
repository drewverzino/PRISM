# Research Agenda — Session 5
**Date:** 2026-04-04
**Diagnostic reference:** notes/diagnostic.md
**Evaluation function:** v2 (book-specific IC horizons, portfolio_score = geo_mean(sharpe,sortino,calmar) × cpcv_pct)

## Priority 1: CTS negative marginal Sharpe (-0.15) despite IC 0.097 at 28d
- Source: Diagnostic sections 4, 6 (signal contribution + dead weight)
- Finding: CTS has the HIGHEST IC of any book but HURTS portfolio by -0.15 Sharpe
- Root causes to investigate:
  1. **CUSUM interaction:** 92.3% of CTL/CTS days zeroed → CTS rarely fires, but when it does the 32% Choppy weight is large relative to fire frequency
  2. **min-of-components blend:** Selects most extreme signal; if one component is wrong, the whole book fires strongly wrong
  3. **Activation gate 3/4:** Very high bar means CTS fires only at extreme consensus — but crypto extremes often persist (momentum continuation)
  4. **28d IC horizon vs 7d rebalance:** CTS predicts 28d forward returns but portfolio rebalances weekly — timing mismatch may cause early entries
- Tracks: 7 (ablation — can we just remove CTS?), 12 (signal interaction), 1 (signal improvement), 4 (CUSUM params)
- Permission tier: A (Track 7/12/1), B (Track 4)
- Estimated impact: HIGH — removing -0.15 Sharpe drag is the single highest-impact fix
- Approach: Start with ablation analysis (what happens if CTS weight → 0?), then investigate interaction mechanism

## Priority 2: TFS zero marginal contribution (-0.025) despite IC 0.066 at 3d
- Source: Diagnostic sections 4, 5 (signal contribution + IC horizons)
- Finding: TFS IC is strong at 3d but contributes -0.025 Sharpe (effectively zero)
- Root causes to investigate:
  1. **IC horizon mismatch:** TFS peaks at 3d but portfolio rebalances weekly — signal may have decayed before rebalance captures it
  2. **Multi-confirm 4/4 gate:** Very strict; when 3/4 agree TFS fires at 50%, when all 4 agree it fires 100% — but 4/4 agreement may be systematically late
  3. **Trending regime correlation:** TFL|TFS = 0.155 in Trending — in the regime where both get most weight, they're overlapping
  4. **Weight allocation:** TFS gets 20% Trending, 8% Choppy, 5% Stress — small allocation means even good signals have limited portfolio impact
- Tracks: 1 (signal improvement), 12 (signal interaction — TFL|TFS decorrelation), 7 (ablation if no fix found)
- Permission tier: A
- Estimated impact: MEDIUM — marginal damage is small, but fixing could add 0.02-0.05 Sharpe

## Priority 3: Choppy regime Sharpe improvement (0.55 over 75% of time)
- Source: Diagnostic section 3 (regime P&L decomposition)
- Finding: Choppy is 75% of time but only Sharpe 0.55 — improving it has outsized impact on overall portfolio
- Root causes:
  1. **CUSUM zeroing 92.3%:** CTL/CTS get 77% of Choppy weight but are CUSUM-gated almost always → weight redistribution sends most of it to TFL (15% Choppy) and TFS (8% Choppy) which have low Choppy weights for good reason
  2. **TFL not suited for Choppy:** TFL is a trend-follow book; in choppy markets it generates noise
  3. **After redistribution, effective Choppy allocation may be ~60-70% TFL:** This defeats the purpose of regime conditioning
- Tracks: 4 (CUSUM decay parameters), 12 (signal interaction in Choppy specifically)
- Permission tier: B (Track 4)
- Estimated impact: MEDIUM-HIGH — small Sharpe improvement in 75% of time has large effect on full-period metrics

## Priority 4: TFL|TFS correlation in Trending (0.155 > 0.15 threshold)
- Source: Diagnostic section 7 (cross-book correlation)
- Finding: In Trending regime where both get most weight (TFL 55%, TFS 20%), they correlate at 0.155
- This reduces effective diversification in the most important regime (Trending = 56% of P&L)
- Tracks: 12 (signal interaction), 1 (signal improvement to decorrelate)
- Permission tier: A
- Estimated impact: LOW — barely above threshold, but monitoring is warranted

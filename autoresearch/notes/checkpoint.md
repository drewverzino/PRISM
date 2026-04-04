# Autoresearch Checkpoint
**Updated:** 2026-04-04 01:30 (session start, after experiment 24)
**Branch:** autoresearch/20260404-0130

## Current State
- Best composite: -0.094639 (experiment 23)
- IC breakdown: TFL=0.061 TFS=0.015 CTL=0.030 CTS=-0.059
- Avg pairwise corr: 0.213
- Param count: 13/25
- Experiments this session: 0 run, 0 kept, 0 discarded

## Last 5 Experiments (from prior sessions)
| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| 20 | 1 | DISCARD | -0.107507 | TFS-2 pure funding momentum |
| 21 | 1 | NO EFFECT | -0.104733 | CTS gate scaling |
| 22 | 2 | NO EFFECT | -0.104733 | CTL alt weight redistribution |
| 23 | 2 | KEEP | -0.094639 | TFS-4 DXY momentum + 4/4 gate |
| 24 | 1 | DISCARD | -0.084997 | CTL max() combination |

## Failure Patterns (do NOT repeat)
- Market-wide signals inflate avg_corr (common factor across 5 assets)
- Spearman rank IC is scale-invariant — only signal LOGIC changes matter, not calibration
- CTS is structurally anti-predictive at 7d horizon (cycle signal, weekly IC penalizes)
- Volume z-score shared with TFL-4 inflates avg_corr (CTS-4 volume exhaustion)
- L/S ratio pct_change correlated with price momentum (CTS-3 L/S)
- Removing existing signal components hurts more than expected (load-bearing)
- Proportional weight redistribution preserves rank order (invisible to Spearman)
- max() vs weighted sum produces same rank order for non-negative components

## Track Status
| Track | Experiments | Consecutive Discards | Status |
|-------|-------------|---------------------|--------|
| 1 (Signal Improvement) | 15 | 7 (since keep at exp 13) | exhausted |
| 2 (Signal Expansion) | 8 | 0 (keep at exp 23) | active |
| 3 (Portfolio Construction) | 0 | 0 | N/A (already built) |
| 4 (Portfolio Sizing & Risk) | 0 | 0 | N/A (already built) |
| 5 (Regime Classification) | 0 | 0 | N/A (already built) |
| 6 (Validation & Robustness) | 0 | 0 | N/A (already built) |

## Next Hypotheses (ranked)
1. **TFL: TIPS 10y real yield momentum** → BTC/ETH only. Declining real yields = risk-on → TFL confirmation. Orthogonal to TSMOM and funding. Target: TFL IC +0.003, avg_corr neutral.
2. **CTL: Sentiment fear momentum** → fear_greed pct_change(7), BTC/ETH only. Rapid fear increase = capitulation → contrarian long. Different from fear_greed level. Target: CTL IC +0.003.
3. **CTS: Leverage ratio extreme** → Add leverage_ratio access to FeatureStore, use as CTS component. High leverage = crowded longs. BTC/ETH only.
4. **TFS: Recession probability momentum** → Rising recession prob = risk-off. Orthogonal to DXY/funding/TSMOM.
5. **CTL: TIPS real yield spike** → High real yield rise = risk-off → contrarian long (buy the macro panic).

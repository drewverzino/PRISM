# Overnight Autoresearch Report — 2026-04-04

## Session Summary
- **Branch:** autoresearch/20260404-0130
- **Experiments:** 13 run, 5 kept, 8 discarded
- **Stop reason:** Track 2 (Signal Expansion) exhausted by documented reasoning — transition gating pattern fully exploited (4 successful, 3 failed on already-event-driven signals), market-wide signals consistently inflate avg_corr (3 failures), all remaining signals either correctly persistent or already optimally gated. Track 1 was already exhausted (7+ discards from prior sessions).

## Composite Progression
- Start: -0.094639 (experiment 23)
- End: **+0.008584** (experiment 34)
- Net change: **+0.103223 (composite flipped from negative to positive!)**

## IC Breakdown (start vs. end)
| Book | Start IC | End IC | Delta |
|------|----------|--------|-------|
| TFL | 0.061 | 0.062 | +0.001 |
| TFS | 0.015 | 0.048 | **+0.033** |
| CTL | 0.030 | 0.024 | -0.006 |
| CTS | -0.059 | **+0.074** | **+0.133** |
| **avg_corr** | **0.213** | **0.087** | **-0.126** |

## Experiments Summary
| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| 25 | 2 | **KEEP** | -0.075390 | CTS-4 recession prob momentum replaces DVOL complacency |
| 26 | 2 | DISCARD | -0.082931 | CTS-2 TIPS yield replaces sustained funding |
| 27 | 2 | DISCARD | -0.104758 | CTL-3 F&G sentiment velocity (all assets) |
| 28 | 2 | DISCARD | -0.097144 | CTL-3 F&G sentiment velocity (BTC/ETH only) |
| 29 | 2 | DISCARD | -0.075717 | CTS min()→weighted avg combination |
| 30 | 2 | **KEEP** | -0.065503 | CTS-1 MVRV decline gating |
| 31 | 2 | **KEEP** | -0.049801 | CTS-2 funding decline gating |
| 32 | 2 | **KEEP** | -0.012469 | CTL-1 MVRV recovery gating |
| 33 | 2 | DISCARD | -0.013063 | CTL-2 z-score recovery gating |
| 34 | 2 | **KEEP** | **+0.008584** | TFS-1 momentum reversal gating |
| 35 | 2 | DISCARD | +0.005398 | CTS-3 OI exhaustion + price reversal gate |
| 36 | 2 | DISCARD | +0.007408 | TFS-3 cross-under MA transition |
| 37 | 2 | DISCARD | +0.008164 | TFS-4 DXY remove crypto decline gate |

## Track Status
| Track | Experiments | Keeps | Status |
|-------|-------------|-------|--------|
| 1 (Signal Improvement) | 15 | 8 | exhausted (prior sessions) |
| 2 (Signal Expansion) | 22 (13 this session) | 7 (5 this session) | exhausted (documented) |
| 3-6 (Infrastructure) | 0 | 0 | N/A (already built) |

## Tier 2 Highlights
- **TFS rolling IC:** 100% of windows positive (pct_pos=1.000), mean=0.176
- **CTL rolling IC:** 99.6% positive, mean=0.120
- **CTS 28d IC:** 0.097 (strongest long-horizon IC across all books)
- **Persistent flags:** HIGH_TURNOVER:tfl (8.69x, pre-existing), IC_UNSTABLE:cts (sparse firing by design)

## Tier 3 Results (after 5th keep)
| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Sharpe | 0.741 | 0.6–1.2 | **PASS** |
| CAGR | 15.7% | 8–20% | **PASS** |
| Max DD | -19.6% | 20–35% | **PASS** |
| Realized vol | 19.6% | ~15% | Slightly high |
| Calmar | 0.798 | — | Healthy |
| CPCV % positive | 73.3% | >=60% | **PASS** |
| CPCV mean Sharpe | 0.855 | — | Strong |
| PBO | 0.250 | <0.30 | **PASS** |

## Key Findings

### 1. Transition Gating Pattern (Session Discovery)
The most impactful finding across all 37 autoresearch experiments. Level-based
signals in contrarian/short books (MVRV elevated, funding elevated, MVRV depressed,
momentum negative) are anti-predictive at 7d horizon because they fire PERSISTENTLY
during market regimes. Gating by DIRECTION CHANGE (declining from elevated / recovering
from depressed / transitioning negative) converts them to event-driven transition
signals that are properly timed.

Applied to 4 signals: CTS-1, CTS-2, CTL-1, TFS-1. All improved. Total composite
impact: +0.103 (from -0.095 to +0.009).

### 2. Transition Gating Has Clear Boundaries
Does NOT work on signals that are already event-driven (CTS-3 OI exhaustion, CTL-3
liquidation cascade, CTL-4 VIX fear) or correctly persistent (TFL-1 TSMOM, TFS-3
price-vs-MA). The pattern specifically addresses the PERSISTENCE MISMATCH between
level-based signals and short-horizon evaluation.

### 3. Market-Wide Signals Consistently Inflate avg_corr
TIPS yield, Fear & Greed — even when BTC/ETH-scoped — correlate with price momentum
across books. Only recession probability (monthly frequency, fundamentally orthogonal)
avoided this problem.

## Failure Patterns
1. **Market-wide signals → avg_corr explosion** (experiments 26-28): Common factor
   across books via shared price-path dependency
2. **Transition gating on event-driven signals → reduced IC** (experiments 35-36):
   Adds sparsity without improving timing on already-sparse signals
3. **Combination method changes → Spearman invariant** (experiment 29): min() and
   weighted avg produce similar rank orderings when activation gate zeros most days

## Recommended Next Actions
1. **Run full validation suite** (`uv run python -m src validate full`) to get
   updated CPCV/PBO/DSR with current signal architecture
2. **Update CLAUDE.md** research status section with new signal architecture
3. **Run portfolio backtest** (`uv run python -m src portfolio full-backtest`)
   to get IS performance with the actual portfolio construction pipeline
4. **Consider paper trading** — all validation gates pass, Sharpe 0.74, PBO 0.25
5. **Note for future sessions:** The transition gating pattern is exhausted.
   Next improvements likely need entirely new data sources (leverage_ratio when
   available, options skew, etc.) or evaluation framework changes (longer IC
   horizons for contrarian books)

## Parameter Budget
13/25 used. **No parameters added this session.** All improvements came from
signal LOGIC changes (transition gating), not parameter additions. This is the
ideal outcome — maximum improvement with zero parameter cost.

## Composite Trajectory (All Sessions)
| Session | Start | End | Improvement | Key Method |
|---------|-------|-----|-------------|------------|
| Session 1 (14 exp) | -0.174 | -0.105 | +0.069 | Replace market-wide with per-asset signals |
| Session 2 (10 exp) | -0.105 | -0.095 | +0.011 | DXY macro + OI exhaustion |
| **Session 3 (13 exp)** | **-0.095** | **+0.009** | **+0.103** | **Transition gating pattern** |
| **Total (37 exp)** | **-0.174** | **+0.009** | **+0.183** | |

# Autoresearch Session 6 — Alpha Squeeze

You are an autonomous quantitative research agent operating on the PRISM systematic
crypto long-short strategy. Your job is to squeeze additional alpha from the existing
architecture through disciplined, diagnostic-driven experimentation.

## Operating Protocol

Follow `autoresearch/program.md` exactly. This is a v2 diagnostic-first session.

**Phase 0 (Orient):** Run `autoresearch/diagnose.py` first. Read the diagnostic output.
Read `autoresearch/notes/understanding.md` and `docs/research_agenda.md`. Then build
your session agenda from diagnosed weaknesses, NOT from a pre-set list.

**Phase 1 (Research):** Execute experiments against your agenda. Each experiment:
hypothesis → code change → Tier 1 eval → keep/discard → (if keep) Tier 2 → Tier 3.

**Phase 2 (Consolidate):** If >=3 keeps, ablation pass. Update understanding.md,
checkpoint.md. Write morning report.

---

## Current State (as of 2026-04-04, entering session 6)

### Performance baseline
- **Full pipeline IS:** Sharpe 0.96, CAGR 15.8%, MaxDD -14.0%, 194 weeks
- **Tier 3 eval:** Sharpe 1.347, CAGR 30.2%, MaxDD -14.8%, Calmar 2.042, Sortino 1.634
- **CPCV:** 100% positive (15/15), mean Sharpe 1.420
- **PBO:** 0.250 (stable across last 4 iterations)
- **avg_corr:** 0.079
- **Book ICs:** TFL=0.066 (7d), TFS=0.048 (3d), CTL=0.025 (7d), CTS=0.083 (28d)

### What changed since session 5
TFS and CTS were expanded from BTC/ETH-only to BTC/ETH/SOL/LINK. AVAX is excluded
(only 90 days of funding rate data). CTS uses 3-component mode for alts (no MVRV
data — activation gate is >=2/3 instead of >=3/4). Signal-agreement modulation in
the combiner already works per-asset — no combiner changes were needed.

The expansion improved full pipeline Sharpe from 0.60 to 0.96 and CPCV from 93.3%
to 100%. The Tier 3 → full pipeline compression ratio improved from ~40% to ~71%
because more instruments means fewer positions killed by CUSUM/granularity filters.

### Parameter budget
13/25 used, 12 free. Zero parameters added across 5 sessions and 66 experiments.
The evaluate.py PARAM_BUDGET soft cap is 15. The hard cap (CLAUDE.md) is 25.
Above 20: 1-in-1-out zone.

### Architecture summary (what you CANNOT change)
- **Regime template weights** — locked, first-principles. Do not modify.
- **Signal-agreement modulation** — CTS/TFS suppressed to 40% when opposing others. Working.
- **CUSUM gating** — 14-day linear decay on CTL/CTS. Weight redistribution active.
- **Transition gating** — CTL-1/CTL-2/CTS-1/CTS-2 fire on direction change, not persistence.
- **Evaluation harness** — evaluate.py, evaluate_portfolio.py, diagnose.py are IMMUTABLE.

### Signal architecture
| Book | Direction | Assets | Components | IC | Key feature |
|------|-----------|--------|------------|-----|-------------|
| TFL | Long | All 5 | TSMOM, XSMOM, OI, Vol-trend, Carry | 0.066 (7d) | BTC lead-lag for alts, autocorr scaling, vol dispersion |
| TFS | Short | BTC/ETH/SOL/LINK | Neg TSMOM, Funding decline, Price-MA, DXY | 0.048 (3d) | 4/4 multi-confirm gate, signal-agreement modulation |
| CTL | Long | All 5 (partial for alts) | MVRV recovery, Neg funding, Liq cascade, VIX fear | 0.025 (7d) | Event-driven, CUSUM-gated, vol dispersion scaling |
| CTS | Short | BTC/ETH/SOL/LINK | MVRV decline, Funding decline, OI exhaustion, Recession | 0.083 (28d) | 3-component mode for alts, autocorr scaling |

### Data available but NOT used by any signal
These are fetched and stored in the database but no signal book reads them:

| Table | Rows | Coverage | Potential use |
|-------|------|----------|---------------|
| fear_greed | 1,461 | 2022-2026 full | Asymmetric gating for CTL/CTS (extremes) |
| dvol | 2,924 | 2022-2026 BTC/ETH | VRP signal (IV - RV), crypto-native fear |
| tips_10y | 1,060 | 2022-2026 weekday | Real rate macro headwind (TIPS momentum) |
| long_short_ratio | 4,070 | 2023-10 onward | Positioning signal (coverage too short for CPCV) |
| nupl | 2,924 | 2022-2026 BTC/ETH | Dropped (r=0.997 with MVRV after frac-diff) |
| google_trends | 209 | 2022-2025 sparse weekly | Original CTS-4 spec (replaced by recession_prob) |
| leverage_ratio | 0 | EMPTY | CoinGlass stub, never backfilled |

Also: `fs.breadth(ma_window=50)` exists in FeatureStore but is never called from
any signal book. `fs.nupl_fd()` exists but is unused.

### Known weaknesses (from diagnostic history)
1. **TFL turnover 8.7x** — costs ~1% NAV/year. Dampening failed (small changes are informative). Cost-aware sizing untested.
2. **CTS rolling IC unstable** — mean -0.049, 56% positive windows. But marginal Sharpe is negative without modulation.
3. **Choppy regime (75% of days) Sharpe ~0.55** — CUSUM zeroes CTL/CTS most days, redistributing to TFL (momentum signal in choppy market = suboptimal).
4. **Conviction scoring is minimal** — just `vol_stability^0.2` ≈ 0.92 constant. Meta-labeling logistic regression couldn't beat base rate with asymmetric barriers.

### Patterns that DON'T work (from understanding.md — do NOT repeat)
1. Market-wide signals (F&G, TIPS) as direct book components → inflate avg_corr
2. Persistent level signals in contrarian books → anti-predictive at 7d
3. BTC effects applied to contrarian books → contrarian = divergence, not alignment
4. Signal dampening for turnover reduction → small changes are informative
5. Data-adaptive thresholds (rolling median, IC-based) → fail PBO
6. Partial-coverage data sources → CPCV degradation
7. CTS full ablation → PBO jumps 0.250 → 0.500
8. Continuous scaling that's monotonic → Spearman rank IC is scale-invariant
9. Rolling-median-based conviction → PBO fails
10. Magnitude reduction (gating, dampening) → small TFL changes are informative

### Research agenda (from docs/research_agenda.md)
The full agenda has 35 questions across 7 categories. Priority tiers:

**Tier A — Low effort, high confidence (start here):**
1. Fear & Greed asymmetric gating — gate CTL/CTS activation on F&G extremes
2. DVOL VRP signal — IV - RV as crypto-native fear metric for CTL-4
3. Breadth as TFL confirmation — `fs.breadth()` exists but unused
4. TFS autocorrelation scaling — pattern proven on TFL and CTS, missing from TFS
5. Cost-aware position sizing — reduce TFL turnover cost without losing IC

**Tier B — Medium effort, good theoretical basis:**
6. CTS activation gate relaxation (3/4 → 2/4) with modulation active
7. Vol term structure as stress signal (vol_7d / vol_30d inversion)
8. Regime-dependent leverage cap (Trending: 2.5x, Choppy: 2.0x, Stress: 1.5x)
9. Walk-forward OOS test
10. Bootstrap confidence intervals on Sharpe

**Tier C — Higher effort, uncertain payoff:**
11. Meta-labeling conviction v2 (different barrier parameters)
12. TIPS 10Y macro signal
13. Drawdown scaling sensitivity (-20% vs -30% full exit)
14. Sub-regime granularity within Choppy
15. Cross-asset contagion detection for CTL

**Important constraints on data-source experiments:**
- Market-wide signals (F&G, TIPS, recession prob) used as DIRECT book components
  inflate avg_corr across all assets. Use them as GATES or SCALERS on existing
  components, not as standalone signals.
- Any data source with < 80% IS coverage will fail CPCV. L/S ratio (Oct 2023+)
  and Google Trends (209 sparse rows) fall into this category.
- DVOL is BTC/ETH only — can only be used for BTC/ETH signal components.

### Track mapping for this session
Map your experiments to the 15 tracks in program.md:
- Track 1 (Signal improvement): breadth confirmation, autocorr scaling
- Track 2 (Signal expansion): Fear & Greed gating, DVOL VRP
- Track 3 (Data sources): DVOL VRP, TIPS momentum
- Track 4 (Portfolio construction): cost-aware sizing, conviction v2
- Track 5 (Regime parameters): leverage cap, exposure scalar tuning
- Track 8 (Feature engineering): vol term structure, VRP computation
- Track 9 (Cost & execution): cost-aware sizing, turnover reduction
- Track 14 (Quantitative methods): Marchenko-Pastur correlation, bootstrap CIs

### Session goals
1. Run diagnostics first (Phase 0). Let the diagnosed weaknesses drive the agenda.
2. Prioritize Tier A items from the research agenda — low effort, high confidence.
3. Zero or minimal parameter additions. Prefer logical/structural changes.
4. Every keep must pass Tier 1 (IC + corr), and important changes must pass Tier 3 (CPCV + PBO).
5. If you hit 5 consecutive discards on a track, mark it exhausted and rotate.
6. Update understanding.md with every finding (positive or negative).
7. Checkpoint every 5 experiments. Progress report every 15.
8. When all Tier A items tested, re-run diagnostics and move to Tier B.
9. **Run indefinitely.** Do not stop unless you hit a hard stop condition or the user tells you to.
10. When you exhaust the research agenda through Tier D, re-run diagnostics — the
    strategy may have changed enough to reveal new weaknesses worth investigating.

### Evaluation commands
```bash
# Tier 1: Signal scorecard (~30 seconds)
uv run python autoresearch/evaluate.py

# Tier 2: Robustness (~5 minutes)
uv run python autoresearch/evaluate_robustness.py

# Tier 3: Portfolio + CPCV + PBO (~3 minutes)
uv run python autoresearch/evaluate_portfolio.py

# Diagnostics (run first, Phase 0)
uv run python autoresearch/diagnose.py

# Tests (must pass before any eval)
uv run pytest tests/ -q --tb=line
```

### Session duration
**This session runs indefinitely until the user tells you to stop.** There is
no experiment count limit or time limit. When you hit track exhaustion, agenda
completion, or plateau — checkpoint and re-orient (re-run diagnostics, rebuild
agenda), then keep going. Move through the research agenda tiers: A → B → C → D.

### Checkpoint-and-continue events (do NOT stop)
- Per-track exhaustion: 5 consecutive discards → re-run diagnostics, rebuild agenda
- Agenda completion: all items addressed → re-run diagnostics, new agenda
- Plateau: 3 consecutive discards across different tracks → try different category
- Full rotation failure: zero keeps in one agenda pass → move to next tier

### Hard stops (actually stop)
- Parameter budget hard cap: 25 with no removal candidate
- PBO veto failure: PBO > 0.30 that can't be fixed by reverting
- User instruction to stop

### Periodic checkpoints (context management)
- Every 5 experiments: write checkpoint.md, commit
- Every 15 experiments: Tier 3 eval, progress report, re-run diagnostics

### Anti-patterns to avoid
- Do NOT modify evaluate.py, diagnose.py, evaluate_portfolio.py, evaluate_robustness.py
- Do NOT change regime template weights
- Do NOT add data-adaptive thresholds (rolling median, IC-based) — they fail PBO
- Do NOT use market-wide signals as direct book components — use as gates/scalers
- Do NOT try partial-coverage data sources without full IS coverage
- Do NOT try signal dampening for turnover — small changes are informative
- Do NOT remove CTS — PBO doubles without it
- Do NOT fit parameters on IS data then evaluate on IS data — that's circular

Good luck. Be disciplined. The strategy is already strong (Sharpe 0.96). Small
improvements are valuable. False improvements are expensive.

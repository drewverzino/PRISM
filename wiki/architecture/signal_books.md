# Signal Books Architecture
**Type:** architecture  **Updated:** 2026-04-07  
**Tags:** #signal #books #tfl #tfs #ctl #cts

## Summary
*(Populated from memory migration)*

## Findings

## Cross-references

## From: project_ic_hierarchy.md

## The five levels of the signal stack

| Level | What adapts | IC window | Status | Key finding |
|-------|------------|-----------|--------|-------------|
| 1 — Horizon blend | 7d/14d/28d within TFL-1 | 63d | **IMPLEMENTED (v3)** | CPCV +0.022. 28d IC crossed zero → gated off |
| 2 — Asset weights | Per-asset sizing within books | 63d | DEFERRED | K=5 too small (SE ~0.126). Viable at K>=10 |
| 3 — Book weights | TFL/TFS/CTL/CTS allocation | 63d | **IMPLEMENTED (v2)** | Monthly IC gating all books |
| 4 — Regime scalars | Trending/Choppy/Stress exposure | IC ratio | DEFERRED | Violates Rule 6 (locked templates) |
| 5 — Vol target | Strategy-wide risk budget | 252d | **IMPLEMENTED (v3)** | MaxDD -22.6%→-16.0%. Vol compresses in low-IC |

## Why this ordering

- Level 5 > Level 2: aggregate portfolio IC (pooled over K=5 × 4 books) has SE ~0.03,
  vs per-asset SE ~0.126. Stability makes L5 the most likely to generalise OOS.
- Level 5 > Level 4: L5 responds to REALIZED signal quality, independent of regime
  classification accuracy. L4 effectiveness tied to HMM OOS accuracy.
- Level 2 deferred: James-Stein shrinkage at K=5 has high variance. Becomes viable
  at K>=10 (synergistic with universe expansion).
- Level 4 deferred: modifying cross-book allocation based on IS IC is effectively
  optimizing template weights — violates Rule 6.

## Key result: decay slope is structural

| Config | Decay slope (SR/yr) | p-value | CPCV mean |
|--------|--------------------:|---------|-----------|
| v2 (L3 only) | -0.372 | 0.000 | 1.328 |
| v3 + L1 | -0.386 | 0.000 | 1.350 |
| v3 + L1 + L5 | -0.354 | 0.000 | 1.405 |

Three IC levels moved the slope from -0.372 to -0.354 — directional improvement but
still highly significant. Root cause: Q3/4 2023-2024 concentration (rolling 52w SR
peaked ~3.0, now ~1.0). This is a property of the return distribution over time
(favorable regime composition in one period), not signal weight misallocation.

**Conclusion:** IC gating improves robustness (CPCV, MaxDD) but cannot fix period
concentration. The decay slope FAIL is structural and should be accepted.

Why: Multi-level IC adaptivity was the leading hypothesis for decay suppression.
How to apply: Do not pursue further IC gating levels for decay slope improvement.
Focus on CPCV/PBO robustness and drawdown control instead.

## From: project_technical_decisions.md

## Data sources

**MVRV/NUPL**: Use Coin Metrics Community `CapMVRVCur` (free, covers BTC+ETH).
DO NOT use `CapRealUSD` (paywalled, 403 on Community tier as of 2026).
NUPL derived as `(MVRV - 1) / MVRV`. Endpoint: `community-api.coinmetrics.io/v4/timeseries/asset-metrics`.

**CoinGlass**: Hobbyist tier ($29/mo) required for aggregate OI/liq/leverage data.
Currently configured as a stub — fetcher exists but skips gracefully when API key absent.
User does not currently have a CoinGlass key; using Gate.io public API as substitute.

**FRED**: API key is active (`FRED_API_KEY` in `.env`). Two series: `DFII10` (daily TIPS 10Y real yield, drop "." missing values) and `RECPROUSM156N` (monthly recession prob, forward-filled to daily; extend fetch start by 1 month to ensure coverage).

**Gate.io**: `funding_rate.rate` = daily average of three 8h payments. Annualize as `rate * 3 * 365`. Pagination: only pass `to_ts` (not both `from_ts` and `to_ts`) to avoid oldest-first mode.

**Binance/Bybit**: Blocked from US IPs (451/403). Do not attempt to use their futures APIs.

## Schema column names (important — many renames happened during dev)

| Table | Key columns |
|-------|-------------|
| `funding_rate` | `rate` (daily avg, not annualized) |
| `open_interest` | `oi` |
| `liquidations` | `liq_long`, `liq_short`, `liq_total` |
| `long_short_ratio` | `ratio` |
| `fear_greed` | `value`, `classification` |
| `dvol` | `dvol` |
| `mvrv` | `mvrv` |
| `nupl` | `nupl` |
| `tips_10y` | `yield_value` |
| `recession_prob` | `prob` |
| `google_trends` | `svi` |
| `vix`, `dxy`, `cme_basis` | `close` |

## Signal design decisions

**CTL-2 (`_ctl_funding_extreme`) uses absolute thresholding, not z-scoring.**
Reason: signal fires when funding drops below -40% APR (a level-based condition).
Z-scoring a persistent extreme collapses to 0 — wrong behavior.

**TFS/CTS expanded to BTC/ETH/SOL/LINK (2026-04-04).** AVAX excluded (90d funding data).
Diagnostic-first: measured per-asset IC before code changes. All gates passed.
Session 5 exp 74 failure was caused by AVAX data gap + no pre-validation.
CTS uses `_MVRV_SYMBOLS` frozenset to control which assets get CTS-1 (MVRV).

**Universe expansion shotgun data pull (2026-04-06).** 16 candidates probed via
`GET /futures/usdt/contracts` (no limit param -- passing limit=500 returns 400).
MATIC_USDT does NOT exist on Gate.io -- rebranded to POL_USDT Sep 2024.
`src/config.py` GATE_SYMBOL_MAP now has 20 entries (5 core + 15 confirmed).
YF_SYMBOL_MAP has 23 entries. Script: `scripts/universe_expansion_pull.py`.
FULL coverage (spot+perps from Jan 2022): ATOM, DOGE, DOT, FIL, LTC, NEAR, OP, TRX, UNI, XRP.
Note: universe expansion failed at portfolio level (see CLAUDE.md). Data is infrastructure only.

**CTL/CTS activation gate.** >=2 of 4 components with |value| > 0.462 (tanh(0.5)) -> 1.0; exactly 1 -> 0.30; 0 -> 0.0. CTS uses >=3/4 for BTC/ETH, >=2/3 for alts (no MVRV) with min-of-components blend.

**TFS multi-confirm.** >=3/4 active -> 50%, 4/4 -> 100%, <=2 -> 0%. 4 signals: neg. TSMOM, DXY momentum, funding decline, breadth deterioration.

**MVRV/NUPL redundancy resolved:** Dropped NUPL from CTL-1/CTS-1 (r=0.997 with MVRV after frac-diff). Uses frac-diff MVRV only.

**CTS-1 window 252d (not 63d).** Annual context prevents persistent firing during sustained bull markets. Z-score requires elevation vs full-year distribution.

**CTS-3 OI exhaustion replaces leverage crowding.** Event-driven (price at 28d high + OI declining) instead of persistent L/S ratio signal. Reduced avg book correlation by 0.04.

## Transition gating pattern (session 3 discovery, 2026-04-04)

**Key finding:** Level-based signals in contrarian/short books fire PERSISTENTLY during
regimes, making them anti-predictive at 7d horizon. Gating by DIRECTION CHANGE converts
them to event-driven transition signals. Applied to 4 signals:

| Signal | Gate | Mechanism |
|--------|------|-----------|
| CTS-1 | MVRV elevated AND 14d declining | Fires at bull-to-bear transition |
| CTS-2 | Funding elevated AND 14d declining | Fires at crowded-to-unwinding transition |
| CTL-1 | MVRV depressed AND 14d recovering | Fires at bear-to-recovery transition |
| TFS-1 | 7d momentum negative AND 14d was positive | Fires at trend break, not persistent bear |

**CTS-4 replaced DVOL complacency with recession probability momentum** (30d pct_change,
gated by price above 63d MA). Monthly frequency is orthogonal to daily crypto signals.

## Signal-agreement modulation (session 5 BREAKTHROUGH, 2026-04-04)

**Key finding:** CTS had IC 0.097 (strong) but marginal Sharpe -0.15 due to opposing
TFL's long signals. Full ablation (removing CTS) improved IS Sharpe but PBO jumped
from 0.250→0.500 — proving CTS is essential for OOS path diversification.

**Solution:** In combiner, CTS and TFS are suppressed to 40% of signal when they
oppose the net direction of the other 3 books. Full weight when agreeing.
Zero new parameters. Purely logical decision tree.

**Effect:** +0.160 Sharpe, +3.0pp MaxDD improvement, CPCV 80%→93.3%.
Enabled safe Choppy exposure increase from 0.70→0.80.

**Pattern validated:** Portfolio-level construction > signal-level optimization
once signals have reached plateau. Signal-level improvements saturated after
session 4 (50 experiments). Session 5 breakthrough came from how signals interact.

## BTC lead-lag for TFL alt signals (session 5, Track 11)

Non-BTC assets scaled by BTC 7d momentum z-score (range [0.5, 1.5]).
BTC itself unaffected (no double-counting). BTC momentum changes lead
alt price moves by 1-3 days. Zero new parameters.

**Asymmetric behavior discovered:** Works for TREND books (momentum propagation)
but FAILS for CONTRARIAN books (contrarian = divergence, not alignment).

## Autoresearch signal improvements (5 sessions, 66 exp, 25 kept)

| Session | Experiments | Kept | Key method | Tier 3 Sharpe |
|---------|-------------|------|------------|---------------|
| 1 | 14 | 8 | Per-asset signals replace market-wide | — |
| 2 | 10 | 2 | DXY macro + OI exhaustion | — |
| 3 | 13 | 5 | Transition gating pattern | — |
| 4 | 13 | 5 | Regime scaling (autocorr + vol dispersion) | 0.839 |
| 5 | 16 | 5 | **Signal-agreement modulation** | **0.999** |

avg_corr 0.357→0.082. Parameter count: 13/25 (zero added across all 5 sessions).

## Regime design

**3 states:** Trending, Choppy, Stress. Distribution: Trending ~21%, Choppy ~75%, Stress ~3%.

**Regime template weights (LOCKED):**

| Regime | TFL | TFS | CTL | CTS | Exposure scalar |
|--------|-----|-----|-----|-----|-----------------|
| Trending | 0.55 | 0.20 | 0.15 | 0.10 | 1.00 |
| Choppy | 0.15 | 0.08 | 0.45 | 0.32 | 0.80 |
| Stress | 0.20 | 0.05 | 0.55 | 0.20 | 0.40 |

Note: Choppy exposure updated from 0.70→0.80 in session 5 (enabled by signal-agreement modulation).

## Portfolio construction decisions (ALL SIZING FIXES ACTIVE)

**Conviction scorer v1 (current baseline):** `vol_stab^0.2` only.
Does NOT include forecast magnitude or regime alignment.

**CUSUM 14-day linear decay gate.** `gate_ctlcts_on_cusum()` in
`src/portfolio/cusum.py`. Weight redistribution in combiner scales up TFL/TFS when CTL/CTS gated.

**Signal normalization (Carver forecast scaling):** Rolling 63d mean|signal| per book
per asset with target_scale=0.50, 5x cap, output clipped to [-1,+1].

**Correlation-adjusted diversification divisor:** `sqrt(N / (1 + (N-1) * rho))`.
Rolling 30d avg pairwise correlation in both backtest and construct paths.

**Carver sizing formula:** `raw = forecast x conviction x vol_target / (inst_vol x div_mult)`.
Caps: +/-30% per asset, 2.0x gross leverage. $50 granularity filter.

**Drawdown scaling:** Linear 1.0->0.0 over 0%->-30% DD, asymmetric half-rate recovery.

**Database path:** `data/prism.db`. Notebooks use `../data/prism.db`.

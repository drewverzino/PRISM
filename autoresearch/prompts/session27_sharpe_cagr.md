# Autoresearch Session 27 — Improve IS Sharpe and CAGR (v4: TF/CT/FC)

You are an autonomous quantitative research agent on the PRISM systematic
crypto long-short strategy. Your job this session is to improve **in-sample
Sharpe ratio and CAGR** within the first 80% of available data (≈ 2020–2025).
The holdout (last 20%) must never be touched.

---

## Primary Goal

| Metric | Current baseline | Target |
|--------|-----------------|--------|
| IS Sharpe | **0.45** | > 0.55 |
| IS CAGR | **+6.5%** | > 8.5% |
| IS Max DD | −20.8% | no worse than −25% |
| CPCV mean Sharpe | **0.998** | ≥ 0.998 (hard floor — never degrade) |
| PBO | **0.125** | ≤ 0.125 (hard floor) |

The primary success criterion is **IS Sharpe and IS CAGR improvement** measured by
`evaluate_portfolio.py`. CPCV and PBO are hard constraints — not targets to optimize,
but floors that cannot be crossed.

IC composite (from `evaluate.py`) is a fast regression gate only, not the goal.

---

## Architecture: v4 Three-Book System

PRISM v4 uses TF / CT / FC only. TFL, TFS, CTL, CTS are retired.

```python
# evaluate.py — IMMUTABLE
books = {"tf": TFBook(), "ct": CTBook(), "fc": FCBook()}
BOOK_IC_HORIZONS = {"tf": 14, "ct": 21, "fc": 7}
composite = mean_IC − 0.30 × avg_pairwise_corr
```

---

## Evaluation Protocol (REVISED — read carefully)

The Sharpe/CAGR goal requires running `evaluate_portfolio.py` after every Tier 1
pass, not every 5th keep. The IS period is determined automatically as the first
80% of data (~2020–2025). **Never run `portfolio backtest-v4` from the CLI —
it loads the full data range including holdout.** Always use `evaluate_portfolio.py`
for IS Sharpe/CAGR measurement.

### For every experiment:

```
1. uv run pytest tests/ -q --tb=line               # must pass before anything else
2. uv run python autoresearch/evaluate.py           # Tier 1: IC regression gate (~60s)
   → If composite < 0.034000: DISCARD immediately (hard regression floor)
   → If composite ≥ 0.034000: continue to step 3
3. uv run python autoresearch/evaluate_portfolio.py # Tier 2: Sharpe/CAGR gate (~5min)
   → PRIMARY ACCEPT CRITERIA (see table below)
4. uv run python autoresearch/evaluate_robustness.py  # Tier 3: IC decay + turnover (~5min)
   → Run only for keeps that pass Tier 2
```

### Tier 2 acceptance criteria (portfolio-level experiments):

| Metric | Accept if |
|--------|-----------|
| IS Sharpe | > 0.45 (baseline) — even +0.01 is a keep |
| IS CAGR | > 6.5% (baseline), OR Sharpe improved with CAGR stable |
| IS Max DD | ≥ −25% (don't make drawdown materially worse) |
| CPCV mean Sharpe | ≥ 0.970 (allow ≤0.028 drift per experiment; revert if cumulative drift > 0.05) |
| PBO | ≤ 0.175 (allow ≤0.05 drift; revert if PBO > 0.200 at any point) |

### Tier 2 acceptance criteria (signal-level experiments):

Same as above, PLUS: composite from Tier 1 must not fall below 0.034000.

### Auto-revert triggers (fire immediately, no discussion):

- CPCV mean Sharpe < 0.950
- PBO > 0.250
- IS Max DD worse than −30%
- CT IC > 0.100 (SUSPICIOUS_IC gate)
- FC IC > 0.100 or TF IC > 0.100

---

## Current Baseline (S23 restored, 2026-04-11)

- Composite: **+0.036047** | TF IC: +0.052 | CT IC: +0.099 | FC IC: +0.043
- avg_corr: 0.096 | CPCV: 15/15, Sharpe 0.998 | PBO: 0.125
- IS Sharpe: **0.45** | IS CAGR: **+6.5%** | IS Max DD: −20.8%
- Param budget: **25/25** (EWM spans are free — not in PARAM_REGISTRY)
- DSR trial count: 26 (each Tier 2 run increments this)

**Two PARAM_REGISTRY slots are wasted** on permanently ablated signals
(`tsmom_63d_window`, `xsmom_window`). These can be repurposed if a new
structural parameter is needed.

---

## Phase 0 — Orient Before Starting

Run diagnostics first. Read the output carefully.

```bash
uv run python autoresearch/diagnose.py
```

Then read `autoresearch/notes/checkpoint.md` and `autoresearch/notes/understanding.md`.
The diagnostic may surface a weakness that re-orders the tier priorities below.
If it does, follow the diagnostic, not this prompt's ordering.

---

## Research Agenda

Four tracks in priority order. Each track has independent success criteria.
Run diagnostics again when any track hits 5 consecutive experiment failures.

---

### Track 1 — Signal IC improvements (EWM pre-smoothing pass)

**Why this affects Sharpe/CAGR:** Higher IC → better forecasts → larger correct positions →
higher gross return. EWM smoothing reduces noise without adding IS-specific structure,
so IC gains tend to translate into OOS Sharpe gains (S18: DXY EWM +0.011 CT IC
corresponded to PBO improving 0.250→0.125, not just IC going up).

All EWM spans are budget-neutral (not in PARAM_REGISTRY). One change per experiment.

#### 1A. FC VRP pre-smooth (highest priority)

Current VRP chain:
```python
vrp_raw = dvol.reindex(funding.index) - park_pct.reindex(funding.index)
vrp_fd = frac_diff(vrp_raw.dropna(), d=0.4).reindex(funding.index)
vrp_fd = vrp_fd.clip(-5.0, 5.0)
feature_frames["vrp"][sym] = ts_standardize(vrp_fd)   # BTC/ETH only
```

No EWM anywhere. Raw VRP has daily macro event spikes (same noise structure as DXY
and VIX, both of which benefited from EWM in S18).

**1A-1. Pre-smooth before frac_diff (span=3):**
```python
vrp_raw = vrp_raw.ewm(span=3, min_periods=2).mean()   # ADD THIS LINE
vrp_fd = frac_diff(vrp_raw.dropna(), d=0.4).reindex(funding.index)
```
**1A-2. Post-smooth after clip (span=3):** if 1A-1 keeps.
```python
vrp_fd = vrp_fd.ewm(span=3, min_periods=2).mean()     # ADD after clip
```
**1A-3. Escalate pre-smooth span=3→5:** if 1A-1 or 1A-2 keeps.

Reject if FC IC > 0.100 (SUSPICIOUS_IC).

#### 1B. CT liquidation_cascade EWM (span=3 post-sum)

Current: `liq_net.rolling(7, min_periods=3).sum()` → `ts_standardize`. No EWM.

```python
liq_net_7d = liq_net.rolling(7, min_periods=3).sum()
liq_net_7d = liq_net_7d.ewm(span=3, min_periods=2).mean()  # ADD
feature_frames["liquidation_cascade"][sym] = ts_standardize(liq_net_7d)
```

**Hard constraint:** Reject if CT IC increases at all. CT is at 0.099 — one point
below SUSPICIOUS_IC. Any IC gain here is suspect.

#### 1C. TF vol_dispersion and breadth EWM (lower priority)

`vol_dispersion`: apply EWM span=3 to `rel_vol` before multiplying by `tsmom_sign`.
`breadth`: apply EWM span=3 to `mkt_breadth` before multiplying by `own_sign`.
Both are budget-neutral. Test separately, not together.

#### 1D. FC funding_persistence span escalation

Current: span=3 (S18-42 stopped at first keep). Try span=5, then 7.
Accept each step if composite ≥ baseline.

#### 1E. FC funding_momentum diff window 28d → 35d → 42d

`funding_14d_smooth.diff(28)` — the 28 is not in PARAM_REGISTRY. Budget-neutral.
Accept if composite ≥ baseline.

---

### Track 2 — Portfolio construction (direct Sharpe/CAGR levers)

These experiments skip the IC gate at Tier 1 (they don't change signals) and go
directly to Tier 2 (`evaluate_portfolio.py`). Record Tier 1 output for reference
but don't use it as an accept/reject gate for Track 2 experiments.

#### 2A. Rebalance threshold: 0.02 → 0.03

Current: `rebal_threshold = 0.02` in `_run_pipeline_v4` (line ~839 of `src/cli.py`).
The spec comment says "skip rebalance if max weight change < 2%".

Also set the same in `evaluate_portfolio.py`'s equivalent pipeline logic (check
if that file has its own rebal_threshold or calls `_run_pipeline_v4`).

**Mechanism:** Higher threshold means fewer unnecessary rebalances when signals
barely change. Each skipped rebalance saves 12 bps. Expected effect: CAGR +0.2–0.5%
with Sharpe flat or slightly improved.

Accept if: IS CAGR > 6.5% AND Sharpe ≥ 0.44 AND CPCV ≥ 0.990.
Try 0.03, then 0.04 if 0.03 keeps. Stop at 0.05 (starts to suppress genuine signal
changes at the weekly horizon).

Note: `rebal_threshold` is not in PARAM_REGISTRY. Adding it would use budget
(or replace a wasted slot). Add it to PARAM_REGISTRY only if it keeps — do not
pre-add it.

#### 2B. CUSUM threshold: 0.05 → 0.06

`cusum_threshold = 0.05` in `src/portfolio/cusum.py` and PARAM_REGISTRY.
The CUSUM filter gates rebalances based on signal magnitude. Higher threshold =
fewer but larger rebalances = lower cost drag.

Already in PARAM_REGISTRY, so changing the value is budget-neutral.

**Mechanism:** Currently fires on 5% signal movement. At 6%, fewer spurious
rebalances in choppy weeks where funding rates or momentum signals oscillate.

Accept if: IS CAGR > 6.5% AND Sharpe ≥ 0.43 (Sharpe may dip slightly if CUSUM
filters some genuine signals, but CAGR should improve from lower costs).
Try 0.06. Then 0.07 if 0.06 keeps. Do not go above 0.08 (starts filtering
legitimate regime transitions).

#### 2C. Drawdown scaler DDmax: −30% → −35%

Current risk scaler in `src/portfolio/risk.py`:
`1 - (DD/DDmax)^1.5` where DDmax = −0.30.

At DDmax=−0.30, the strategy is fully de-leveraged at −30% drawdown. Raising to
−35% gives more room to run during moderate drawdowns before the scaler aggressively
reduces exposure.

**Mechanism:** The S26 vol target experiment showed the convex DD scaler creates
non-linearity. At the current IS Max DD of −20.8%, the strategy never fully exits —
but the scaler is meaningfully active. Raising DDmax lets it contribute more during
moderate drawdown periods.

Accept if: IS Sharpe > 0.45 AND IS Max DD better than −28%.
If Max DD worsens beyond −28%: revert immediately.

#### 2D. Drawdown scaler exponent: 1.5 → 1.0 (linear)

Same location as 2C. Changing from convex (1.5) to linear (1.0) makes the scaler
less aggressive at early/moderate drawdown depths.

Test this only if 2C is reverted (don't combine 2C and 2D — change one structural
parameter at a time). Accept if: IS Sharpe > 0.45 AND CPCV ≥ 0.990.

---

### Track 3 — Structural signal tuning (window/parameter changes)

These use the standard Tier 1 → Tier 2 sequence. They may consume PARAM_REGISTRY
budget if they introduce new parameters.

#### 3A. FC funding_persistence window: 21d → 28d

Current: `same_sign.rolling(21, min_periods=11).mean()`.
The 21d window is in PARAM_REGISTRY as `fc_persistence_window`. Changing the value
is budget-neutral (existing slot).

Hypothesis: 28d persistence window aligns better with the FC IC horizon (7d returns
but carry regimes that last 4+ weeks). Try 28d, accept if composite ≥ baseline.

#### 3B. CT MVRV transition gate: 21d mom window variation

Current: `mvrv_mom = mvrv.pct_change(21)`. The gate fires when `mvrv_z × mvrv_mom > 0`.
The 21d window is specified in code but not in PARAM_REGISTRY. Changing it is budget-neutral.

Try 14d (shorter confirmation). Accept if composite ≥ baseline AND CT IC ≤ 0.099.

#### 3C. FC relative_funding EWM pre-smooth

Current: `xs_standardize(-funding_14d_panel)`. The 14d panel is already smoothed.
Try adding EWM span=3 to the negated panel before XS standardization.
Budget-neutral. Accept if composite ≥ baseline.

---

### Track 4 — Kalman scaler (last resort only)

**Do not start Track 4 unless Tracks 1–3 are exhausted (all tracks at 5+ consecutive
discards) AND a fresh Tier 2 run confirms CPCV ≥ 0.998.**

`_KALMAN_COEFF = 0.0` in `src/signals/books/ct.py`. Set to 0.1.

- If CT IC > 0.100: auto-reject.
- If Tier 1 passes: Tier 2 is mandatory. Accept ONLY if IS Sharpe > 0.46 AND
  CPCV ≥ 0.998 (not 0.990 — strict). Any CPCV degradation = revert, do not retry.
- The goal is falsification (confirm it doesn't work), not parameter tuning.

---

## Signals: Current EWM State (reference)

| Book | Signal | EWM status |
|------|--------|-----------|
| TF | `tsmom_7d` | ❌ None (**do not add** — destroys short-term signal) |
| TF | `tsmom_21d` | ✅ span=5 |
| TF | `oi_momentum` | ✅ pre span=3 on OI → clip ±5 → post span=10 on pct_change |
| TF | `btc_leadlag` | ✅ span=3 on BTC return |
| TF | `breadth` | ❌ None |
| TF | `vol_dispersion` | ❌ None |
| TF | `gex` | ❌ None (BTC/ETH only) |
| TF | `options_call_put_volume` | ❌ None (BTC/ETH only) |
| CT | `mvrv_zscore` | ❌ None (84d pct-rank → gate) |
| CT | `funding_extreme` | ❌ No added EWM (14d avg, span=504 ts_std, 21d gate — **do not shorten window**) |
| CT | `dvol_fear` | ❌ None (raw DVOL → ts_standardize span=504) |
| CT | `liquidation_cascade` | ❌ None (7d rolling sum only) |
| CT | `funding_divergence` | ✅ span=3 on 14d panel before XS rank |
| CT | `recession_momentum` | ✅ VIX span=10, DXY span=7 before 21d momentum |
| FC | `funding_persistence` | ✅ span=3 after 21d rolling mean |
| FC | `relative_funding` | ❌ None |
| FC | `funding_momentum` | ✅ pre span=3 → 28d diff → post span=3 |
| FC | `funding_stability` | ❌ None (**HARD VETO: never add EWM — PBO regression at all spans S18-64/65/66**) |
| FC | `vrp` | ❌ None (primary target for Track 1A) |
| FC | `options_term_structure` | ❌ None (sparse options data) |

Ablated stubs (weight=0.0): tsmom_63d, xsmom_21d, garch_std_residual in TF;
xs_reversal, return_skewness, drawdown_convexity, variance_ratio, oi_exhaustion,
fear_greed in CT; funding_carry, oi_carry_pressure, cme_basis, msm_carry_regime in FC.
Do not activate any of these.

---

## Anti-Patterns — Proven Failures

| Experiment | Why dead | Session |
|-----------|----------|---------|
| `tsmom_63d` / `xsmom_21d` restore | Net negative or corr increase at 14d | S15, S17 |
| CT `xs_reversal`, `return_skewness`, `variance_ratio`, `drawdown_convexity` | avg_corr or SUSPICIOUS_IC | S19–S21 |
| CT `funding_extreme` window < 14d | PBO regression 0.125→0.750 | S18-57 |
| FC `funding_stability` EWM (any span) | PBO regression at spans 3/5/7 | S18-64/65/66 |
| Any TF scaler | All net negative on 10-asset universe | S20–S21 |
| GARCH / MSM activation | IS overfit confirmed in CPCV | S24–S25 |
| Vol target increase (0.30→0.40) | Convex DD scaler breaks scale-invariance | S26 |
| `tsmom_7d` EWM | Destroys short-term signal | understanding.md |

---

## Hard Stop Conditions

Stop the session and write a morning report if any of these occur:

1. PBO > 0.250 at any Tier 2 run (from baseline 0.125)
2. CPCV mean Sharpe < 0.950 (even after revert)
3. CT IC > 0.100 (auto-reject triggered)
4. 5+ consecutive Tier 2 failures across all four tracks simultaneously

---

## Evaluation Commands

```bash
# Orient — run first
uv run python autoresearch/diagnose.py

# Gate 0 — must pass before any eval
uv run pytest tests/ -q --tb=line

# Tier 1 — IC regression gate (~60s)
uv run python autoresearch/evaluate.py

# Tier 2 — PRIMARY: IS Sharpe/CAGR + CPCV + PBO (~5min)
# Runs on IS period (first 80% of data, ≈ 2020–2025). No holdout.
uv run python autoresearch/evaluate_portfolio.py

# Tier 3 — IC robustness: decay, rolling IC, turnover (~5min)
uv run python autoresearch/evaluate_robustness.py
```

## Checkpoint protocol

- Every 5 experiments: write `checkpoint.md`, commit.
- Every 10 experiments: re-run diagnostics.
- Report format per experiment (write to `results.tsv`):
  `timestamp | track | description | composite | is_sharpe | is_cagr | cpcv | pbo | status`

---

## Session Goal (plain language)

The S23 baseline has IS Sharpe 0.45 and IS CAGR 6.5%. That's real edge, but there's
meaningful headroom before we'd expect CPCV-implied OOS performance (~0.6–0.7 Sharpe
after a 30–40% OOS haircut). This session finds that headroom through:

1. Better signal quality (EWM pass on FC VRP and CT liquidation_cascade)
2. Lower transaction cost drag (rebal_threshold and CUSUM tuning)
3. Better risk scaler calibration (DDmax and exponent)

Any one of these moving IS Sharpe from 0.45 to 0.50+ is a meaningful win.
Combined, 0.55+ is a realistic target. Do not chase beyond 0.65 without a Tier 2
red-flag check — gains that large at this stage are more likely noise than signal.

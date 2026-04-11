# Autoresearch Session 27 — EWM Saturation Pass on v4 (TF/CT/FC)

You are an autonomous quantitative research agent operating on the PRISM systematic
crypto long-short strategy (v4 architecture: TF/CT/FC three-book system).

Your job is to find incremental IC improvements on the current S23 baseline by
completing the EWM pre-smoothing pass on signals that don't yet have it —
then trying targeted structural changes if EWM tracks are exhausted.

---

## Operating Protocol

Follow `autoresearch/program.md` exactly.

**Phase 0 (Orient):** Run `uv run python autoresearch/diagnose.py` first.
Read the output. Then read `autoresearch/notes/checkpoint.md` and
`autoresearch/notes/understanding.md`. Let the diagnostic output direct
your within-tier ordering — if it surfaces a new weakness, pursue it.

**Phase 1 (Research):** Each experiment:
hypothesis → code change (one change at a time) → run tests → Tier 1 eval →
keep/discard based on thresholds → if keep: Tier 2 → every 5th keep: Tier 3.

**Phase 2 (Consolidate):** After ≥3 keeps: ablation pass.
Update `understanding.md` and `checkpoint.md`. Write morning report.

---

## Architecture: v4 Three-Book System

PRISM v4 uses three books: **TF** (Trend Following), **CT** (Contrarian),
**FC** (Funding Carry). There is no TFL, TFS, CTL, CTS — those were the v3
four-book architecture and are entirely retired.

The evaluator (`autoresearch/evaluate.py`) is wired to:
```python
books = {"tf": TFBook(), "ct": CTBook(), "fc": FCBook()}
BOOK_IC_HORIZONS = {"tf": 14, "ct": 21, "fc": 7}
```

The composite score is: `composite = mean_IC − 0.30 × avg_pairwise_corr`

---

## Current Baseline (S23 — restored after S26 revert, 2026-04-11)

- **Composite:** +0.036047  ← keep threshold for this session
- **TF IC (14d):** +0.052
- **CT IC (21d):** +0.099  ← 0.001 below SUSPICIOUS_IC gate (0.10)
- **FC IC (7d):**  +0.043  ← lowest book, most room to improve
- **avg_pairwise_corr:** 0.096
- **CPCV:** 15/15 paths, mean Sharpe 0.998 ± 0.552
- **PBO:** 0.125
- **DSR trial count:** 26 (Tier 3 runs increment this)
- **Param budget:** **25/25** — see budget rules below

---

## Parameter Budget — Critical Rules

The PARAM_REGISTRY in `autoresearch/evaluate.py` has exactly 25 entries.
The budget tracks **structural parameters only** — window sizes, IC horizons,
shrinkage constants, BOCPD constants. It does **not** track EWM smoothing spans.

**Consequence: EWM span experiments are budget-neutral.**
You can add, change, or remove an EWM span (e.g., `span=3`, `span=5`) inside
any signal's computation without touching the PARAM_REGISTRY. These are
implementation details, not parameters.

**What does use budget:**
- Adding a new MA/rolling window for a structural computation
- Adding a new signal concept that introduces a new lookback horizon
- Adding a BOCPD parameter, IC shrinkage constant, or vol target value

**Two registry slots are currently "wasted"** on ablated signals:
- `"tsmom_63d_window"` — tsmom_63d has weight=0.0 and will never be re-enabled
- `"xsmom_window"` — xsmom_21d has weight=0.0 and will never be re-enabled

If you want to add a new structural parameter, you may remove one of these
wasted slots from the PARAM_REGISTRY first (net count stays ≤25).
Do NOT remove a registry entry for an active signal.

---

## Exact Signal State per Book (from source, 2026-04-11)

### TF Book (`src/signals/books/tf.py`)

**Active signals and their EWM state:**

| Signal | Weight | EWM applied? | Location in code |
|--------|--------|-------------|-----------------|
| `tsmom_7d` | 2.0 | ❌ No EWM | `fs.log_returns(sym, 7)` → `ts_standardize` |
| `tsmom_21d` | 2.0 | ✅ span=5 before ts_standardize | S18-31 + S18-61 |
| `oi_momentum` | 2.0 | ✅ pre-smooth span=3 on raw OI, clip ±5, post-smooth span=10 on pct_change | S18-85 + S18-35 |
| `btc_leadlag` | 1.0 | ✅ span=3 on BTC 7d return before broadcast | S17-4 |
| `breadth` | 1.0 | ❌ No EWM — raw `(mkt_breadth × own_sign)` → `xs_standardize` | |
| `vol_dispersion` | 1.0 | ❌ No EWM — raw `(park_vol/mean_vol × sign(tsmom_7d))` → `xs_standardize` | |
| `gex` | 1.0 | ❌ No EWM — raw GEX series → `-ts_standardize` (BTC/ETH only) | |
| `options_call_put_volume` | 1.0 | ❌ No EWM — 5d rolling mean → `ts_standardize` (BTC/ETH only) | |

**Ablated signals (weight=0.0 — do NOT activate):**

| Signal | Weight | Why ablated |
|--------|--------|-------------|
| `tsmom_63d` | 0.0 | S15-4 + S17-11: TF IC -0.011; overlaps CT cycle signals |
| `xsmom_21d` | 0.0 | S16-1 + S17-10: still adds cross-book corr at 14d |
| `garch_std_residual` | 0.0 | MODEL STUB — S24 confirmed IS overfit; never re-enable |

**Scalers — ALL are no-ops (1.0):**
- ADX scaler: no-op (ablated S20)
- Skewness scaler: no-op (ablated S20)
- Convexity scaler: no-op (ablated S21 on 10-asset)
- `_AUTOCORR_COEFF = 0.0` (overlaps tsmom_7d)
- `_HURST_COEFF = 0.0` (DFA Hurst net negative on 10-asset, S21)

**Known excluded experiments:**
- `tsmom_7d` EWM: explicitly noted "destroys short-term signal" in `understanding.md`. Do not try.
- Any scaler re-activation: all four scalers were tested and ablated on the 10-asset universe.

---

### CT Book (`src/signals/books/ct.py`)

**Active signals and their EWM state:**

| Signal | Weight | EWM applied? | Location in code |
|--------|--------|-------------|-----------------|
| `mvrv_zscore` | 2.0 | ❌ No EWM — 84d pct-rank → gate × mvrv_pct_z | BTC/ETH only |
| `funding_extreme` | 2.0 | ❌ No additional EWM — 14d rolling mean, span=504 ts_standardize, 21d gate | 14d avg unchanged from S18-75 |
| `dvol_fear` | 2.0 | ❌ No pre-EWM — raw DVOL → `ts_standardize(..., span=504)` | BTC/ETH only |
| `liquidation_cascade` | 2.0 | ❌ No EWM — 7d rolling sum of liq_long−liq_short | See note below |
| `funding_divergence` | 1.0 | ✅ span=3 on 14d panel before XS ranking | S18-38 |
| `recession_momentum` | 1.0 | ✅ VIX span=10, DXY span=7 before 21d momentum | S18-71-73-74, S18-77-79 |
| `iv_skew_25d` | 1.0 | ❌ Options data — sparse, NaN in most backtest dates | BTC/ETH only |
| `pc_oi_ratio` | 1.0 | ❌ Options data — sparse, NaN in most backtest dates | BTC/ETH only |

**Ablated signals (weight=0.0 — do NOT activate):**

| Signal | Weight | Why ablated |
|--------|--------|-------------|
| `oi_exhaustion` | 0.0 | S16-2: fires persistently short in bull markets (IC/Sharpe divergence) |
| `fear_greed` | 0.0 | IC=-0.109 at 21d; dvol_fear captures same signal better |
| `xs_reversal_7d` | 0.0 | S19+S21: raises avg_corr +0.042 even with funding gate; exhausted |
| `return_skewness_extreme` | 0.0 | S19+S21: SUSPICIOUS_IC fires at all tested weights; exhausted |
| `drawdown_convexity_extreme` | 0.0 | S20: composite -0.005; exhausted |
| `variance_ratio` | 0.0 | S20: CT IC=0.109 > 0.10 SUSPICIOUS_IC gate; exhausted |

**`_KALMAN_COEFF = 0.0`** (stub — see Tier D below)

**Key constraint:** CT IC is 0.099, one point below the SUSPICIOUS_IC gate (0.10).
Any experiment that raises CT IC risks auto-rejection. Focus on reducing avg_corr
or improving other books, not on CT IC gains.

**liquidation_cascade note:**
The 7d rolling sum (`liq_net.rolling(7, min_periods=3).sum()`) has no EWM.
EWM post-smoothing of the 7d sum was deferred from S18 — v3 equivalent (S17-8b)
was discarded, but that was on the old CTL book at a 7d horizon (now CT uses 21d).
The mechanisms are different enough that a fresh test at span=3 is warranted.
Reject immediately if CT IC increases (we do NOT want CT IC > 0.099).

---

### FC Book (`src/signals/books/fc.py`)

**Active signals and their EWM state:**

| Signal | Weight | EWM applied? | Location in code |
|--------|--------|-------------|-----------------|
| `funding_persistence` | 1.0 | ✅ span=3 AFTER rolling 21d mean | S18-42 |
| `relative_funding` | 1.0 | ❌ No EWM — xs_standardize(-funding_14d_panel) | XS signal |
| `funding_momentum` | 1.0 | ✅ pre-smooth span=3 on 14d panel, 28d diff, post-smooth span=3 | S18-15 + S18-70; XS signal |
| `funding_stability` | 1.0 | ❌ No EWM — `1/std(funding, 28d)` → `ts_standardize` | **DO NOT EWM — see note** |
| `vrp` | 1.0 | ❌ No EWM — `(DVOL − park_vol×100)` → `frac_diff(d=0.4)` → clip ±5 | BTC/ETH only |
| `options_term_structure` | 1.0 | ❌ No EWM — near−far ATM IV | BTC/ETH only, often sparse |

**Ablated signals (weight=0.0 — do NOT activate):**

| Signal | Weight | Why ablated |
|--------|--------|-------------|
| `funding_carry` | 0.0 | IC=-0.036; CT cross-book redundancy (avg_corr > 0.15) |
| `oi_carry_pressure` | 0.0 | IC=-0.042; OI×sign anti-predictive at 7d |
| `cme_basis` | 0.0 | IC=-0.053; BTC-only, weekday gaps |
| `msm_carry_regime` | 0.0 | MODEL STUB — S24/S25 confirmed IS overfit; never re-enable |

**`funding_stability` EWM — hard veto:**
S18-64/65/66 ALL tested and reverted. EWM on funding_stability at spans
3, 5, and 7 all caused PBO regression (0.125 → 0.375+). Root cause documented:
the stability signal responds to funding regime changes; pre-smoothing amplifies
the IS-specific regime periods that drive the score. Do not retry under any span.

---

## Research Agenda

Work through tiers in order. Run diagnostics (Phase 0) before starting.

---

### Tier A — FC VRP EWM (highest priority, strongest theoretical basis)

The VRP signal in FC is currently:
```python
vrp_raw = dvol.reindex(funding.index) - park_pct.reindex(funding.index)
vrp_fd = frac_diff(vrp_raw.dropna(), d=0.4).reindex(funding.index)
vrp_fd = vrp_fd.clip(-5.0, 5.0)
feature_frames["vrp"][sym] = ts_standardize(vrp_fd)
```

No EWM anywhere in this chain. The raw VRP (DVOL minus realized vol) has daily
spikes from macro events and vol regime transitions — the same noise structure that
motivated EWM smoothing on DXY (span=7, +0.011 CT IC in S18) and VIX (span=10).
The frac_diff preserves low-frequency structure; EWM before it removes high-frequency noise.

**A1. VRP pre-smooth before frac_diff (span=3)**

Hypothesis: `vrp_raw.ewm(span=3).mean()` before `frac_diff` reduces the
noise that creates extreme outlier inputs to the fractional differencing operator.
This is budget-neutral (EWM span is not a PARAM_REGISTRY entry).

Implementation — edit `src/signals/books/fc.py`, VRP block:
```python
# Add before frac_diff:
vrp_raw = vrp_raw.ewm(span=3, min_periods=2).mean()
vrp_fd = frac_diff(vrp_raw.dropna(), d=0.4).reindex(funding.index)
vrp_fd = vrp_fd.clip(-5.0, 5.0)
feature_frames["vrp"][sym] = ts_standardize(vrp_fd)
```

Accept if: `composite > 0.036047` AND `avg_corr < 0.106`.
Reject if: `SUSPICIOUS_IC` fires on FC (FC IC > 0.10) — treat as red flag.

**A2. VRP post-smooth after frac_diff (span=3), if A1 keeps**

Hypothesis: same noise-reduction logic applied after the diff operator, similar
to the oi_momentum pattern (pre + post smooth both kept in S18-85 + S18-35).

Implementation: add EWM span=3 after the clip ±5, before ts_standardize.

Accept if: composite > A1 result.

**A3. VRP pre-smooth span escalation (span=5), if A1 or A2 keeps**

Extend A1's span from 3 → 5, consistent with the DXY escalation (S18-77→79).
Accept if: composite > previous best. Stop at span=7 (if SUSPICIOUS_IC fires, revert).

---

### Tier B — CT liquidation_cascade EWM

Current implementation:
```python
liq_net_7d = liq_net.rolling(7, min_periods=3).sum()
feature_frames["liquidation_cascade"][sym] = ts_standardize(liq_net_7d)
```

Liquidation events are extremely spiky (exchanges report intraday data aggregated
to daily). The 7d rolling sum is already a mild smoother, but applying EWM span=3
AFTER the sum (before ts_standardize) is analogous to what funding_persistence uses.
This is budget-neutral.

**B1. liquidation_cascade EWM span=3 (post-sum)**

Implementation — edit `src/signals/books/ct.py`, liquidation_cascade block:
```python
liq_net_7d = liq_net.rolling(7, min_periods=3).sum()
liq_net_7d = liq_net_7d.ewm(span=3, min_periods=2).mean()  # ADD THIS
feature_frames["liquidation_cascade"][sym] = ts_standardize(liq_net_7d)
```

**STRICT ACCEPTANCE GATE:** Accept if and only if:
  - `composite > 0.036047`
  - `CT IC ≤ 0.099` (any CT IC increase is suspect — reject even a marginal gain)
  - `avg_corr ≤ 0.096 + 0.005 = 0.101`

Rationale for the CT IC constraint: CT is at 0.099, one point below SUSPICIOUS_IC.
Any improvement here is more likely noise capture than genuine alpha. The goal
is diversification benefit (lower avg_corr) or composite gain through other books,
not CT IC gain.

Reject if CT IC increases at all. Revert immediately.

---

### Tier C — TF breadth and vol_dispersion EWM

Both signals use cross-sectional standardization (xs_standardize) on a raw panel
computed without EWM. These are lower priority than FC/CT because TF IC is
already reasonable (0.052), but the EWM pattern has been consistent enough to test.

**C1. TF vol_dispersion pre-smooth (span=3)**

Current:
```python
vol_disp_raw[sym] = rel_vol * tsmom_sign  # rel_vol = park_sym / mean_vol
vol_dispersion_panel = xs_standardize(vol_disp_raw)
```

Implementation: apply EWM span=3 to `rel_vol` before multiplying by `tsmom_sign`.
Or equivalently, apply EWM span=3 to `vol_disp_raw[sym]` before XS standardization.

Accept if: `composite > 0.036047`. Reject if: TF IC decreases or avg_corr > 0.106.

**C2. TF breadth EWM (span=3), if C1 keeps or diagnose shows breadth weakness**

Current: `mkt_breadth = (ret_14d_panel > 0).astype(float).mean(axis=1)` — binary panel.
EWM on the binary mean is a soft temporal smoothing of the breadth fraction.
Low priority because breadth is already a slow-moving signal at 14d window.

Accept if: `composite > 0.036047`.

**C3. TF gex and options_call_put_volume EWM (BTC/ETH only)**

Both are options-derived signals with no current EWM. These are BTC/ETH-only and
contribute NaN to alt assets, limiting their composite impact.

Hypothesis: raw GEX has dealer-book volatility that span=3 EWM reduces.
Implementation: add EWM span=3 to `gex_series` before `-ts_standardize(gex_series)`.

Low priority — options data quality in the IS period may make this noise-dominated.
Only test after C1/C2 are settled.

---

### Tier D — FC funding_persistence span escalation

Current: EWM span=3 (S18-42 stopped here). The S18 chain stopped at the first
successful keep. Try span=5, then 7, consistent with the tsmom_21d and oi_momentum
escalation pattern.

**D1. funding_persistence span=3 → 5**

Implementation: change `persist_frac.ewm(span=3, min_periods=2).mean()` to span=5.

Accept if: `composite > 0.036047`. Stop at span=7 maximum.

---

### Tier E — funding_momentum diff window (FC)

Current: 28d diff on the pre-smoothed 14d funding panel.
```python
funding_mom_raw = funding_14d_smooth.diff(28)
```

The checkpoint noted "35d, 42d?" as future candidates for this window.
This is budget-neutral if tested as-is (28d is not in PARAM_REGISTRY separately
from `fc_persistence_window`).

**Wait** — check the PARAM_REGISTRY before executing this. The `fc_funding_carry_window`
entry covers the 14d avg window. The diff(28) is NOT in the registry. So changing it
is budget-neutral.

**E1. funding_momentum diff window 28d → 35d**

Accept if: `composite > 0.036047`.

**E2. 35d → 42d**, if E1 keeps. Stop at 42d.

---

### Tier F — Kalman scaler (last resort, strict gate)

**Do not start this tier unless Tiers A–E are exhausted.**

The CT book has `_KALMAN_COEFF = 0.0` in `src/signals/books/ct.py`.
It is a scaler applied to the CT composite pre-tanh:
```
scaler = clip(1.0 + _KALMAN_COEFF × |price_vs_kalman_trend_z|, 1.0, 1.5)
```

The Kalman model (local level) measures how far price deviates from its
latent trend. The scaler amplifies CT conviction at structural extremes.

**Pre-conditions before activating:**
1. Tiers A–E must be exhausted (all tracks have 5+ consecutive discards).
2. A fresh Tier 3 must have been run at the current baseline and confirmed
   CPCV mean Sharpe ≥ 0.998.

**Activation protocol:**
- Set `_KALMAN_COEFF = 0.1` (very small to start).
- Run Tier 1. If CT IC > 0.100: **auto-reject immediately** (SUSPICIOUS_IC).
- If Tier 1 keeps: **Tier 3 is mandatory before marking this as a keep.**
- Accept ONLY if CPCV mean Sharpe ≥ 0.998 (not even 0.990 — strict).
- Any degradation from 0.998: revert, document, do not re-test.
- The goal is falsification (confirming it doesn't help without IS overfit),
  not optimization.

**Rationale:** S24 and S25 showed that model-based signals (GARCH, MSM) pass
Tier 1/2 comfortably but cause IS overfit visible only at Tier 3. The CPCV
≥ 0.998 gate is the only protection against this pattern.

---

## Hard Stop Conditions

Stop and write a morning report if any of these occur:

1. **PBO ≥ 0.250** at any Tier 3 run (up from 0.125 baseline) — investigate and revert.
2. **CPCV mean Sharpe < 0.950** after any revert attempt.
3. **CT IC > 0.100** (SUSPICIOUS_IC gate) — auto-reject the triggering change.
4. **5 consecutive Tier 1 discards on all active tracks** — checkpoint, re-orient.
5. **Param budget would exceed 25** — remove a wasted slot first or stop.

## Checkpoint-and-continue events (do NOT stop)

- Per-track exhaustion (5 consecutive discards on one track) → rotate to next tier.
- Tier exhaustion → move to next tier, re-run diagnostics first.
- Plateau across all tracks → re-run diagnostics; if composite has genuinely
  flattened, checkpoint and write a summary.

---

## Evaluation Commands

```bash
# Tier 1: IC + diversity score (~60 seconds including tests)
uv run python autoresearch/evaluate.py

# Tier 2: IC decay + rolling IC + turnover (~5 minutes)
uv run python autoresearch/evaluate_robustness.py

# Tier 3: Full portfolio CPCV + PBO (~3–5 minutes)
uv run python autoresearch/evaluate_portfolio.py

# Phase 0: diagnostic (run first; re-run when track exhausted)
uv run python autoresearch/diagnose.py

# Tests (must pass before any Tier 1)
uv run pytest tests/ -q --tb=line
```

## Checkpoints

- Every 5 experiments: write `checkpoint.md`, commit.
- Every 15 experiments OR at Tier 3: write progress report, re-run diagnostics.

---

## Anti-Patterns — Do Not Repeat

These are known failures with exact session references:

| What | Why | Session |
|------|-----|---------|
| `tsmom_7d` EWM | Destroys short-term signal | understanding.md |
| `tsmom_63d` restore | Net negative at 14d; overlaps CT signals | S15-4, S17-11 |
| `xsmom_21d` restore | Still adds cross-book corr at 14d | S16-1, S17-10 |
| CT `xs_reversal_7d` | avg_corr +0.042 even with funding gate | S19, S21 |
| CT `return_skewness` | SUSPICIOUS_IC at all weights | S19, S21 |
| CT `variance_ratio` | SUSPICIOUS_IC | S20 |
| CT `funding_extreme` window < 14d | PBO regression 0.125→0.750 | S18-57 |
| FC `funding_stability` EWM | PBO regression at spans 3, 5, 7 | S18-64/65/66 |
| Any TF scaler (ADX, skew, convexity, autocorr, Hurst) | All net negative on 10-asset | S20-21 |
| GARCH activation | IS overfit; CPCV 0.998→0.957 | S24 |
| MSM activation | IS overfit; CPCV →0.800 | S24-25 |
| Market-wide signals as direct components | Inflates avg_corr across all assets | S6-9 |
| Data-adaptive thresholds | Fail PBO | Early sessions |
| Vol target increase | Non-linear DD scaler breaks Sharpe scale-invariance | S26 |

---

## Session Goal

The FC VRP signal (IC contribution ~+0.013 to overall composite) has no EWM
anywhere in its chain, while every other high-IC component in the system has
at least one EWM applied. The EWM pre-smooth on VRP before frac_diff is the
most direct analogue to the S18 DXY experiment (+0.011 CT IC, PBO 0.250→0.125).

A composite improvement of +0.001 to +0.003 from Tiers A–D is realistic.
If a single experiment shows > +0.005 composite gain, treat it as suspicious
and run Tier 3 before counting it as a keep.

**The primary constraint is protecting CPCV 0.998 and PBO 0.125.
IC improvements are secondary to OOS robustness.**

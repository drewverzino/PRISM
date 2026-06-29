# PRISM Research Consolidation — 2026-06-24 → 2026-06-28

**The "ship the books" arc.** Single authoritative record of every research thread run in this
window, with verdicts, sourced numbers, code location, and disposition. Compiled 2026-06-28.

> **Provenance discipline.** Every number below was read from a source file (cited inline) and
> independently re-verified by an adversarial fact-checker against that file. Where the
> fact-checker found an error in the source material, the corrected value is used and the
> correction is noted. Two source-level errors were caught and fixed here: (1) the Phase-2
> summary said "4 of 15" NaN folds — the JSONs show **5**; (2) the memory note said idle-cash was
> "not merged" — git shows it **is** merged (`7f9cb04`). This doc supersedes those source phrasings.

---

## 0. TL;DR

Across ~14 distinct research threads (a full ML program, a vol/regime program, sizing/leverage
work, a cost re-validation, and supporting data/refactor/policy work), **exactly one produced a
deployable gain, and it is not alpha** — idle-cash yield (an accounting overlay) plus a no-trade
band. **Every machine-learning arm is net-of-cost NULL or a MIRAGE.** The honest current
strategy headline, on rebuilt data at realistic $10MM costs, is a **disciplined near-null:
IS Sharpe ≈ 0.38–0.50, below BTC buy-and-hold (0.77)**.

The single mechanism that explains nearly every ML null is **rank-IC ≠ PnL**: models repeatedly
learned a low-vol cross-sectional tilt that scores positive rank-IC on the many quiet names but
loses money by shorting the few high-vol winners that dominate crypto returns. The books' edge is
*structural* (construction), and no learned signal, sizer, or cadence reproduced it net of cost.

**Decision: ship the hand-built books. Stop the signal/label/cadence search.** Keep the measurement
infrastructure; it did its job — it caught three would-be "wins" that dissolved under scrutiny.

---

## 1. The honest current state (lead with this)

| Cell | What | IS Sharpe | CAGR | MaxDD | WFCV OOS | vs BTC B&H |
|---|---|--:|--:|--:|--|--:|
| A | old data, flat cost | 0.854 | 17.6% | −18.8% | 3/3, mean 0.98 | — |
| B | **new** data, flat cost | 0.531 | 10.9% | −27.5% | 3/3, mean 0.42 | — |
| C | **new** data, **empirical @ $10MM** | **0.377** | **6.0%** | **−30.1%** | 3/3, mean 0.27 | **below 0.768** |

_Source: `docs/presentation/2026-06-27-cost-revalidation.json`. n=332 weekly, 2020-02-09→2026-06-14,
net-of-cost, in-sample. Cell A reproduces the documented post-audit ~0.85 → the harness is trustworthy._

- **The data swap alone roughly halved the edge** (A→B, 0.854→0.531): the old Sharpe was largely a
  property of the old (yfinance, shallow-derivatives) data, not the strategy.
- **Realistic $10MM costs take another ~0.15** (B→C, 0.531→0.377): alt-driven (RUNE 104bps, ICP 49,
  INJ 44 vs BTC/ETH ~12–13bps). All-in 1-way ≈ **33 bps** avg (`2026-06-27-cost-capacity-10MM.md`).
- **Two data versions exist.** A 06-28 re-run on a silently-rewritten `prism.db` reported cell C at
  **0.497** (cell B 0.628) — confirmed a *data-version effect, not noise* (pipeline is deterministic;
  bit-identical reruns). **Pin a data-version hash before quoting any number.**
  Source: `docs/presentation/2026-06-28-cost-revalidation.json`.
- **Do not present cell C as a winning strategy.** At n=332 / Sharpe ~0.4 it is statistically
  indistinguishable from noise (Rule 9); the in-sample bootstrap 95% lower bound is **negative
  (−0.46)** and regime stability is **2/4**. The defensible claim is *disciplined near-null* — the
  validation framework working before capital is risked.

### ⚠️ LIVE OPEN ITEM — 2026-H1 strategy-level OOS failure
Extending WFCV from 3 to 5 folds exposed a **2026-H1 OOS fold ≈ −0.9 across ALL configs**, which the
3-fold cutoff had hidden. It drags the 5-fold mean from ~0.27 down to **0.06–0.18**. This is **not a
vol/regime-feature problem** (it appears identically with every lever on/off) — it is a strategy-level
failure in the live paper-trading window. **Deferred by the user; needs strategy-level investigation.**
Sources: `2026-06-27-extended-folds-revalidation.md`, `2026-06-28-cost-revalidation.json`, memory
`prism-vol-regime-phase1a`.

---

## 2. The meta-finding: rank-IC ≠ PnL

This is the thread that ties the ML nulls together and is the most reusable lesson:

- Models fit a **cross-sectional low-vol tilt** (signal·Parkinson-vol corr ≈ −0.5 to −0.70, every
  year), a fitted artifact of the 2022-crash-heavy training window.
- Inverse-vol position sizing then **amplifies that tilt into shorting the high-vol winners** — e.g.
  in 2023 the learned ensemble shorted INJ (+2704%) and SOL (+920%).
- So **rank-IC is "right" on the ~13 quiet names but PnL is "wrong" on the 2–4 rockets** that
  dominate crypto returns. The cleanest one-line demonstration: the `vol_risk` family had the **best
  gross IC (+0.079) and the worst net Sharpe (−1.85)** of any family.
- Confirmed not an artifact: a 3-agent adversarial audit found no injection bug and no leak
  (shuffle-control collapses IC +0.094 → +0.01).

Corollary observed repeatedly: **gross IC and net Sharpe move in opposite directions across arms.**
Factor-neutralizing beta+vol *zeroed* the IC (−0.003) but *raised* the headline Sharpe; vol-only
neutralization *kept* IC (+0.053) but turned Sharpe negative. The "signal" WAS the tilt.

Source: memory `prism-learned-multibook-null`, `prism-factor-neutral-pooled-ml-null`,
`docs/presentation/2026-06-28-factor-neutral-pooled-ml.md`.

---

## 3. Thread-by-thread ledger

Verdict legend: **WIN** · **NULL** · **NEAR-NULL** · **MIRAGE** (looked like a win, dissolved under
scrutiny) · **INFRASTRUCTURE** · **REFACTOR** · **POLICY**.

### A. Data + cost foundation

#### A1 — Intraday flat-file lake + daily feature library  · INFRASTRUCTURE · merged (+ branch)
Replaced sparse daily-only data with an intraday 5-minute Parquet+DuckDB lake (`data/lake/`) refined
into the daily SQLite tables. Spot/funding/OI from **Binance global flat files** (`data.binance.vision`,
US-IP-reachable unlike geo-blocked Futures REST); **Binance.US is QC-only**. Liquidations from
Coinalyze. Funding/OI held as a **global-perp proxy**, not the live Coinbase/Kraken venue. Integrity
PASS; spot reconciled 3 ways (median |Δclose| 0.04–0.11%).
- Coverage (`STRATEGY_STATE.md §1`): `ohlcv_spot` 66,907×25 (2014→); `realized_vol` 43,682×18;
  `funding_rate` 45,878×25; `liquidations` 34,192×25; `transaction_cost` 43,682×18 @ $10MM scale;
  on-chain usable **11 of 18** (CoinMetrics omits SOL/AVAX/NEAR/RUNE/FIL/INJ; DOT frozen 2022-06).
- Footgun: OHLC spread estimators overstate the real BTC/ETH quoted spread (~0.03–0.06 bps, L1-validated)
  by ~50× — they are an *effective-friction* proxy. Source: memory `intraday-flatfile-lake`.
- **Disposition:** lake + refined tables merged to master (Spec #2). The **daily intraday feature
  library** (microstructure/flow/session/positioning recipes) lives on branch **`nice-bhabha`,
  unmerged** — derived series NOT wired into books; keep as infra pending a feature-by-feature
  net-of-cost gate.

#### A2 — Cost re-validation ($10MM empirical model)  · NEAR-NULL · merged
The deferred gate, run. See §1 for the headline. The empirical, size/regime-aware cost model
(`src/data/lake/transaction_cost.py::EmpiricalCostModel`) is wired into the canonical daily-mode
pipeline (`cost_model="empirical"`, flag-gated; flat path bit-exact). Almgren impact η=0.543
(book-walk-calibrated, valid $100K–$10M). Capacity: equal-weight binds at **~$12MM** (RUNE);
dropping RUNE → **$78MM** (6.5×); inverse-vol ≈ $16MM.
- **Disposition:** documented near-null; cost model + capacity analysis + 5-fold WFCV battery are
  reusable infra. Reproduce: `uv run python scripts/run_cost_revalidation.py`. Cost is a *floor* not a
  ceiling (½-spread mildly understated) — returns marginally optimistic, conclusion robust.

### B. The ML program — every arm net-of-cost NULL

#### B1 — Per-book ML, Phase 1 (4-model linear bake-off)  · NULL · merged (`1db47bb`)
Elastic-net/ridge/lasso/PLS per book (TF/CT/FC), causal nested walk-forward (per-fold retrain,
2-week embargo), empirical $10MM cost. **Mean OOS net Sharpe negative on all three: TF −0.55,
CT −0.77, FC −0.22.** ICs tiny and sign-inconsistent (within ~0.05 of zero); FC 2024 collapsed to
NaN. Framed up front as "measurement, not rescue" — result confirms the framing.
Source: `2026-06-27-{tf,ct,fc}-ml-phase1.json`. **Disposition:** harness merged + kept; no ML book deployed.

#### B2 — Per-book ML, Phase 2 (causal feature partition + seed pool)  · NEAR-NULL · merged (`feat/per-book-ml-phase2`)
8 new causal FeatureStore accessors; RecipeSpec registry of **21 seed features** (full ~291-feature
transcription = Task A6, pending, `task_f79606b8`); frozen-window (2020-21) correlation partition →
TF/CT/FC = 18/14/13 features. **5-fold mean OOS net Sharpe negative on all three: TF −0.18, CT −0.43,
FC −0.85.** TF's earlier 3-fold "+0.22" was a small-sample artifact that flipped to −0.18 once
2025/2026 were added.
- **Corrections to source material (caught here):** **5 of 15** folds have NaN IC (TF 2024+2025,
  CT 2025, FC 2024+2025) — not "4" as the source summary said. And the "largest IC +0.109 (CT 2022),
  all within ~1 SE" framing is overstated: **CT 2026 IC = −0.209** is larger-magnitude and ~1.5 SE.
  Both corrections make the null *cleaner*, not weaker. Source: `2026-06-27-{tf,ct,fc}-ml-phase2.json`,
  `2026-06-27-phase2-summary.md`.
- **Disposition:** framework complete + causally clean; do NOT tune to chase a number. **Note: the
  2025 Rule-7 holdout was deliberately spent in this run** and can no longer serve as a clean final OOS gate.

#### B3 — Per-book meta-labeling (triple-barrier keep/drop gate)  · NULL · merged (`feat/per-book-ml-phase2`)
Secondary logistic on triple-barrier labels predicts P(book is right); gated score = (s_b·P_act).clip.
**The secondary model has no skill: every gate-fold AUC is 0.46–0.56 (≈ chance) in all three books.**
Gated ≈ ungated net of cost (TF −0.22, FC +0.09, CT +0.14). CT's positive ΔSharpe is a false positive:
with AUC≈0.50, P_act≈base-rate uniformly shrinks positions ~half → mechanical de-risking (Δturnover<0
in 14/15 folds), not precision. No book meets the kill criterion (≥3/4 folds Sharpe-up via turnover-down).
Source: `2026-06-27-{tf,ct,fc}-metalabel.json`, `-metalabel-summary.md`. **Disposition:** ship UNGATED books.

#### B4 — Factor-neutral pooled ML + label-overlap ablation  · NULL · merged
Pre-registered $1M weekly net-of-cost ablation. **(A) Factor-neutral target** (neutralize BTC-beta +
log-vol): matched IC → **−0.003** — proves the "signal" WAS the beta/vol bet, no idiosyncratic alpha.
**(B) Label-overlap** (disjoint phase-offset subsample): arm 0.619 ≈ baseline 0.614, identical IC
+0.069 — the "more independent labels = more power" premise is **dead** on a complete daily grid.
- The eye-catching factor-neutral headline (gate **0.951 > books 0.806**; full 0.881 > 0.707) is a
  **noise mirage**: gross IC ≈ 0, bootstrap CI spans zero, regime-fragile, and it does **not reproduce
  in a clean cost-explicit standalone backtest** (−0.72 to −1.09 under every sizer). Market-beta decomp
  rejects hidden net-beta (mktβ ≈ −0.02, idioSharpe ≈ 0.95, but CI [−0.11, 1.85]).
- Three follow-on levers in the same doc, all NULL: cvx MVO sizer (Exp D, worse on every axis); h=1
  daily trade (Exp B, Carver net −1.12 to −2.58, hits the cost wall); cost-aware triple-barrier
  (Exp C, best arm gate 0.428 < baseline 0.614). Source: `2026-06-28-factor-neutral-pooled-ml.md`.

#### B5 — Learned multi-book (5-family ensemble)  · MIRAGE → NULL · scripts on master
Per-family causal WF parsimony models + XGBoost/HGB + cost-aware cvxpy. **Best gross OOS rank-IC of the
entire effort (+0.094 whole / +0.082 gate, positive every gate year) — yet a net-of-cost disaster:
gate Sharpe −1.25 vs books +0.42, and it loses GROSS at 0bps (−0.16) at LOWER turnover than the books.**
This is the canonical rank-IC ≠ PnL case (see §2). Every rescue tested + killed (XGBoost/HGB, per-family
hyperparams, regime routing, cost-aware cvxpy, 2021-present — which *widens* the books' lead). Residual
~1.3 Sharpe gap is directional; no optimizer fixes it. Source: memory `prism-learned-multibook-null`.
- **Side note (real master regression, fix bundled elsewhere):** a `src/data/features.py` `realized_vol`
  method-name collision broke `build_feature_library`; flagged + fixed.

#### B6 — ML-as-overlay (diversifying)  · MIRAGE · scripts/auto/ (uncommitted research scaffolding)
Overnight loop tested ML as a *diversifying overlay*: `final = xs_z(books) + λ·xs_z(ML_residual)`.
Initially looked like **Sharpe 0.53 → 0.72**, smooth/monotone in λ. **The adversarial audit found it
~half artifact:** the standalone cvx backtest **re-demeans every signal**, market-neutralizing and
understating the books — and in that demeaned world a **pure-NOISE overlay also beat the books**
(20-seed Gaussian placebo mean gate 0.570 vs books 0.463; real residual 0.677 = only 85–90th pct of the
noise envelope). A *small* real edge exists (~+0.11, rises monotonically with λ which noise can't fake)
but is concentrated in ~1.5 stress-years (2024, 2026) → within 1 SE. **Under a fair direction-preserving
harness the books score gate 0.846 and no overlay beats them.** Verdict: do not deploy. Source: memory
`prism-overnight-ml-loop`. *Process lesson: noise-placebo BEFORE getting excited (Rule 3).*

#### B7 — Triple-barrier signal-gen + cvx-MVO + daily cadence  · NULL · merged (`65a4993`/`979e7e1`/`72d5f47`)
Three levers, all fail. (1) Cost-aware triple-barrier: gross IC ~0.059–0.066 ≤ baseline 0.069 at higher
turnover; the cost-aware floor **never binds (0/42,642 cells)** because crypto vol-barriers are 10–100×
round-trip cost. (2) cvx MVO sizer in-pipeline: gate 0.513 vs Carver 0.806, 70% more turnover, deeper DD.
(3) Daily cadence (GP glide-to-aim): churns (turnover 137 vs 29.5/yr, 5×), full Sharpe 0.091 vs weekly
0.707; the "daily carver gate 0.929" is a 2022-24 window artifact (full 0.691 < weekly 0.707). Daily
trading buys no statistical power (Lo 2002: t-stat set by calendar span). CUSUM gating already captures
the daily-rebalance benefit at 1/3 turnover. Source: memory `prism-factor-neutral-pooled-ml-null`.

### C. Construction / sizing

#### C1 — cvx MVO vs Carver + leverage frontier  · NEAR-NULL · reverted (Carver kept)
At **0-cost cvx ≈ Carver Sharpe (1.386 vs 1.379, Δ+0.007)** → no allocation edge; the entire +0.13
net-Sharpe gap was **pure cost savings** from ~half turnover, and bootstrap ΔSharpe CIs span zero. cvx
also runs **hot** (realized vol 0.25–0.31 vs 0.20 target → equicorrelation Σ understates risk, stealth
leverage). Leverage frontier: **CAGR plateaus ~20% by vt 0.35** while MaxDD keeps climbing; Sharpe/Calmar
**peak at vt 0.20** — current vt 0.26 is slightly past the efficiency optimum; leverage is not a free CAGR
lever. **Durable gain:** cost-aware direction gives better drawdown (−0.12/−0.20 vs −0.30) and lower
turnover (0.27 vs 0.46) at comparable return — risk/cost, not alpha. Captured the simple way: the existing
Carver `rebal_threshold` no-trade band (not cvxpy). `cvx_sizer.py` deleted, pipeline edits reverted.
Source: memory `prism-overnight-ml-loop`.

#### C2 — Idle-cash yield + no-trade band  · ✅ WIN · MERGED (`7f9cb04`)
**The only deployable gain of the entire arc — and it is operational, not alpha.** With ~90%+ of NAV
sitting idle, sweeping idle collateral into the risk-free rate (DFF) is a pure **accounting overlay**.
Combined deployable picture (carver vt0.26 standalone): **CAGR 0.195 → 0.228 (idle) → ~0.24 (+band);
Sharpe 0.87 → 0.99 → ~1.06**, better drawdown. Both levers ship **default-OFF (bit-exact)**, enabled via
live yaml. 49 tests pass; `idle_cash.py` has 8.
- **Honesty caveats (load-bearing):** these numbers are from the *carver vt0.26 standalone* analysis, NOT
  the post-remediation institutional harness — the strategy itself is the §1 near-null (~0.38 at $10MM).
  The idle-cash gain is **contingent on the operational requirement that idle collateral actually earns
  the rate** (sweep to T-bills / a paying venue). Source: memory `prism-overnight-ml-loop`, `STRATEGY_STATE §3`.

### D. Vol / regime program — 7 levers, all NULL/noise

#### D1 — Vol/regime enhancement (realized-vol sizing, RV/micro/x-book/VIX/PCA emission, HAR/GARCH)  · NULL · branch `worktree-vol-regime-upgrade`
All seven levers gated net-of-cost against the Cell-C incumbent (WFCV 3-fold mean 0.274) on the true
day-by-day sim. None robust:
| Lever | WFCV mean Δ | Read |
|---|---|---|
| 1a realized-vol sizing | 0.274 → 0.248 | NULL |
| 2a RV-emission HMM | 0.274 → 0.278 | noise |
| 2b vol_of_vol + order_flow HMM | 0.274 → **0.297** | weak-but-real, **fragile/2023-concentrated** |
| R1 cross_asset_corr emission | 0.297 → 0.291 | NULL |
| VIX macro emission | 0.297 → 0.309 | NULL — every whole-sample guard contradicts |
| per-fold PCA (5 PCs) | 0.297 → 0.304 | NULL — IS/bootstrap/CPCV all degrade |
| HAR-RV / GARCH forecasters | h=1 tie | **h=7 R²=0.998 is a SMOOTHING ARTIFACT, not skill** |

The HAR h=7 "win" is a false positive: the truth proxy `rv_5m` is itself a 21d-rolling RV, so a 7d-ahead
forecast cannot legitimately beat 1d. At the trustworthy h=1 horizon Parkinson ties-to-beats HAR
(DM p=0.089, n.s.) and GARCH is significantly worse. **The new intraday data buys better vol/regime
*measurement* (all built, validated, reusable) but the alpha is NOT in the vol/regime layer.** All flags
default bit-exact; none adopted. Source: `2026-06-27-{vol-forecast-bakeoff,vol-realized-revalidation,
rv-regime-revalidation,micro-regime-revalidation,vix-pca-revalidation,xbook-regime-revalidation,
regime-emission-battery}.md`, memory `prism-vol-regime-phase1a`. (This program also surfaced the §1 LIVE
OPEN ITEM — the 2026-H1 OOS failure.)

### E. Infrastructure / refactor / policy

#### E1 — Turnover single-source-of-truth + simple-returns PnL  · REFACTOR · merged
`run_v4_pipeline` now emits `turnover_per_rebal` (Σ|Δw|) and `cost_per_rebal_by_asset` at the cost-charge
site; all readers consume the emission instead of re-deriving via `daily_weights.diff().abs()` (which
carries a one-day drift lag under `cost_drift_correction`). Charged cost unchanged (NAV bit-exact, A/B
verified). Companion: simple-returns PnL aggregation migration (cross-sectional additivity; see CLAUDE.md
"Returns convention"). Golden-test re-pin pending (GOLDEN_N_WEEKS 247→256, pre-existing data-swap drift,
not a regression). Source: memory `turnover-single-source-of-truth`.

#### E2 — Validation policy: DSR + PBO retired  · POLICY
DSR and PBO dropped as gates/metrics (2026-06-27). **Rationale:** DSR was mis-specified (used CPCV
path-dispersion as the Sharpe SE); PBO sat at a structural floor (~0.375) portfolio-layer changes couldn't
move. **The nested walk-forward OOS is now the sole trust anchor** (per-fold retrain + purge + embargo,
reported with fold distribution + bootstrap CI + regime coverage vs the frozen `prism.db.pre_lake_baseline`).
CPCV is a subsample-stability *descriptor* only. Source: memory `validation-no-dsr-pbo`.

---

## 4. Disposition summary

**DEPLOYED (merged, ship):** idle-cash yield + no-trade band (default-OFF, enable via yaml) · the
hand-built TF/CT/FC books (unchanged) · empirical $10MM cost model · turnover SSoT + simple-returns ·
intraday lake + refined daily tables · DSR/PBO retirement.

**DOCUMENTED-NULL (do not productionize, do not re-litigate):** all per-book ML (Phase 1/2,
meta-labeling) · factor-neutral pooled ML + label-overlap · learned multi-book ensemble · ML overlay ·
triple-barrier signal-gen · daily cadence · cvx MVO as a *return* edge · all 7 vol/regime levers.

**INFRASTRUCTURE-KEEP (reusable, not wired):** nested-WF harness + net-of-cost gate · feature-pool
framework + 21 seed registry + meta-labeling (merged to master via `feat/per-book-ml-phase2`) · daily
intraday feature library (branch `nice-bhabha`, unmerged) · `vol_forecast.py` HAR/GARCH + flags
(default bit-exact) · `scripts/auto/`
overlay/sizing harness (the `neutralize`/`noise_placebo`/`regime_sizer` toggles are the valuable part) ·
cvx sizer as an opt-in research flag · `neutralize.py`/`sampling.py` helpers.

---

## 5. Open items

1. **🔴 LIVE: 2026-H1 strategy-level OOS failure** (~−0.9 Sharpe, all configs) — strategy-level, not
   vol/regime; deferred by user. The single most important follow-up.
2. **Holdout spent.** The 2025 Rule-7 holdout was deliberately contaminated in the Phase-2 run
   (user-directed). It can no longer serve as a clean final OOS gate — note this in any future gating.
3. **Task A6** (`task_f79606b8`): transcribe the remaining ~270 pool features into Phase-2 registry,
   re-run. Prior: breadth will not convert the null into a distinguishable edge.
4. **Idle-cash operational requirement:** the +~3–4pp CAGR is real only if idle collateral actually earns
   the rate (T-bill sweep / paying venue).
5. **Data-version hygiene:** the 06-27 vs 06-28 ~0.1 Sharpe gap was a silent DB rewrite. Pin a
   data-version hash to every quoted metric.
6. **Golden-test re-pin** (GOLDEN_N_WEEKS 247→256) — mechanical, pre-existing data-swap drift.

---

## 6. Where the code lives (post-cleanup)

See `wiki/log.md` and the cleanup record for the full worktree disposition. Key:
- **master:** cost model + revalidation battery, per-book-ml Phase 1, factor-neutral/triple-barrier/
  cvx/cadence experiments, idle-cash + no-trade band, turnover SSoT, intraday lake/refine.
- **master** also contains the Phase-2 feature-pool framework + meta-labeling (merged via
  `feat/per-book-ml-phase2`, ahead=0).
- **branch `nice-bhabha`** (unmerged, 16 commits): daily intraday feature library + pooled-dataset builder.
- **branch `feature/rolling-ic-book-weights`** (unmerged, 1 commit, 2026-04 vintage): left as-is.
- **branch `worktree-vol-regime-upgrade`** (merged): vol/regime levers + `vol_forecast.py`.
- **`scripts/auto/` + `scripts/ensemble_*`:** overnight ML-loop / overlay / sizing research harness
  (preserved on branch `archive/overnight-ml-experiments-2026-06-28`).

## 7. Provenance index

Presentation artifacts: `docs/presentation/2026-06-27-cost-revalidation.{md,json}`,
`2026-06-28-cost-revalidation.{md,json}`, `2026-06-27-cost-capacity-10MM.md`,
`2026-06-27-extended-folds-revalidation.md`, `2026-06-27-{tf,ct,fc}-ml-phase1.json`,
`2026-06-27-{tf,ct,fc}-ml-phase2.json`, `2026-06-27-phase2-summary.md`,
`2026-06-27-{tf,ct,fc}-metalabel.json`, `2026-06-27-metalabel-summary.md`,
`2026-06-28-factor-neutral-pooled-ml.md`, `2026-06-27-{vol-forecast-bakeoff,vol-realized-revalidation,
rv-regime-revalidation,micro-regime-revalidation,vix-pca-revalidation,xbook-regime-revalidation,
regime-emission-battery}.{md,json}`. Memory: `prism-revalidation-gate-pending`,
`prism-ml-phase1-done-phase2-designed`, `prism-meta-labeling-null`, `prism-factor-neutral-pooled-ml-null`,
`prism-learned-multibook-null`, `prism-overnight-ml-loop`, `prism-vol-regime-phase1a`,
`intraday-flatfile-lake`, `turnover-single-source-of-truth`, `validation-no-dsr-pbo`. Golden state:
`docs/STRATEGY_STATE.md`. All numbers re-verified against these files by an adversarial fact-checker
(2026-06-28); 13/14 threads clean on first pass, 1 corrected (Phase-2, noted in §3.B2).

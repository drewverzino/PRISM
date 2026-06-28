# Meta-Labeling Notebook — Design Addendum

**Date:** 2026-06-27 · **Branch:** `feat/per-book-ml-phase2` · **Status:** Approved, building
**Parent spec:** `docs/superpowers/specs/2026-06-27-meta-labeling-target-design.md`
**Parent plan:** `docs/superpowers/plans/2026-06-27-meta-labeling.md`
**Author:** Drew Verzino + Claude (brainstorming session)

This addendum records the decisions specific to the **teaching + measurement notebook**
`notebooks/14_meta_labeling.ipynb`. It does **not** restate or alter the parent spec — the
triple-barrier label, the `MetaLabelPipeline` (causal logistic P(act)), the gated score
`(s_b × P_act).clip(-1,1)`, the `book_scores_override` injection, and the linear-first /
no-GBT / no-threshold discipline are all unchanged and imported from the already-built,
already-tested `src/signals/ml/meta_label.py`.

---

## 1. Why a notebook (vs. the existing runner)

`scripts/run_book_meta_label.py` already exists (parallel, cached, batch CLI) and is the
canonical headless measurement. The notebook is a **complementary artifact**: it (a) *teaches*
triple-barrier labeling + meta-labeling with visualizations, and (b) reproduces the same
net-of-cost gated-vs-ungated measurement in-line so every number traces to a visible cell.
It joins the existing `notebooks/00–13` series as `notebooks/14_meta_labeling.ipynb`.

The notebook **does not re-implement** the label/classifier logic — it imports `label_from_path`,
`triple_barrier_label_matrix`, and `MetaLabelPipeline`. The measurement glue (grid alignment,
OOS weekly Sharpe, turnover, AUC, the dual `run_v4_pipeline` call) mirrors the runner's
`_run_fold` exactly, so notebook and runner agree up to the one deliberate divergence below.

## 2. Decisions specific to the notebook

| Axis | Decision | Rationale |
|---|---|---|
| **Purpose** | Both — pedagogy **and** the real net-of-cost verdict | User choice. Self-contained: explains, visualizes, then measures. |
| **Horizon `H`** | **`H = 7` uniform** for TF / CT / FC | The triple-barrier window should match the period over which P&L is *realized before re-deciding* — PRISM's ~weekly holding period — not the signal's theoretical predictive horizon. First-principles, pinned before results (Rule 6/9), not tuned. **Diverges** from the runner's per-book `_H = {tf:5, ct:21, fc:7}`. See §3. |
| **Book scope** | CT deep (full teaching + viz + measurement), then TF + FC compact (verdict tables only) | Matches the parent spec's "build on CT first, apply the *frozen* pipeline to TF/FC." CT has the cleanest idiosyncratic edge. |
| **Folds** | All 5 in the main table by default: 2022 / 2023 / 2024 / **2025** / **2026-H1** | User choice. Mirrors the runner's `EXTENDED_FOLDS`. |
| **Gate** | **2022–2024 only** for the pass/fail verdict | 2025 is the **spent holdout** (Rule 7, burned in a prior session) → context, not gate. 2026-H1 is partial + the live paper period → indicative only. Both are shown in the same table, clearly flagged `[BURNED]`, never used for the decision. |
| **Plotting** | matplotlib only (`seaborn-v0_8-whitegrid` bundled style) | seaborn is not in the venv; the style ships with matplotlib. |
| **Caching** | Per-(book, fold) JSON in `.metalabel_nb_cache/` (gitignored) | The heavy cells (dual `run_v4_pipeline` × fold) are resumable; re-running the notebook is cheap. |
| **Untouched** | `meta_label.py`, the books, `combiner / constructor / conviction / pipeline_v4` | The gated score plugs into the existing socket via `book_scores_override`. No tuning of `k`, horizons, or thresholds. |

## 3. The one honest caveat (CT × H=7)

CT is a contrarian/mean-reversion book whose edge is theorized to play out over ~3 weeks.
A 7-day label can hit the **time barrier mid-reversion** and, if the 7-day signed return is
still negative, label a genuinely-good-but-slow CT trade `0` — which could teach the classifier
the wrong thing. The counter-argument (and why H=7 is still the pinned choice): PRISM only
*holds* ~a week, so the 7-day outcome is the return actually booked before re-weighting. H=7 is
the more truthful target for how PRISM trades, and it is strictly **safer** on leakage (shorter
label window than the runner's CT=21, so the existing purge over-covers it). The notebook prints
this caveat next to the CT result. Reverting to the spec horizons is a one-line `H` change.

## 4. Honest framing (carried verbatim from the parent spec)

Meta-labeling **cannot manufacture direction** the primary signal lacks — its ceiling is the
book's raw hit-rate. Success = net-of-cost Sharpe **up via turnover down**. A null
(gated ≈ ungated → ship the ungated book) is a valid, capital-preserving result. Phase-1 and
Phase-2 ML both returned fair nulls; the notebook runs the **Rule-3 humility checklist live** on
any positive ΔSharpe, and treats a Sharpe gain *without* a turnover drop as a **red flag**
(re-check the label purge before believing it). 2026-H1 is ~−0.9 for *all* configs (a known
strategy-level structural failure period) — a bad 2026 gated number is not a meta-labeling signal.

## 5. Notebook structure

| § | Content |
|---|---|
| 0 | Title, honest framing, setup (path, DataStore, FeatureStore, 18 symbols, 2020→2026-06) |
| 1 | Concept: triple-barrier on one CT/BTC example — signed cumulative-return path with ±k·σ_p·√h barriers + time barrier; which barrier is hit → label |
| 2 | Labels at scale (CT): `triple_barrier_label_matrix`; base rate, PT/SL/time-out breakdown, distribution by asset |
| 3 | Secondary model (CT): fit `MetaLabelPipeline` (H=7); train base rate, covered features, P(act) distribution, OOS AUC + calibration |
| 4 | Gated vs ungated — CT, the verdict: 5 folds, dual `run_v4_pipeline` (empirical $10MM), table of net Sharpe (gated/ungated/Δ), turnover Δ, AUC; live Rule-3 checklist; gate = 2022–24 |
| 5 | TF + FC compact: same frozen pipeline (H=7) — verdict tables only |
| 6 | Honest summary: per book, lift-via-turnover or null; 2025/26 flagged as burned/partial |

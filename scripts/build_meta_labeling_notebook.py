#!/usr/bin/env python
"""Build notebooks/14_meta_labeling.ipynb — a runnable teaching + measurement notebook for
per-book meta-labeling (triple-barrier target). Writes nbformat v4.5 JSON directly (no nbformat
dep), mirroring scripts/build_walkthrough_notebook.py.

Design: docs/superpowers/specs/2026-06-27-meta-labeling-notebook-addendum.md (parent spec
2026-06-27-meta-labeling-target-design.md). The notebook IMPORTS the tested
src/signals/ml/meta_label.py — it does not re-implement labels/classifier. Measurement glue
(grid alignment, OOS weekly Sharpe, turnover, AUC, dual run_v4_pipeline) mirrors
scripts/run_book_meta_label.py::_run_fold, with H=7 uniform (notebook choice) instead of the
runner's per-book _H={tf:5,ct:21,fc:7}.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "14_meta_labeling.ipynb"

cells: list[tuple[str, str]] = []


def md(src: str) -> None:
    cells.append(("markdown", src.strip("\n") + "\n"))


def code(src: str) -> None:
    cells.append(("code", src.strip("\n") + "\n"))


# ---------------------------------------------------------------------------
# 0. Title + honest framing + setup
# ---------------------------------------------------------------------------
md(r"""
# 14 — Per-Book Meta-Labeling (Triple-Barrier Target)

**Spec:** `docs/superpowers/specs/2026-06-27-meta-labeling-target-design.md`
+ notebook addendum `…-meta-labeling-notebook-addendum.md`.

**What this is.** Each hand-built book (`TF`/`CT`/`FC`) gives a *direction* `s_b ∈ [-1,1]`. Meta-labeling
keeps that direction as the **primary** signal and trains a small linear classifier (the **secondary**
model) to predict `P_act ∈ [0,1]` — the probability the book's call is *worth acting on*. The traded
score becomes the **gated** score `s_b · P_act`, clipped to `[-1,1]`. This composes with the existing
conviction layer; it is López de Prado's bet-sizing use of meta-labels.

**What this is NOT — read before interpreting anything below.**
- Meta-labeling **cannot manufacture direction** the primary lacks. Its ceiling is the book's raw
  hit-rate. This is a **precision / turnover** play, not a "make the signal stronger" play.
- **Success = net-of-cost Sharpe ↑ *via* turnover ↓.** A **null** (gated ≈ ungated → ship the ungated
  book) is a valid, capital-preserving result. PRISM's Phase-1 and Phase-2 ML both returned fair nulls.
- A Sharpe gain **without** a turnover drop is a **red flag** (re-check the label purge) — not a win.
- The **meta-label OOS AUC** is the honesty check: AUC ≈ 0.50 means the classifier has **no** skill, so
  any Sharpe wiggle is noise from position shrinkage, not the gate "knowing" when to trust the book.

**Gate discipline.** Folds 2022/2023/2024 are the **decision gate**. 2025 is the **spent holdout**
(Rule 7 — burned in a prior session) and 2026-H1 is partial + the live paper period; both are shown
(flagged `[BURNED]`) as context, **never** as the gate. 2026-H1 is ~−0.9 for *all* configs (a known
strategy-level failure window), so a bad 2026 number is not a meta-labeling signal.

Run top-to-bottom. §§1–3 are seconds; §§4–5 run the full v4 pipeline twice per fold at empirical
$10MM cost (~45 s/fold) and **cache** to `.metalabel_nb_cache/`, so re-runs are instant.
""")

code(r"""
import sys
sys.path.insert(0, '..')

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

plt.style.use('seaborn-v0_8-whitegrid')  # bundled matplotlib style (no seaborn pkg needed)

from src.data.store import DataStore
from src.data.features import FeatureStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.signals.books.tf import TFBook
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
from src.signals.ml.meta_label import (
    MetaLabelPipeline,
    triple_barrier_label_matrix,
    label_from_path,
)

DB_PATH = '../data/prism.db'
SYMBOLS = ['BTC', 'ETH', 'SOL', 'AVAX', 'LINK', 'XRP', 'DOT', 'DOGE', 'LTC', 'ADA',
           'BCH', 'UNI', 'NEAR', 'RUNE', 'ICP', 'AAVE', 'FIL', 'INJ']
_BOOKS = {'tf': TFBook, 'ct': CTBook, 'fc': FCBook}

# --- Notebook-wide constants (see addendum) ---
H = 7            # triple-barrier horizon, UNIFORM across books = ~weekly holding period.
                 # Runner scripts/run_book_meta_label.py uses per-book _H={tf:5,ct:21,fc:7};
                 # set H per book there to reproduce. H=7 is the only deliberate divergence.
K = 1.0          # barrier multiple: PT/SL = ±k·σ_p·√(h/365). Fixed, not tuned.
EMBARGO = 14     # purge = horizon + embargo days before train_end (label fully realized in train)

store = DataStore(DB_PATH)
print('Setup OK | symbols:', len(SYMBOLS), '| H =', H, 'days | k =', K, '| embargo =', EMBARGO, 'days')
""")

# ---------------------------------------------------------------------------
# Shared measurement helpers (mirror scripts/run_book_meta_label.py::_run_fold, H=7)
# ---------------------------------------------------------------------------
md(r"""
### Shared helpers — grid alignment, the gated/ungated fold runner, caching

These mirror `scripts/run_book_meta_label.py::_run_fold` **exactly** (so notebook and batch runner
agree), except `H` is uniform. The fold runner:

1. builds a fold `FeatureStore` (train start → test end),
2. computes the book direction `s_b`, the feature `panels`, daily `returns`, and Parkinson `vol`,
3. fits `MetaLabelPipeline` **on train only** (purge = `H` + `EMBARGO`), predicts `P_act`,
4. forms `gated = (s_b · P_act).clip(-1,1)`,
5. runs the **unchanged** v4 pipeline twice — once with `gated`, once with raw `s_b` — injecting via
   `book_scores_override` at empirical \$10MM cost, and
6. reports OOS weekly Sharpe, mean turnover-per-rebalance, and the meta-label OOS AUC.

Only the **target book** changes between the two runs; the other two books use their raw `compute()`
in both, so the gate (`· P_act`) is the *only* difference.
""")

code(r"""
CACHE = Path('../.metalabel_nb_cache')   # gitignored; per-(book, test-year) JSON
CACHE.mkdir(exist_ok=True)

# Expanding-window folds. 2022-2024 = GATE; 2025 (spent holdout) + 2026-H1 (partial/live) = context.
EXTENDED_FOLDS = [
    ('2020-01-01', '2021-12-31', '2022-01-01', '2022-12-31'),
    ('2020-01-01', '2022-12-31', '2023-01-01', '2023-12-31'),
    ('2020-01-01', '2023-12-31', '2024-01-01', '2024-12-31'),
    ('2020-01-01', '2024-12-31', '2025-01-01', '2025-12-31'),  # SPENT holdout
    ('2020-01-01', '2025-12-31', '2026-01-01', '2026-06-30'),  # partial / live
]
GATE_YEARS = {'2022', '2023', '2024'}
_FOLD_NOTE = {
    '2025': 'SPENT HOLDOUT (Rule 7) — burned in a prior session; context, NOT the gate',
    '2026': 'PARTIAL year (~H1) + live paper period; indicative only, NOT the gate',
}


def _to_grid(df: pd.DataFrame, grid: pd.Index) -> pd.DataFrame:
    # Reindex onto the canonical 'YYYY-MM-DD' string-date grid (panels have heterogeneous indices).
    out = df.copy()
    out.index = pd.Index([str(d)[:10] for d in out.index], name='date')
    return out.reindex(grid)


def _oos_sharpe(res, te_start, te_end):
    d = res.daily_returns.copy(); d.index = pd.to_datetime(d.index)
    oos = d[(d.index >= pd.Timestamp(te_start)) & (d.index <= pd.Timestamp(te_end))]
    w = oos.resample('W-FRI').sum()
    return float(w.mean() / w.std() * math.sqrt(52)) if len(w) > 2 and w.std() else 0.0


def _oos_turnover(res, te_start, te_end):
    t = res.turnover_per_rebal
    if t is None or t.empty:
        return float('nan')
    t = t.copy(); t.index = pd.to_datetime(t.index)
    o = t[(t.index >= pd.Timestamp(te_start)) & (t.index <= pd.Timestamp(te_end))]
    return float(o.mean()) if len(o) else float('nan')


def _meta_auc(s_b, rets, vol, P, te_dates):
    # OOS AUC of P_act vs test-fold triple-barrier labels (diagnostic; NaN if one class).
    labels = triple_barrier_label_matrix(s_b, rets, vol, H, K, te_dates)
    yt, ys = [], []
    for (d, a), y in labels.items():
        if d in P.index and a in P.columns and pd.notna(P.at[d, a]):
            yt.append(int(y)); ys.append(float(P.at[d, a]))
    return float(roc_auc_score(yt, ys)) if len(set(yt)) >= 2 else float('nan')


def run_fold(book, fold, use_cache=True):
    # Gated-vs-ungated net-of-cost for one (book, fold). Cached by (book, test-year).
    year = fold[2][:4]
    cache_file = CACHE / f'{book}-{year}.json'
    if use_cache and cache_file.exists():
        return json.loads(cache_file.read_text())

    tr_start, tr_end, te_start, te_end = fold
    fs = FeatureStore(store, SYMBOLS, tr_start, te_end)
    base = _BOOKS[book]()

    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name='date')
    grid = rets.index
    vol = _to_grid(fs.parkinson_vol_panel(window=21), grid)
    s_b = _to_grid(base.compute(fs), grid)
    panels = {k: _to_grid(v, grid) for k, v in base.compute_panels(fs).items()}
    tr_end_eff = str(grid[grid <= tr_end].max())   # snap to last available train date (causal)

    pipe = MetaLabelPipeline(horizon=H, k=K, embargo=EMBARGO).fit(s_b, rets, vol, panels, tr_end_eff)
    P = pipe.predict(panels)
    gated = (s_b * P).reindex_like(s_b).clip(-1.0, 1.0)

    def _ovr(target):
        return {n: (target if n == book else _BOOKS[n]().compute(fs)) for n in _BOOKS}

    common = dict(enable_daily_mode=True, cost_model='empirical', cost_nav=1e7, participation_cap=0.10)
    res_g = run_v4_pipeline(fs, SYMBOLS, book_scores_override=_ovr(gated), **common)
    res_u = run_v4_pipeline(fs, SYMBOLS, book_scores_override=_ovr(s_b), **common)

    te_dates = grid[(grid >= te_start) & (grid <= te_end)]
    out = {
        'book': book, 'test_year': year, 'test_period': f'{te_start}..{te_end}',
        'is_gate': year in GATE_YEARS,
        'last_train': pipe.last_train_date_, 'base_rate': pipe.train_base_rate_,
        'n_features': len(pipe.feature_names_),
        'gated_sharpe': _oos_sharpe(res_g, te_start, te_end),
        'ungated_sharpe': _oos_sharpe(res_u, te_start, te_end),
        'gated_turnover': _oos_turnover(res_g, te_start, te_end),
        'ungated_turnover': _oos_turnover(res_u, te_start, te_end),
        'meta_auc': _meta_auc(s_b, rets, vol, P, te_dates),
    }
    out['d_sharpe'] = out['gated_sharpe'] - out['ungated_sharpe']
    out['d_turnover'] = out['gated_turnover'] - out['ungated_turnover']
    out['note'] = _FOLD_NOTE.get(year, '')
    cache_file.write_text(json.dumps(out, indent=2, default=str))
    return out


print('Helpers defined. Folds:', [f[2][:4] for f in EXTENDED_FOLDS], '| gate =', sorted(GATE_YEARS))
""")

# ---------------------------------------------------------------------------
# 1. The triple-barrier label — one CT/BTC example
# ---------------------------------------------------------------------------
md(r"""
## 1. The triple-barrier label, visualized

For a (date, asset) where the book takes a position (`s_b ≠ 0`), we walk the **direction-signed**
cumulative return forward over the horizon and set three barriers:

- **Profit-take** at `+k·σ_p·√(h/365)` and **stop-loss** at `−k·σ_p·√(h/365)` (`σ_p` = annualized
  Parkinson vol; the `√(h/365)` scales daily→horizon),
- **Time barrier** at `h = H` days.

**Label = 1** if profit-take is hit first, **0** if stop-loss first; on time-out, `1` if the signed
cumulative return is positive else `0`. This is `label_from_path` in `meta_label.py`. Below: one BTC
example chosen automatically so a barrier is actually touched (a clearer teaching case than a time-out).
""")

code(r"""
# Build a teaching FeatureStore: 2020-01-01 .. 2022-12-31, focus on CT/BTC.
fs_demo = FeatureStore(store, SYMBOLS, '2020-01-01', '2022-12-31')
ct_demo = CTBook()
rets_demo = fs_demo.log_returns_panel(horizon=1).copy()
rets_demo.index = pd.Index([str(d)[:10] for d in rets_demo.index], name='date')
grid_demo = rets_demo.index
vol_demo = _to_grid(fs_demo.parkinson_vol_panel(window=21), grid_demo)
sb_demo = _to_grid(ct_demo.compute(fs_demo), grid_demo)

asset = 'BTC'
ret_a = rets_demo[asset].to_numpy()
vol_a = vol_demo[asset]
sb_a = sb_demo[asset]

# Find an example date where a barrier is actually touched within H (for a clear plot).
example_i = None
for i in range(len(grid_demo) - H - 1):
    s = sb_a.iloc[i]; v = vol_a.iloc[i]
    if not np.isfinite(s) or s == 0 or not np.isfinite(v) or v <= 0:
        continue
    path = ret_a[i + 1: i + 1 + H]
    if np.isnan(path).any():
        continue
    cum = (1.0 if s > 0 else -1.0) * np.cumsum(path)
    barrier = K * v * math.sqrt(H / 365.0)
    if (cum >= barrier).any() or (cum <= -barrier).any():
        example_i = i
        break

d0 = grid_demo[example_i]
s0 = sb_a.iloc[example_i]; v0 = vol_a.iloc[example_i]
path0 = ret_a[example_i + 1: example_i + 1 + H]
cum0 = (1.0 if s0 > 0 else -1.0) * np.cumsum(path0)
barrier0 = K * v0 * math.sqrt(H / 365.0)
lab0 = label_from_path(cum0, barrier0)

print(f'{asset} @ {d0}: side = {"LONG" if s0 > 0 else "SHORT"} (s_b={s0:+.2f}), '
      f'Parkinson vol={v0:.2f} ann. -> barrier = ±{barrier0:.3%} over {H}d -> label = {lab0}')

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(1, H + 1)
ax.axhline(barrier0, color='green', ls='--', lw=1.5, label=f'profit-take +{barrier0:.2%}')
ax.axhline(-barrier0, color='red', ls='--', lw=1.5, label=f'stop-loss −{barrier0:.2%}')
ax.axvline(H, color='gray', ls=':', lw=1.5, label=f'time barrier (h={H}d)')
ax.axhline(0, color='black', lw=0.8)
ax.plot(x, cum0, 'o-', color='steelblue', lw=2, label='signed cumulative return')
# mark the first touch
touch = next((j for j, c in enumerate(cum0) if c >= barrier0 or c <= -barrier0), None)
if touch is not None:
    ax.scatter([x[touch]], [cum0[touch]], s=180, facecolors='none', edgecolors='black', lw=2, zorder=5)
    ax.annotate('first touch', (x[touch], cum0[touch]), textcoords='offset points', xytext=(8, 10))
ax.set_title(f'Triple-barrier on {asset} @ {d0}  →  label = {lab0} '
             f'({"PT first" if lab0 == 1 and touch is not None else "see rule"})')
ax.set_xlabel('days forward'); ax.set_ylabel('signed cumulative return'); ax.legend(loc='best')
plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------------------
# 2. Labels at scale (CT)
# ---------------------------------------------------------------------------
md(r"""
## 2. Labels at scale — the CT book

`triple_barrier_label_matrix` applies the same rule to every (date, asset) train cell with a non-flat
signal and a fully-realized `H`-day forward path (cells without a full window are **dropped**, not
imputed — that is the purge). We inspect the label distribution: a base rate far from 0.5 would mean
the book is mostly right (or mostly wrong); near 0.5 means the gate has real work to do.
""")

code(r"""
train_dates_demo = grid_demo[grid_demo <= '2021-12-31']
labels_ct = triple_barrier_label_matrix(sb_demo, rets_demo, vol_demo, H, K, train_dates_demo)
lab_series = pd.Series(labels_ct)
lab_series.index = lab_series.index.set_names(['date', 'asset'])

print(f'CT labels (train ≤ 2021-12-31): n = {len(lab_series)}, base rate P(act=1) = {lab_series.mean():.3f}')

# Per-asset base rate
by_asset = lab_series.groupby(level='asset').agg(['size', 'mean']).sort_values('mean', ascending=False)
by_asset.columns = ['n_labels', 'base_rate']
print('\nPer-asset base rate (top/bottom):')
print(pd.concat([by_asset.head(5), by_asset.tail(3)]).round(3).to_string())

# Decompose PT / SL / time-out by re-walking (illustrative; uses the same machinery)
outcome = {'profit-take': 0, 'stop-loss': 0, 'timeout+': 0, 'timeout-': 0}
arr = rets_demo.to_numpy()
pos_of = {d: i for i, d in enumerate(grid_demo)}
cols = list(rets_demo.columns)
scale = math.sqrt(H / 365.0)
for (d, a) in lab_series.index:
    i = pos_of[d]; j = cols.index(a)
    s = sb_demo.at[d, a]; v = vol_demo.at[d, a]
    cum = (1.0 if s > 0 else -1.0) * np.cumsum(arr[i + 1:i + 1 + H, j])
    b = K * v * scale
    hit = next((c for c in cum if c >= b or c <= -b), None)
    if hit is not None and hit >= b:
        outcome['profit-take'] += 1
    elif hit is not None:
        outcome['stop-loss'] += 1
    else:
        outcome['timeout+' if cum[-1] > 0 else 'timeout-'] += 1

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(outcome.keys(), outcome.values(),
            color=['green', 'red', 'mediumseagreen', 'indianred'])
axes[0].set_title('CT triple-barrier outcomes (train)'); axes[0].set_ylabel('count')
axes[0].tick_params(axis='x', rotation=15)
axes[1].barh(by_asset.index[::-1], by_asset['base_rate'][::-1], color='steelblue')
axes[1].axvline(0.5, color='black', ls='--', lw=1); axes[1].set_title('CT per-asset base rate P(act=1)')
axes[1].set_xlabel('base rate')
plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------------------
# 3. Secondary model (CT) — P(act), AUC, calibration
# ---------------------------------------------------------------------------
md(r"""
## 3. The secondary model — `P_act` on CT

`MetaLabelPipeline` fits a causal **logistic** classifier (L2, `class_weight='balanced'`, `lbfgs`) on the
book's own `compute_panels`, predicting `P_act`. It refits per fold on train rows only; the
available-since coverage gate drops sparse columns; `StandardScaler` is fit on train only. We fit on
≤ 2021 and look at the in-sample `P_act` distribution, the **OOS AUC on 2022**, and a calibration curve.

**The AUC is the load-bearing number.** AUC ≈ 0.50 ⇒ no skill ⇒ any downstream Sharpe change is
position-shrinkage noise, not the gate adding information.
""")

code(r"""
panels_demo = {k: _to_grid(v, grid_demo) for k, v in ct_demo.compute_panels(fs_demo).items()}
pipe_demo = MetaLabelPipeline(horizon=H, k=K, embargo=EMBARGO).fit(
    sb_demo, rets_demo, vol_demo, panels_demo, '2021-12-31')
P_demo = pipe_demo.predict(panels_demo)

print(f'Fit: last_train={pipe_demo.last_train_date_} | base_rate={pipe_demo.train_base_rate_:.3f} | '
      f'n_features={len(pipe_demo.feature_names_)}')
print('Covered features:', pipe_demo.feature_names_)

# OOS AUC on 2022 (test fold of the demo window)
te_demo = grid_demo[(grid_demo >= '2022-01-01') & (grid_demo <= '2022-12-31')]
auc_demo = _meta_auc(sb_demo, rets_demo, vol_demo, P_demo, te_demo)
print(f'\nMeta-label OOS AUC (2022) = {auc_demo:.3f}   '
      f'({"NO skill (~coin flip)" if abs(auc_demo - 0.5) < 0.03 else "some signal — verify vs purge"})')

# P_act distribution (only where the book is active) + calibration on 2022
active_mask = sb_demo.reindex_like(P_demo).fillna(0) != 0
p_vals = P_demo.where(active_mask).stack().dropna()

# Calibration: bin OOS P_act into deciles, compare mean predicted vs empirical label rate
oos_labels = pd.Series(triple_barrier_label_matrix(sb_demo, rets_demo, vol_demo, H, K, te_demo))
oos_labels.index = oos_labels.index.set_names(['date', 'asset'])
oos_p = P_demo.stack(); oos_p.index = oos_p.index.set_names(['date', 'asset'])
cal = pd.DataFrame({'p': oos_p, 'y': oos_labels}).dropna()
cal['bin'] = pd.qcut(cal['p'], 10, duplicates='drop')
cal_grp = cal.groupby('bin', observed=True).agg(p_mean=('p', 'mean'), y_rate=('y', 'mean'), n=('y', 'size'))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(p_vals, bins=40, color='steelblue', alpha=0.85)
axes[0].axvline(float(p_vals.mean()), color='black', ls='--', lw=1, label=f'mean={p_vals.mean():.2f}')
axes[0].set_title('CT P_act distribution (active cells, full window)'); axes[0].set_xlabel('P_act'); axes[0].legend()
axes[1].plot([0, 1], [0, 1], 'k:', lw=1, label='perfect calibration')
axes[1].plot(cal_grp['p_mean'], cal_grp['y_rate'], 'o-', color='darkorange', label='CT (OOS 2022)')
axes[1].set_title(f'Calibration (OOS 2022, AUC={auc_demo:.3f})')
axes[1].set_xlabel('mean predicted P_act'); axes[1].set_ylabel('empirical P(act=1)'); axes[1].legend()
plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------------------
# 4. Gated vs ungated — CT, the verdict
# ---------------------------------------------------------------------------
md(r"""
## 4. Gated vs ungated — CT, net-of-cost verdict

Now the measurement that matters. For each fold we run the **unchanged** v4 pipeline twice (gated `s_b·P`
vs raw `s_b`), at empirical \$10MM cost, and read OOS weekly Sharpe, turnover, and AUC. The gate is
**2022–2024**; 2025/2026 are shown flagged `[BURNED]`.

⏳ First run computes 5 folds (~4 min) and caches; re-runs are instant. Set `use_cache=False` to recompute.
""")

code(r"""
ct_results = [run_fold('ct', f) for f in EXTENDED_FOLDS]
ct_df = pd.DataFrame(ct_results)[
    ['test_year', 'is_gate', 'ungated_sharpe', 'gated_sharpe', 'd_sharpe',
     'ungated_turnover', 'gated_turnover', 'd_turnover', 'meta_auc', 'base_rate']
].set_index('test_year').round(3)
print('CT — gated vs ungated (net of $10MM empirical cost):\n')
print(ct_df.to_string())
""")

code(r"""
def verdict_panel(results, book_name):
    # Plot ΔSharpe and Δturnover per fold; gate folds solid, burned folds hatched.
    df = pd.DataFrame(results).set_index('test_year')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = ['#2a6f97' if g else '#b0b0b0' for g in df['is_gate']]
    hatch = [None if g else '//' for g in df['is_gate']]
    for ax, col, ttl in [(axes[0], 'd_sharpe', 'ΔSharpe (gated − ungated)'),
                         (axes[1], 'd_turnover', 'Δturnover (gated − ungated)')]:
        bars = ax.bar(df.index, df[col], color=colors)
        for b, h in zip(bars, hatch):
            if h:
                b.set_hatch(h)
        ax.axhline(0, color='black', lw=1)
        ax.set_title(f'{book_name}: {ttl}')
        ax.set_xlabel('test year (gray hatched = BURNED, not gated)')
    axes[0].set_ylabel('ΔSharpe'); axes[1].set_ylabel('Δturnover')
    plt.tight_layout(); plt.show()

verdict_panel(ct_results, 'CT')
""")

code(r"""
def rule3_checklist(results, book_name):
    # Honest read on the GATE folds only (2022-2024). Prints the Rule-3 humility checks.
    gate = [r for r in results if r['is_gate']]
    n = len(gate)
    n_up = sum(1 for r in gate if r['d_sharpe'] > 0)
    n_up_via_turn = sum(1 for r in gate if r['d_sharpe'] > 0 and r['d_turnover'] < 0)
    mean_ds = np.mean([r['d_sharpe'] for r in gate])
    mean_dt = np.mean([r['d_turnover'] for r in gate])
    mean_auc = np.nanmean([r['meta_auc'] for r in gate])
    red_flag = any(r['d_sharpe'] > 0 and r['d_turnover'] >= 0 for r in gate)

    print(f'=== {book_name}: Rule-3 read on the GATE (2022-2024, n={n} folds) ===')
    print(f'  Sharpe up:                 {n_up}/{n} folds')
    print(f'  Sharpe up VIA turnover ↓:  {n_up_via_turn}/{n} folds   (the hypothesized mechanism)')
    print(f'  mean ΔSharpe:              {mean_ds:+.3f}')
    print(f'  mean Δturnover:            {mean_dt:+.4f}')
    print(f'  mean meta-label AUC:       {mean_auc:.3f}', end='')
    print('   <- ≈0.50 => NO classifier skill; Sharpe moves are shrinkage noise'
          if abs(mean_auc - 0.5) < 0.03 else '   <- away from 0.50; verify vs purge before believing')
    if red_flag:
        print('  ⚠ RED FLAG: a gate fold shows Sharpe ↑ WITHOUT turnover ↓ — re-check the label purge.')
    # Verdict
    helps = (n_up_via_turn >= max(1, n - 1)) and (mean_ds > 0) and (mean_auc > 0.52)
    print('  VERDICT:', 'gating HELPS (Sharpe↑ via turnover↓ AND AUC>0.52) — verify before trusting'
          if helps else 'NULL — gating ≈ ungated / no AUC skill => ship the UNGATED book (Rule 9: n is tiny)')
    print('  Reminder: n=3 weekly-OOS folds is near-noise (Rule 9). 2025/26 are burned context, not the gate.')
    return dict(book=book_name, n_up=n_up, n_up_via_turn=n_up_via_turn,
                mean_d_sharpe=float(mean_ds), mean_d_turnover=float(mean_dt), mean_auc=float(mean_auc))

ct_summary = rule3_checklist(ct_results, 'CT')
""")

# ---------------------------------------------------------------------------
# 5. TF + FC — compact
# ---------------------------------------------------------------------------
md(r"""
## 5. TF + FC — same frozen pipeline (compact)

The pipeline is now frozen; apply it verbatim to TF and FC (still `H=7`). No re-teaching — just the
verdict tables and the same Rule-3 read. ⏳ ~4 min each on first run, then cached.
""")

code(r"""
tf_results = [run_fold('tf', f) for f in EXTENDED_FOLDS]
fc_results = [run_fold('fc', f) for f in EXTENDED_FOLDS]

for name, res in [('TF', tf_results), ('FC', fc_results)]:
    df = pd.DataFrame(res)[
        ['test_year', 'is_gate', 'ungated_sharpe', 'gated_sharpe', 'd_sharpe',
         'd_turnover', 'meta_auc']
    ].set_index('test_year').round(3)
    print(f'\n{name} — gated vs ungated (net of $10MM empirical cost):')
    print(df.to_string())
""")

code(r"""
verdict_panel(tf_results, 'TF')
verdict_panel(fc_results, 'FC')
tf_summary = rule3_checklist(tf_results, 'TF')
print()
fc_summary = rule3_checklist(fc_results, 'FC')
""")

# ---------------------------------------------------------------------------
# 6. Honest summary
# ---------------------------------------------------------------------------
md(r"""
## 6. Honest summary

The table below is computed from the gate folds (2022–2024) only. Read it against the framing in §0:
meta-labeling earns its place **only** if net-of-cost Sharpe rises **via** a turnover drop **and** the
classifier shows real OOS skill (AUC meaningfully > 0.5). Otherwise the disciplined call is to **ship the
ungated book** and log the null — which is a legitimate, capital-preserving outcome, not a failure.
""")

code(r"""
summary = pd.DataFrame([ct_summary, tf_summary, fc_summary]).set_index('book').round(3)
summary['mechanism_ok'] = (summary['mean_d_sharpe'] > 0) & (summary['mean_d_turnover'] < 0)
summary['auc_skill'] = summary['mean_auc'] > 0.52
summary['ship'] = np.where(summary['mechanism_ok'] & summary['auc_skill'],
                           'GATED (verify first)', 'UNGATED (null)')
print('PER-BOOK META-LABELING VERDICT (gate = 2022-2024, net of $10MM cost):\n')
print(summary[['n_up_via_turn', 'mean_d_sharpe', 'mean_d_turnover', 'mean_auc',
               'mechanism_ok', 'auc_skill', 'ship']].to_string())
print('\nReminders:')
print(' • n = 3 weekly-OOS folds per book — near-noise (Rule 9). Treat any single number with suspicion.')
print(' • 2025 = spent holdout, 2026-H1 = partial/live: shown in the per-book tables, NEVER in this gate.')
print(' • Meta-labeling cannot add direction; a null here means the edge is not a precision/turnover problem.')
print(' • AUC ≈ 0.50 across books => the classifier has no skill on the book-own features; that IS the finding.')
""")

code("store.close()\nprint('Done — meta-labeling notebook complete.')")

# ---------------------------------------------------------------------------
# Emit notebook JSON
# ---------------------------------------------------------------------------
KERNEL = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
nb = {
    "cells": [
        ({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}
         if t == "markdown" else
         {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
          "source": src.splitlines(keepends=True)})
        for (t, src) in cells
    ],
    "metadata": KERNEL,
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUT.write_text(json.dumps(nb, indent=1))
print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {len(cells)} cells)")

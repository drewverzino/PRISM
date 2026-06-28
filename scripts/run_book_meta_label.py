"""Per-book meta-labeling: gated (s_b x P_act) vs ungated (s_b) net-of-cost measurement.

Keeps each hand-built book as the directional primary; trains a linear logistic secondary
model on triple-barrier labels to predict P(act); gates the book score = (s_b * P_act).clip(-1,1)
and injects it into the unchanged v4 pipeline via ``book_scores_override``. Per DEFAULT_FOLD
(2022 / 2023 / 2024 = the gate) it reports gated vs ungated OOS weekly Sharpe, OOS mean
turnover_per_rebal, and the meta-label OOS AUC.

Honest framing (spec 2026-06-27-meta-labeling-target-design, Rule 3/9): meta-labeling cannot
manufacture direction the primary lacks — its ceiling is the book's raw hit-rate. Success =
net-of-cost Sharpe up *via* turnover down; a null (gated ~= ungated -> ship ungated) is a valid,
capital-preserving result. A Sharpe gain WITHOUT turnover dropping is a RED FLAG (re-check the
label purge before believing it).

Gate folds only: 2022/2023/2024. 2025 is the SPENT holdout (Rule 7) and 2026 is partial/live —
NEITHER is run here, by design, to avoid touching them again.

Parallelism: each (book, fold) job is independent (own DataStore, read-only SQLite). They run in
a ProcessPoolExecutor — this changes ONLY wall-clock, not the numbers (the logistic fit is lbfgs,
deterministic, no RNG; the pipeline is deterministic). Each completed fold is cached to a partial
file so a killed run resumes without recompute.

Usage:
  uv run python scripts/run_book_meta_label.py all        # all 3 books x 3 folds, parallel
  uv run python scripts/run_book_meta_label.py ct         # one book's 3 folds, parallel
  uv run python scripts/run_book_meta_label.py all --workers 6
  uv run python scripts/run_book_meta_label.py all --fresh # ignore cached partials
"""
from __future__ import annotations

# Pin BLAS/OpenMP to 1 thread BEFORE numpy is imported (directly or transitively): N worker
# processes each single-threaded keeps total threads ~= cores instead of N*cores oversubscribed.
import os  # noqa: E402

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline  # noqa: E402
from src.signals.books.ct import CTBook  # noqa: E402
from src.signals.books.fc import FCBook  # noqa: E402
from src.signals.books.tf import TFBook  # noqa: E402
from src.signals.ml.meta_label import (  # noqa: E402
    MetaLabelPipeline,
    triple_barrier_label_matrix,
)
from src.validation.walk_forward import DEFAULT_FOLDS  # noqa: E402

DB = "data/prism.db"
SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]

_BOOKS = {"tf": TFBook, "ct": CTBook, "fc": FCBook}
_H = {"tf": 5, "ct": 21, "fc": 7}   # canonical book horizons (ic_estimator.py / nested_wf)
EMBARGO = 14                         # purge = horizon + embargo days before train_end
PARTIAL_DIR = Path(".metalabel_partials")   # teardown-durable cache (NOT committed)

# "2020-present": test folds extended past the 2022-2024 gate to the spent holdout (2025) and the
# partial/live period (2026), mirroring the Phase-2 EXTENDED_FOLDS. Training expands from 2020-01-01
# in every fold. The GATE decision (summary stats) stays 2022-2024 only (GATE_YEARS); 2025/2026 are
# reported as burned/partial context, never the gate (Rule 7).
EXTENDED_FOLDS: list[tuple[str, str, str, str]] = list(DEFAULT_FOLDS) + [
    ("2020-01-01", "2024-12-31", "2025-01-01", "2025-12-31"),
    ("2020-01-01", "2025-12-31", "2026-01-01", "2026-06-30"),
]
GATE_YEARS = {"2022", "2023", "2024"}
_FOLD_NOTE = {
    "2025": "SPENT HOLDOUT (Rule 7) — burned in a prior session; NOT a clean OOS, NOT the gate",
    "2026": "PARTIAL year (~H1) + live paper-trading period; indicative only, NOT the gate",
}

_T0 = time.time()   # per-process (per-worker under spawn) start, for elapsed-time logging


def _log(tag: str, msg: str) -> None:
    """Timestamped, flushed progress line so a long run is visibly alive (elapsed s since start)."""
    print(f"[{time.time() - _T0:7.1f}s][{tag}] {msg}", flush=True)


def _to_grid(df: pd.DataFrame, grid: pd.Index) -> pd.DataFrame:
    """Reindex *df* onto the canonical 'YYYY-MM-DD' string date grid.

    compute_panels builds each panel on its OWN per-feature index (on-chain panels cover
    fewer dates than OHLCV), so everything must be aligned to one grid before the label
    join and the s_b * P multiply. Mirrors src/validation/nested_wf.py.
    """
    out = df.copy()
    out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def _sharpe(res, te_start: str, te_end: str) -> float:
    """OOS weekly (W-FRI) annualized Sharpe of the pipeline's daily simple returns."""
    d = res.daily_returns.copy()
    d.index = pd.to_datetime(d.index)
    oos = d[(d.index >= pd.Timestamp(te_start)) & (d.index <= pd.Timestamp(te_end))]
    w = oos.resample("W-FRI").sum()
    return float(w.mean() / w.std() * math.sqrt(52)) if len(w) > 2 and w.std() else 0.0


def _turnover(res, te_start: str, te_end: str) -> float:
    """OOS mean turnover_per_rebal (Sigma_i |Delta w_i| per rebalance)."""
    t = res.turnover_per_rebal
    if t is None or t.empty:
        return float("nan")
    t = t.copy()
    t.index = pd.to_datetime(t.index)
    o = t[(t.index >= pd.Timestamp(te_start)) & (t.index <= pd.Timestamp(te_end))]
    return float(o.mean()) if len(o) else float("nan")


def _meta_auc(s_b: pd.DataFrame, rets: pd.DataFrame, vol: pd.DataFrame, P: pd.DataFrame,
              horizon: int, te_dates: pd.Index) -> float:
    """OOS AUC of P_act against test-fold triple-barrier labels (diagnostic; both-class only).

    The test-fold labels use forward returns within the test fold (legitimate ground truth);
    P was trained causally on train only, so this measures the classifier's OOS skill. NaN if
    only one class is realized on the test fold.
    """
    labels = triple_barrier_label_matrix(s_b, rets, vol, horizon, 1.0, te_dates)
    y_true, y_score = [], []
    for (d, a), y in labels.items():
        if d in P.index and a in P.columns:
            score = P.at[d, a]
            if pd.notna(score):
                y_true.append(int(y))
                y_score.append(float(score))
    if len(set(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _run_fold(book: str, db: str, fold: tuple[str, str, str, str]) -> dict:
    tr_start, tr_end, te_start, te_end = fold
    horizon = _H[book]
    tag = f"{book}:{te_start[:4]}"
    _log(tag, f"START train {tr_start}->{tr_end}, test {te_start}->{te_end} (h={horizon})")
    store = DataStore(db)                     # each worker opens its own read-only connection
    fold_fs = FeatureStore(store, SYMBOLS, tr_start, te_end)
    base_book = _BOOKS[book]()

    # Canonical string-date grid from returns; align s_b, vol, panels to it.
    rets = fold_fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    vol = _to_grid(fold_fs.parkinson_vol_panel(window=21), grid)
    _log(tag, f"computing {book}.compute() book signal over {len(grid)} dates...")
    s_b = _to_grid(base_book.compute(fold_fs), grid)
    panels = {k: _to_grid(v, grid) for k, v in base_book.compute_panels(fold_fs).items()}
    _log(tag, f"signals+panels built ({len(panels)} feature panels); fitting meta-label...")

    # Snap train_end to the last available grid date <= tr_end so fit()'s exact get_indexer
    # cannot miss a year-end with no bar (causal: snaps backward to last train date).
    tr_end_eff = str(grid[grid <= tr_end].max())

    pipe = MetaLabelPipeline(horizon=horizon, embargo=EMBARGO).fit(
        s_b, rets, vol, panels, tr_end_eff)
    P = pipe.predict(panels)
    gated = (s_b * P).reindex_like(s_b).clip(-1.0, 1.0)
    _log(tag, f"fit done (base_rate={pipe.train_base_rate_:.3f}, n_feat={len(pipe.feature_names_)}); "
              f"pipeline leg 1/2 (gated)...")

    # Both legs inject via the same override path: target book = gated|s_b, others = raw compute.
    # Using the SAME aligned s_b for the ungated leg isolates the gate (x P) as the only diff.
    def _ovr(target_scores: pd.DataFrame) -> dict:
        return {n: (target_scores if n == book else _BOOKS[n]().compute(fold_fs)) for n in _BOOKS}

    common = dict(enable_daily_mode=True, cost_model="empirical", cost_nav=1e7,
                  participation_cap=0.10)
    res_g = run_v4_pipeline(fold_fs, SYMBOLS, book_scores_override=_ovr(gated), **common)
    _log(tag, "pipeline leg 2/2 (ungated)...")
    res_u = run_v4_pipeline(fold_fs, SYMBOLS, book_scores_override=_ovr(s_b), **common)
    _log(tag, "both pipeline legs done; scoring Sharpe/turnover/AUC...")

    te_dates = grid[(grid >= te_start) & (grid <= te_end)]
    sharpe_g = _sharpe(res_g, te_start, te_end)
    sharpe_u = _sharpe(res_u, te_start, te_end)
    turn_g = _turnover(res_g, te_start, te_end)
    turn_u = _turnover(res_u, te_start, te_end)
    auc = _meta_auc(s_b, rets, vol, P, horizon, te_dates)
    _log(tag, f"DONE dSharpe={sharpe_g - sharpe_u:+.3f} (g={sharpe_g:+.3f} u={sharpe_u:+.3f}) "
              f"dTurn={turn_g - turn_u:+.4f} AUC={auc:.3f}")

    return {
        "status": "ok",
        "test_period": f"{te_start}..{te_end}",
        "last_train_date": pipe.last_train_date_,
        "train_base_rate": pipe.train_base_rate_,
        "n_features": len(pipe.feature_names_),
        "gated_sharpe_net": sharpe_g,
        "ungated_sharpe_net": sharpe_u,
        "d_sharpe": sharpe_g - sharpe_u,
        "gated_turnover": turn_g,
        "ungated_turnover": turn_u,
        "d_turnover": turn_g - turn_u,
        "meta_auc": auc,
    }


def _partial_path(book: str, fold: tuple[str, str, str, str]) -> Path:
    return PARTIAL_DIR / f"{book}-{fold[2][:4]}.json"     # book-<test_year>.json


def _worker(job: tuple[str, tuple[str, str, str, str]]) -> tuple[str, str, dict]:
    """Pool entry point: resume from cache if present, else run the fold; persist a partial."""
    book, fold = job
    cache = _partial_path(book, fold)
    res = None
    if cache.exists():
        try:
            cached = json.loads(cache.read_text())
            if cached.get("status") == "ok":
                res = cached                      # cached OK fold -> skip recompute
        except Exception:
            res = None                            # corrupt cache -> recompute
    if res is None:
        try:
            res = _run_fold(book, DB, fold)
        except Exception as exc:                   # record-and-continue: never lose other folds
            res = {"status": "error", "test_period": f"{fold[2]}..{fold[3]}",
                   "error": f"{type(exc).__name__}: {exc}",
                   "d_sharpe": float("nan"), "d_turnover": float("nan"),
                   "meta_auc": float("nan")}
        PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(res, indent=2, default=str))
    note = _FOLD_NOTE.get(fold[2][:4])            # flag 2025 (spent holdout) / 2026 (partial/live)
    if note:
        res["note"] = note
    return book, fold[2], res


def _assemble(book: str, fold_results: list[dict]) -> None:
    ok = [f for f in fold_results if f.get("status") == "ok"]
    # GATE = 2022-2024 only. 2025 (spent holdout) / 2026 (partial/live) are reported but EXCLUDED
    # from the decision summary (Rule 7).
    gate = [f for f in ok if f["test_period"][:4] in GATE_YEARS]
    # The hypothesis: Sharpe up VIA turnover down. Sharpe up with turnover up/flat is a red flag.
    n_gated_better = sum(1 for f in gate if f["d_sharpe"] > 0)
    n_better_via_turnover = sum(1 for f in gate if f["d_sharpe"] > 0 and f["d_turnover"] < 0)
    mean_d_sharpe = float(sum(f["d_sharpe"] for f in gate) / len(gate)) if gate else float("nan")
    mean_d_turn = float(sum(f["d_turnover"] for f in gate) / len(gate)) if gate else float("nan")

    out = {
        "book": book,
        "framing": ("Per-book meta-labeling: gated (s_b * P_act) vs ungated (s_b), net-of-cost "
                    "empirical $10MM. Gate = 2022/2023/2024 only. Success = Sharpe up VIA "
                    "turnover down; a null (ship ungated) is valid. Sharpe up WITHOUT turnover "
                    "down is a red flag (re-check the label purge)."),
        "holdout_warning": ("Test folds extended to 2025 (SPENT holdout, Rule 7) and 2026 "
                            "(partial ~H1 / live paper period). Those two folds are burned/partial "
                            "context only and are EXCLUDED from the gate summary below."),
        "horizon": _H[book],
        "embargo_days": EMBARGO,
        "gate_years": sorted(GATE_YEARS),
        "n_ok_folds": len(ok),
        "n_gate_folds": len(gate),
        "gate_n_gated_better_sharpe": n_gated_better,
        "gate_n_gated_better_via_turnover": n_better_via_turnover,
        "gate_mean_d_sharpe": mean_d_sharpe,
        "gate_mean_d_turnover": mean_d_turn,
        "folds": fold_results,
    }
    out_path = Path(f"docs/presentation/2026-06-27-{book}-metalabel.json")
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(f"\n=== {book} (gate=2022-2024; 2025/2026 burned context) ===", flush=True)
    print(json.dumps({k: out[k] for k in (
        "n_gate_folds", "gate_n_gated_better_sharpe", "gate_n_gated_better_via_turnover",
        "gate_mean_d_sharpe", "gate_mean_d_turnover")}, indent=2), flush=True)
    for f in fold_results:
        flag = "  [BURNED]" if f["test_period"][:4] not in GATE_YEARS else ""
        if f.get("status") == "ok":
            print(f"  {f['test_period']}: dSharpe={f['d_sharpe']:+.3f} "
                  f"(g={f['gated_sharpe_net']:+.3f} u={f['ungated_sharpe_net']:+.3f}) "
                  f"dTurn={f['d_turnover']:+.4f} AUC={f['meta_auc']:.3f}{flag}", flush=True)
        else:
            print(f"  {f['test_period']}: ERROR {f.get('error')}{flag}", flush=True)
    print(f"wrote {out_path}", flush=True)


def main(books: list[str], folds: list[tuple[str, str, str, str]],
         max_workers: int, fresh: bool) -> None:
    if fresh and PARTIAL_DIR.exists():
        for p in PARTIAL_DIR.glob("*.json"):
            p.unlink()
    jobs = [(b, f) for b in books for f in folds]
    fold_pos = {f: i for i, f in enumerate(folds)}
    by_book: dict[str, list] = {b: [None] * len(folds) for b in books}
    print(f"running {len(jobs)} (book,fold) jobs on {max_workers} workers "
          f"(books={books}, folds={[f[2][:4] for f in folds]})", flush=True)

    if len(jobs) == 1:
        # Single fold: run in-process (no pool/spawn) so the smoke test isolates the core logic.
        book, fold = jobs[0]
        _, _, res = _worker(jobs[0])
        by_book[book][fold_pos[fold]] = res
        print(f"[1/1] {book} {res.get('test_period')} status={res.get('status')} "
              f"dSharpe={res.get('d_sharpe')}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_worker, job): job for job in jobs}
            done = 0
            for fut in as_completed(futs):
                book, _te_start, res = fut.result()
                job = futs[fut]
                by_book[book][fold_pos[job[1]]] = res
                done += 1
                print(f"[{done}/{len(jobs)}] {book} {res.get('test_period')} "
                      f"status={res.get('status')} dSharpe={res.get('d_sharpe')}", flush=True)

    for b in books:
        _assemble(b, [r for r in by_book[b] if r is not None])


if __name__ == "__main__":
    argv = sys.argv[1:]
    fresh = "--fresh" in argv
    argv = [a for a in argv if a != "--fresh"]
    workers = None
    if "--workers" in argv:
        i = argv.index("--workers")
        workers = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    year = None
    if "--year" in argv:
        i = argv.index("--year")
        year = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    if len(argv) != 1 or argv[0] not in (*_BOOKS, "all"):
        raise SystemExit(
            "usage: run_book_meta_label.py <ct|tf|fc|all> [--year YYYY] [--workers N] [--fresh]")
    books = list(_BOOKS) if argv[0] == "all" else [argv[0]]
    folds = [f for f in EXTENDED_FOLDS if f[2][:4] == year] if year else EXTENDED_FOLDS
    if year and not folds:
        raise SystemExit(f"--year {year}: no fold with that test year "
                         f"(have {[f[2][:4] for f in EXTENDED_FOLDS]})")
    n_jobs = len(books) * len(folds)
    main(books, folds, workers or min(n_jobs, 9), fresh)

"""Nested walk-forward harness for per-book ML (spec §6, cost amendment).

Outer = annual folds (per-fold retrain, frozen for test). Inner = forward-chaining
model selection (OOS rank IC + turnover tiebreaker). Each outer fold is scored
NET-OF-COST by injecting the ML book score into the unchanged v4 pipeline via
book_scores_override and running with cost_model='empirical'. Reports per-fold:
net-of-cost OOS Sharpe, ML OOS IC, equal-weight-baseline OOS IC, BTC B&H Sharpe.

Each per-fold dict in ``NestedWFResult.fold_results`` carries a ``"status"`` key
(``"ok"`` or ``"error"``): folds are run under try/except so a single failing fold
never aborts the run. All aggregates (``n_folds_positive``, ``mean_oos_sharpe_net``,
``beats_baseline_folds``) are computed over OK folds only; ``beats_baseline_folds``
is counted out of ``n_ic_eligible_folds`` (OK folds with non-NaN ML and baseline IC)."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.features import FeatureStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
from src.signals.books.tf import TFBook
from src.signals.ml.baseline import equal_weight_book_score
from src.signals.ml.pipeline import MLBookPipeline
from src.signals.ml.selection import select_model
from src.validation.ic_diagnostics import cross_sectional_ic, forward_returns
from src.validation.walk_forward import DEFAULT_FOLDS

_BOOK_CLASSES = {"tf": TFBook, "ct": CTBook, "fc": FCBook}
_BOOK_HORIZON = {"tf": 5, "ct": 21, "fc": 7}   # canonical (ic_estimator.py)


@dataclass
class NestedWFResult:
    """Aggregated nested walk-forward result.

    ``fold_results`` dicts each carry a ``"status"`` key (``"ok"``/``"error"``);
    aggregates below are over OK folds only. ``beats_baseline_folds`` is counted
    out of ``n_ic_eligible_folds`` (OK folds with non-NaN ML and baseline IC)."""
    book_name: str
    fold_results: list[dict]
    n_folds_positive: int
    mean_oos_sharpe_net: float
    beats_baseline_folds: int = 0
    n_ic_eligible_folds: int = 0
    config: dict = field(default_factory=dict)


def _sharpe_weekly(weekly: pd.Series) -> float:
    w = weekly.dropna()
    if len(w) < 3 or w.std() == 0:
        return 0.0
    return float(w.mean() / w.std() * math.sqrt(52))


def run_nested_wf(
    fs: FeatureStore,
    symbols: Sequence[str],
    book_name: str,
    folds: list[tuple[str, str, str, str]] | None = None,
    cost_model: str = "empirical",
    cost_nav: float | None = 10_000_000.0,
    participation_cap: float | None = 0.10,
    n_inner: int = 3,
    min_obs: int = 150,
    embargo_weeks: int = 2,
    panel_source: Callable[[FeatureStore], dict] | None = None,
) -> NestedWFResult:
    if book_name not in _BOOK_CLASSES:
        raise ValueError(f"book_name {book_name!r} invalid; choose from {sorted(_BOOK_CLASSES)}")
    folds = folds or DEFAULT_FOLDS
    horizon = _BOOK_HORIZON[book_name]
    base_book = _BOOK_CLASSES[book_name]()
    # Phase-2 seam: default = the book's own compute_panels (Phase-1 bit-unchanged); a
    # Phase-2 caller injects allocated_panels(library, partition, book) to swap the design matrix.
    panel_provider = panel_source if panel_source is not None else base_book.compute_panels

    fold_results: list[dict] = []
    for (tr_start, tr_end, te_start, te_end) in folds:
        try:
            # Per-fold FeatureStore truncated to test_end — the pipeline and the ML
            # model never see data beyond the fold (matches walk_forward._run_single_fold).
            fold_fs = FeatureStore(fs.store, list(symbols), tr_start, te_end)
            # Align panels + returns to one canonical 'YYYY-MM-DD' date grid.
            # compute_panels builds each feature panel on its OWN per-feature index
            # (MVRV/on-chain cover fewer assets/dates than OHLCV), so on a heterogeneous
            # real universe the panel indices differ from each other AND from the returns
            # index — which breaks the date-label .loc[] used downstream (select_model, IC).
            # Use the returns (trading-calendar) index as the grid and reindex every panel
            # to it. .copy() before mutating the index: log_returns_panel returns a CACHED
            # frame, so in-place mutation would corrupt the FeatureStore cache.
            returns_panel = fold_fs.log_returns_panel(horizon=1).copy()
            returns_panel.index = pd.Index(
                [str(d)[:10] for d in returns_panel.index], name="date")
            grid = returns_panel.index
            panels = {}
            for _k, _v in panel_provider(fold_fs).items():
                _v = _v.copy()
                _v.index = pd.Index([str(d)[:10] for d in _v.index], name="date")
                panels[_k] = _v.reindex(grid)
            fwd = forward_returns(returns_panel, horizon)
            btc_rets = returns_panel["BTC"] if "BTC" in returns_panel.columns else None
            all_dates = grid
            train_dates = all_dates[(all_dates >= tr_start) & (all_dates <= tr_end)]

            choice = select_model(panels, returns_panel, horizon, train_dates, n_inner=n_inner)
            pipe = MLBookPipeline(model_name=choice["model_name"], horizon=horizon,
                                  min_obs=min_obs, embargo=embargo_weeks * 7).fit(
                panels, returns_panel, train_end=tr_end)
            ml_scores = pipe.predict(panels)               # causal over [tr_start, te_end]

            override = {}
            for name, cls in _BOOK_CLASSES.items():
                override[name] = ml_scores if name == book_name else cls().compute(fold_fs)

            result = run_v4_pipeline(
                fold_fs, symbols, enable_daily_mode=True, cost_model=cost_model,
                cost_nav=cost_nav, participation_cap=participation_cap,
                book_scores_override=override)
            daily = result.daily_returns.copy()
            daily.index = pd.to_datetime(daily.index)
            oos = daily[(daily.index >= pd.Timestamp(te_start)) & (daily.index <= pd.Timestamp(te_end))]
            weekly = oos.resample("W-FRI").sum()
            sharpe_net = _sharpe_weekly(weekly)

            te_dates = all_dates[(all_dates >= te_start) & (all_dates <= te_end)]
            ic_ml = cross_sectional_ic(ml_scores.loc[te_dates], fwd.loc[te_dates])
            base_scores = equal_weight_book_score(panels)
            ic_base = cross_sectional_ic(base_scores.loc[te_dates], fwd.loc[te_dates])

            btc_sharpe = 0.0
            if btc_rets is not None:
                bt = btc_rets.copy()
                bt.index = pd.to_datetime(bt.index)
                bt_oos = bt[(bt.index >= pd.Timestamp(te_start)) & (bt.index <= pd.Timestamp(te_end))]
                btc_sharpe = _sharpe_weekly(bt_oos.resample("W-FRI").sum())

            fold_results.append({
                "status": "ok",
                "test_period": f"{te_start}..{te_end}",
                "model_name": choice["model_name"],
                "last_train_date": pipe.last_train_date_,
                "oos_sharpe_net": sharpe_net,
                "oos_ic_ml": float(ic_ml.mean()) if len(ic_ml) else float("nan"),
                "oos_ic_baseline": float(ic_base.mean()) if len(ic_base) else float("nan"),
                "btc_bh_sharpe": btc_sharpe,
            })
        except Exception as exc:   # record-and-continue: never lose the other folds
            fold_results.append({
                "test_period": f"{te_start}..{te_end}",
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "model_name": None,
                "last_train_date": None,
                "oos_sharpe_net": float("nan"),
                "oos_ic_ml": float("nan"),
                "oos_ic_baseline": float("nan"),
                "btc_bh_sharpe": float("nan"),
            })

    ok = [f for f in fold_results if f.get("status") == "ok"]
    n_pos = sum(1 for f in ok if f["oos_sharpe_net"] > 0)
    ic_eligible = [f for f in ok
                   if not (math.isnan(f["oos_ic_ml"]) or math.isnan(f["oos_ic_baseline"]))]
    beats_base = sum(1 for f in ic_eligible if f["oos_ic_ml"] > f["oos_ic_baseline"])
    mean_sharpe = float(np.mean([f["oos_sharpe_net"] for f in ok])) if ok else float("nan")
    return NestedWFResult(
        book_name=book_name, fold_results=fold_results,
        n_folds_positive=n_pos, mean_oos_sharpe_net=mean_sharpe,
        beats_baseline_folds=beats_base, n_ic_eligible_folds=len(ic_eligible),
        config={"cost_model": cost_model, "cost_nav": cost_nav,
                "participation_cap": participation_cap, "horizon": horizon,
                "embargo_weeks": embargo_weeks, "n_inner": n_inner, "min_obs": min_obs})

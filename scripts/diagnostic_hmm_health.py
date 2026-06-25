"""HMM health probe — is the regime-model degeneracy real or cosmetic?

Background
----------
The 2026-06 adversarial audit flagged the regime HMM as "degenerating ~33× per
run." That count was read off the *throttled legacy weekly path*
(``RegimeHMM(n_restarts=5, n_restarts_subsequent=2, n_iter=500)`` at
``pipeline_v4.py``), which is pinned by the golden regression test and not the
path that actually runs. The canonical **daily** path uses the robust
``RegimeHMM(n_restarts=20, n_restarts_subsequent=8)`` with ``n_iter=1000``.

This script measures the *default daily-path* HMM directly and separates
cosmetic warning noise from real signal damage:

  - ``not_converging``  — hmmlearn's ConvergenceMonitor logging. Cosmetic: with
    MAP priors the EM monotonicity guarantee is inexact, so most of the ~20
    restarts × ~90 monthly refits log a benign negative-delta message. The
    best-of-N model is still selected by score.
  - ``sanity_fail``     — REAL: a refit whose occupancy sanity check failed, so
    the previous (stale) model was retained. This is the metric that matters.
  - ``regime_scorecard``— flip_rate, min_occupancy, per-state occupancy, crisis
    STRESS alignment.
  - posterior confidence — mean max-probability (0.33 = flat, 1.0 = certain).

Run
---
    uv run python scripts/diagnostic_hmm_health.py

Reproduces the numbers asserted by
``tests/test_regime/test_hmm_health.py::test_daily_hmm_is_not_degenerate``.
Read-only; isolated to the regime layer (no portfolio run).
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.regime.hmm import RegimeHMM, build_hmm_features, regime_scorecard

START, END = "2019-11-01", "2026-06-13"

# Canonical stress windows where the STRESS state should appear. COVID (2020-03)
# is intentionally omitted: it falls inside the first 504-day training window
# (burn-in), so no prediction exists for it.
CRISIS_WINDOWS: list[tuple[str, str]] = [
    ("2022-05-05", "2022-05-20"),   # LUNA / UST collapse
    ("2022-11-05", "2022-11-25"),   # FTX collapse
]


class _CountingHandler(logging.Handler):
    """Tally hmmlearn / RegimeHMM warnings by category."""

    def __init__(self) -> None:
        super().__init__()
        self.counts = {"not_converging": 0, "sanity_fail": 0, "other": 0}

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "not converging" in msg:
            self.counts["not_converging"] += 1
        elif "sanity FAIL" in msg or "retaining previous model" in msg:
            self.counts["sanity_fail"] += 1
        else:
            self.counts["other"] += 1


def probe_daily_hmm_health() -> dict:
    """Fit the default daily-path HMM on current data and return health metrics.

    Returns
    -------
    dict with keys: ``n_refits``, ``not_converging``, ``sanity_fail``,
    ``sanity_fail_frac``, ``flip_rate``, ``min_occupancy``, ``occupancy``,
    ``crisis_alignment``, ``mean_posterior_confidence``, ``n_predicted``.
    """
    handler = _CountingHandler()
    # Count BOTH our own degeneracy warnings (src.regime.hmm) and hmmlearn's,
    # regardless of the suppression applied during fitting (we attach directly).
    for name in ("src.regime.hmm", "hmmlearn"):
        lg = logging.getLogger(name)
        lg.addHandler(handler)
        lg.setLevel(logging.WARNING)

    store = DataStore(DB_PATH)
    try:
        fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
        features = build_hmm_features(fs)
        hmm = RegimeHMM(n_restarts=20, n_restarts_subsequent=8)  # canonical daily settings
        n_refits = len(range(hmm.window_days, len(features), hmm.refit_freq))
        states, post, _trans = hmm.fit_predict(features)
    finally:
        store.close()

    card = regime_scorecard(
        states, n_states=3, crisis_windows=CRISIS_WINDOWS, stress_state=2
    )
    post_valid = post.dropna()
    mean_conf = float(post_valid.max(axis=1).mean()) if len(post_valid) else float("nan")

    return {
        "n_refits": n_refits,
        "not_converging": handler.counts["not_converging"],
        "sanity_fail": handler.counts["sanity_fail"],
        "sanity_fail_frac": handler.counts["sanity_fail"] / max(n_refits, 1),
        "flip_rate": card["flip_rate"],
        "min_occupancy": card["min_occupancy"],
        "occupancy": card["occupancy"],
        "crisis_alignment": card["crisis_alignment"],
        "mean_posterior_confidence": mean_conf,
        "n_predicted": int(states.notna().sum()),
        "n_total": int(len(states)),
    }


def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    m = probe_daily_hmm_health()
    print("\n=== HMM HEALTH PROBE (default daily path: 20/8 restarts, 1000 iter) ===")
    print(f"refits: {m['n_refits']}")
    print(f"warnings: not_converging={m['not_converging']} (cosmetic)  "
          f"sanity_fail/stale={m['sanity_fail']} (real)")
    print(f"stale-model fraction: {m['sanity_fail']}/{m['n_refits']} = {m['sanity_fail_frac']:.1%}")
    print(f"flip_rate: {m['flip_rate']:.4f}")
    print(f"min_occupancy: {m['min_occupancy']:.3f}")
    print(f"occupancy [Trend,Chop,Stress]: {[round(x, 3) for x in m['occupancy']]}")
    print(f"crisis STRESS alignment: {m['crisis_alignment']}")
    print(f"mean posterior confidence: {m['mean_posterior_confidence']:.3f}  (0.33=flat, 1.0=certain)")
    print(f"predicted days: {m['n_predicted']}/{m['n_total']}")
    healthy = (
        m["sanity_fail_frac"] < 0.15
        and m["min_occupancy"] > 0.05
        and m["mean_posterior_confidence"] > 0.5
    )
    print(f"\nVERDICT: {'HEALTHY — no robustness fix needed' if healthy else 'INVESTIGATE'}")


if __name__ == "__main__":
    main()

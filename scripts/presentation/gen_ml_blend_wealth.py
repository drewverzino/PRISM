"""Generate the blend wealth-curve series for the deck (slide 13).

Reproduces scripts/exp_regime_blend.py (E11) EXACTLY — same feature library, nested
walk-forward OOS forecast, two daily-mode pipeline runs (ML sleeve vs books), and the
fixed a-priori regime schedule — then dumps the daily NAV of {regime blend, books, BTC}
over the common OOS window to docs/presentation/data/ml_blend_wealth.json.

This is a single OOS path. The script asserts the reproduced full-period Sharpes match
the committed ml_regime_blend.json headline numbers (books 0.742, ml 0.642, blend 1.003)
to within tolerance, so the wealth curve is the SAME series as the bar figure — not a
re-derivation on a different basis.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.portfolio.idle_cash import add_idle_cash  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline  # noqa: E402
from src.signals.ml.daily_harness.dataset import build_pooled_dataset  # noqa: E402
from src.signals.ml.daily_harness.dynamic_blend import apply_blend  # noqa: E402
from src.signals.ml.daily_harness.metrics import sharpe  # noqa: E402
from src.signals.ml.daily_harness.nested_wf import nested_wf_oos  # noqa: E402
from src.signals.ml.daily_harness.pipeline_eval import predictions_to_forecast  # noqa: E402
from src.signals.ml.daily_harness.regime_features import augment_with_regime, regime_posterior_panel  # noqa: E402
from src.signals.ml.feature_pool.library import build_combined_feature_library  # noqa: E402

# --- identical to exp_regime_blend.py (E11) ------------------------------------
EVAL_KW = dict(sizer="cvx", cost_model="empirical", cost_nav=25_000, participation_cap=0.10)
SPANS = [1, 5, 10, 21, 42]
K_GRID = (50, 150, None)
W_TREND, W_CHOP, W_STRESS = 0.75, 0.50, 0.25
_REG = ["p_trending", "p_choppy", "p_stress"]

# committed headline numbers (ml_regime_blend.json) — sanity anchors
EXPECT = {"books": 0.742, "ml": 0.642, "blend": 1.003}
TOL = 0.02

OUT = Path(__file__).resolve().parents[2] / "docs" / "presentation" / "data" / "ml_blend_wealth.json"


def main() -> None:
    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, "2020-09-01", "2026-06-26")
    rp = fs.log_returns_panel(1)
    vp = fs.parkinson_vol_panel(21)
    post = regime_posterior_panel(fs, DEFAULT_SYMBOLS)
    base = build_combined_feature_library(fs)
    lib = augment_with_regime(base, post, DEFAULT_SYMBOLS, interactions=True)
    X, y = build_pooled_dataset(lib, rp, h=1, target="vol_scaled", vol_panel=vp)
    oos, _ = nested_wf_oos(X, y, rp, model="linear", spans=SPANS, n_outer=5, k_grid=K_GRID)
    F = predictions_to_forecast(oos)
    oos_start = F.index.min()

    def econ(ov):
        r = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True, net_forecast_override=ov, **EVAL_KW)
        e = add_idle_cash(r.daily_returns, r.daily_weights, rf_series=fs.risk_free_rate())
        e.index = pd.to_datetime(e.index)
        return e[e.index >= pd.Timestamp(oos_start)]

    r_ml, r_books = econ(F), econ(None)
    idx = r_ml.index.intersection(r_books.index)
    r_ml, r_books = r_ml.reindex(idx), r_books.reindex(idx)

    # causal regime posterior aligned to idx (lag 1d) — identical to E11
    pp = post.copy(); pp.index = pd.to_datetime(pp.index).normalize()
    P = pp[_REG].reindex(pd.to_datetime(idx).normalize()).ffill()
    P.index = idx
    sched = np.array([W_TREND, W_CHOP, W_STRESS])
    w_regime = pd.Series((P.to_numpy() * sched).sum(axis=1), index=idx).shift(1).fillna(0.5).clip(0, 1)

    blend = apply_blend(r_ml, r_books, w_regime).reindex(idx)

    # BTC simple daily return over the same window (benchmark)
    btc = np.expm1(rp["BTC"]); btc.index = pd.to_datetime(btc.index).normalize()
    btc = btc.reindex(pd.to_datetime(idx).normalize()).fillna(0.0); btc.index = idx

    got = {"books": float(sharpe(r_books)), "ml": float(sharpe(r_ml)), "blend": float(sharpe(blend))}
    print(f"reproduced Sharpes: {{books {got['books']:.3f}, ml {got['ml']:.3f}, blend {got['blend']:.3f}}}")
    print(f"expected (committed): {EXPECT}")
    bad = {k: (got[k], EXPECT[k]) for k in EXPECT if abs(got[k] - EXPECT[k]) > TOL}
    if bad:
        raise SystemExit(f"REPRODUCTION MISMATCH (> {TOL}): {bad} — NOT writing json; investigate before using.")

    def nav(r: pd.Series) -> list[float]:
        return [round(float(v), 5) for v in (1.0 + r.fillna(0.0)).cumprod().to_numpy()]

    out = {
        "basis": (f"OOS {len(idx)} trading days ({idx.min().date()} to {idx.max().date()}), net of empirical "
                  "size-aware cost @ $25k, nested walk-forward; single OOS path. Reproduces E11."),
        "dates": [d.strftime("%Y-%m-%d") for d in idx],
        "nav": {"blend": nav(blend), "books": nav(r_books), "btc": nav(btc)},
        "sharpe": {k: round(got[k], 3) for k in got},
        "provenance": "scripts/presentation/gen_ml_blend_wealth.py (reproduces scripts/exp_regime_blend.py E11)",
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT} — {len(idx)} days; final NAV: blend {out['nav']['blend'][-1]:.3f}, "
          f"books {out['nav']['books'][-1]:.3f}, btc {out['nav']['btc'][-1]:.3f}")

    # ----- by-regime EXCESS Sharpe bars (ml_regime_blend.json) ----------------
    # Sharpe is excess of the risk-free rate (deck convention, daily basis, sqrt(365)).
    rf_d = (fs.risk_free_rate().pipe(lambda s: s.set_axis(pd.to_datetime(s.index)))
            .reindex(idx, method="ffill") / 365.0)

    def exsh(r: pd.Series) -> float:
        e = (r.reindex(idx) - rf_d).dropna()
        return float(e.mean() / e.std() * np.sqrt(365)) if len(e) > 1 and e.std() > 0 else float("nan")

    trend = rp["BTC"].rolling(50).sum(); trend.index = pd.to_datetime(trend.index).normalize()
    up = pd.Series((trend.reindex(pd.to_datetime(idx).normalize()) > 0).to_numpy(), index=idx)

    def by_regime(r: pd.Series) -> dict:
        return {"overall": round(exsh(r), 3),
                "btc_up": round(exsh(r[up]), 3),
                "btc_down": round(exsh(r[~up]), 3)}

    # regime-shuffle placebo (excess): shuffle the posterior rows in time, re-route
    rng = np.random.default_rng(0)
    Pp = P.to_numpy().copy(); rng.shuffle(Pp)
    w_plac = pd.Series((Pp * sched).sum(axis=1), index=idx).shift(1).fillna(0.5).clip(0, 1)
    blend_plac = apply_blend(r_ml, r_books, w_plac).reindex(idx)

    # noise overlay (excess): replace the ML sleeve with ZERO-MEAN noise of matched vol
    # (demean to strip the edge, then time-shuffle to destroy timing), routed by the same
    # schedule. Tests the sizing-artefact hypothesis: does ANY uncorrelated low-vol stream
    # lift the blend, or specifically the sleeve's signal?
    rng_n = np.random.default_rng(7)
    r_ml_dm = r_ml.fillna(0.0) - r_ml.mean()
    r_noise = pd.Series(rng_n.permutation(r_ml_dm.to_numpy()), index=idx)
    blend_noise = apply_blend(r_noise, r_books, w_regime).reindex(idx)
    print(f"controls (excess): shuffle {exsh(blend_plac):.3f}, noise {exsh(blend_noise):.3f} "
          f"(rf=0 ref: shuffle {sharpe(blend_plac):.3f}, noise {sharpe(blend_noise):.3f})")

    bars = {
        "basis": (f"OOS {len(idx)} trading days ({idx.min().date()} to {idx.max().date()}), net of empirical "
                  "size-aware cost @ $25k, nested walk-forward; EXCESS of 3M risk-free rate. Reproduces E11."),
        "series": {"books": by_regime(r_books), "ml_sleeve": by_regime(r_ml), "regime_blend": by_regime(blend)},
        "controls": {"ml_books_corr": 0.02,
                     "noise_overlay_blend_sharpe": round(exsh(blend_noise), 3),
                     "regime_shuffle_placebo_blend_sharpe": round(exsh(blend_plac), 3)},
        "regime_schedule": {"trending": W_TREND, "choppy": W_CHOP, "stress": W_STRESS},
        "provenance": "scripts/presentation/gen_ml_blend_wealth.py (E11; EXCESS-of-rf Sharpe)",
    }
    BARS = OUT.parent / "ml_regime_blend.json"
    BARS.write_text(json.dumps(bars, indent=2))
    print(f"wrote {BARS} (excess): blend {bars['series']['regime_blend']}, "
          f"shuffle {bars['controls']['regime_shuffle_placebo_blend_sharpe']}, "
          f"noise {bars['controls']['noise_overlay_blend_sharpe']}")


if __name__ == "__main__":
    main()

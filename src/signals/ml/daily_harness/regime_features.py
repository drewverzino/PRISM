"""Regime-augmented features: add the pipeline's causal regime posterior (and
feature×regime interactions) to a feature library, so the pooled model learns
regime-conditional signal weighting (mirroring the books' regime routing)."""
from __future__ import annotations

import pandas as pd

from src.portfolio.pipeline_v4 import run_v4_pipeline

_REGIMES = ["p_trending", "p_choppy", "p_stress"]


def regime_posterior_panel(fs, symbols, **pipeline_kwargs) -> pd.DataFrame:
    """Causal regime posterior (p_trending/p_choppy/p_stress) from a books pipeline run.

    The posterior is computed by the pipeline's rule+HMM regime layer (rolling monthly
    refit — causal) and is independent of the cost model / forecast, so this runs with
    pipeline defaults. Returns a string-date-indexed frame.
    """
    result = run_v4_pipeline(fs, symbols, enable_daily_mode=True, **pipeline_kwargs)
    bp = result.blended_posterior
    post = bp[_REGIMES].copy()
    post.index = [str(d) for d in post.index]
    return post


def augment_with_regime(
    library: dict[str, pd.DataFrame],
    posterior: pd.DataFrame,
    symbols: list[str],
    interactions: bool,
) -> dict[str, pd.DataFrame]:
    """Return library + 3 broadcast regime-posterior panels (+ feature×posterior panels).

    Each posterior column is broadcast to every asset column. When ``interactions`` is
    True (linear arm), also add ``{feature}_x_{regime}`` panels (base × broadcast posterior).
    GBT arm passes ``interactions=False`` (it learns interactions from the posteriors).
    """
    posterior = posterior.copy()
    posterior.index = [str(d) for d in posterior.index]
    out = dict(library)
    bcast: dict[str, pd.DataFrame] = {}
    for r in _REGIMES:
        col = posterior[r]
        panel = pd.DataFrame({s: col for s in symbols})
        bcast[r] = panel
        out[f"regime_{r}"] = panel
    if interactions:
        for name, panel in library.items():
            for r in _REGIMES:
                b = bcast[r].reindex(index=panel.index, columns=panel.columns)
                out[f"{name}_x_{r}"] = panel * b
    return out

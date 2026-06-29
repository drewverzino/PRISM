"""Triple-barrier labeling + sample uniqueness (López de Prado, *AFML* Ch. 3 & 4).

The fixed-horizon target (return at exactly t+h) ignores the *path*: a position that
ran to a large gain then reversed is labeled the same as one that drifted. The
triple-barrier method instead labels each event by which of three barriers it touches
FIRST — a profit-take (+pt·σ), a stop-loss (−sl·σ), or a vertical/time barrier (t+max_h) —
with barriers scaled by the as-of-t volatility (so labels are risk-normalised).

Because barriers resolve at variable horizons, labels OVERLAP in time and are no longer
IID. ``average_uniqueness`` computes the Ch. 4 concurrency-based sample weight (a label
that shares its lifespan with many others is down-weighted) for use as ``sample_weight``
in the model fit. (Uniqueness is a no-op for fixed h=1 non-overlapping labels — it only
becomes meaningful with the variable-horizon triple-barrier labels here.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.validation.ic_diagnostics import forward_returns


def triple_barrier_target(
    returns_panel: pd.DataFrame,
    vol_panel: pd.DataFrame,
    *,
    pt: float = 1.0,
    sl: float = 1.0,
    max_h: int = 5,
    demean: bool = True,
    barrier_scale: str = "flat",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """First-touch realized return (vol-scaled, optionally demeaned) + touch horizon.

    For each (date, asset): walk the cumulative forward log return over k = 1..max_h days
    and record the realized return at the FIRST k where the cumulative return crosses the
    up/down barrier; if neither is crossed by max_h, use the time-barrier return (cumulative
    over max_h). The realized return is divided by σ_t (risk-normalisation, matching the
    vol-scaled target convention) and, if ``demean``, cross-sectionally demeaned per date.

    ``barrier_scale`` controls the barrier level vs. the k-day horizon:
    - ``"flat"`` (default): constant ±pt·σ_t / ±sl·σ_t over the whole window — de Prado's
      canonical ``applyPtSlOnT1`` (horizontal price barriers). NOTE: with pt≈sl≈1 a typical
      1-day move is ~1σ, so most labels touch at k=1 and the target ≈ a noisy 1-day signal;
      use wider barriers to let the multi-day path matter.
    - ``"sqrt"``: ±pt·σ_t·√k / ±sl·σ_t·√k — barriers grow with the random-walk std of a
      k-day cumulative return, giving the path room so longer horizons are not pre-empted.

    Returns ``(target_panel, horizon_panel)`` where ``horizon_panel`` is the integer days
    to first touch (used by ``average_uniqueness``). Tail rows (no full max_h lookahead)
    are NaN and dropped downstream.
    """
    if max_h < 1:
        raise ValueError("max_h must be >= 1")
    if barrier_scale not in ("flat", "sqrt"):
        raise ValueError(f"barrier_scale must be 'flat' or 'sqrt', got {barrier_scale!r}")
    cum = {k: forward_returns(returns_panel, k) for k in range(1, max_h + 1)}

    # default = time barrier (k = max_h); then let smaller-k touches overwrite (process
    # k from max_h down to 1 so the EARLIEST touch wins).
    realized = cum[max_h].copy()
    horizon = pd.DataFrame(float(max_h), index=returns_panel.index, columns=returns_panel.columns)
    horizon = horizon.where(cum[max_h].notna())  # NaN where no lookahead
    for k in range(max_h, 0, -1):
        ck = cum[k]
        scale = float(np.sqrt(k)) if barrier_scale == "sqrt" else 1.0
        up_k = pt * vol_panel * scale
        dn_k = -sl * vol_panel * scale
        hit = (ck >= up_k) | (ck <= dn_k)
        realized = realized.where(~hit, ck)
        horizon = horizon.where(~hit, float(k))

    tgt = realized.div(vol_panel.replace(0.0, np.nan))
    if demean:
        tgt = tgt.sub(tgt.mean(axis=1), axis=0)
    return tgt, horizon


def average_uniqueness(horizon_panel: pd.DataFrame) -> pd.DataFrame:
    """Concurrency-based average uniqueness per label (AFML Ch. 4), per asset.

    Each label at date index i spans [i, i + horizon). Concurrency c_t = number of labels
    live at time t. A label's uniqueness = mean over its span of 1/c_t. Returns a panel of
    uniqueness weights in (0, 1] aligned to ``horizon_panel`` (NaN where horizon is NaN).
    Computed independently per asset (its own label timeline).
    """
    out = pd.DataFrame(np.nan, index=horizon_panel.index, columns=horizon_panel.columns)
    n = len(horizon_panel)
    for col in horizon_panel.columns:
        h = horizon_panel[col].to_numpy()
        # concurrency over integer time positions
        conc = np.zeros(n, dtype=float)
        spans: list[tuple[int, int]] = []
        for i in range(n):
            if not np.isfinite(h[i]):
                spans.append((-1, -1))
                continue
            end = min(i + int(h[i]), n)  # span [i, end)
            conc[i:end] += 1.0
            spans.append((i, end))
        uniq = np.full(n, np.nan)
        for i, (s, e) in enumerate(spans):
            if s < 0:
                continue
            seg = conc[s:e]
            seg = seg[seg > 0]
            uniq[i] = float(np.mean(1.0 / seg)) if len(seg) else np.nan
        out[col] = uniq
    return out

"""Per-book meta-labeling: triple-barrier labels + a linear P(act) classifier.

Spec: docs/superpowers/specs/2026-06-27-meta-labeling-target-design.md. The hand-built book
gives direction (primary); this learns a confidence/conviction gate. Causal: labels use only the
asset's forward path realized within the train window (purged by horizon); features use the
existing causal panels. Linear-first (logistic); no GBT.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.signals.ml.coverage import select_covered_columns, zero_impute


def label_from_path(cum_signed: np.ndarray, barrier: float) -> int:
    """Triple-barrier label on a direction-signed cumulative-return path.

    Returns 1 if the path reaches +barrier before -barrier (profit-take first); 0 if -barrier
    first (stop first); on time-out (neither touched), 1 if the final signed return > 0 else 0.
    """
    for v in cum_signed:
        if v >= barrier:
            return 1
        if v <= -barrier:
            return 0
    return 1 if cum_signed[-1] > 0 else 0

"""Regime detection layer for PRISM.

Exports the primary convenience function ``compute_regime`` which runs the
full pipeline (rule-based + HMM + blender) and returns a DataFrame of
per-date book weights and exposure scalars.
"""

from src.regime.blender import RegimeBlender
from src.regime.hmm import RegimeHMM, build_hmm_features
from src.regime.rule_based import RuleBasedClassifier
from src.regime.templates import BOOK_WEIGHTS, BOOKS, EXPOSURE_SCALAR, CHOPPY, STRESS, TRENDING

__all__ = [
    "compute_regime",
    "RegimeBlender",
    "RegimeHMM",
    "RuleBasedClassifier",
    "build_hmm_features",
    "BOOK_WEIGHTS",
    "BOOKS",
    "EXPOSURE_SCALAR",
    "TRENDING",
    "CHOPPY",
    "STRESS",
]


def compute_regime(fs) -> "pd.DataFrame":  # type: ignore[name-defined]
    """One-shot regime computation over the full FeatureStore date range.

    Parameters
    ----------
    fs:
        :class:`~src.data.features.FeatureStore` loaded for the desired
        date range and symbol universe.

    Returns
    -------
    pd.DataFrame
        Index: date strings (same as FeatureStore date range).
        Columns: ``["tfl", "tfs", "ctl", "cts", "exposure_scalar"]``.
        NaN rows during HMM burn-in fall back to rule-based weights.
    """
    import pandas as pd  # local to avoid circular at module level

    rule_states = RuleBasedClassifier().compute(fs)
    features = build_hmm_features(fs)
    _, hmm_posteriors, _ = RegimeHMM().fit_predict(features)
    # Align HMM posteriors to rule-based index (HMM may cover a subset)
    posteriors_aligned = hmm_posteriors.reindex(rule_states.index)
    return RegimeBlender().blend(rule_states, posteriors_aligned)

"""De Prado bet sizing via meta-labeling (AFML Ch. 3 + Ch. 10).

Replaces the hand-engineered conviction scorer with a data-driven bet size
derived from P(trade success) estimated by logistic regression on triple-barrier
label outcomes.

Architecture:
1. For each rebalance date, compute triple-barrier labels on trailing data
2. Build feature matrix from signal/regime/vol context
3. Fit logistic regression (expanding window, purged, with embargo)
4. P(success) -> Kelly-derived bet fraction

The key insight: the Carver formula produces ~0.9% positions when net forecasts
are 0.07. The current conviction (~0.96) barely scales this. Kelly bet sizing
can produce fractions > 1.0 when the meta-model is confident, acting as a
LEVERAGE MULTIPLIER that the hand-tuned conviction cannot.

Kelly fraction: f* = (p * b - (1-p) * a) / (a * b)
where p = P(profit), a = |stop loss %|, b = |profit target %|
Half-Kelly: f*/2 (more conservative, avoids Kelly's known over-aggressiveness)

Source: Lopez de Prado, Advances in Financial Machine Learning, Ch. 3, 10.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.portfolio.labels import BOOK_BARRIERS, triple_barrier_labels

log = logging.getLogger(__name__)


@dataclass
class BetSizingConfig:
    """Configuration for the meta-labeling bet sizing model."""
    min_train_obs: int = 126        # ~6 months of daily data
    purge_days: int = 7             # gap between features and label window
    embargo_days: int = 7           # gap after label window ends
    kelly_fraction: float = 0.50    # half-Kelly (conservative)
    max_bet_size: float = 3.0       # cap to prevent extreme leverage
    regularization: float = 1.0     # L2 penalty (C=1.0, fixed from literature)


def build_meta_features(
    net_forecast: pd.DataFrame,
    regime_weights: pd.DataFrame,
    fs,
    symbols: list[str],
) -> pd.DataFrame:
    """Build feature matrix for the meta-labeling model.

    6 features (minimizes overfitting risk with ~200-1000 daily obs):
    1. |net_forecast| (signal strength, averaged across assets)
    2. book_agreement (fraction of active books agreeing on direction)
    3. regime_alignment (exposure_scalar from blender)
    4. vol_stability (30d/90d Parkinson vol ratio, BTC proxy)
    5. funding_z (z-scored BTC funding rate)
    6. mvrv_fd (fractionally-differenced MVRV, cycle position)
    """
    from src.portfolio.conviction import compute_vol_stability
    from src.data.features import z_score_normalize

    dates = net_forecast.index
    features = pd.DataFrame(index=dates)

    # 1. Signal strength: mean |forecast| across assets
    features["signal_strength"] = net_forecast.abs().mean(axis=1)

    # 2. Book agreement: sign consistency of net forecast across assets
    signs = np.sign(net_forecast)
    dominant_sign = signs.mode(axis=1).iloc[:, 0] if len(signs.columns) > 0 else signs
    agreement = (signs.eq(dominant_sign, axis=0)).mean(axis=1)
    features["book_agreement"] = agreement

    # 3. Regime alignment (exposure_scalar)
    features["regime_alignment"] = regime_weights["exposure_scalar"].reindex(dates)

    # 4. Vol stability (BTC proxy for market-wide vol regime)
    v30 = fs.parkinson_vol("BTC", 30).reindex(dates)
    v90 = fs.parkinson_vol("BTC", 90).reindex(dates)
    features["vol_stability"] = compute_vol_stability(v30, v90)

    # 5. Funding z-score (BTC, 30d window)
    try:
        funding = fs.funding_rate("BTC") * 3 * 365  # annualized
        features["funding_z"] = z_score_normalize(funding, window=30).reindex(dates)
    except Exception:
        features["funding_z"] = 0.0

    # 6. MVRV frac-diff (BTC cycle position)
    try:
        mvrv_fd = fs.mvrv_fd("BTC")
        features["mvrv_fd"] = mvrv_fd.reindex(dates)
    except Exception:
        features["mvrv_fd"] = 0.0

    return features.fillna(0.0)


def compute_daily_labels(
    fs,
    symbols: list[str],
    book_name: str = "tfl",
) -> pd.Series:
    """Compute triple-barrier labels using the dominant book's parameters.

    Uses TFL barrier params as the reference (most frequent book, long-biased
    like the net forecast). Labels are computed on BTC close as the market proxy.

    Returns
    -------
    pd.Series
        Index = entry dates, values in {-1, 0, +1}.
    """
    bp = BOOK_BARRIERS[book_name]
    close = fs.close("BTC")
    if close.empty:
        return pd.Series(dtype=float)

    labels_df = triple_barrier_labels(
        close,
        upper_pct=bp.upper_pct,
        lower_pct=bp.lower_pct,
        max_hold=bp.max_hold,
        side=bp.side,
    )
    return labels_df["label"]


def calibrated_bet_size(
    prob: float,
    base_rate: float,
    max_size: float = 3.0,
) -> float:
    """Compute bet fraction calibrated against the training base rate.

    Maps P from [base_rate, 1.0] to [0, max_size]. When the model predicts
    exactly the base rate, bet = 0 (no edge). When the model predicts P=1.0,
    bet = max_size.

    This is the AFML Ch. 10 approach: the triple-barrier labels define the
    target variable, and bet size is a linear function of the model's
    confidence ABOVE the base rate. Unlike Kelly with barrier payoffs, this
    doesn't penalize asymmetric barriers.

    Parameters
    ----------
    prob:
        Model's predicted P(label=+1).
    base_rate:
        Training set's proportion of label=+1 (e.g., 0.33 for +12%/-6%).
    max_size:
        Maximum bet multiplier. Default 3.0.

    Returns
    -------
    float
        Bet size in [0, max_size]. Returns 0 if P <= base_rate.
    """
    if prob <= base_rate or base_rate >= 1.0:
        return 0.0
    edge = (prob - base_rate) / (1.0 - base_rate)
    return float(np.clip(edge * max_size, 0.0, max_size))


def compute_bet_sizes(
    net_forecast: pd.DataFrame,
    regime_weights: pd.DataFrame,
    fs,
    symbols: list[str],
    config: BetSizingConfig | None = None,
) -> pd.DataFrame:
    """Compute bet sizes for all dates using expanding-window meta-labeling.

    For each date t:
    1. Fit logistic regression on labels from [start, t - purge - max_hold]
    2. Predict P(success) at date t using current features
    3. Convert P to Kelly bet fraction

    Falls back to conviction v1 (vol_stab^0.2) when insufficient training data.

    Parameters
    ----------
    net_forecast:
        Net forecast DataFrame (dates x symbols).
    regime_weights:
        Blender output with exposure_scalar column.
    fs:
        FeatureStore for computing features and labels.
    symbols:
        List of asset symbols.
    config:
        Bet sizing configuration. Default uses standard params.

    Returns
    -------
    pd.DataFrame
        Bet sizes (dates x symbols). Values in [0, max_bet_size].
        Replaces conviction in the Carver formula.
    """
    if config is None:
        config = BetSizingConfig()

    bp = BOOK_BARRIERS["tfl"]  # reference book for barriers
    dates = net_forecast.index

    # Build features for full period
    feat = build_meta_features(net_forecast, regime_weights, fs, symbols)
    feat_cols = feat.columns.tolist()

    # Build labels (BTC as market proxy)
    labels = compute_daily_labels(fs, symbols, book_name="tfl")

    # Binary target: +1 = success (profit target hit), 0 = failure (stop or timeout)
    y_all = (labels == 1).astype(int)

    # Expanding window prediction
    result = pd.DataFrame(1.0, index=dates, columns=symbols)  # default: bet_size=1.0

    # Align features and labels
    common_dates = feat.index.intersection(y_all.index)
    if len(common_dates) < config.min_train_obs:
        log.warning(
            "Insufficient data for meta-labeling (%d < %d). Using fallback.",
            len(common_dates), config.min_train_obs,
        )
        return result

    # Expanding window: for each date, train on all prior data
    refit_dates = dates[config.min_train_obs::21]  # refit monthly (every 21 days)

    current_model = None
    current_bet = 1.0
    current_base_rate = 0.5  # default until computed from data

    for i, dt in enumerate(dates):
        # Refit model at refit_dates
        if dt in refit_dates or current_model is None:
            cutoff = dt
            train_end_idx = common_dates.searchsorted(cutoff, side="left")
            effective_end = train_end_idx - config.purge_days - bp.max_hold
            if effective_end < config.min_train_obs:
                continue

            train_dates = common_dates[:effective_end]
            X_train = feat.loc[train_dates, feat_cols].values
            y_train = y_all.loc[train_dates].values

            if len(np.unique(y_train)) < 2:
                continue

            current_base_rate = float(y_train.mean())

            try:
                model = LogisticRegression(
                    C=config.regularization,
                    max_iter=1000,
                    random_state=42,
                )
                model.fit(X_train, y_train)
                current_model = model
            except Exception as e:
                log.debug("Meta-label fit failed at %s: %s", dt, e)
                continue

        # Predict at current date
        if current_model is not None and dt in feat.index:
            X_t = feat.loc[[dt], feat_cols].values
            try:
                prob = current_model.predict_proba(X_t)[0, 1]
                current_bet = calibrated_bet_size(
                    prob,
                    base_rate=current_base_rate,
                    max_size=config.max_bet_size,
                )
            except Exception:
                current_bet = 1.0

        result.loc[dt] = current_bet

    log.info(
        "Bet sizing: mean=%.2f, median=%.2f, >1.0=%.1f%%, zero=%.1f%%",
        result.mean().mean(),
        result.median().median(),
        (result > 1.0).mean().mean() * 100,
        (result < 0.01).mean().mean() * 100,
    )

    return result

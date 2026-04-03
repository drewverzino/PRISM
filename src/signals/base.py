"""Base class and validation for PRISM signal books."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


# |tanh(z/2)| threshold corresponding to |z-score| > 1.0 (pre-tanh).
# Used by CTL and CTS to determine whether a component is in its "extreme range".
ACTIVATION_THRESHOLD: float = 0.462  # tanh(0.5)


class BaseBook(ABC):
    """Abstract base for all four PRISM signal books.

    Each book accepts a :class:`~src.data.features.FeatureStore` and returns a
    DataFrame of shape ``(dates × symbols)`` with values in ``(-1, +1)``.
    Positive = conviction in the book's directional bias; negative = against-bias.
    """

    #: Short identifier used in logs and the CLI.
    name: str

    @abstractmethod
    def compute(self, fs) -> pd.DataFrame:
        """Compute the book's signal scores.

        Parameters
        ----------
        fs:
            :class:`~src.data.features.FeatureStore` loaded for the desired
            date range and symbol universe.

        Returns
        -------
        pd.DataFrame
            Index: date strings.  Columns: symbols.  Values in ``(-1, +1)``.
            NaN where data is unavailable for a symbol/date.
        """


def validate_forecast(df: pd.DataFrame, book_name: str = "") -> None:
    """Raise ``ValueError`` if *df* fails basic forecast sanity checks.

    Checks
    ------
    1. NaN rate < 50 % across the entire DataFrame.
    2. All non-NaN values are in the range ``[-1, 1]``.
    3. At least one column has std ≥ 1e-9 (not completely constant).

    Parameters
    ----------
    df:
        Output of a book's ``compute()`` call.
    book_name:
        Optional label for clearer error messages.
    """
    label = f"[{book_name}] " if book_name else ""

    nan_rate = df.isna().mean().mean()
    if nan_rate > 0.50:
        raise ValueError(
            f"{label}Forecast NaN rate {nan_rate:.1%} exceeds 50% threshold"
        )

    valid = df.stack().dropna()
    if not valid.empty and (valid.abs() > 1.0 + 1e-6).any():
        raise ValueError(
            f"{label}Forecast contains values outside [-1, 1]"
        )

    col_stds = df.std()
    if (col_stds < 1e-9).all():
        raise ValueError(
            f"{label}Forecast is constant across all columns (std < 1e-9)"
        )

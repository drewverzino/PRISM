"""Shared test fixtures for PRISM tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.store import DataStore


@pytest.fixture
def mem_store(tmp_path: Path) -> DataStore:
    """DataStore backed by an in-memory SQLite database."""
    return DataStore(":memory:")


@pytest.fixture
def sample_ohlcv() -> pd.DataFrame:
    """Sample OHLCV DataFrame for BTC, 3 rows."""
    return pd.DataFrame({
        "symbol": ["BTC", "BTC", "BTC"],
        "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "open": [42000.0, 42500.0, 43000.0],
        "high": [42800.0, 43200.0, 43500.0],
        "low": [41500.0, 42000.0, 42800.0],
        "close": [42500.0, 43000.0, 43200.0],
        "volume": [1e9, 1.1e9, 9e8],
        "source": ["yfinance", "yfinance", "yfinance"],
    })


@pytest.fixture
def sample_fear_greed() -> pd.DataFrame:
    """Sample Fear and Greed DataFrame, 3 rows (no symbol column)."""
    return pd.DataFrame({
        "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "value": [25, 30, 45],
        "classification": ["Extreme Fear", "Fear", "Fear"],
        "source": ["alternative.me", "alternative.me", "alternative.me"],
    })

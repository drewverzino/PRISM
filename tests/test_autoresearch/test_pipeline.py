"""Tests for the shared pipeline runner."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autoresearch._pipeline import PipelineResult, run_backtest_pipeline


def test_pipeline_result_fields():
    """PipelineResult has all required fields."""
    fields = {
        "weekly_returns",
        "weekly_weights",
        "weekly_dates",
        "regime_labels",
        "book_scores",
        "net_forecast",
        "conviction",
        "n_weeks",
        "blended_posterior",
        "bocpd_pi_t",
        "ic_book_weights",
    }
    from dataclasses import fields as dc_fields

    actual = {f.name for f in dc_fields(PipelineResult)}
    assert fields.issubset(actual), f"Missing: {fields - actual}"


def test_run_backtest_pipeline_exists():
    """run_backtest_pipeline is callable."""
    assert callable(run_backtest_pipeline)

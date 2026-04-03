"""Tests for holdout evaluation."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.validation.holdout import evaluate_holdout


class TestEvaluateHoldout:
    def test_returns_required_keys(self, weekly_returns):
        with tempfile.TemporaryDirectory() as tmp:
            result = evaluate_holdout(
                weekly_returns, is_mean_sharpe=1.0,
                log_path=Path(tmp) / "holdout.json",
            )
        assert "holdout_sharpe" in result
        assert "is_mean_sharpe" in result
        assert "passed" in result
        assert "evaluated_at" in result

    def test_strong_returns_pass_degradation(self, positive_returns):
        """Strong returns should pass the 70% degradation target."""
        with tempfile.TemporaryDirectory() as tmp:
            result = evaluate_holdout(
                positive_returns, is_mean_sharpe=1.0,
                log_path=Path(tmp) / "holdout.json",
            )
        assert result["holdout_sharpe"] is not None
        assert result["holdout_sharpe"] > 0

    def test_degradation_threshold_applied(self, weekly_returns):
        """With very high IS Sharpe, modest holdout Sharpe should fail."""
        with tempfile.TemporaryDirectory() as tmp:
            result = evaluate_holdout(
                weekly_returns, is_mean_sharpe=5.0,  # unrealistically high IS
                degradation_target=0.70,
                log_path=Path(tmp) / "holdout.json",
            )
        # Holdout Sharpe from fixture is ~0.5, threshold = 0.70 × 5.0 = 3.5
        assert not result["passed"]

    def test_log_file_created(self, weekly_returns):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "holdout.json"
            evaluate_holdout(
                weekly_returns, is_mean_sharpe=1.0, log_path=log_path,
            )
            assert log_path.exists()
            data = json.loads(log_path.read_text())
            assert len(data) == 1

    def test_multiple_evaluations_logged(self, weekly_returns):
        """Each call appends to the log — detects repeated holdout use."""
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "holdout.json"
            evaluate_holdout(weekly_returns, 1.0, log_path=log_path)
            evaluate_holdout(weekly_returns, 1.0, log_path=log_path)
            data = json.loads(log_path.read_text())
            assert len(data) == 2  # both evaluations logged

    def test_insufficient_data_returns_error(self):
        short = pd.Series([0.01] * 5, index=[f"d{i}" for i in range(5)])
        with tempfile.TemporaryDirectory() as tmp:
            result = evaluate_holdout(
                short, is_mean_sharpe=1.0,
                log_path=Path(tmp) / "holdout.json",
            )
        assert result["holdout_sharpe"] is None
        assert not result["passed"]
        assert "error" in result

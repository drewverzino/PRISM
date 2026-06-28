"""Tests for src/signals/ml/sampling.py — disjoint phase-offset subsampling.

The fwd-h target sampled daily has h-fold overlap (effective n ≈ n/h). Splitting the
training dates into h disjoint phase classes (date position mod h) yields, within each
class, NON-overlapping h-day labels — genuinely independent observations. Training one
model per phase and averaging recovers the full sample without letting any single model
overfit autocorrelated overlapping runs.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.signals.ml import sampling as sm


def test_returns_h_masks():
    dates = pd.date_range("2022-01-01", periods=30, freq="D")
    masks = sm.phase_subsample_masks(dates, h=7)
    assert len(masks) == 7
    for m in masks:
        assert isinstance(m, pd.Series)
        assert m.dtype == bool
        assert list(m.index) == list(dates)


def test_masks_are_disjoint_and_cover_all():
    dates = pd.date_range("2022-01-01", periods=30, freq="D")
    masks = sm.phase_subsample_masks(dates, h=7)
    stacked = pd.concat(masks, axis=1)
    # every date selected by exactly one phase
    assert (stacked.sum(axis=1) == 1).all()


def test_phase_k_selects_positions_k_mod_h():
    dates = pd.date_range("2022-01-01", periods=21, freq="D")
    masks = sm.phase_subsample_masks(dates, h=7)
    for k, m in enumerate(masks):
        selected_positions = [i for i, v in enumerate(m.values) if v]
        assert selected_positions == list(range(k, 21, 7))


def test_within_phase_dates_are_h_apart_non_overlapping():
    """Consecutive selected dates within a phase are exactly h positions apart, so their
    forward-h label windows do not overlap."""
    dates = pd.date_range("2022-01-01", periods=70, freq="D")
    h = 7
    masks = sm.phase_subsample_masks(dates, h=h)
    for m in masks:
        positions = [i for i, v in enumerate(m.values) if v]
        gaps = [b - a for a, b in zip(positions, positions[1:])]
        assert all(g == h for g in gaps)


def test_h_one_is_single_full_mask():
    dates = pd.date_range("2022-01-01", periods=10, freq="D")
    masks = sm.phase_subsample_masks(dates, h=1)
    assert len(masks) == 1
    assert masks[0].all()

"""Tests for per-book meta-labeling: triple-barrier labels + causal logistic P(act)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.ml.meta_label import label_from_path


class TestLabelFromPath:
    def test_pt_first(self):  # reaches +barrier before -barrier
        assert label_from_path(np.array([0.2, 0.5]), 0.3) == 1

    def test_sl_first(self):
        assert label_from_path(np.array([-0.4]), 0.3) == 0

    def test_pt_before_sl_same_window(self):
        assert label_from_path(np.array([0.4, -0.9]), 0.3) == 1

    def test_timeout_positive(self):
        assert label_from_path(np.array([0.1, 0.2]), 0.5) == 1

    def test_timeout_negative(self):
        assert label_from_path(np.array([-0.1, -0.2]), 0.5) == 0

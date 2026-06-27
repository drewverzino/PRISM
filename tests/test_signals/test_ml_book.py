"""Tests for MLBook: expanding-window production scoring (Task 8)."""
import numpy as np
import pandas as pd
import pytest

from src.signals.base import validate_forecast
from src.signals.books.ct import CTBook
from src.signals.ml.book_ml import MLBook


class TestMLBook:
    def test_emits_valid_forecast_panel(self, fs):
        book = MLBook(base_book=CTBook(), model_name="elastic_net",
                      horizon=21, refit_freq=21, min_obs=150)
        scores = book.compute(fs)
        assert isinstance(scores, pd.DataFrame)
        validate_forecast(scores, book_name="ct_ml")  # must not raise

    def test_score_is_causal_under_future_corruption(self, fs):
        # Corrupting future data must not change a past score (no lookahead).
        book = MLBook(base_book=CTBook(), model_name="elastic_net",
                      horizon=21, refit_freq=21, min_obs=150)
        s_full = book.compute(fs)
        mid = s_full.index[len(s_full) // 2]
        book2 = MLBook(base_book=CTBook(), model_name="elastic_net",
                       horizon=21, refit_freq=21, min_obs=150, score_end=mid)
        s_trunc = book2.compute(fs)
        common = s_full.loc[:mid].index.intersection(s_trunc.index)
        assert len(common) > 0, "no overlapping dates — test would be vacuous"
        left = s_full.loc[common].iloc[:-21]
        right = s_trunc.loc[common].iloc[:-21]
        assert len(left) > 0, "too few overlapping rows after trimming — test would be vacuous"
        pd.testing.assert_frame_equal(left, right)

    def test_all_refits_fail_raises(self, fs):
        book = MLBook(base_book=CTBook(), model_name="elastic_net",
                      horizon=21, refit_freq=21, min_obs=999_999)  # impossible -> every fit raises
        with pytest.raises(ValueError, match="no successful refit"):
            book.compute(fs)

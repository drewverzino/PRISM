import numpy as np
import pandas as pd

from src.signals.ml.target import demeaned_forward_return, winsorize_causal


def _returns_panel(n=60, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    return pd.DataFrame(rng.normal(0, 0.02, (n, 4)),
                        index=dates, columns=["BTC", "ETH", "SOL", "LINK"])


class TestTarget:
    def test_demean_rows_sum_to_zero(self):
        rp = _returns_panel()
        tgt = demeaned_forward_return(rp, h=7)
        row_means = tgt.dropna(how="any").mean(axis=1)
        assert np.allclose(row_means.values, 0.0, atol=1e-12)

    def test_forward_and_causal(self):
        rp = _returns_panel()
        tgt = demeaned_forward_return(rp, h=7)
        assert tgt.iloc[-7:].isna().all().all()
        assert tgt.index.equals(rp.index)

    def test_winsorize_uses_train_quantiles_only(self):
        s = pd.Series(np.arange(-50, 50, dtype=float))
        clipped, lo, hi = winsorize_causal(s, train_mask=s.index < 50, q=0.05)
        train = s[s.index < 50]
        assert lo == train.quantile(0.05)
        assert hi == train.quantile(0.95)
        assert clipped.max() <= hi and clipped.min() >= lo

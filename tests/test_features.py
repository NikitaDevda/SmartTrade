"""Feature engineering ke tests. Run: pytest tests/test_features.py -v"""
import numpy as np
import pandas as pd
import pytest

from smarttrade.features.feature_engineering import build_features, get_model_features


@pytest.fixture
def raw_ohlcv() -> pd.DataFrame:
    """400 din ka reproducible fake OHLCV data (random walk)."""
    rng = np.random.default_rng(42)
    n = 400
    close = 1000 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    high = close * (1 + rng.uniform(0.001, 0.01, n))
    low = close * (1 - rng.uniform(0.001, 0.01, n))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    idx = pd.bdate_range("2022-01-03", periods=n, name="date")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx
    )


def test_no_nan_in_features(raw_ohlcv):
    df = build_features(raw_ohlcv)
    cols = get_model_features(df)
    assert df[cols].isna().sum().sum() == 0


def test_rsi_and_bollinger_ranges(raw_ohlcv):
    df = build_features(raw_ohlcv)
    assert df["rsi_14"].between(0, 100).all()
    assert df["bb_pct"].between(-0.5, 1.5).all()


def test_target_is_binary_and_last_row_unknown(raw_ohlcv):
    df = build_features(raw_ohlcv)
    assert set(df["target"].dropna().unique()) <= {0.0, 1.0}
    assert np.isnan(df["target"].iloc[-1])  # last din ka kal pata nahi


def test_no_lookahead_bias(raw_ohlcv):
    """Last 50 din kaat do: purani rows ke features bilkul nahi badalne chahiye."""
    full = build_features(raw_ohlcv)
    cut = build_features(raw_ohlcv.iloc[:-50])
    cols = get_model_features(full)
    common = cut.index.intersection(full.index)
    assert len(common) > 100
    max_diff = (full.loc[common, cols] - cut.loc[common, cols]).abs().max().max()
    assert max_diff < 1e-9
"""Time-split aur CV-split ke leakage tests. Run: pytest tests/test_train.py -v"""
import numpy as np
import pandas as pd
import pytest

from smarttrade.models.train import make_date_splits, time_split


@pytest.fixture
def pooled() -> pd.DataFrame:
    """3 fake stocks x 300 trading days, pooled aur date se sorted."""
    dates = pd.bdate_range("2021-01-01", periods=300, name="date")
    frames = [
        pd.DataFrame({"f1": np.arange(300.0), "target": np.arange(300) % 2, "symbol": s}, index=dates)
        for s in ["A", "B", "C"]
    ]
    return pd.concat(frames).sort_index(kind="stable")


def test_time_split_is_chronological_with_embargo(pooled):
    train, test, _ = time_split(pooled, test_frac=0.2, gap=5)
    assert train.index.max() < test.index.min()
    unique = np.sort(pooled.index.unique())
    pos_gap = np.searchsorted(unique, test.index.min()) - np.searchsorted(unique, train.index.max())
    assert pos_gap >= 5


def test_time_split_test_size(pooled):
    _, test, _ = time_split(pooled, test_frac=0.2, gap=5)
    assert test.index.nunique() == 60  # 300 dates ka 20%


def test_cv_splits_chronological_no_overlap_with_gap(pooled):
    dates = pooled.index.to_numpy()
    unique = np.sort(pd.unique(dates))
    splits = make_date_splits(dates, n_splits=4, gap=5)
    assert len(splits) == 4
    for tr, va in splits:
        assert len(np.intersect1d(tr, va)) == 0
        assert dates[tr].max() < dates[va].min()
        distance = np.searchsorted(unique, dates[va].min()) - np.searchsorted(unique, dates[tr].max())
        assert distance > 5


def test_same_date_never_split_across_train_and_val(pooled):
    """Ek date ki saari stocks ek hi side hon (pooled data ka sabse important check)."""
    dates = pooled.index.to_numpy()
    for tr, va in make_date_splits(dates, n_splits=4, gap=5):
        assert len(np.intersect1d(np.unique(dates[tr]), np.unique(dates[va]))) == 0
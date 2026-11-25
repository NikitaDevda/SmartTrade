"""Signal generator ke tests. Run: pytest tests/test_signal_generator.py -v"""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from smarttrade.models.train import make_date_splits
from smarttrade.strategy.signal_generator import (
    BUY,
    HOLD,
    SELL,
    compute_thresholds,
    generate_signals,
    get_oof_probabilities,
    signal_diagnostics,
)


def test_generate_signals_dead_zone():
    proba = np.array([0.10, 0.30, 0.50, 0.70, 0.90])
    out = generate_signals(proba, buy_thr=0.70, sell_thr=0.30)
    assert out.tolist() == [SELL, SELL, HOLD, BUY, BUY]  # thresholds inclusive


def test_generate_signals_rejects_bad_thresholds():
    with pytest.raises(ValueError):
        generate_signals(np.array([0.5]), buy_thr=0.4, sell_thr=0.6)


def test_thresholds_ignore_nan_and_use_quantiles():
    oof = np.concatenate([[np.nan] * 5, np.linspace(0, 1, 101)])
    buy_thr, sell_thr = compute_thresholds(oof, buy_q=0.8, sell_q=0.2)
    assert buy_thr == pytest.approx(0.8)
    assert sell_thr == pytest.approx(0.2)


def test_oof_probabilities_only_cover_validation_rows():
    rng = np.random.default_rng(0)
    dates = np.repeat(pd.bdate_range("2022-01-03", periods=120).to_numpy(), 2)
    X = pd.DataFrame(rng.normal(size=(len(dates), 3)), columns=list("abc"))
    y = pd.Series(rng.integers(0, 2, len(dates)))

    cv = make_date_splits(dates, n_splits=3, gap=2)
    oof = get_oof_probabilities(LogisticRegression(), X, y, cv)

    all_val = np.concatenate([va for _, va in cv])
    assert (~np.isnan(oof)).sum() == len(all_val)  # sirf validation rows ke paas probability hai
    assert not np.isnan(oof[all_val]).any()
    assert np.isnan(oof[0])  # sabse purani row kabhi validation mein nahi aati
    assert ((oof[all_val] >= 0) & (oof[all_val] <= 1)).all()


def test_signal_diagnostics_counts():
    signals = np.array([BUY, BUY, SELL, HOLD])
    diag = signal_diagnostics(signals, fut_ret=[0.01, -0.02, 0.0, 0.03], y=[1, 0, 0, 1])
    assert diag.loc["BUY", "count"] == 2
    assert diag.loc["BUY", "up_day_rate"] == 0.5
    assert diag.loc["BUY", "avg_next_day_ret_pct"] == pytest.approx(-0.5)
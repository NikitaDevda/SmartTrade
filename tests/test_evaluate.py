"""Evaluation helpers ke tests. Run: pytest tests/test_evaluate.py -v"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from smarttrade.models.evaluate import bootstrap_auc_ci, evaluate_model


def _fake_dates(n_dates: int = 200, n_stocks: int = 3) -> np.ndarray:
    return np.repeat(pd.bdate_range("2023-01-02", periods=n_dates).to_numpy(), n_stocks)


def test_bootstrap_ci_random_scores_is_near_half():
    rng = np.random.default_rng(0)
    dates = _fake_dates()
    y = rng.integers(0, 2, len(dates))
    p = rng.random(len(dates))
    lo, hi = bootstrap_auc_ci(y, p, dates, n_boot=300, seed=1)
    assert 0.35 < lo < hi < 0.65


def test_bootstrap_ci_perfect_signal_is_near_one():
    rng = np.random.default_rng(0)
    dates = _fake_dates()
    y = rng.integers(0, 2, len(dates))
    lo, hi = bootstrap_auc_ci(y, y.astype(float), dates, n_boot=200, seed=1)
    assert lo > 0.99 and hi <= 1.0


def test_evaluate_model_outputs_are_consistent():
    rng = np.random.default_rng(1)
    dates = _fake_dates(n_dates=150)
    n = len(dates)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    y = pd.Series(rng.integers(0, 2, n))
    model = LogisticRegression().fit(X, y)

    metrics, proba, cm = evaluate_model(
        model, X, y, dates, rng.normal(0, 0.01, n), threshold=0.5, n_boot=100
    )
    assert cm.sum() == n
    assert len(proba) == n and ((proba >= 0) & (proba <= 1)).all()
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "auc_ci_low", "auc_ci_high"):
        assert key in metrics
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert metrics["auc_ci_low"] <= metrics["auc_ci_high"]
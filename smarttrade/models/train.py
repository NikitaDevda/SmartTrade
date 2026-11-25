"""
train.py
Pooled (multi-stock) ML training pipeline:
Logistic Regression, Random Forest, XGBoost + baseline.

Input : data/features/<SYMBOL>/<timeframe>.csv
Output: artifacts/<model>.joblib
        artifacts/metadata.json
        reports/cv_results.csv

Run (project root se):
    python -m smarttrade.models.train
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    TimeSeriesSplit,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from smarttrade.features.feature_engineering import get_model_features

logger = logging.getLogger(__name__)

# smarttrade/models/train.py -> parents[2] = project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RANDOM_STATE = 42
DEFAULT_GAP = 5  # din: train aur validation/test ke beech embargo


# ----------------------------------------------------------------------
# 1. DATA LOADING
# ----------------------------------------------------------------------
def load_dataset(features_dir: Path, timeframe: str = "1D") -> tuple[pd.DataFrame, list[str]]:
    """
    Saare stocks ki feature files padho aur ek hi DataFrame mein pool karo.
    Return: (data, feature_cols). Index = date, sorted ascending.
    Extra columns: target, future_return_1d (backtest ke liye, FEATURE nahi), symbol.
    """
    frames: list[pd.DataFrame] = []
    feature_cols: list[str] | None = None

    for path in sorted(features_dir.glob(f"*/{timeframe}.csv")):
        df = pd.read_csv(path, index_col="date", parse_dates=True)
        if feature_cols is None:
            feature_cols = get_model_features(df)
        df = df.dropna(subset=["target"])  # last row ka target unknown hota hai
        df["symbol"] = path.parent.name
        frames.append(df[feature_cols + ["target", "future_return_1d", "symbol"]])
        logger.info("Loaded %s: %d rows", path.parent.name, len(df))

    if not frames or feature_cols is None:
        raise FileNotFoundError(f"{features_dir} mein '*/{timeframe}.csv' nahi mili. Phase 5 chalao.")

    data = pd.concat(frames).sort_index(kind="stable")
    data["target"] = data["target"].astype(int)
    return data, feature_cols


# ----------------------------------------------------------------------
# 2. TIME-BASED SPLITS (date ke hisaab se, row ke hisaab se nahi)
# ----------------------------------------------------------------------
def time_split(
    data: pd.DataFrame, test_frac: float = 0.2, gap: int = DEFAULT_GAP
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Last `test_frac` dates test ke liye, baaki train. Beech mein `gap` din ka embargo
    (train ke last `gap` din hata diye) taaki label overlap se leakage na ho.
    """
    dates = np.sort(data.index.unique())
    cut = int(len(dates) * (1 - test_frac))
    test_start = dates[cut]
    train_end = dates[cut - gap]  # exclusive

    train = data[data.index < train_end]
    test = data[data.index >= test_start]

    to_str = lambda d: pd.Timestamp(d).date().isoformat()  # noqa: E731
    info = {
        "train_start": to_str(train.index.min()),
        "train_end": to_str(train.index.max()),
        "test_start": to_str(test.index.min()),
        "test_end": to_str(test.index.max()),
        "gap_days": gap,
        "test_frac": test_frac,
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
    }
    return train, test, info


def make_date_splits(dates: np.ndarray, n_splits: int = 5, gap: int = DEFAULT_GAP) -> list:
    """
    Expanding-window CV, UNIQUE DATES par. Phir dates ko wapas row positions mein map karte hain,
    taaki ek date ki saari stocks hamesha ek hi side rahein.
    """
    unique_dates = np.sort(pd.unique(dates))
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    splits = []
    for tr_d, va_d in tscv.split(unique_dates):
        tr_idx = np.where(np.isin(dates, unique_dates[tr_d]))[0]
        va_idx = np.where(np.isin(dates, unique_dates[va_d]))[0]
        splits.append((tr_idx, va_idx))
    return splits


# ----------------------------------------------------------------------
# 3. MODELS + HYPERPARAMETER SPACES
# ----------------------------------------------------------------------
def get_model_specs(seed: int, n_iter: int) -> dict:
    """
    Finance data mein signal bahut kam hota hai, isliye search space jaan-boojhkar
    'simple' rakha hai: shallow trees, bada min_samples_leaf, strong regularization.
    """
    return {
        "logistic_regression": {
            # Scaler Pipeline ke andar hai => har CV fold mein sirf train pe fit hota hai (no leakage)
            "estimator": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
                ]
            ),
            "params": {"clf__C": [0.001, 0.01, 0.1, 1.0, 10.0]},
            "search": "grid",
        },
        "random_forest": {
            "estimator": RandomForestClassifier(random_state=seed, n_jobs=1),
            "params": {
                "n_estimators": [200, 400, 600],
                "max_depth": [3, 4, 6, 8],
                "min_samples_leaf": [20, 50, 100],
                "max_features": ["sqrt", 0.5],
            },
            "search": "random",
            "n_iter": n_iter,
        },
        "xgboost": {
            "estimator": XGBClassifier(random_state=seed, n_jobs=1, eval_metric="logloss"),
            "params": {
                "n_estimators": [100, 200, 400],
                "max_depth": [2, 3, 4],
                "learning_rate": [0.01, 0.03, 0.05, 0.1],
                "subsample": [0.6, 0.8, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0],
                "min_child_weight": [5, 10, 20],
                "reg_lambda": [1, 5, 10],
            },
            "search": "random",
            "n_iter": n_iter,
        },
    }


def run_search(name: str, spec: dict, X: pd.DataFrame, y: pd.Series, cv: list, seed: int):
    """Ek model ke liye hyperparameter search chalao, best estimator + summary lautao."""
    common = dict(
        scoring={"roc_auc": "roc_auc", "accuracy": "accuracy"},
        refit="roc_auc",  # best params ROC-AUC se chuno, phir poore train pe refit
        cv=cv,
        n_jobs=-1,
        verbose=1,
        return_train_score=True,  # train vs validation gap = overfitting ka signal
    )
    if spec["search"] == "grid":
        search = GridSearchCV(spec["estimator"], spec["params"], **common)
    else:
        search = RandomizedSearchCV(
            spec["estimator"],
            spec["params"],
            n_iter=spec["n_iter"],
            random_state=seed,
            **common,
        )
    search.fit(X, y)

    i, res = search.best_index_, search.cv_results_
    summary = {
        "model": name,
        "cv_roc_auc": res["mean_test_roc_auc"][i],
        "cv_roc_auc_std": res["std_test_roc_auc"][i],
        "cv_accuracy": res["mean_test_accuracy"][i],
        "train_roc_auc": res["mean_train_roc_auc"][i],
        "best_params": search.best_params_,
    }
    return search.best_estimator_, summary


# ----------------------------------------------------------------------
# 4. MAIN
# ----------------------------------------------------------------------
def _json_default(obj):
    return obj.item() if hasattr(obj, "item") else str(obj)


def main() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    p = argparse.ArgumentParser(description="Train ML models")
    p.add_argument("--features-dir", default=str(PROJECT_ROOT / "data" / "features"))
    p.add_argument("--artifacts-dir", default=str(PROJECT_ROOT / "artifacts"))
    p.add_argument("--reports-dir", default=str(PROJECT_ROOT / "reports"))
    p.add_argument("--timeframe", default="1D")
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--gap", type=int, default=DEFAULT_GAP)
    p.add_argument("--n-iter", type=int, default=20, help="RandomizedSearch iterations")
    p.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = p.parse_args()

    artifacts_dir, reports_dir = Path(args.artifacts_dir), Path(args.reports_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1) Data
    data, feature_cols = load_dataset(Path(args.features_dir), args.timeframe)
    train, test, split_info = time_split(data, args.test_frac, args.gap)
    logger.info("Features (%d): %s", len(feature_cols), feature_cols)
    logger.info(
        "TRAIN %s -> %s (%d rows) | TEST %s -> %s (%d rows, LOCKED)",
        split_info["train_start"], split_info["train_end"], split_info["n_train_rows"],
        split_info["test_start"], split_info["test_end"], split_info["n_test_rows"],
    )

    X_train, y_train = train[feature_cols], train["target"]
    logger.info("Train target balance (up days): %.3f", y_train.mean())

    # 2) CV folds (sirf train ke andar)
    cv = make_date_splits(train.index.to_numpy(), args.n_splits, args.gap)

    # 3) Baseline: hamesha majority class bolne wala model
    baseline_acc = cross_val_score(
        DummyClassifier(strategy="most_frequent"), X_train, y_train, cv=cv, scoring="accuracy"
    ).mean()
    logger.info("BASELINE accuracy (majority class): %.4f | ROC-AUC = 0.5 by definition", baseline_acc)

    # 4) Har model train + tune + save
    summaries = []
    for name, spec in get_model_specs(args.seed, args.n_iter).items():
        logger.info("=== Training: %s ===", name)
        best_model, summary = run_search(name, spec, X_train, y_train, cv, args.seed)
        joblib.dump(best_model, artifacts_dir / f"{name}.joblib")
        logger.info(
            "%s | CV AUC %.4f (+/- %.4f) | CV acc %.4f | train AUC %.4f | params=%s",
            name, summary["cv_roc_auc"], summary["cv_roc_auc_std"], summary["cv_accuracy"],
            summary["train_roc_auc"], summary["best_params"],
        )
        summaries.append(summary)

    # 5) Comparison table + metadata (Phase 7 evaluate.py inhe padhega)
    table = pd.DataFrame(summaries).drop(columns=["best_params"]).set_index("model")
    table.to_csv(reports_dir / "cv_results.csv")
    print("\n=== MODEL COMPARISON (cross-validation, TRAIN period only) ===")
    print(table.round(4).to_string())
    print(f"Baseline accuracy (majority class): {baseline_acc:.4f}\n")

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "timeframe": args.timeframe,
        "feature_cols": feature_cols,
        "split": split_info,
        "cv": {"n_splits": args.n_splits, "gap": args.gap},
        "seed": args.seed,
        "baseline_accuracy": float(baseline_acc),
        "models": {s["model"]: s for s in summaries},
    }
    with open(artifacts_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=_json_default)
    logger.info("Saved models + metadata -> %s", artifacts_dir)


if __name__ == "__main__":
    main()
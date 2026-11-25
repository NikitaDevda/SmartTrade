"""
evaluate.py
Trained models ka final evaluation LOCKED TEST set par.

Input : artifacts/<model>.joblib, artifacts/metadata.json, data/features/<SYMBOL>/<tf>.csv
Output: reports/test_metrics.csv, reports/roc_curves.png, reports/confusion_matrices.png

Run (project root se):
    python -m smarttrade.models.evaluate
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # bina GUI ke plot save karo (Windows/server dono pe safe)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from smarttrade.models.train import load_dataset, time_split  # noqa: E402

logger = logging.getLogger(__name__)

# smarttrade/models/evaluate.py -> parents[2] = project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------
# 1. SETUP: metadata se wahi split dubara banao
# ----------------------------------------------------------------------
def load_metadata(artifacts_dir: Path) -> dict:
    path = artifacts_dir / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} nahi mili. Pehle train.py chalao.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_train_test(features_dir: Path, meta: dict):
    """Split config metadata se lo, aur verify karo ki training wale dates se match karta hai."""
    data, feature_cols = load_dataset(features_dir, meta["timeframe"])

    if feature_cols != meta["feature_cols"]:
        raise RuntimeError(
            "Features badal gaye hain training ke baad. Pehle train.py dobara chalao."
        )

    split = meta["split"]
    train, test, info = time_split(data, split["test_frac"], split["gap_days"])

    if info["train_end"] != split["train_end"] or info["test_start"] != split["test_start"]:
        raise RuntimeError(
            f"Split dates match nahi kar rahe. Training: {split['train_end']} / {split['test_start']}, "
            f"abhi: {info['train_end']} / {info['test_start']}. Data badal gaya hai, retrain karo."
        )
    return train, test, feature_cols


# ----------------------------------------------------------------------
# 2. STATISTICS: bootstrap CI (dates ke hisaab se resample)
# ----------------------------------------------------------------------
def bootstrap_auc_ci(
    y_true: np.ndarray,
    proba: np.ndarray,
    dates: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """
    ROC-AUC ka (1-alpha) confidence interval.
    Rows nahi, DATES resample hoti hain: ek date ki saari stocks saath rehti hain,
    kyunki wo aapas mein correlated hain. Row-wise bootstrap CI ko jhoothi tarah chhota dikhata.
    """
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    uniq, inverse = np.unique(dates, return_inverse=True)
    groups = [np.where(inverse == i)[0] for i in range(len(uniq))]

    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in picked])
        if len(np.unique(y_true[idx])) < 2:  # AUC ke liye dono classes chahiye
            continue
        aucs.append(roc_auc_score(y_true[idx], proba[idx]))

    lo, hi = np.quantile(aucs, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


# ----------------------------------------------------------------------
# 3. METRICS
# ----------------------------------------------------------------------
def evaluate_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    dates: np.ndarray,
    fut_ret: np.ndarray,
    threshold: float = 0.5,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Ek model ke saare metrics. Return: (metrics dict, probabilities, confusion matrix)."""
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)

    cm = confusion_matrix(y, pred, labels=[0, 1])
    lo, hi = bootstrap_auc_ci(y.to_numpy(), proba, dates, n_boot=n_boot, seed=seed)

    up, down = pred == 1, pred == 0
    metrics = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
        "auc_ci_low": lo,
        "auc_ci_high": hi,
        "pct_pred_up": up.mean(),  # 100% ya 0% ke kareeb = model degenerate hai
        # Trading preview: kal ka average return (% mein) signal ke hisaab se
        "avg_ret_if_up_%": fut_ret[up].mean() * 100 if up.any() else np.nan,
        "avg_ret_if_down_%": fut_ret[down].mean() * 100 if down.any() else np.nan,
    }
    return metrics, proba, cm


def per_symbol_auc(symbols: np.ndarray, y: np.ndarray, proba: np.ndarray) -> pd.Series:
    df = pd.DataFrame({"symbol": symbols, "y": y, "p": proba})
    return df.groupby("symbol").apply(
        lambda g: roc_auc_score(g["y"], g["p"]) if g["y"].nunique() > 1 else np.nan,
        include_groups=False,
    )


# ----------------------------------------------------------------------
# 4. PLOTS
# ----------------------------------------------------------------------
def plot_roc(y: np.ndarray, probas: dict[str, np.ndarray], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random (AUC=0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (TEST set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrices(cms: dict[str, np.ndarray], path: Path) -> None:
    fig, axes = plt.subplots(1, len(cms), figsize=(4.5 * len(cms), 4))
    axes = np.atleast_1d(axes)
    for ax, (name, cm) in zip(axes, cms.items()):
        ConfusionMatrixDisplay(cm, display_labels=["Down", "Up"]).plot(
            ax=ax, colorbar=False, values_format="d"
        )
        ax.set_title(name)
    fig.suptitle("Confusion Matrices (TEST set)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
# 5. MAIN
# ----------------------------------------------------------------------
def main() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    p = argparse.ArgumentParser(description="Evaluate trained models on the locked test set")
    p.add_argument("--features-dir", default=str(PROJECT_ROOT / "data" / "features"))
    p.add_argument("--artifacts-dir", default=str(PROJECT_ROOT / "artifacts"))
    p.add_argument("--reports-dir", default=str(PROJECT_ROOT / "reports"))
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()

    artifacts_dir, reports_dir = Path(args.artifacts_dir), Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    meta = load_metadata(artifacts_dir)
    train, test, feature_cols = get_train_test(Path(args.features_dir), meta)
    X_test, y_test = test[feature_cols], test["target"]
    dates = test.index.to_numpy()
    fut_ret = test["future_return_1d"].to_numpy()

    # Baseline: train ki majority class ko hamesha predict karo
    majority = int(train["target"].mean() >= 0.5)
    baseline_acc = float((y_test == majority).mean())
    logger.info(
        "TEST %s -> %s | %d rows | up-day share: %.3f | BASELINE accuracy: %.4f",
        meta["split"]["test_start"], meta["split"]["test_end"], len(test), y_test.mean(), baseline_acc,
    )

    rows, probas, cms, sym_auc = {}, {}, {}, {}
    for name in meta["models"]:
        model = joblib.load(artifacts_dir / f"{name}.joblib")
        metrics, proba, cm = evaluate_model(
            model, X_test, y_test, dates, fut_ret, args.threshold, args.n_boot
        )
        rows[name], probas[name], cms[name] = metrics, proba, cm
        sym_auc[name] = per_symbol_auc(test["symbol"].to_numpy(), y_test.to_numpy(), proba)
        logger.info("Evaluated %s", name)

    table = pd.DataFrame(rows).T
    table.index.name = "model"
    table.to_csv(reports_dir / "test_metrics.csv")

    pd.set_option("display.width", 200)
    print("\n=== TEST SET RESULTS (threshold = %.2f) ===" % args.threshold)
    print(table.round(4).to_string())
    print(f"\nBaseline accuracy (majority class from TRAIN): {baseline_acc:.4f}")

    print("\n=== CONFUSION MATRICES  [rows = actual Down/Up, cols = predicted Down/Up] ===")
    for name, cm in cms.items():
        print(f"{name}: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")

    print("\n=== ROC-AUC PER STOCK ===")
    print(pd.DataFrame(sym_auc).round(3).to_string())

    # CV vs TEST: model ne unseen future mein kitna generalize kiya?
    compare = pd.DataFrame(
        {
            "cv_auc": {m: meta["models"][m]["cv_roc_auc"] for m in meta["models"]},
            "test_auc": table["roc_auc"],
        }
    )
    print("\n=== CV AUC vs TEST AUC ===")
    print(compare.round(4).to_string())

    plot_roc(y_test.to_numpy(), probas, reports_dir / "roc_curves.png")
    plot_confusion_matrices(cms, reports_dir / "confusion_matrices.png")
    logger.info("Saved reports -> %s", reports_dir)


if __name__ == "__main__":
    main()
"""
signal_generator.py
Model probabilities -> BUY / HOLD / SELL signals.

Thresholds PERCENTILE se tay hote hain, OUT-OF-FOLD (OOF) train probabilities par.
Test set se thresholds kabhi nahi chune jaate.

Output: data/signals/<model>_test_signals.csv   (date, symbol, proba, signal, action)
        data/signals/<model>_thresholds.json

Run (project root se):
    python -m smarttrade.strategy.signal_generator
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
from sklearn.base import clone

from smarttrade.models.evaluate import get_train_test, load_metadata
from smarttrade.models.train import make_date_splits

logger = logging.getLogger(__name__)

# smarttrade/strategy/signal_generator.py -> parents[2] = project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

BUY, HOLD, SELL = 1, 0, -1
LABELS = {BUY: "BUY", HOLD: "HOLD", SELL: "SELL"}


# ----------------------------------------------------------------------
# 1. OUT-OF-FOLD PROBABILITIES
# ----------------------------------------------------------------------
def get_oof_probabilities(model, X: pd.DataFrame, y: pd.Series, cv: list) -> np.ndarray:
    """
    Har CV fold mein model ka FRESH clone sirf fold ke train hisse par fit hota hai,
    aur validation hisse ki probabilities nikalta hai. Isliye har probability aisi hai
    jaise model ne wo row kabhi dekhi hi nahi.
    NaN = row kisi validation fold mein nahi aayi (sabse pehla training hissa).
    """
    oof = np.full(len(X), np.nan)
    for tr_idx, va_idx in cv:
        fold_model = clone(model)  # same hyperparameters, bina fitted state ke
        fold_model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof[va_idx] = fold_model.predict_proba(X.iloc[va_idx])[:, 1]
    return oof


# ----------------------------------------------------------------------
# 2. THRESHOLDS + SIGNALS
# ----------------------------------------------------------------------
def compute_thresholds(oof: np.ndarray, buy_q: float, sell_q: float) -> tuple[float, float]:
    """OOF probabilities ke percentiles se (buy_thr, sell_thr). NaN ignore hote hain."""
    valid = oof[~np.isnan(oof)]
    if len(valid) == 0:
        raise ValueError("OOF probabilities khaali hain, CV folds check karo.")
    if not 0 < sell_q < buy_q < 1:
        raise ValueError("0 < sell_q < buy_q < 1 hona chahiye.")
    sell_thr, buy_thr = np.quantile(valid, [sell_q, buy_q])
    return float(buy_thr), float(sell_thr)


def generate_signals(proba: np.ndarray, buy_thr: float, sell_thr: float) -> np.ndarray:
    """proba -> +1 (BUY), 0 (HOLD), -1 (SELL). Dead-zone ke andar HOLD."""
    if sell_thr >= buy_thr:
        raise ValueError("sell_thr, buy_thr se chhota hona chahiye.")
    proba = np.asarray(proba)
    signals = np.full(len(proba), HOLD, dtype=int)
    signals[proba >= buy_thr] = BUY
    signals[proba <= sell_thr] = SELL
    return signals


def build_signal_frame(test: pd.DataFrame, proba: np.ndarray, signals: np.ndarray) -> pd.DataFrame:
    """Backtest ke liye clean table. Prices Phase 9 mein alag se aayengi (data leak se bachne ke liye)."""
    return pd.DataFrame(
        {
            "symbol": test["symbol"].to_numpy(),
            "proba": proba,
            "signal": signals,
            "action": pd.Series(signals).map(LABELS).to_numpy(),
        },
        index=test.index,
    )


# ----------------------------------------------------------------------
# 3. DIAGNOSTICS (sirf dekhne ke liye, backtest mein use nahi hota)
# ----------------------------------------------------------------------
def signal_diagnostics(signals: np.ndarray, fut_ret: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Har signal type ke liye: count, share, up-day rate, avg next-day return (%)."""
    df = pd.DataFrame(
        {
            "action": pd.Series(signals).map(LABELS),
            "ret_pct": np.asarray(fut_ret) * 100,
            "up": np.asarray(y),
        }
    )
    out = df.groupby("action").agg(
        count=("up", "size"),
        up_day_rate=("up", "mean"),
        avg_next_day_ret_pct=("ret_pct", "mean"),
    )
    out["share"] = out["count"] / len(df)
    return out.reindex(["BUY", "HOLD", "SELL"])


# ----------------------------------------------------------------------
# 4. MAIN
# ----------------------------------------------------------------------
def main() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    p = argparse.ArgumentParser(description="Generate BUY/HOLD/SELL signals")
    p.add_argument("--features-dir", default=str(PROJECT_ROOT / "data" / "features"))
    p.add_argument("--artifacts-dir", default=str(PROJECT_ROOT / "artifacts"))
    p.add_argument("--signals-dir", default=str(PROJECT_ROOT / "data" / "signals"))
    p.add_argument("--model", default="xgboost", help="logistic_regression | random_forest | xgboost")
    p.add_argument("--buy-q", type=float, default=0.80, help="OOF percentile jiske upar BUY")
    p.add_argument("--sell-q", type=float, default=0.20, help="OOF percentile jiske neeche SELL")
    args = p.parse_args()

    artifacts_dir, signals_dir = Path(args.artifacts_dir), Path(args.signals_dir)
    signals_dir.mkdir(parents=True, exist_ok=True)

    meta = load_metadata(artifacts_dir)
    if args.model not in meta["models"]:
        raise SystemExit(f"Model '{args.model}' nahi mila. Options: {list(meta['models'])}")

    train, test, feature_cols = get_train_test(Path(args.features_dir), meta)
    model = joblib.load(artifacts_dir / f"{args.model}.joblib")

    # 1) Thresholds: sirf TRAIN ke OOF probabilities se
    cv = make_date_splits(train.index.to_numpy(), meta["cv"]["n_splits"], meta["cv"]["gap"])
    oof = get_oof_probabilities(model, train[feature_cols], train["target"], cv)
    buy_thr, sell_thr = compute_thresholds(oof, args.buy_q, args.sell_q)
    logger.info(
        "OOF coverage: %.1f%% of train rows | sell_thr=%.4f (q=%.2f) | buy_thr=%.4f (q=%.2f)",
        100 * (~np.isnan(oof)).mean(), sell_thr, args.sell_q, buy_thr, args.buy_q,
    )

    # 2) TEST period ke signals
    proba = model.predict_proba(test[feature_cols])[:, 1]
    signals = generate_signals(proba, buy_thr, sell_thr)
    frame = build_signal_frame(test, proba, signals)

    out_csv = signals_dir / f"{args.model}_test_signals.csv"
    frame.to_csv(out_csv)
    with open(signals_dir / f"{args.model}_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": args.model,
                "buy_q": args.buy_q,
                "sell_q": args.sell_q,
                "buy_thr": buy_thr,
                "sell_thr": sell_thr,
                "model_trained_at": meta["trained_at"],
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
            f,
            indent=2,
        )

    # 3) Diagnostics
    pd.set_option("display.width", 160)
    print(f"\nTest probability quantiles (5/25/50/75/95%): {np.quantile(proba, [.05, .25, .5, .75, .95]).round(4)}")
    print(f"Thresholds (from TRAIN OOF): SELL <= {sell_thr:.4f} | BUY >= {buy_thr:.4f}")
    print("\n=== SIGNALS ON TEST PERIOD (diagnostics only) ===")
    diag = signal_diagnostics(signals, test["future_return_1d"].to_numpy(), test["target"].to_numpy())
    print(diag.round(4).to_string())
    print(f"\nOverall up-day rate in test: {test['target'].mean():.4f}")
    print(f"Saved -> {out_csv}")


if __name__ == "__main__":
    main()
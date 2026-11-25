"""
feature_engineering.py
Cleaned OHLCV data se technical indicators aur ML target banata hai.

Input : data/processed/<SYMBOL>.csv  ya  .parquet
Output: data/features/<SYMBOL>.csv

Run (project root se):
    python -m smarttrade.features.feature_engineering
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# smarttrade/features/feature_engineering.py -> parents[2] = project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]
DATE_CANDIDATES = ["date", "datetime", "timestamp", "time", "index"]
TRADING_DAYS = 252  # annualization ke liye


# ----------------------------------------------------------------------
# 1. LOADING
# ----------------------------------------------------------------------
def load_clean_data(path: Path) -> pd.DataFrame:
    """CSV/Parquet padho, columns lowercase karo, sorted datetime index lagao."""
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)

    # Parquet mein date aksar index hoti hai, usse normal column bana do
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()

    df.columns = [str(c).strip().lower() for c in df.columns]

    date_col = next((c for c in DATE_CANDIDATES if c in df.columns), None)
    if date_col is None:
        raise ValueError(f"{path.name}: date column nahi mila. Columns: {list(df.columns)}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: ye columns missing hain: {missing}")

    return df[REQUIRED_COLUMNS].astype(float)


# ----------------------------------------------------------------------
# 2. INDICATORS
# ----------------------------------------------------------------------
def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Returns = price mein % change (momentum ka basic measure)."""
    df["ret_1d"] = df["close"].pct_change(1)
    df["ret_5d"] = df["close"].pct_change(5)
    df["ret_10d"] = df["close"].pct_change(10)
    df["log_ret_1d"] = np.log(df["close"] / df["close"].shift(1))
    return df


def add_sma_ema(df: pd.DataFrame, sma_windows=(10, 20, 50), ema_spans=(12, 26, 50)) -> pd.DataFrame:
    """SMA = simple average, EMA = recent prices ko zyada weight. dist_* = scale-free feature."""
    for w in sma_windows:
        df[f"sma_{w}"] = df["close"].rolling(window=w).mean()
        df[f"dist_sma_{w}"] = df["close"] / df[f"sma_{w}"] - 1
    for s in ema_spans:
        df[f"ema_{s}"] = df["close"].ewm(span=s, adjust=False).mean()
    df["dist_ema_12"] = df["close"] / df["ema_12"] - 1
    return df


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """RSI (Wilder smoothing): 0-100, >70 overbought, <30 oversold."""
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    df[f"rsi_{period}"] = 100 - (100 / (1 + rs))
    return df


def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD = EMA(fast) - EMA(slow). Histogram = MACD - signal. _pct versions price-normalized."""
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    df["macd"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd"].ewm(span=signal, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["macd_pct"] = df["macd"] / df["close"] * 100
    df["macd_hist_pct"] = df["macd_hist"] / df["close"] * 100
    return df


def add_bollinger(df: pd.DataFrame, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    """bb_width = volatility, bb_pct = price band ke andar kahan hai (0=lower, 1=upper)."""
    mid = df["close"].rolling(window).mean()
    std = df["close"].rolling(window).std()
    df["bb_mid"] = mid
    df["bb_upper"] = mid + num_std * std
    df["bb_lower"] = mid - num_std * std
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / mid
    df["bb_pct"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])
    return df


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """ATR = True Range ka Wilder average. Phase 10 mein stop-loss/position sizing ke liye."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df[f"atr_{period}"] = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    df["atr_pct"] = df[f"atr_{period}"] / df["close"]
    return df


def add_volatility(df: pd.DataFrame, bars_per_year: int = TRADING_DAYS) -> pd.DataFrame:
    """Log returns ka rolling std. vol_20d_ann ko sqrt(bars_per_year) se annualize kiya."""
    df["vol_10d"] = df["log_ret_1d"].rolling(10).std()
    df["vol_20d"] = df["log_ret_1d"].rolling(20).std()
    df["vol_20d_ann"] = df["vol_20d"] * np.sqrt(bars_per_year)
    return df


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aaj ka volume apne 20-din average se kitna zyada/kam."""
    df["vol_ratio_20"] = df["volume"] / df["volume"].rolling(20).mean()
    df["vol_change_1d"] = df["volume"].pct_change(1)
    return df


# ----------------------------------------------------------------------
# 3. TARGET
# ----------------------------------------------------------------------
def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    target = 1 agar kal ka close aaj se zyada, warna 0.
    shift(-1) FUTURE laata hai, isliye ye poore project mein SIRF yahin allowed hai.
    Last row ka target NaN rehta hai (train.py mein hata denge).
    """
    df["future_return_1d"] = df["close"].shift(-1) / df["close"] - 1
    df["target"] = (df["future_return_1d"] > 0).astype(float).where(df["future_return_1d"].notna())
    return df


# ----------------------------------------------------------------------
# 4. PIPELINE
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# 4. PIPELINE
# ----------------------------------------------------------------------
# Ek saal mein kitne bars: daily = 252, 15-min = 252 din * 25 bars (9:15 se 15:30)
BARS_PER_YEAR = {"1D": 252, "15m": 252 * 25}


def build_features(
    df: pd.DataFrame, add_label: bool = True, bars_per_year: int = TRADING_DAYS
) -> pd.DataFrame:
    """Saare indicators ek ke baad ek lagao."""
    df = df.copy().sort_index()
    df = add_returns(df)
    df = add_sma_ema(df)
    df = add_rsi(df)
    df = add_macd(df)
    df = add_bollinger(df)
    df = add_atr(df)
    df = add_volatility(df, bars_per_year=bars_per_year)
    df = add_volume_features(df)
    if add_label:
        df = add_target(df)

    df = df.replace([np.inf, -np.inf], np.nan)

    # Warm-up rows hatao (jahan indicator window poori nahi hui)
    feature_cols = [c for c in df.columns if c not in ("future_return_1d", "target")]
    before = len(df)
    df = df.dropna(subset=feature_cols)
    logger.info("Warm-up NaN rows hataye: %d | final rows: %d", before - len(df), len(df))
    return df


# Raw price-level columns (non-stationary): model ko ye nahi dena
_PRICE_LEVEL = {"bb_mid", "bb_upper", "bb_lower", "macd", "macd_signal", "macd_hist", "atr_14"}
_NON_FEATURE = {"open", "high", "low", "close", "volume", "future_return_1d", "target"}
_REDUNDANT = {"log_ret_1d", "vol_20d_ann"}  # ret_1d / vol_20d ke near-duplicates


def get_model_features(df: pd.DataFrame) -> list[str]:
    """ML ke liye safe (scale-free) feature columns. Phase 6 ka train.py isko import karega."""
    cols = []
    for c in df.columns:
        if c in _NON_FEATURE or c in _PRICE_LEVEL or c in _REDUNDANT:
            continue
        if c.startswith(("sma_", "ema_")):
            continue
        cols.append(c)
    return cols


def find_input_files(input_dir: Path, timeframe: str) -> list[Path]:
    """
    Structure: <input_dir>/<SYMBOL>/<timeframe>.parquet (ya .csv)
    Example : data/processed/NSE_TCS-EQ/1D.parquet
    """
    files = []
    for ext in (".parquet", ".csv"):
        files.extend(input_dir.glob(f"*/{timeframe}{ext}"))
    return sorted(files)


def process_file(path: Path, output_dir: Path, timeframe: str) -> None:
    symbol = path.parent.name  # folder ka naam = stock symbol
    logger.info("Processing %s [%s]", symbol, timeframe)

    df = load_clean_data(path)
    features = build_features(df, bars_per_year=BARS_PER_YEAR.get(timeframe, TRADING_DAYS))

    out_dir = output_dir / symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{timeframe}.csv"
    features.to_csv(out_path)
    logger.info("Saved -> %s (shape=%s)", out_path, features.shape)


def main() -> None:
    # Agar tumhare logger.py ne pehle se logging configure ki hai toh ye skip ho jayega
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    parser = argparse.ArgumentParser(description="Feature engineering pipeline")
    parser.add_argument("--input-dir", default=str(PROJECT_ROOT / "data" / "processed"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "data" / "features"))
    parser.add_argument("--timeframe", default="1D", help="1D (default) ya 15m")
    args = parser.parse_args()

    input_dir, output_dir = Path(args.input_dir), Path(args.output_dir)
    files = find_input_files(input_dir, args.timeframe)
    if not files:
        logger.error("%s mein '*/%s.parquet|csv' pattern ki koi file nahi mili", input_dir, args.timeframe)
        return

    ok, failed = 0, []
    for f in files:
        try:
            process_file(f, output_dir, args.timeframe)
            ok += 1
        except Exception as exc:  # ek stock fail ho toh baaki chalte rahein
            logger.exception("FAILED %s: %s", f.parent.name, exc)
            failed.append(f.parent.name)

    logger.info("Done. Success=%d Failed=%d %s", ok, len(failed), failed)


if __name__ == "__main__":
    main()
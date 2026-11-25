"""Clean raw FYERS candles and save them to data/processed/ as Parquet.

Usage (from project root):
    python -m smarttrade.data.clean_data
    python -m smarttrade.data.clean_data --symbols NSE:SBIN-EQ --timeframes D
    python -m smarttrade.data.clean_data --csv      # also write CSV copies for eyeballing
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from smarttrade.config import load_settings
from smarttrade.data.download_data import raw_path, timeframe_label
from smarttrade.logger import get_logger

log = get_logger(__name__)

IST = "Asia/Kolkata"
PRICE_COLS = ["open", "high", "low", "close"]
NUMERIC_COLS = PRICE_COLS + ["volume"]
COLUMNS = ["datetime"] + NUMERIC_COLS

OPEN_MIN = 9 * 60 + 15      # 09:15
CLOSE_MIN = 15 * 60 + 30    # 15:30 (a bar must START before this)
SESSION_MINUTES = CLOSE_MIN - OPEN_MIN  # 375

# An outlier needs BOTH: a big move AND a big robust z-score.
MIN_ABS_RETURN = {"daily": 0.10, "intraday": 0.03}
ROBUST_Z_THRESHOLD = 8.0


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def is_daily(resolution: str) -> bool:
    return resolution in {"D", "W", "M"}


def bars_expected(resolution: str) -> int | None:
    """Bars in a full 09:15-15:30 session (None for daily+)."""
    if is_daily(resolution):
        return None
    return -(-SESSION_MINUTES // int(resolution))  # ceiling division


def processed_path(symbol: str, resolution: str) -> Path:
    folder = symbol.replace(":", "_")
    return load_settings().processed_dir / folder / f"{timeframe_label(resolution)}.parquet"


def load_raw(path: Path) -> pd.DataFrame:
    """Read a raw CSV; times become naive IST wall-clock (NSE has a single timezone)."""
    df = pd.read_csv(path)
    dt = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(IST)
    df["datetime"] = dt.dt.tz_localize(None)
    return df


# --------------------------------------------------------------------------
# Core cleaning (pure function: no file I/O, easy to test)
# --------------------------------------------------------------------------
def clean_frame(df: pd.DataFrame, resolution: str) -> tuple[pd.DataFrame, dict]:
    """Input: columns datetime (tz-naive IST), open, high, low, close, volume."""
    stats: dict = {"rows_in": int(len(df)), "outside_session_dates": []}
    df = df.copy()

    # 1) types
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

    # 2) missing values: no price -> drop (never invent prices); no volume -> 0
    bad_dt = df["datetime"].isna()
    bad_price = df[PRICE_COLS].isna().any(axis=1)
    stats["dropped_bad_datetime"] = int(bad_dt.sum())
    stats["dropped_missing_price"] = int((bad_price & ~bad_dt).sum())
    df = df.loc[~(bad_dt | bad_price)].copy()
    stats["volume_nan_filled"] = int(df["volume"].isna().sum())
    df["volume"] = df["volume"].fillna(0)

    # 3) datetime processing
    # Weekend sessions (e.g. Budget day) can be real, so count them, don't drop them.
    stats["weekend_rows_kept"] = int((df["datetime"].dt.day_of_week >= 5).sum())
    if is_daily(resolution):
        df["datetime"] = df["datetime"].dt.normalize()   # 05:30 -> 00:00
        stats["dropped_outside_session"] = 0
    else:
        minute_of_day = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
        outside = (minute_of_day < OPEN_MIN) | (minute_of_day >= CLOSE_MIN)
        stats["dropped_outside_session"] = int(outside.sum())
        stats["outside_session_dates"] = sorted(
            {str(d) for d in df.loc[outside, "datetime"].dt.date}
        )[:10]
        df = df.loc[~outside].copy()

    # 4) duplicates (latest download wins)
    n_before = len(df)
    df = df.drop_duplicates(subset="datetime", keep="last")
    stats["dropped_duplicates"] = n_before - len(df)

    # 5) OHLC sanity
    bad_ohlc = (
        (df[PRICE_COLS] <= 0).any(axis=1)
        | (df["high"] < df["low"])
        | (df["open"] > df["high"]) | (df["open"] < df["low"])
        | (df["close"] > df["high"]) | (df["close"] < df["low"])
        | (df["volume"] < 0)
    )
    stats["dropped_invalid_ohlc"] = int(bad_ohlc.sum())
    df = df.loc[~bad_ohlc]

    df = df.sort_values("datetime").reset_index(drop=True)
    stats["rows_out"] = int(len(df))
    return df[COLUMNS], stats


# --------------------------------------------------------------------------
# Analysis helpers (flag and report, never silently change data)
# --------------------------------------------------------------------------
def find_return_outliers(df: pd.DataFrame, resolution: str, top: int = 10) -> tuple[int, list[dict]]:
    """Flag bars whose log-return is huge in absolute terms AND vs the series' own noise (MAD)."""
    min_abs = MIN_ABS_RETURN["daily" if is_daily(resolution) else "intraday"]
    ret = np.log(df["close"]).diff()
    median = ret.median()
    mad = (ret - median).abs().median()
    if mad == 0 or np.isnan(mad):
        return 0, []
    robust_z = (ret - median) / (1.4826 * mad)
    flagged = (ret.abs() > min_abs) & (robust_z.abs() > ROBUST_Z_THRESHOLD)

    out = df.loc[flagged, ["datetime", "close"]].copy()
    out["log_return"] = ret[flagged]
    out = out.loc[out["log_return"].abs().sort_values(ascending=False).index].head(top)
    rows = [
        {"datetime": str(r.datetime), "close": float(r.close),
         "return_pct": round(float(np.expm1(r.log_return)) * 100, 2)}
        for r in out.itertuples()
    ]
    return int(flagged.sum()), rows


def short_days(df: pd.DataFrame, resolution: str) -> list[dict]:
    """Intraday days with fewer bars than a full session."""
    expected = bars_expected(resolution)
    if expected is None:
        return []
    counts = df.groupby(df["datetime"].dt.date).size()
    short = counts[counts < expected]
    return [{"date": str(d), "bars": int(n)} for d, n in short.items()]


def trading_calendar(dates_by_symbol: dict[str, set]) -> set:
    """A date is a trading session if MORE than half of the symbols have data for it."""
    n = len(dates_by_symbol)
    counts = Counter(d for ds in dates_by_symbol.values() for d in ds)
    return {d for d, c in counts.items() if c > n / 2}


def weekday_holidays(calendar: set) -> list[date]:
    """Weekdays inside the calendar's span that nobody traded = market holidays."""
    if not calendar:
        return []
    return [d.date() for d in pd.bdate_range(min(calendar), max(calendar)) if d.date() not in calendar]


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def run(symbols: list[str], resolutions: list[str], write_csv: bool = False) -> dict:
    report: dict = {"generated_at": datetime.now().isoformat(timespec="seconds"),
                    "series": {}, "calendar": {}}
    for res in resolutions:
        cleaned: dict[str, pd.DataFrame] = {}
        for symbol in symbols:
            path = raw_path(symbol, res)
            if not path.exists():
                log.warning("Raw file missing, skipping: %s", path)
                continue
            df, stats = clean_frame(load_raw(path), res)
            n_out, top = find_return_outliers(df, res)
            stats.update(
                outlier_count=n_out, top_outliers=top, short_days=short_days(df, res),
                first=str(df["datetime"].min()), last=str(df["datetime"].max()),
            )
            out = processed_path(symbol, res)
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(out, index=False)
            if write_csv:
                df.to_csv(out.with_suffix(".csv"), index=False)
            cleaned[symbol] = df
            report["series"][f"{symbol}|{res}"] = stats
            log.info("%s [%s]: %d -> %d rows", symbol, res, stats["rows_in"], stats["rows_out"])

        if cleaned:
            dates = {sym: set(d.dt.date) for sym, d in ((s, f["datetime"]) for s, f in cleaned.items())}
            calendar = trading_calendar(dates)
            holidays = weekday_holidays(calendar)
            for sym, ds in dates.items():
                missing = sorted(calendar - ds)
                report["series"][f"{sym}|{res}"]["missing_sessions"] = [str(d) for d in missing]
                if missing:
                    log.warning("%s [%s] missing %d session(s) others have", sym, res, len(missing))
            report["calendar"][res] = {
                "sessions": len(calendar),
                "weekday_holidays_detected": len(holidays),
                "holiday_dates": [str(d) for d in holidays],
            }
    return report


def print_summary(report: dict) -> None:
    print("\nSERIES                      IN -> OUT    dropped  outliers  missing  short_days")
    for key, st in report["series"].items():
        dropped = sum(st[k] for k in (
            "dropped_bad_datetime", "dropped_missing_price", "dropped_outside_session",
            "dropped_duplicates", "dropped_invalid_ohlc"))
        print(f"{key:<26} {st['rows_in']:>6} -> {st['rows_out']:<6} {dropped:>6} {st['outlier_count']:>9} "
              f"{len(st.get('missing_sessions', [])):>8} {len(st['short_days']):>10}")
    for res, c in report["calendar"].items():
        print(f"calendar[{res}]: {c['sessions']} sessions, {c['weekday_holidays_detected']} weekday holidays detected")

def main(argv: list[str] | None = None) -> int:
    s = load_settings()
    parser = argparse.ArgumentParser(description="Clean raw FYERS candles")
    parser.add_argument("--symbols", nargs="+", default=s.symbols)
    parser.add_argument("--timeframes", nargs="+", default=s.timeframes)
    parser.add_argument("--csv", action="store_true", help="also write CSV copies")
    args = parser.parse_args(argv)

    report = run(args.symbols, args.timeframes, write_csv=args.csv)
    (s.reports_dir / "cleaning_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")
    print_summary(report)
    log.info("Report saved to reports/cleaning_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
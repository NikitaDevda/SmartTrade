"""Download historical OHLCV candles from FYERS into data/raw/.

Usage (from project root, with a valid token):
    python -m smarttrade.data.download_data --dry-run
    python -m smarttrade.data.download_data
    python -m smarttrade.data.download_data --symbols NSE:SBIN-EQ --timeframes D
    python -m smarttrade.data.download_data --full      # re-fetch full range and merge
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from smarttrade.config import load_settings
from smarttrade.data.fyers_client import FyersAuthError, get_fyers_client
from smarttrade.logger import get_logger

log = get_logger(__name__)

IST = "Asia/Kolkata"
RAW_COLS = ["timestamp", "open", "high", "low", "close", "volume"]
COLUMNS = ["datetime", "open", "high", "low", "close", "volume"]

# Standard plan data limit is 50 calls/min -> 1.3s gap keeps us under it.
MIN_CALL_INTERVAL_SEC = 1.3
MAX_RETRIES = 4
# FYERS allows 100 (intraday) / 366 (daily+) days per request; we keep a margin.
MAX_DAYS_INTRADAY = 95
MAX_DAYS_DAILY = 360


class FyersDataError(RuntimeError):
    """A history request failed in a way retrying will not fix."""


# --------------------------------------------------------------------------
# Small pure helpers (easy to unit-test, no network)
# --------------------------------------------------------------------------
def max_days_per_request(resolution: str) -> int:
    return MAX_DAYS_DAILY if resolution in {"D", "W", "M"} else MAX_DAYS_INTRADAY


def timeframe_label(resolution: str) -> str:
    """'D' -> '1D', '15' -> '15m' (used in file names)."""
    return f"1{resolution}" if resolution in {"D", "W", "M"} else f"{resolution}m"


def raw_path(symbol: str, resolution: str) -> Path:
    folder = symbol.replace(":", "_")  # NSE:SBIN-EQ -> NSE_SBIN-EQ
    return load_settings().raw_dir / folder / f"{timeframe_label(resolution)}.csv"


def build_chunks(start: date, end: date, max_days: int) -> list[tuple[date, date]]:
    """Split [start, end] (inclusive) into consecutive windows of <= max_days."""
    chunks: list[tuple[date, date]] = []
    current = start
    while current <= end:
        chunk_end = min(current + timedelta(days=max_days - 1), end)
        chunks.append((current, chunk_end))
        current = chunk_end + timedelta(days=1)
    return chunks


def resolve_end(end_str: str) -> date:
    return date.today() if end_str.strip().lower() == "today" else date.fromisoformat(end_str)


def candles_to_frame(candles: list[list]) -> pd.DataFrame:
    """FYERS candles [[epoch, o, h, l, c, v, ...], ...] -> tidy DataFrame in IST."""
    if not candles:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame([c[:6] for c in candles], columns=RAW_COLS)
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.tz_convert(IST)
    return df[COLUMNS]


def merge_frames(old: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Combine old + new; on duplicate timestamps the newest download wins."""
    if old is None or old.empty:
        combined = new
    else:
        combined = pd.concat([old, new], ignore_index=True)
    combined = combined.drop_duplicates(subset="datetime", keep="last")
    return combined.sort_values("datetime").reset_index(drop=True)


def sanity_report(df: pd.DataFrame) -> dict:
    """Cheap checks only. Deep cleaning happens in Phase 4."""
    return {
        "rows": int(len(df)),
        "first": str(df["datetime"].min()) if len(df) else None,
        "last": str(df["datetime"].max()) if len(df) else None,
        "null_cells": int(df.isna().sum().sum()),
        "high_below_low": int((df["high"] < df["low"]).sum()),
        "non_positive_price": int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum()),
    }


def load_existing(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(IST)
    return df


# --------------------------------------------------------------------------
# Rate limiting + one API request with retry
# --------------------------------------------------------------------------
class RateLimiter:
    """Guarantees a minimum gap between consecutive API calls."""

    def __init__(self, min_interval: float) -> None:
        self.min_interval = min_interval
        self._last = 0.0

    def wait(self) -> None:
        elapsed = time.monotonic() - self._last
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last = time.monotonic()


def fetch_chunk(fyers, limiter: RateLimiter, symbol: str, resolution: str,
                start: date, end: date) -> list[list]:
    """Fetch one date window. Returns candles ([] for no_data)."""
    payload = {
        "symbol": symbol,
        "resolution": resolution,
        "date_format": "1",              # we pass yyyy-mm-dd strings
        "range_from": start.isoformat(),
        "range_to": end.isoformat(),
        "cont_flag": "1",
    }
    for attempt in range(1, MAX_RETRIES + 1):
        limiter.wait()
        try:
            resp = fyers.history(data=payload)
        except Exception as exc:  # network hiccup etc.
            log.warning("%s %s: request raised %s (attempt %d)", symbol, resolution, exc, attempt)
            resp = None

        if isinstance(resp, dict):
            status = resp.get("s")
            if status == "ok":
                return resp.get("candles", [])
            if status == "no_data":
                return []
            code = resp.get("code")
            message = str(resp.get("message", ""))
            retryable = code == 429 or "limit" in message.lower()
            if not retryable:
                raise FyersDataError(
                    f"{symbol} [{resolution}] {start}..{end}: code={code} message={message}"
                )
            log.warning("Rate limited (attempt %d): %s", attempt, message)

        time.sleep(5 * 2 ** (attempt - 1))  # 5s, 10s, 20s, 40s

    raise FyersDataError(f"{symbol} [{resolution}] {start}..{end}: failed after {MAX_RETRIES} retries")

# ------------------
def fetch_partial_chunk(fyers, limiter: RateLimiter, symbol: str, resolution: str,
                        start: date, end: date) -> list[list]:
    """[start, end] was rejected because `start` is older than the plan's history limit.

    Binary-search the earliest start date the API accepts (about 7 calls for a
    95-day window), then return the candles from there to `end`.
    """
    lo, hi = 0, (end - start).days       # day offsets; offset 0 is known-bad, `hi` assumed good
    best: list[list] | None = None
    while lo < hi:
        mid = (lo + hi) // 2
        try:
            best = fetch_chunk(fyers, limiter, symbol, resolution, start + timedelta(days=mid), end)
            hi = mid                      # accepted: try an even earlier start
        except FyersDataError:
            lo = mid + 1                  # still too old
    if best is None:                      # never accepted: try the last day on its own
        try:
            best = fetch_chunk(fyers, limiter, symbol, resolution, start + timedelta(days=hi), end)
        except FyersDataError:
            return []
    return best
# --------------------------------------------------------------------------
# Download one (symbol, timeframe)
# --------------------------------------------------------------------------
def download_one(fyers, limiter: RateLimiter, symbol: str, resolution: str, full: bool = False) -> dict:
    s = load_settings()
    path = raw_path(symbol, resolution)
    existing = load_existing(path)

    start = date.fromisoformat(s.start_dates.get(resolution, s.start_date))
    incremental = existing is not None and not existing.empty and not full
    if incremental:
        start = max(start, existing["datetime"].max().date())  # re-fetch last day (may have been partial)
    end = resolve_end(s.end_date)

    chunks = build_chunks(start, end, max_days_per_request(resolution))
    # Hitting an availability limit is only safe to accept at the OLD end of a
    # fresh/full download. In incremental mode it would leave a permanent gap.
    boundary_ok = not incremental

    frames: list[pd.DataFrame] = []
    for c_start, c_end in reversed(chunks):  # newest -> oldest
        try:
            candles = fetch_chunk(fyers, limiter, symbol, resolution, c_start, c_end)
        except FyersDataError as exc:
            if frames and boundary_ok:
                log.warning("History limit hit for %s [%s] (%s). Searching earliest valid date...",
                            symbol, resolution, exc)
                partial = fetch_partial_chunk(fyers, limiter, symbol, resolution, c_start, c_end)
                if partial:
                    frames.append(candles_to_frame(partial))
                break
            raise
        log.info("%s [%s] %s..%s -> %d candles", symbol, resolution, c_start, c_end, len(candles))
        if not candles and frames and boundary_ok:
            log.info("Empty window after data: start of available history reached.")
            break
        if candles:
            frames.append(candles_to_frame(candles))

    if frames:
        merged = merge_frames(existing, pd.concat(frames, ignore_index=True))
        path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(path, index=False)
    else:
        merged = existing if existing is not None else pd.DataFrame(columns=COLUMNS)
        log.warning("%s [%s]: no data returned", symbol, resolution)

    report = sanity_report(merged)
    if report["null_cells"] or report["high_below_low"] or report["non_positive_price"]:
        log.warning("%s [%s] sanity issues: %s", symbol, resolution, report)
    return {"symbol": symbol, "resolution": resolution, "file": str(path.name),
            "fetched_at": datetime.now().isoformat(timespec="seconds"), **report}


def update_fetch_log(entry: dict) -> None:
    log_path = load_settings().raw_dir / "fetch_log.json"
    data = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
    data[f"{entry['symbol']}|{entry['resolution']}"] = entry
    log_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def print_plan(symbols: list[str], timeframes: list[str]) -> None:
    s = load_settings()
    end = resolve_end(s.end_date)
    total = 0
    for res in timeframes:
        start = date.fromisoformat(s.start_dates.get(res, s.start_date))
        n = len(build_chunks(start, end, max_days_per_request(res)))
        total += n * len(symbols)
        print(f"  timeframe {res:>3}: {start} -> {end}  = {n} request(s) per symbol")
    print(f"\nSymbols: {len(symbols)} | worst-case requests: {total} "
          f"| ~{total * MIN_CALL_INTERVAL_SEC / 60:.1f} min at the safe call rate")


def main(argv: list[str] | None = None) -> int:
    s = load_settings()
    parser = argparse.ArgumentParser(description="Download FYERS historical candles")
    parser.add_argument("--symbols", nargs="+", default=s.symbols)
    parser.add_argument("--timeframes", nargs="+", default=s.timeframes)
    parser.add_argument("--full", action="store_true", help="re-fetch the whole configured range")
    parser.add_argument("--dry-run", action="store_true", help="show the plan, make no API calls")
    args = parser.parse_args(argv)

    if args.dry_run:
        print_plan(args.symbols, args.timeframes)
        return 0

    try:
        fyers = get_fyers_client()
    except FyersAuthError as exc:
        log.error("%s", exc)
        return 1

    limiter = RateLimiter(MIN_CALL_INTERVAL_SEC)
    failures: list[str] = []
    for symbol in args.symbols:
        for res in args.timeframes:
            try:
                entry = download_one(fyers, limiter, symbol, res, full=args.full)
                update_fetch_log(entry)
                log.info("DONE %s [%s]: %d rows (%s -> %s)", symbol, res,
                         entry["rows"], entry["first"], entry["last"])
            except FyersDataError as exc:
                log.error("FAILED: %s", exc)
                failures.append(f"{symbol}|{res}")

    if failures:
        log.error("Failures: %s", ", ".join(failures))
        return 1
    log.info("All downloads finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
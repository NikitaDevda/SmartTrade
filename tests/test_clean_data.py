from datetime import date

import numpy as np
import pandas as pd
import pytest

from smarttrade.data.clean_data import (
    bars_expected, clean_frame, find_return_outliers,
    short_days, trading_calendar, weekday_holidays,
)

COLS = ["datetime", "open", "high", "low", "close", "volume"]


def make_df(rows):
    return pd.DataFrame(rows, columns=COLS)


def test_daily_datetime_is_normalized_to_midnight():
    df = make_df([["2026-11-25 05:30:00", 100, 110, 95, 105, 1000]])
    out, _ = clean_frame(df, "D")
    assert out["datetime"].iloc[0] == pd.Timestamp("2026-11-25")


def test_duplicates_removed_keep_last():
    df = make_df([
        ["2026-11-24 05:30:00", 100, 110, 95, 105, 1000],
        ["2026-11-24 05:30:00", 100, 110, 95, 106, 1000],
    ])
    out, stats = clean_frame(df, "D")
    assert len(out) == 1 and out["close"].iloc[0] == 106
    assert stats["dropped_duplicates"] == 1


def test_missing_price_dropped_and_missing_volume_zeroed():
    df = make_df([
        ["2026-11-23 05:30:00", 100, 110, 95, np.nan, 1000],
        ["2026-11-24 05:30:00", 100, 110, 95, 105, np.nan],
    ])
    out, stats = clean_frame(df, "D")
    assert len(out) == 1 and out["volume"].iloc[0] == 0
    assert stats["dropped_missing_price"] == 1 and stats["volume_nan_filled"] == 1


def test_invalid_ohlc_rows_are_dropped():
    df = make_df([
        ["2026-11-20 05:30:00", 100, 90, 95, 92, 10],     # high < low
        ["2026-11-23 05:30:00", 100, 110, 95, 120, 10],   # close > high
        ["2026-11-24 05:30:00", 0, 110, 95, 100, 10],     # non-positive price
        ["2026-11-25 05:30:00", 100, 110, 95, 105, 10],   # valid
    ])
    out, stats = clean_frame(df, "D")
    assert len(out) == 1 and stats["dropped_invalid_ohlc"] == 3


def test_intraday_bars_outside_session_are_dropped():
    df = make_df([
        ["2026-11-24 09:00:00", 100, 110, 95, 105, 10],   # before open
        ["2026-11-24 09:15:00", 100, 110, 95, 105, 10],
        ["2026-11-24 15:15:00", 100, 110, 95, 105, 10],
        ["2026-11-24 15:30:00", 100, 110, 95, 105, 10],   # starts at close
    ])
    out, stats = clean_frame(df, "15")
    assert len(out) == 2
    assert stats["dropped_outside_session"] == 2
    assert stats["outside_session_dates"] == ["2026-11-24"]


def test_weekend_rows_are_kept_but_counted():
    df = make_df([["2026-11-21 09:15:00", 100, 110, 95, 105, 10]])  # a Saturday
    out, stats = clean_frame(df, "15")
    assert len(out) == 1 and stats["weekend_rows_kept"] == 1


def test_trading_calendar_uses_majority_and_finds_holidays():
    mon, tue, wed = date(2026, 11, 23), date(2026, 11, 24), date(2026, 11, 25)
    cal = trading_calendar({"A": {mon, wed}, "B": {mon, wed}, "C": {mon, wed, tue}})
    assert cal == {mon, wed}
    assert weekday_holidays(cal) == [tue]


def test_short_days_flags_incomplete_sessions():
    full = pd.date_range("2026-11-23 09:15", periods=25, freq="15min")
    short = pd.date_range("2026-11-24 09:15", periods=5, freq="15min")
    df = pd.DataFrame({"datetime": full.append(short)})
    assert short_days(df, "15") == [{"date": "2026-11-24", "bars": 5}]


def _random_walk(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))


def test_split_like_drop_is_flagged_as_outlier():
    close = _random_walk()
    close[150:] = close[150:] * 0.5
    df = pd.DataFrame({"datetime": pd.bdate_range("2025-01-01", periods=300), "close": close})
    n, top = find_return_outliers(df, "D")
    assert n == 1
    assert top[0]["return_pct"] == pytest.approx(-50, abs=3)


def test_calm_series_has_no_outliers():
    df = pd.DataFrame({"datetime": pd.bdate_range("2025-01-01", periods=300), "close": _random_walk()})
    assert find_return_outliers(df, "D") == (0, [])


def test_bars_expected():
    assert bars_expected("15") == 25
    assert bars_expected("D") is None
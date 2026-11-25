from datetime import date

import pytest

from smarttrade.data import download_data as dd
from smarttrade.data.download_data import (
    FyersDataError, RateLimiter, build_chunks, candles_to_frame,
    fetch_chunk, fetch_partial_chunk, merge_frames, timeframe_label,
)


# ---------- build_chunks ----------
def test_chunks_cover_range_without_gaps_or_overlap():
    start, end = date(2026, 1, 1), date(2026, 12, 31)
    chunks = build_chunks(start, end, 95)
    assert chunks[0][0] == start and chunks[-1][1] == end
    for (a_start, a_end), (b_start, _) in zip(chunks, chunks[1:]):
        assert (b_start - a_end).days == 1
    assert all((e - s).days + 1 <= 95 for s, e in chunks)


def test_single_day_chunk():
    assert build_chunks(date(2026, 5, 5), date(2026, 5, 5), 95) == [(date(2026, 5, 5), date(2026, 5, 5))]


def test_start_after_end_gives_no_chunks():
    assert build_chunks(date(2026, 5, 6), date(2026, 5, 5), 95) == []


# ---------- labels ----------
def test_timeframe_labels():
    assert timeframe_label("D") == "1D"
    assert timeframe_label("15") == "15m"


# ---------- candles_to_frame / merge ----------
def test_epoch_is_converted_to_ist():
    # 2026-11-25 03:45:00 UTC == 09:15 IST
    df = candles_to_frame([[1795578300, 100, 110, 95, 105, 5000]])
    assert df["datetime"].iloc[0].strftime("%H:%M") == "09:15"
    assert str(df["datetime"].dt.tz) == "Asia/Kolkata"


def test_extra_columns_are_ignored_and_empty_is_safe():
    df = candles_to_frame([[1795578300, 1, 2, 0.5, 1.5, 10, 999]])
    assert list(df.columns) == ["datetime", "open", "high", "low", "close", "volume"]
    assert candles_to_frame([]).empty


def test_merge_removes_duplicates_and_keeps_newest():
    old = candles_to_frame([[1795578300, 1, 2, 0.5, 1.5, 10], [1795579200, 1, 2, 0.5, 1.6, 10]])
    new = candles_to_frame([[1795579200, 1, 2, 0.5, 9.9, 10], [1795580100, 1, 2, 0.5, 1.7, 10]])
    merged = merge_frames(old, new)
    assert len(merged) == 3
    assert merged["datetime"].is_monotonic_increasing
    assert merged.loc[1, "close"] == 9.9


# ---------- fetch_chunk with a fake client ----------
class FakeFyers:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def history(self, data):
        self.calls += 1
        return self.responses.pop(0)


@pytest.fixture(autouse=True)
def no_real_sleep(monkeypatch):
    monkeypatch.setattr(dd.time, "sleep", lambda _s: None)


D1, D2 = date(2026, 1, 1), date(2026, 1, 31)


def test_fetch_chunk_ok():
    fake = FakeFyers([{"s": "ok", "candles": [[1, 1, 1, 1, 1, 1]]}])
    assert fetch_chunk(fake, RateLimiter(0), "NSE:X-EQ", "D", D1, D2) == [[1, 1, 1, 1, 1, 1]]


def test_fetch_chunk_no_data_is_empty_not_error():
    fake = FakeFyers([{"s": "no_data", "candles": []}])
    assert fetch_chunk(fake, RateLimiter(0), "NSE:X-EQ", "D", D1, D2) == []


def test_fetch_chunk_non_retryable_error_raises_immediately():
    fake = FakeFyers([{"s": "error", "code": -300, "message": "Invalid symbol provided"}])
    with pytest.raises(FyersDataError):
        fetch_chunk(fake, RateLimiter(0), "NSE:BAD", "D", D1, D2)
    assert fake.calls == 1


def test_fetch_chunk_retries_on_rate_limit_then_succeeds():
    fake = FakeFyers([
        {"s": "error", "code": 429, "message": "rate limit exceeded"},
        {"s": "ok", "candles": [[1, 1, 1, 1, 1, 1]]},
    ])
    assert len(fetch_chunk(fake, RateLimiter(0), "NSE:X-EQ", "D", D1, D2)) == 1
    assert fake.calls == 2

class LimitFyers:
    """Rejects any request whose range_from is before `limit` (like a plan's history limit)."""

    def __init__(self, limit: date):
        self.limit = limit.isoformat()
        self.accepted_from: list[str] = []

    def history(self, data):
        if data["range_from"] < self.limit:
            return {"s": "error", "code": -50, "message": "Invalid input"}
        self.accepted_from.append(data["range_from"])
        return {"s": "ok", "candles": [[1, 1, 1, 1, 1, 1]]}


def test_partial_chunk_finds_earliest_valid_start():
    fake = LimitFyers(date(2026, 1, 20))
    candles = fetch_partial_chunk(fake, RateLimiter(0), "NSE:X-EQ", "15", date(2026, 1, 1), date(2026, 1, 31))
    assert candles
    assert min(fake.accepted_from) == "2026-01-20"


def test_partial_chunk_returns_empty_when_nothing_is_valid():
    fake = LimitFyers(date(2026, 3, 1))
    assert fetch_partial_chunk(fake, RateLimiter(0), "NSE:X-EQ", "15", date(2026, 1, 1), date(2026, 1, 31)) == []
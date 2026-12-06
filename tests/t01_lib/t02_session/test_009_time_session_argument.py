"""
``time()`` and ``time_close()`` with a session argument.

Covers gating and hourly buckets in the exchange timezone or in the ``timezone`` argument,
the day digits, an overnight session, the symbol's own session for an empty or non-numeric
string, and hours past 24.

Every expected value is a TradingView measurement; the comment above each block names the
probe's symbol, chart and bar. The installed session templates are the ones the
TradingView provider builds for the measured CAPITALCOM symbols, all in America/New_York.
"""
from datetime import datetime, time as dt_time
from zoneinfo import ZoneInfo

import pynecore.lib as lib
from pynecore.lib import syminfo, time, time_close, na
from pynecore.core.syminfo import SymInfoInterval, SymInfoSession

__test_helper_NY = ZoneInfo("America/New_York")
__test_helper_UTC = ZoneInfo("UTC")


def __test_helper_bar(monkeypatch, period: str, bar_ms: int, sym_type: str,
                      session_days: tuple[int, ...], start: dt_time, end: dt_time) -> None:
    """Install the state the script runner sets for one chart bar of a New York symbol"""
    monkeypatch.setattr(lib, "_script_timeframe", None)
    monkeypatch.setattr(lib, "_main_timeframe", None)
    monkeypatch.setattr(lib, "_time", bar_ms)
    monkeypatch.setattr(lib, "_datetime", datetime.fromtimestamp(bar_ms / 1000, __test_helper_NY))
    # The multi-period grid tracker is fed by the runner; without data it resolves arithmetically
    monkeypatch.setattr(lib, "_dg_mode", "")
    monkeypatch.setattr(lib, "_dg_tz", __test_helper_NY)
    monkeypatch.setattr(lib, "_dg_day", None)
    monkeypatch.setattr(syminfo, "period", period)
    monkeypatch.setattr(syminfo, "type", sym_type)
    monkeypatch.setattr(syminfo, "timezone", "America/New_York")
    monkeypatch.setattr(syminfo, "session_corrections", None, raising=False)
    # Fresh lists on every call: lib caches its per-template tables by list identity
    monkeypatch.setattr(syminfo, "_opening_hours", [
        SymInfoInterval(day=d, start=start, end=end) for d in session_days])
    monkeypatch.setattr(syminfo, "_session_starts", [
        SymInfoSession(day=d, time=start) for d in session_days])


def __test_helper_btcusd(monkeypatch, period: str, bar_ms: int) -> None:
    """CAPITALCOM:BTCUSD: 17:00 -> 17:00, opening every day"""
    __test_helper_bar(monkeypatch, period, bar_ms, "crypto", (0, 1, 2, 3, 4, 5, 6),
                      dt_time(17), dt_time(17))


def __test_helper_aapl(monkeypatch, period: str, bar_ms: int) -> None:
    """CAPITALCOM:AAPL: 09:30-16:00, Monday to Friday"""
    __test_helper_bar(monkeypatch, period, bar_ms, "stock", (0, 1, 2, 3, 4),
                      dt_time(9, 30), dt_time(16))


def __test_helper_utc(y: int, mo: int, d: int, h: int, mi: int = 0) -> int:
    """Epoch milliseconds of a UTC wall-clock time"""
    return int(datetime(y, mo, d, h, mi, tzinfo=__test_helper_UTC).timestamp() * 1000)


def __test_session_gates_and_tiles_in_the_exchange_timezone__(monkeypatch):
    """ Without a timezone argument the session is read in the exchange timezone """
    utc = __test_helper_utc
    session = "0930-1600:23456"
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:BTCUSD@10, exchange America/New_York),
    # Monday 2026-09-21: 09:30-16:00 EDT is 13:30-20:00 UTC, tiled in hours from the open.
    # 10:10 UTC (06:10 EDT) is before the open
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 21, 10, 10))
    assert na(time("60", session))
    assert na(time_close("60", session))
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 21, 15, 10))
    assert time("60", session) == utc(2026, 9, 21, 14, 30)
    assert time_close("60", session) == utc(2026, 9, 21, 15, 30)
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 21, 17, 10))
    assert time("60", session) == utc(2026, 9, 21, 16, 30)
    assert time_close("60", session) == utc(2026, 9, 21, 17, 30)


def __test_session_timezone_argument_overrides_the_exchange_timezone__(monkeypatch):
    """ A timezone argument reads the session's wall clocks in that timezone """
    utc = __test_helper_utc
    session = "0930-1600:23456"
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:BTCUSD@10, exchange America/New_York),
    # Monday 2026-09-21, the session read in UTC
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 21, 10, 10))
    assert time("60", session, "UTC") == utc(2026, 9, 21, 9, 30)
    assert time_close("60", session, "UTC") == utc(2026, 9, 21, 10, 30)
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 21, 17, 10))  # after 16:00 UTC
    assert na(time("60", session, "UTC"))
    assert na(time_close("60", session, "UTC"))
    # A session opening at midnight tiles its hours from midnight
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 21, 15, 10))
    assert time("60", "0000-2359:23456", "UTC") == utc(2026, 9, 21, 15)


def __test_session_last_bucket_ends_at_the_session_close__(monkeypatch):
    """ The last hourly bucket of a session is cut at the session's close """
    utc = __test_helper_utc
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:BTCUSD@10), Monday 2026-09-21, both with
    # and without the day digits
    for session in ("0000-2359:1234567", "0000-2359"):
        __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 21, 15, 10))
        assert time("60", session, "UTC") == utc(2026, 9, 21, 15), session
        assert time_close("60", session, "UTC") == utc(2026, 9, 21, 16), session
        __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 21, 23, 10))
        assert time("60", session, "UTC") == utc(2026, 9, 21, 23), session
        assert time_close("60", session, "UTC") == utc(2026, 9, 21, 23, 59), session


def __test_session_day_digits_run_from_sunday__(monkeypatch):
    """ Session day digits run 1 = Sunday ... 7 = Saturday """
    utc = __test_helper_utc
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:BTCUSD@10, sessions read in UTC, 1500 bars
    # from 2026-09-14): "0930-1600:<days>" on the 15:10 UTC bar, in the 14:30 bucket or na
    in_session = {
        utc(2026, 9, 20, 15, 10): ("1", "17", "1234567"),  # Sunday
        utc(2026, 9, 21, 15, 10): ("2", "23456", "1234567"),  # Monday
        utc(2026, 9, 18, 15, 10): ("67", "23456", "1234567"),  # Friday
        utc(2026, 9, 19, 15, 10): ("67", "17", "1234567"),  # Saturday
    }
    for bar_ms, days_in in in_session.items():
        __test_helper_btcusd(monkeypatch, "10", bar_ms)
        for days in ("1", "2", "67", "17", "23456", "1234567"):
            result = time("60", "0930-1600:" + days, "UTC")
            if days in days_in:
                assert result == bar_ms - 40 * 60_000, (bar_ms, days)
            else:
                assert na(result), (bar_ms, days)
    # MEASURED: the close of the Friday and Saturday bucket
    for bar_ms in (utc(2026, 9, 18, 15, 10), utc(2026, 9, 19, 15, 10)):
        __test_helper_btcusd(monkeypatch, "10", bar_ms)
        assert time_close("60", "0930-1600:67", "UTC") == bar_ms + 20 * 60_000
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 18, 15, 10))
    assert time_close("60", "0930-1600:23456", "UTC") == utc(2026, 9, 18, 15, 30)


def __test_overnight_session__(monkeypatch):
    """ An overnight session runs past midnight and is na between its close and next open """
    utc = __test_helper_utc
    session = "2200-0600:1234567"
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:BTCUSD@10, session read in UTC)
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 21, 15, 10))
    assert na(time("60", session, "UTC"))
    assert na(time_close("60", session, "UTC"))
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 21, 21, 50))
    assert na(time("60", session, "UTC"))
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 21, 22, 0))
    assert time("60", session, "UTC") == utc(2026, 9, 21, 22)
    assert time_close("60", session, "UTC") == utc(2026, 9, 21, 23)
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 21, 23, 10))
    assert time("60", session, "UTC") == utc(2026, 9, 21, 23)
    assert time_close("60", session, "UTC") == utc(2026, 9, 22, 0)
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 22, 5, 10))
    assert time("60", session, "UTC") == utc(2026, 9, 22, 5)
    assert time_close("60", session, "UTC") == utc(2026, 9, 22, 6)
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 22, 6, 10))
    assert na(time("60", session, "UTC"))


def __test_empty_or_non_numeric_session_is_the_symbol_session__(monkeypatch):
    """ An empty session or one not starting with a digit runs on the symbol's session """
    utc = __test_helper_utc
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:AAPL@10, 09:30-16:00 New York), Tuesday
    # 2026-09-22 13:30 UTC, the 09:30 EDT open: the all-day "0000-0000" tiles its hours
    # from midnight
    __test_helper_aapl(monkeypatch, "10", utc(2026, 9, 22, 13, 30))
    assert time("60", "0000-0000") == utc(2026, 9, 22, 13)
    assert time_close("60", "0000-0000") == utc(2026, 9, 22, 14)
    assert time("60", "0000-0000", "UTC") == utc(2026, 9, 22, 13)
    # MEASURED (AAPL@10): with a timezone argument the symbol's 09:30-16:00 is read in UTC
    assert time("60", "invalid", "UTC") == utc(2026, 9, 22, 13, 30)
    __test_helper_aapl(monkeypatch, "10", utc(2026, 9, 22, 19, 30))
    assert na(time("60", "invalid", "UTC"))

    # MEASURED (TradingView 2026-09-25, CAPITALCOM:BTCUSD@10), Monday 2026-09-21: the
    # symbol's 17:00 -> 17:00 run read in UTC tiles its hours from 17:00 UTC and, unlike
    # "0000-2359", is not cut before midnight
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 21, 10, 10))
    assert time("60", "", "UTC") == utc(2026, 9, 21, 10)
    assert time_close("60", "", "UTC") == utc(2026, 9, 21, 11)
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 21, 23, 10))
    assert time("60", "", "UTC") == utc(2026, 9, 21, 23)
    assert time_close("60", "", "UTC") == utc(2026, 9, 22, 0)


def __test_session_end_hour_past_24_runs_into_the_next_day__(monkeypatch):
    """ An end hour of 25 is 01:00 of the next day, not an invalid session """
    utc = __test_helper_utc
    session = "0930-2500"
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:BTCUSD@10, session read in UTC, 300 bars
    # from 2026-09-23 08:40 UTC): hourly buckets from 09:30 to 01:00 of the next day, na
    # from 01:00 to 09:20 UTC
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 23, 15, 10))
    assert time("60", session, "UTC") == utc(2026, 9, 23, 14, 30)
    assert time_close("60", session, "UTC") == utc(2026, 9, 23, 15, 30)
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 24, 0, 10))
    assert time("60", session, "UTC") == utc(2026, 9, 23, 23, 30)
    assert time_close("60", session, "UTC") == utc(2026, 9, 24, 0, 30)
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 24, 0, 50))
    assert time("60", session, "UTC") == utc(2026, 9, 24, 0, 30)
    assert time_close("60", session, "UTC") == utc(2026, 9, 24, 1)
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 24, 5))
    assert na(time("60", session, "UTC"))
    assert na(time_close("60", session, "UTC"))
    __test_helper_btcusd(monkeypatch, "10", utc(2026, 9, 24, 9, 30))
    assert time("60", session, "UTC") == utc(2026, 9, 24, 9, 30)
    assert time_close("60", session, "UTC") == utc(2026, 9, 24, 10, 30)

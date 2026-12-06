"""
``time()`` and ``time_close()`` with a timeframe argument.

Covers the chart bar's close; the bar of a requested timeframe (intraday, D, nD, W, nW, M,
nM) and how its close depends on the chart's timeframe; an intraday request on a D, W or M
chart; an na, empty or unparsable timeframe; and Pine's keyword names.

Every expected value is a TradingView measurement; the comment above each block names the
probe's symbol, chart and bar. The installed session templates are the ones the
TradingView provider builds for the measured CAPITALCOM symbols, all in America/New_York.
"""
from datetime import datetime, time as dt_time
from zoneinfo import ZoneInfo

import pynecore.lib as lib
from pynecore.lib import syminfo, time, time_close, na
from pynecore.core.syminfo import SymInfoInterval, SymInfoSession
from pynecore.types.na import NA

from ._time_argument_helpers import (__test_helper_aapl, __test_helper_btcusd, __test_helper_eurusd,
                                     __test_helper_gold, __test_helper_ny)

__test_helper_HOUR_MS = 3_600_000


def __test_time_close_is_the_chart_bar_close__(monkeypatch):
    """ ``time_close()`` is the chart bar's close on every chart timeframe """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:EURUSD@60): the week's last hourly bar,
    # Friday 2025-11-21 16:00
    __test_helper_eurusd(monkeypatch, "60", ny(2025, 11, 21, 16))
    assert time() == ny(2025, 11, 21, 16)
    assert time_close() == ny(2025, 11, 21, 17)
    assert type(time_close()) is float  # a Pine int is a double at runtime
    # MEASURED (EURUSD@D): the bar opening Thursday 2025-11-20 17:00 is Friday's trading day
    __test_helper_eurusd(monkeypatch, "D", ny(2025, 11, 20, 17))
    assert time_close() == ny(2025, 11, 21, 17)
    # MEASURED (EURUSD@W): the week opening Sunday 2025-11-16 17:00 closes at Friday's
    # session end, not seven days later
    __test_helper_eurusd(monkeypatch, "W", ny(2025, 11, 16, 17))
    assert time_close() == ny(2025, 11, 21, 17)


def __test_intraday_and_daily_requests_resolve_the_containing_bar__(monkeypatch):
    """ "60", "240" and "1D" report the requested bar that contains the chart bar """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:EURUSD@60), Friday 2025-11-21 16:00
    __test_helper_eurusd(monkeypatch, "60", ny(2025, 11, 21, 16))
    assert time("60") == ny(2025, 11, 21, 16)
    assert time_close("60") == ny(2025, 11, 21, 17)
    assert time("240") == ny(2025, 11, 21, 13)  # 4-hour grid anchored at the 17:00 open
    assert time_close("240") == ny(2025, 11, 21, 17)
    assert time("1D") == ny(2025, 11, 20, 17)  # the daily bar opens at the session open
    assert time_close("1D") == ny(2025, 11, 21, 17)
    # MEASURED (EURUSD@60): the week's first bar, Sunday 2025-11-23 17:00, opens Monday's
    # trading day
    __test_helper_eurusd(monkeypatch, "60", ny(2025, 11, 23, 17))
    assert time("240") == ny(2025, 11, 23, 17)
    assert time_close("240") == ny(2025, 11, 23, 21)
    assert time("1D") == ny(2025, 11, 23, 17)
    assert time_close("1D") == ny(2025, 11, 24, 17)
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:BTCUSD@60), Friday 2026-02-13 03:00
    __test_helper_btcusd(monkeypatch, "60", ny(2026, 2, 13, 3))
    assert time("60") == ny(2026, 2, 13, 3)
    assert time_close("60") == ny(2026, 2, 13, 4)
    assert time("240") == ny(2026, 2, 13, 1)
    assert time_close("240") == ny(2026, 2, 13, 5)
    assert time("1D") == ny(2026, 2, 12, 17)
    assert time_close("1D") == ny(2026, 2, 13, 17)


def __test_weekly_and_monthly_bars_open_at_the_session_open__(monkeypatch):
    """ W/M bars open at the session open of the period's first trading day """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:EURUSD@60), Friday 2025-11-21 16:00: the
    # week opened Sunday 17:00; November's first trading day (Monday 11-03) opened Sunday
    # 11-02 17:00
    __test_helper_eurusd(monkeypatch, "60", ny(2025, 11, 21, 16))
    assert time("1W") == ny(2025, 11, 16, 17)
    assert time("1M") == ny(2025, 11, 2, 17)
    # MEASURED (EURUSD@W): the requested weekly bar is the chart bar itself
    __test_helper_eurusd(monkeypatch, "W", ny(2025, 11, 16, 17))
    assert time("1W") == ny(2025, 11, 16, 17)
    assert time_close("1W") == ny(2025, 11, 21, 17)
    assert time("1M") == ny(2025, 11, 2, 17)
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:BTCUSD@60), Friday 2026-02-13 03:00:
    # February's first trading day opens Saturday 01-31 17:00
    __test_helper_btcusd(monkeypatch, "60", ny(2026, 2, 13, 3))
    assert time("1W") == ny(2026, 2, 8, 17)
    assert time_close("1W") == ny(2026, 2, 15, 17)
    assert time("1M") == ny(2026, 1, 31, 17)
    assert time_close("1M") == ny(2026, 2, 28, 17)


def __test_weekly_and_monthly_close_depends_on_the_chart__(monkeypatch):
    """ On an intraday chart a W/M bar closes when the next period opens """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:EURUSD@60), Friday 2025-11-21 16:00: next
    # Sunday 17:00, and the Sunday 17:00 open of December's first trading day
    __test_helper_eurusd(monkeypatch, "60", ny(2025, 11, 21, 16))
    assert time_close("1W") == ny(2025, 11, 23, 17)
    assert time_close("1M") == ny(2025, 11, 30, 17)
    # MEASURED (EURUSD@D), same week: the last session end (Friday 17:00)
    __test_helper_eurusd(monkeypatch, "D", ny(2025, 11, 20, 17))
    assert time_close("1W") == ny(2025, 11, 21, 17)
    assert time_close("1M") == ny(2025, 11, 28, 17)


def __test_session_weekly_and_monthly_close_depends_on_the_chart__(monkeypatch):
    """ With a session, a W/M bar closes at its last run's end on a D, W or M chart """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:EURUSD@D), Thursday 2025-11-20 17:00:
    # the symbol's session ends the week at Friday 17:00, "0000-2359" -- a lone range, so it
    # runs every day -- at Sunday 23:59
    __test_helper_eurusd(monkeypatch, "D", ny(2025, 11, 20, 17))
    assert time("W", "") == ny(2025, 11, 16, 17)
    assert time_close("W", "") == ny(2025, 11, 21, 17)
    assert time_close("M", "") == ny(2025, 11, 28, 17)
    assert time("W", "0000-2359") == ny(2025, 11, 17, 0)
    assert time_close("W", "0000-2359") == ny(2025, 11, 23, 23, 59)
    assert time_close("M", "0000-2359") == ny(2025, 11, 30, 23, 59)
    assert time_close("W", "", timeframe_bars_back=1) == ny(2025, 11, 14, 17)
    # MEASURED (EURUSD@W), the week opening Sunday 2025-11-16 17:00
    __test_helper_eurusd(monkeypatch, "W", ny(2025, 11, 16, 17))
    assert time_close("W", "") == ny(2025, 11, 21, 17)
    assert time_close("W", "0000-2359") == ny(2025, 11, 16, 23, 59)
    # MEASURED (EURUSD@60), Friday 2025-11-21 16:00: the next period's first session open
    __test_helper_eurusd(monkeypatch, "60", ny(2025, 11, 21, 16))
    assert time_close("W", "") == ny(2025, 11, 23, 17)
    assert time_close("M", "") == ny(2025, 11, 30, 17)
    assert time_close("W", "0000-2359") == ny(2025, 11, 24, 0)
    assert time_close("M", "0000-2359") == ny(2025, 12, 1, 0)


def __test_multi_period_close_depends_on_the_chart__(monkeypatch):
    """ nD/nW/nM bars close at the next period's open on an intraday chart """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:EURUSD@60), Wednesday 2026-09-23 18:00:
    # the 2D bar holds Thursday and Friday
    __test_helper_eurusd(monkeypatch, "60", ny(2026, 9, 23, 18))
    assert time("2D") == ny(2026, 9, 23, 17)
    assert time_close("2D") == ny(2026, 9, 27, 17)
    assert time("3D") == ny(2026, 9, 22, 17)
    assert time_close("3D") == ny(2026, 9, 27, 17)
    assert time("2W") == ny(2026, 9, 13, 17)
    assert time_close("2W") == ny(2026, 9, 27, 17)
    assert time("3M") == ny(2026, 6, 30, 17)
    assert time_close("3M") == ny(2026, 9, 30, 17)
    assert time("12M") == ny(2025, 12, 31, 17)
    assert time_close("12M") == ny(2026, 12, 31, 17)
    # MEASURED (EURUSD@D), Thursday 2025-11-20 17:00: the 2D bar (Friday + Monday) closes
    # at Monday's session end
    __test_helper_eurusd(monkeypatch, "D", ny(2025, 11, 20, 17))
    assert time("2D") == ny(2025, 11, 20, 17)
    assert time_close("2D") == ny(2025, 11, 24, 17)
    # MEASURED (EURUSD@2D): the same bar as the chart bar
    __test_helper_eurusd(monkeypatch, "2D", ny(2025, 11, 20, 17))
    assert time_close() == ny(2025, 11, 24, 17)
    assert time_close("2D") == ny(2025, 11, 24, 17)


def __test_period_close_across_a_session_break__(monkeypatch):
    """ A break between sessions separates a period's last session end from the next open """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:GOLD@60), Friday 2025-11-21 16:00
    __test_helper_gold(monkeypatch, "60", ny(2025, 11, 21, 16))
    assert time_close() == ny(2025, 11, 21, 17)
    assert time("D") == ny(2025, 11, 20, 18)
    assert time_close("D") == ny(2025, 11, 21, 17)
    assert time("2D") == ny(2025, 11, 20, 18)
    assert time_close("2D") == ny(2025, 11, 24, 18)
    assert time("W") == ny(2025, 11, 16, 18)
    assert time_close("W") == ny(2025, 11, 23, 18)
    assert time("M") == ny(2025, 11, 2, 18)
    assert time_close("M") == ny(2025, 11, 30, 18)
    # MEASURED (GOLD@D), Thursday 2025-11-20 18:00: every period closes at its last
    # session end
    __test_helper_gold(monkeypatch, "D", ny(2025, 11, 20, 18))
    assert time_close() == ny(2025, 11, 21, 17)
    assert time_close("2D") == ny(2025, 11, 24, 17)
    assert time_close("W") == ny(2025, 11, 21, 17)
    assert time_close("M") == ny(2025, 11, 28, 17)
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:AAPL@60), Friday 2025-08-29 15:30: the
    # next week and month open on Labor Day, a holiday the session template does not know
    __test_helper_aapl(monkeypatch, "60", ny(2025, 8, 29, 15, 30))
    assert time_close() == ny(2025, 8, 29, 16)
    assert time("D") == ny(2025, 8, 29, 9, 30)
    assert time_close("D") == ny(2025, 8, 29, 16)
    assert time("W") == ny(2025, 8, 25, 9, 30)
    assert time_close("W") == ny(2025, 9, 1, 9, 30)
    assert time("M") == ny(2025, 8, 1, 9, 30)
    assert time_close("M") == ny(2025, 9, 1, 9, 30)


def __test_daily_close_is_the_trading_day_end__(monkeypatch):
    """ On a clock-change day the daily bar is shorter and cuts the 4-hour bar """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:BTCUSD@60), Sunday 2026-03-08 15:00, the
    # day New York moves from EST to EDT
    __test_helper_btcusd(monkeypatch, "60", ny(2026, 3, 8, 15))
    assert time_close() == ny(2026, 3, 8, 16)
    assert time("1D") == ny(2026, 3, 7, 17)  # 17:00 EST
    assert time_close("1D") == ny(2026, 3, 8, 17)  # 17:00 EDT
    assert time_close("1D") - time("1D") == 23 * __test_helper_HOUR_MS
    # The 4-hour grid shifted by the clock change: its 14:00 bar is cut at the 17:00 roll
    assert time("240") == ny(2026, 3, 8, 14)
    assert time_close("240") == ny(2026, 3, 8, 17)


def __test_requested_bar_contains_the_chart_bar__(monkeypatch):
    """ time(tf) <= time, time_close <= time_close(tf) and time(tf) <= time_close(tf) """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:EURUSD@60): the 121 hourly bars from
    # Sunday 2025-11-16 17:00 to Friday 16:00 plus the next week's first bar are the chart's
    # bars, and TradingView's values satisfy the three relations on every one of them (and on
    # all 23240 bars of the probe, and of the BTCUSD, GOLD and AAPL 60-minute probes)
    start = ny(2025, 11, 16, 17)
    bars = [start + i * __test_helper_HOUR_MS for i in range(120)] + [ny(2025, 11, 23, 17)]
    for bar in bars:
        __test_helper_eurusd(monkeypatch, "60", bar)
        for tf in ("60", "240", "1D", "1W", "1M"):
            assert time(tf) <= time(), (tf, bar)
            assert time_close() <= time_close(tf), (tf, bar)
            assert time(tf) <= time_close(tf), (tf, bar)


def __test_intraday_request_on_a_dwm_chart_resolves_as_daily__(monkeypatch):
    """ A daily, weekly or monthly chart resolves an intraday request as "D" """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:EURUSD@D), Thursday 2025-11-20 17:00
    # (Friday's trading day)
    __test_helper_eurusd(monkeypatch, "D", ny(2025, 11, 20, 17))
    for tf in ("1", "30", "60", "240"):
        assert time(tf) == ny(2025, 11, 20, 17), tf
        assert time_close(tf) == ny(2025, 11, 21, 17), tf
    # A session filters the daily bar: the 00:00-23:59 session of the chart bar's date
    assert time("60", "0000-2359") == ny(2025, 11, 20, 0)
    assert time_close("60", "0000-2359", "UTC") == ny(2025, 11, 20, 18, 59)
    assert na(time("60", "1000-1400"))
    # MEASURED (EURUSD@W), the week opening Sunday 2025-11-16 17:00: the trading day the
    # weekly bar opens with
    __test_helper_eurusd(monkeypatch, "W", ny(2025, 11, 16, 17))
    for tf in ("1", "30", "60", "240"):
        assert time(tf) == ny(2025, 11, 16, 17), tf
        assert time_close(tf) == ny(2025, 11, 17, 17), tf
    assert time("60", "0000-2359") == ny(2025, 11, 16, 0)
    # MEASURED (EURUSD@M), November 2025, opening Sunday 11-02 17:00
    __test_helper_eurusd(monkeypatch, "M", ny(2025, 11, 2, 17))
    assert time_close() == ny(2025, 11, 28, 17)
    for tf in ("1", "60", "240"):
        assert time(tf) == ny(2025, 11, 2, 17), tf
        assert time_close(tf) == ny(2025, 11, 3, 17), tf


def __test_keyword_arguments_use_pine_names__(monkeypatch):
    """ Pine's keyword names select the timeframe, the session and its timezone """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:EURUSD@60), Tuesday 2025-11-18 18:00 New
    # York = 23:00 UTC: time(timeframe="60", session="0000-2359") and
    # time_close(timeframe="60", session="0000-2359", timezone="UTC")
    __test_helper_eurusd(monkeypatch, "60", ny(2025, 11, 18, 18))
    assert time(timeframe="60", session="0000-2359") == ny(2025, 11, 18, 18)
    # Read in UTC the session ends at 23:59 UTC and cuts the 23:00 UTC bar
    close = time_close(timeframe="60", session="0000-2359", timezone="UTC")
    assert close == ny(2025, 11, 18, 18, 59)


def __test_na_and_empty_timeframe_are_the_chart_timeframe__(monkeypatch):
    """ An na or empty timeframe string selects the chart's timeframe """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:EURUSD@60, 50 bars): time(na) ==
    # time("") == time and time_close(na) == time_close("") == time_close on every bar; here
    # the probe's first bar, Wednesday 2026-09-23 05:00
    __test_helper_eurusd(monkeypatch, "60", ny(2026, 9, 23, 5))
    assert time(NA(str)) == ny(2026, 9, 23, 5)
    assert time("") == ny(2026, 9, 23, 5)
    assert time_close(NA(str)) == ny(2026, 9, 23, 6)
    assert time_close("") == ny(2026, 9, 23, 6)


def __test_invalid_timeframe_is_na__(monkeypatch):
    """ An unparsable timeframe gives na instead of halting the script """
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:EURUSD@60): time("invalid"), and time()
    # and time_close() of a series string "invalid", halt the script on bar 0 with "Cannot
    # parse resolution 'invalid'"; PyneCore returns na so a running script keeps going
    __test_helper_eurusd(monkeypatch, "60", __test_helper_ny(2026, 9, 23, 3))
    assert na(time("invalid"))
    assert na(time_close("invalid"))


def __test_helper_us500(monkeypatch, period: str, bar_ms: int) -> None:
    """CAPITALCOM:US500 in Chicago: Sunday 17:00 -> Monday 16:00, then 16:00 -> 16:00"""
    chicago = ZoneInfo("America/Chicago")
    monkeypatch.setattr(lib, "_script_timeframe", None)
    monkeypatch.setattr(lib, "_main_timeframe", None)
    monkeypatch.setattr(lib, "_time", bar_ms)
    monkeypatch.setattr(lib, "_datetime", datetime.fromtimestamp(bar_ms / 1000, chicago))
    monkeypatch.setattr(lib, "_dg_mode", "")
    monkeypatch.setattr(lib, "_dg_tz", chicago)
    monkeypatch.setattr(lib, "_dg_day", None)
    monkeypatch.setattr(syminfo, "period", period)
    monkeypatch.setattr(syminfo, "type", "forex")
    monkeypatch.setattr(syminfo, "timezone", "America/Chicago")
    monkeypatch.setattr(syminfo, "session_corrections", None, raising=False)
    starts = {6: dt_time(17), 0: dt_time(16), 1: dt_time(16), 2: dt_time(16), 3: dt_time(16)}
    monkeypatch.setattr(syminfo, "_opening_hours", [
        SymInfoInterval(day=d, start=t, end=dt_time(16)) for d, t in starts.items()])
    monkeypatch.setattr(syminfo, "_session_starts", [
        SymInfoSession(day=d, time=t) for d, t in starts.items()])


def __test_intraday_chart_bar_belongs_to_the_day_of_its_scheduled_close__(monkeypatch):
    """ A chart bar cut short by a session end belongs to the day that end closes """
    def chi(y: int, mo: int, d: int, h: int) -> int:
        return int(datetime(y, mo, d, h, tzinfo=ZoneInfo("America/Chicago")).timestamp() * 1000)
    # MEASURED (TradingView, 2026-09-26, CAPITALCOM:US500 240-minute chart, 2017-2026):
    # the Monday session ends at 16:00 and the next one opens at once, so the 13:00 bar
    # runs only to 16:00 and is Monday's last bar -- time("D") on it is Sunday 17:00,
    # one bar back Thursday 16:00 -- while the 16:00 bar starts Tuesday's trading day.
    __test_helper_us500(monkeypatch, "240", chi(2017, 5, 1, 13))
    assert time("D") == chi(2017, 4, 30, 17)
    assert time("D", timeframe_bars_back=1) == chi(2017, 4, 27, 16)
    __test_helper_us500(monkeypatch, "240", chi(2017, 5, 1, 16))
    assert time("D") == chi(2017, 5, 1, 16)
    assert time("D", timeframe_bars_back=1) == chi(2017, 4, 30, 17)

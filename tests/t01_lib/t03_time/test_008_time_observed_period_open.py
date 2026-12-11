"""
@pyne

``time("W")`` / ``time("M")`` on an exchange chart open at the first day with data
"""
from pynecore.lib import plot, script, time


@script.indicator(title="Observed period open", shorttitle="OPO")
def main():
    plot(time("W"), "tW")
    plot(time("M"), "tM")


def __test_helper_ny_ms(year, month, day, hour, minute=0):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return int(datetime(year, month, day, hour, minute,
                        tzinfo=ZoneInfo("America/New_York")).timestamp() * 1000)


# 2026-01-01 (Thursday, New Year) and 2026-01-19 (Monday, MLK Day) are market holidays:
# the chart has no bar on them.
__test_helper_HOLIDAYS = ((2026, 1, 1), (2026, 1, 19))


def __test_helper_days():
    """Weekdays from Monday 2025-12-29 to Friday 2026-01-30 without the holidays."""
    from datetime import date, timedelta
    out = []
    day = date(2025, 12, 29)
    while day <= date(2026, 1, 30):
        if day.weekday() < 5 and (day.year, day.month, day.day) not in __test_helper_HOLIDAYS:
            out.append(day)
        day += timedelta(days=1)
    return out


def __test_helper_bars():
    """Hourly bars 09:30-15:30 New York on every chart day."""
    from pynecore.types.ohlcv import OHLCV
    bars = []
    for day in __test_helper_days():
        for hour in range(9, 16):
            ms = __test_helper_ny_ms(day.year, day.month, day.day, hour, 30)
            bars.append(OHLCV(timestamp=ms, open=1.0, high=1.0, low=1.0, close=1.0,
                              volume=1.0))
    return bars


def __test_helper_run(runner, prefix):
    from datetime import time as dt_time
    from pynecore.core.syminfo import SymInfoInterval, SymInfoSession
    r = runner(__test_helper_bars(), syminfo_override=dict(
        prefix=prefix, ticker="AAPL", type="stock", timezone="America/New_York",
        period="60",
        opening_hours=[SymInfoInterval(day=d, start=dt_time(9, 30), end=dt_time(16))
                       for d in range(5)],
        session_starts=[SymInfoSession(day=d, time=dt_time(9, 30)) for d in range(5)],
        session_ends=[SymInfoSession(day=d, time=dt_time(16)) for d in range(5)]))
    return {c.timestamp: (pv["tW"], pv["tM"]) for c, pv in r.run_iter()}


def __test_helper_check(rows, week_opens, month_opens):
    """Compare every bar; return the number of bars compared."""
    from datetime import date
    compared = 0
    for day in __test_helper_days():
        monday = date.fromordinal(day.toordinal() - day.weekday())
        want_w = week_opens.get(monday, (monday.year, monday.month, monday.day))
        want_m = month_opens[(day.year, day.month)]
        for hour in range(9, 16):
            t_w, t_m = rows[__test_helper_ny_ms(day.year, day.month, day.day, hour, 30)]
            assert t_w == __test_helper_ny_ms(*want_w, 9, 30), f"{day} {hour}:30 time('W')"
            assert t_m == __test_helper_ny_ms(*want_m, 9, 30), f"{day} {hour}:30 time('M')"
            compared += 1
    return compared


def __test_exchange_week_and_month_open_on_the_first_day_with_data__(runner):
    """An exchange week or month whose first day is a holiday opens on the next day.

    MEASURED (TradingView 2026-12-10, NASDAQ:AAPL@60, 2015-2026 with no exception): the MLK
    week opens Tuesday 2026-01-20 09:30, January 2026 opens Friday 01-02 09:30. The holiday
    is read from the data, not from a calendar: the chart has no bar on it. The run's first,
    partial month keeps its scheduled open (December 2025: Monday 12-01), as TradingView's
    deeper history shows it.
    """
    from datetime import date
    rows = __test_helper_run(runner, "NASDAQ")
    compared = __test_helper_check(rows, {date(2026, 1, 19): (2026, 1, 20)},
                                   {(2025, 12): (2025, 12, 1), (2026, 1): (2026, 1, 2)})
    assert compared == 23 * 7


def __test_cfd_week_and_month_keep_the_scheduled_open__(runner):
    """A CFD week or month opens on its scheduled first day even when it has no bar.

    MEASURED (TradingView 2026-12-10, CAPITALCOM:AAPL@60): the MLK week opens Monday
    2026-01-19 09:30 and January 2026 Thursday 01-01 09:30, days without a bar.
    """
    rows = __test_helper_run(runner, "CAPITALCOM")
    compared = __test_helper_check(rows, {}, {(2025, 12): (2025, 12, 1), (2026, 1): (2026, 1, 1)})
    assert compared == 23 * 7

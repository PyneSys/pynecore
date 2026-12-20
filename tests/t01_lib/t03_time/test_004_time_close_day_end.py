"""
@pyne

``time_close`` at the trading-day end
"""
from pynecore.lib import script, plot, time, time_close


@script.indicator(title="Trading-day close", shorttitle="tdc")
def main():
    plot(time, "t")
    plot(time_close, "tc")
    plot(time_close("60"), "tc60")
    plot(time_close("240"), "tc240")
    plot(time_close("D"), "tcD")
    plot(time("D"), "tD")


def __test_helper_bars(isos):
    from datetime import datetime, UTC
    from pynecore.types.ohlcv import OHLCV
    out = []
    for iso in isos:
        ts = int(datetime.fromisoformat(iso).replace(tzinfo=UTC).timestamp()) * 1000
        out.append(OHLCV(timestamp=ts, open=1.0, high=1.0, low=1.0, close=1.0, volume=1.0))
    return out


def __test_helper_ms(tz_name, y, mo, d, h, mi=0, s=0):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return int(datetime(y, mo, d, h, mi, s, tzinfo=ZoneInfo(tz_name)).timestamp() * 1000)


def __test_time_close_trading_day_end__(runner, log):
    """ The (shortened) last bar of an exchange day closes at the trading-day end """
    from datetime import time as dt_time
    from pynecore.core.syminfo import SymInfoInterval, SymInfoSession

    # TSE-style template (TradingView reports 7203 as a single 09:00-15:31
    # interval; the 15:30 closing-auction bar is shortened to one minute).
    days = (0, 1, 2, 3, 4)
    override = {
        "period": "30",
        "type": "stock",
        "timezone": "Asia/Tokyo",
        "opening_hours": [SymInfoInterval(day=d, start=dt_time(9, 0), end=dt_time(15, 31)) for d in days],
        "session_starts": [SymInfoSession(day=d, time=dt_time(9, 0)) for d in days],
        "session_ends": [SymInfoSession(day=d, time=dt_time(15, 31)) for d in days],
    }

    # Wednesday 2025-01-08, bars in UTC (JST = UTC+9)
    bars = __test_helper_bars([
        "2025-01-08T00:00:00",  # 09:00 JST
        "2025-01-08T02:30:00",  # 11:30 JST
        "2025-01-08T06:00:00",  # 15:00 JST
        "2025-01-08T06:30:00",  # 15:30 JST (shortened auction bar)
    ])
    tz = "Asia/Tokyo"
    ms = __test_helper_ms
    expected = {
        # Mid-day bars close at open + span, the auction bar at the day end
        "tc": [ms(tz, 2025, 1, 8, 9, 30), ms(tz, 2025, 1, 8, 12, 0),
               ms(tz, 2025, 1, 8, 15, 30), ms(tz, 2025, 1, 8, 15, 31)],
        # The last hourly bar (15:00-16:00 by the clock) is day-end capped
        "tc60": [ms(tz, 2025, 1, 8, 10, 0), ms(tz, 2025, 1, 8, 12, 0),
                 ms(tz, 2025, 1, 8, 15, 31), ms(tz, 2025, 1, 8, 15, 31)],
        "tcD": [ms(tz, 2025, 1, 8, 15, 31)] * 4,
        # Daily bars open at the session open, not at midnight
        "tD": [ms(tz, 2025, 1, 8, 9, 0)] * 4,
    }

    results = {k: [] for k in expected}
    for _candle, plots in runner(iter(bars), syminfo_override=override).run_iter():
        for k in results:
            results[k].append(plots[k])
    assert results == expected, f"exchange-day mismatch: {results} != {expected}"


def __test_overnight_session_time_close__(runner):
    """ Overnight (FX) sessions: no midnight cap, day ends at 17:00, daily opens 17:00 """
    from datetime import time as dt_time
    from pynecore.core.syminfo import SymInfoInterval, SymInfoSession

    ny_days = (0, 1, 2, 3, 4, 6)
    override = {
        "period": "60",
        "type": "forex",
        "timezone": "America/New_York",
        "opening_hours": [SymInfoInterval(day=d, start=dt_time(17, 0), end=dt_time(17, 0)) for d in ny_days],
        "session_starts": [SymInfoSession(day=d, time=dt_time(17, 0)) for d in ny_days],
        "session_ends": [SymInfoSession(day=d, time=dt_time(17, 0)) for d in ny_days],
    }

    # Sun 2025-01-05 .. Tue 2025-01-07, bars in UTC (NY = EST = UTC-5)
    bars = __test_helper_bars([
        "2025-01-05T22:00:00",  # Sun 17:00 NY — session open, Monday's trading day
        "2025-01-06T14:00:00",  # Mon 09:00 NY
        "2025-01-06T21:00:00",  # Mon 16:00 NY — last hour of Monday's trading day
        "2025-01-06T22:00:00",  # Mon 17:00 NY — Tuesday's trading day
        "2025-01-07T02:00:00",  # Mon 21:00 NY — 4H bar crossing midnight
    ])
    tz = "America/New_York"
    ms = __test_helper_ms
    expected = {
        "tc": [ms(tz, 2025, 1, 5, 18, 0), ms(tz, 2025, 1, 6, 10, 0),
               ms(tz, 2025, 1, 6, 17, 0), ms(tz, 2025, 1, 6, 18, 0),
               ms(tz, 2025, 1, 6, 22, 0)],
        # 4H bars anchor to the 17:00 session open; the 21:00 bar runs into the
        # next calendar day uncapped (continuous overnight session)
        "tc240": [ms(tz, 2025, 1, 5, 21, 0), ms(tz, 2025, 1, 6, 13, 0),
                  ms(tz, 2025, 1, 6, 17, 0), ms(tz, 2025, 1, 6, 21, 0),
                  ms(tz, 2025, 1, 7, 1, 0)],
        "tcD": [ms(tz, 2025, 1, 6, 17, 0), ms(tz, 2025, 1, 6, 17, 0),
                ms(tz, 2025, 1, 6, 17, 0), ms(tz, 2025, 1, 7, 17, 0),
                ms(tz, 2025, 1, 7, 17, 0)],
        # Daily bars open at the previous evening's session open
        "tD": [ms(tz, 2025, 1, 5, 17, 0), ms(tz, 2025, 1, 5, 17, 0),
               ms(tz, 2025, 1, 5, 17, 0), ms(tz, 2025, 1, 6, 17, 0),
               ms(tz, 2025, 1, 6, 17, 0)],
    }

    results = {k: [] for k in expected}
    for _candle, plots in runner(iter(bars), syminfo_override=override).run_iter():
        for k in results:
            results[k].append(plots[k])
    assert results == expected, f"overnight-session mismatch: {results} != {expected}"


def __test_24_7_time_close__(runner):
    """ 24/7 markets: the trading-day end is the next midnight — nothing changes """
    from datetime import time as dt_time
    from pynecore.core.syminfo import SymInfoInterval, SymInfoSession

    override = {
        "period": "60",
        "type": "crypto",
        "timezone": "Etc/UTC",
        "opening_hours": [SymInfoInterval(day=d, start=dt_time(0, 0), end=dt_time(0, 0)) for d in range(7)],
        "session_starts": [SymInfoSession(day=d, time=dt_time(0, 0)) for d in range(7)],
        "session_ends": [SymInfoSession(day=d, time=dt_time(0, 0)) for d in range(7)],
    }

    bars = __test_helper_bars([
        "2025-01-08T20:00:00",
        "2025-01-08T23:00:00",
    ])
    tz = "Etc/UTC"
    ms = __test_helper_ms
    expected = {
        "tc": [ms(tz, 2025, 1, 8, 21, 0), ms(tz, 2025, 1, 9, 0, 0)],
        "tc240": [ms(tz, 2025, 1, 9, 0, 0), ms(tz, 2025, 1, 9, 0, 0)],
        "tcD": [ms(tz, 2025, 1, 9, 0, 0), ms(tz, 2025, 1, 9, 0, 0)],
        "tD": [ms(tz, 2025, 1, 8, 0, 0), ms(tz, 2025, 1, 8, 0, 0)],
    }

    results = {k: [] for k in expected}
    for _candle, plots in runner(iter(bars), syminfo_override=override).run_iter():
        for k in results:
            results[k].append(plots[k])
    assert results == expected, f"mismatch: {results} != {expected}"


def __test_session_correction_moves_the_monthly_close__(runner):
    """ An effective-dated half-day correction moves the monthly bar's close """
    from datetime import date, time as dt_time
    from pynecore.core.syminfo import SymInfoInterval, SymInfoSession

    days = (0, 1, 2, 3, 4)
    base = {
        "period": "M",
        "type": "stock",
        "timezone": "America/New_York",
        "opening_hours": [SymInfoInterval(day=d, start=dt_time(9, 30), end=dt_time(16, 0)) for d in days],
        "session_starts": [SymInfoSession(day=d, time=dt_time(9, 30)) for d in days],
        "session_ends": [SymInfoSession(day=d, time=dt_time(16, 0)) for d in days],
    }
    # 2024-11-29 is the last trading day of the month; the correction is a half day
    corrected = dict(base)
    corrected["session_corrections"] = {
        date(2024, 11, 29): (SymInfoInterval(day=4, start=dt_time(9, 30), end=dt_time(13, 0)),),
    }

    bars = __test_helper_bars(["2024-11-01T14:30:00"])  # 09:30 New York
    tz = "America/New_York"
    ms = __test_helper_ms
    for override, hour in ((base, 16), (corrected, 13)):
        got = []
        for _candle, plots in runner(iter(bars), syminfo_override=override).run_iter():
            got.append(plots["tc"])
        expected = [ms(tz, 2024, 11, 29, hour)]
        assert got == expected, f"session-correction mismatch: {got} != {expected}"


def __test_24_7_end_marker_235959_time_close__(runner):
    """ 24/7 sessions spelled ``00:00-23:59:59`` (as PyneCore's providers write them) end at midnight """
    from datetime import time as dt_time
    from pynecore.core.syminfo import SymInfoInterval, SymInfoSession

    override = {
        "period": "60",
        "type": "crypto",
        "timezone": "Etc/UTC",
        "opening_hours": [SymInfoInterval(day=d, start=dt_time(0, 0), end=dt_time(23, 59, 59)) for d in range(7)],
        "session_starts": [SymInfoSession(day=d, time=dt_time(0, 0)) for d in range(7)],
        "session_ends": [SymInfoSession(day=d, time=dt_time(23, 59, 59)) for d in range(7)],
    }

    bars = __test_helper_bars([
        "2025-01-08T20:00:00",
        "2025-01-08T23:00:00",
    ])
    tz = "Etc/UTC"
    ms = __test_helper_ms
    expected = {
        "tc": [ms(tz, 2025, 1, 8, 21, 0), ms(tz, 2025, 1, 9, 0, 0)],
        "tc240": [ms(tz, 2025, 1, 9, 0, 0), ms(tz, 2025, 1, 9, 0, 0)],
        "tcD": [ms(tz, 2025, 1, 9, 0, 0), ms(tz, 2025, 1, 9, 0, 0)],
        "tD": [ms(tz, 2025, 1, 8, 0, 0), ms(tz, 2025, 1, 8, 0, 0)],
    }

    results = {k: [] for k in expected}
    for _candle, plots in runner(iter(bars), syminfo_override=override).run_iter():
        for k in results:
            results[k].append(plots[k])
    # The last bar's time_close equals the day's close, as on TradingView
    assert results == expected, f"24/7 23:59:59 mismatch: {results} != {expected}"

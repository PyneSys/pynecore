"""
``time()`` with ``bars_back`` and ``timeframe_bars_back``.

Covers ``bars_back`` over the chart's bar history and into future bars, and
``timeframe_bars_back`` on an intraday, daily and monthly grid, forward on an intraday one.

Every expected value is a TradingView measurement; the comment above each block names the
probe's symbol, chart and bar. The installed session templates are the ones the
TradingView provider builds for the measured CAPITALCOM symbols, all in America/New_York.
"""
import pynecore.lib as lib
from pynecore.lib import time, time_close, na

from ._time_argument_helpers import (__test_helper_aapl, __test_helper_btcusd, __test_helper_eurusd,
                                     __test_helper_gold, __test_helper_ny)


def __test_helper_history(monkeypatch, *opens: int) -> None:
    """Install the chart bar history the script runner records, the current bar last"""
    monkeypatch.setattr(lib, "_bar_opens", list(opens))
    monkeypatch.setattr(lib, "bar_index", float(len(opens) - 1))


def __test_intraday_offset_skips_the_session_break__(monkeypatch):
    """ ``timeframe_bars_back`` on an intraday grid steps over the time between sessions """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:EURUSD@60): time("60",
    # timeframe_bars_back=1) on the week's first bar is Friday's last hourly bar
    __test_helper_eurusd(monkeypatch, "60", ny(2025, 11, 16, 17))
    assert time("60", timeframe_bars_back=1) == ny(2025, 11, 14, 16)
    assert time_close("60", timeframe_bars_back=1) == ny(2025, 11, 14, 17)
    __test_helper_eurusd(monkeypatch, "60", ny(2025, 11, 16, 18))
    assert time("60", timeframe_bars_back=1) == ny(2025, 11, 16, 17)
    assert time_close("60", timeframe_bars_back=1) == ny(2025, 11, 16, 18)


def __test_negative_intraday_offset_walks_the_session_schedule__(monkeypatch):
    """ A negative ``timeframe_bars_back`` on an intraday grid steps over the session break """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:EURUSD@60): on the week's first bar,
    # Sunday 2023-01-08 17:00, bars_back 1 is Friday's 16:00 bar, and the hourly bar after
    # that one is the Sunday 17:00 open
    __test_helper_eurusd(monkeypatch, "60", ny(2023, 1, 8, 17))
    __test_helper_history(monkeypatch, ny(2023, 1, 6, 16), ny(2023, 1, 8, 17))
    assert time("60", bars_back=1, timeframe_bars_back=-1) == ny(2023, 1, 8, 17)
    assert time_close("60", bars_back=1, timeframe_bars_back=-1) == ny(2023, 1, 8, 18)


def __test_bars_back_evaluates_on_an_earlier_chart_bar__(monkeypatch):
    """ ``bars_back`` evaluates the call on the chart bar that many bars back """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:EURUSD@60): the week's first bar, Sunday
    # 2023-01-08 17:00, looks back over the weekend to Friday's last bars
    __test_helper_eurusd(monkeypatch, "60", ny(2023, 1, 8, 17))
    __test_helper_history(monkeypatch, ny(2023, 1, 6, 14), ny(2023, 1, 6, 15),
                          ny(2023, 1, 6, 16), ny(2023, 1, 8, 17))
    assert time("", 1) == ny(2023, 1, 6, 16)
    assert time_close("", 1) == ny(2023, 1, 6, 17)
    assert time("", 3) == ny(2023, 1, 6, 14)
    assert time("60", 1) == ny(2023, 1, 6, 16)
    assert time("D", 1) == ny(2023, 1, 5, 17)
    assert time_close("D", 1) == ny(2023, 1, 6, 17)
    assert time("D", bars_back=1, timeframe_bars_back=1) == ny(2023, 1, 4, 17)
    assert time("60", bars_back=2, timeframe_bars_back=1) == ny(2023, 1, 6, 14)
    # MEASURED (EURUSD@60): the data has no 18:00 bar on its first Sunday, 2023-01-01, so
    # the 19:00 bar's previous one is 17:00, and no bar lies three back
    __test_helper_eurusd(monkeypatch, "60", ny(2023, 1, 1, 19))
    __test_helper_history(monkeypatch, ny(2023, 1, 1, 17), ny(2023, 1, 1, 19))
    assert time("", 1) == ny(2023, 1, 1, 17)
    assert time_close("", 1) == ny(2023, 1, 1, 18)
    assert na(time("", 3))
    # MEASURED (EURUSD@60): the first bar has no previous one
    __test_helper_eurusd(monkeypatch, "60", ny(2023, 1, 1, 17))
    __test_helper_history(monkeypatch, ny(2023, 1, 1, 17))
    assert na(time("", 1))
    assert na(time_close("", 1))


def __test_negative_bars_back_is_the_next_scheduled_chart_bar__(monkeypatch):
    """ A negative ``bars_back`` walks the session schedule, blind to holidays and gaps """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:EURUSD@60): the week's last bar, Friday
    # 2023-01-06 16:00, is followed by the Sunday 17:00 open
    __test_helper_eurusd(monkeypatch, "60", ny(2023, 1, 6, 16))
    assert time("", -1) == ny(2023, 1, 8, 17)
    assert time_close("", -1) == ny(2023, 1, 8, 18)
    assert time("60", -3) == ny(2023, 1, 8, 19)
    assert time("D", -1) == ny(2023, 1, 8, 17)
    assert time_close("D", -1) == ny(2023, 1, 9, 17)
    # MEASURED (EURUSD@60): the data's first Sunday has no 18:00 bar, the schedule has one
    __test_helper_eurusd(monkeypatch, "60", ny(2023, 1, 1, 17))
    assert time("", -1) == ny(2023, 1, 1, 18)
    # MEASURED (EURUSD@60): Christmas Day has no bars, yet the schedule opens its trading
    # day on Christmas Eve at 17:00
    __test_helper_eurusd(monkeypatch, "60", ny(2024, 12, 24, 16))
    assert time("", -1) == ny(2024, 12, 24, 17)
    assert time_close("D", -1) == ny(2024, 12, 25, 17)


def __test_daily_and_monthly_offset_steps_to_the_previous_trading_day__(monkeypatch):
    """ A D/M ``timeframe_bars_back`` step lands on the session template's previous day """
    ny = __test_helper_ny
    # MEASURED (TradingView 2026-09-25, CAPITALCOM:AAPL@60): Labor Day, a template day
    # without data, is the day before Tuesday 2025-09-02, and a Monday steps over the weekend
    __test_helper_aapl(monkeypatch, "60", ny(2025, 9, 2, 10, 30))
    assert time("D", timeframe_bars_back=1) == ny(2025, 9, 1, 9, 30)
    assert time_close("D", timeframe_bars_back=1) == ny(2025, 9, 1, 16)
    assert time("D", timeframe_bars_back=2) == ny(2025, 8, 29, 9, 30)
    __test_helper_aapl(monkeypatch, "60", ny(2025, 11, 17, 10, 30))
    assert time("D", timeframe_bars_back=1) == ny(2025, 11, 14, 9, 30)
    assert time("M", timeframe_bars_back=1) == ny(2025, 10, 1, 9, 30)
    # MEASURED (EURUSD@60): the week's first bar, Sunday 2025-11-16 17:00, steps to Friday's
    # trading day, not into the Sunday before the open
    __test_helper_eurusd(monkeypatch, "60", ny(2025, 11, 16, 17))
    assert time("D", timeframe_bars_back=1) == ny(2025, 11, 13, 17)
    assert time_close("D", timeframe_bars_back=1) == ny(2025, 11, 14, 17)
    assert time("D", timeframe_bars_back=2) == ny(2025, 11, 12, 17)
    # MEASURED (EURUSD@D), the same bar: an intraday request resolves as "D" there
    __test_helper_eurusd(monkeypatch, "D", ny(2025, 11, 16, 17))
    assert time("60", timeframe_bars_back=1) == ny(2025, 11, 13, 17)
    assert time_close("60", timeframe_bars_back=1) == ny(2025, 11, 14, 17)
    # MEASURED (GOLD@60): October opens Tuesday 2025-09-30 18:00, an hour after the 17:00
    # close; one month back is September, opening Sunday 08-31 18:00
    __test_helper_gold(monkeypatch, "60", ny(2025, 9, 30, 18))
    assert time("D", timeframe_bars_back=1) == ny(2025, 9, 29, 18)
    assert time_close("D", timeframe_bars_back=1) == ny(2025, 9, 30, 17)
    assert time("M", timeframe_bars_back=1) == ny(2025, 8, 31, 18)


def __test_weekly_offset_across_the_year_follows_the_year_tiling__(monkeypatch):
    """ A backward nW offset that crosses the turn of the year lands on TradingView's tile """
    ny = __test_helper_ny
    # MEASURED (TradingView, 2026-09-26, CAPITALCOM:US500, EURUSD, BTCUSD, AAPL and GOLD
    # daily charts, every multiplier 1..18, 20, 25, 26, 30, 40 and 52, offsets 1..20, 27
    # year boundaries): 2019 has 52 weeks, its last 3W bar is the lone week of December 30.
    # From the first week of 2020 the offset reaches it, from the second week it skips to
    # the bar of December 9 -- the bar length taken off the chart bar's time falls 2 weeks
    # before the year's first Monday, and 52 weeks tile into 2-week tiles with none left
    # over -- and from the third week it reaches it again.
    __test_helper_eurusd(monkeypatch, "D", ny(2020, 1, 5, 17))
    assert time("3W", timeframe_bars_back=1) == ny(2019, 12, 29, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(2020, 1, 12, 17))
    assert time("3W", timeframe_bars_back=1) == ny(2019, 12, 8, 17)
    assert time("3W", timeframe_bars_back=2) == ny(2019, 11, 17, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(2020, 1, 19, 17))
    assert time("3W", timeframe_bars_back=1) == ny(2019, 12, 29, 17)
    # The days of January before the year's first Monday belong to the previous year's
    # last week; after a 53-week year (2018) one bar back is that same week, after a
    # 52-week year (2019) it is the week before
    __test_helper_eurusd(monkeypatch, "D", ny(2018, 12, 31, 17))
    assert time("W", timeframe_bars_back=1) == ny(2018, 12, 30, 17)
    assert time("W", timeframe_bars_back=2) == ny(2018, 12, 23, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(2019, 12, 31, 17))
    assert time("W", timeframe_bars_back=1) == ny(2019, 12, 22, 17)
    # A yearly bar: 2018 has 53 weeks, its second 52W bar is the lone week of December 31.
    # From week 48 of 2019 one bar back is that week and two bars back the 2018 bar; from
    # week 49 the lone week is skipped and the walk continues from where it landed
    __test_helper_eurusd(monkeypatch, "D", ny(2019, 12, 8, 17))
    assert time("52W", timeframe_bars_back=1) == ny(2018, 12, 30, 17)
    assert time("52W", timeframe_bars_back=2) == ny(2017, 12, 31, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(2019, 12, 15, 17))
    assert time("52W", timeframe_bars_back=1) == ny(2017, 12, 31, 17)
    assert time("52W", timeframe_bars_back=2) == ny(2017, 1, 1, 17)


def __test_forward_and_monthly_offsets_move_by_whole_bar_lengths__(monkeypatch):
    """ Forward weekly and any monthly offset take the bar holding the moved chart time """
    ny = __test_helper_ny
    # MEASURED (TradingView, 2026-09-26, CAPITALCOM:US500 and BTCUSD daily charts, 1W..26W
    # offsets -1 and -2, 5M..11M offsets -1, 1 and 2): from the second week of the last
    # full 3W bar of 2019 the next bar is the first bar of 2020 -- 3 weeks on is already
    # January -- while from its first week it is the lone week of December 30
    __test_helper_eurusd(monkeypatch, "D", ny(2019, 12, 15, 17))
    assert time("3W", timeframe_bars_back=-1) == ny(2020, 1, 5, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(2019, 12, 8, 17))
    assert time("3W", timeframe_bars_back=-1) == ny(2019, 12, 29, 17)
    # 5M bars: January-May, June-October, November-December. From March 2020 one bar back
    # is October 2019 minus nothing -- 5 months before March is October, the June bar --
    # while from April it is November, the two-month bar. Forward from September 2019 the
    # next bar is February 2020, the January bar
    __test_helper_eurusd(monkeypatch, "D", ny(2020, 3, 1, 17))
    assert time("5M", timeframe_bars_back=1) == ny(2019, 6, 2, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(2020, 3, 31, 17))
    assert time("5M", timeframe_bars_back=1) == ny(2019, 10, 31, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(2019, 9, 1, 17))
    assert time("5M", timeframe_bars_back=-1) == ny(2019, 12, 31, 17)
    # A month that opens on a weekend opens at its first session: one bar back from
    # June 2016 is May, opening Sunday May 1 17:00
    __test_helper_eurusd(monkeypatch, "D", ny(2016, 5, 31, 17))
    assert time("M", timeframe_bars_back=1) == ny(2016, 5, 1, 17)


def __test_multi_day_offsets_step_the_scheduled_days__(monkeypatch):
    """ An nD offset moves the chart bar's trading day by scheduled days, holidays included """
    ny = __test_helper_ny
    # MEASURED (TradingView, 2026-09-26, CAPITALCOM:US500 daily chart, 2D..10D): 2D bars
    # pair the weekdays counted from January 1; Christmas 2019 is a scheduled Wednesday
    # without data, so from Friday December 27 one bar back opens Tuesday 17:00 for the
    # Wednesday-Thursday bar, and one bar forward is the lone Tuesday December 31
    __test_helper_eurusd(monkeypatch, "D", ny(2019, 12, 26, 17))
    assert time("2D", timeframe_bars_back=1) == ny(2019, 12, 24, 17)
    assert time("2D", timeframe_bars_back=-1) == ny(2019, 12, 30, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(2020, 1, 2, 17))
    assert time("2D", timeframe_bars_back=1) == ny(2019, 12, 31, 17)
    assert time("3D", timeframe_bars_back=2) == ny(2019, 12, 23, 17)


def __test_daily_offsets_cross_the_year_the_way_tradingview_does__(monkeypatch):
    """ A daily offset across the turn of the year mirrors the year's first scheduled day """
    ny = __test_helper_ny
    # MEASURED (TradingView, 2026-09-26, CAPITALCOM:US500 daily chart 1999-2026, offsets
    # -4..6): stepping back from the year's first scheduled day lands as many days before
    # the year end as that day lies after January 1. 2000 starts on Saturday: from Monday
    # January 3 one bar back is Wednesday December 29, not Friday the 31st, and the walk
    # continues from there. 2001 starts on Monday: from Tuesday January 2 one bar back is
    # January 1, two bars back is January 1 again (the mirror of the first day is Sunday
    # the 31st, which reports as the next scheduled day) and three is Friday December 29.
    __test_helper_eurusd(monkeypatch, "D", ny(2000, 1, 2, 17))
    assert time("D", timeframe_bars_back=1) == ny(1999, 12, 28, 17)
    assert time("D", timeframe_bars_back=2) == ny(1999, 12, 27, 17)
    assert time("D", timeframe_bars_back=4) == ny(1999, 12, 23, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(2001, 1, 1, 17))
    assert time("D", timeframe_bars_back=1) == ny(2000, 12, 31, 17)
    assert time("D", timeframe_bars_back=2) == ny(2000, 12, 31, 17)
    assert time("D", timeframe_bars_back=3) == ny(2000, 12, 28, 17)
    assert time("D", timeframe_bars_back=4) == ny(2000, 12, 27, 17)
    # Stepping forward from the year's last scheduled day stops on an unscheduled
    # December 31, which reports as the next year's first day: from Friday 2000-12-29
    # one and two bars forward are both Monday 2001-01-01, three is Tuesday January 2.
    # A year ending on a scheduled day walks straight on.
    __test_helper_eurusd(monkeypatch, "D", ny(2000, 12, 28, 17))
    assert time("D", timeframe_bars_back=-1) == ny(2000, 12, 31, 17)
    assert time("D", timeframe_bars_back=-2) == ny(2000, 12, 31, 17)
    assert time("D", timeframe_bars_back=-3) == ny(2001, 1, 1, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(1999, 12, 30, 17))
    assert time("D", timeframe_bars_back=-1) == ny(2000, 1, 2, 17)
    assert time("D", timeframe_bars_back=-2) == ny(2000, 1, 3, 17)


def __test_multi_day_offsets_cross_the_year_the_way_tradingview_does__(monkeypatch):
    """ An nD offset across the turn of the year is placed from the chart bar's own bar """
    ny = __test_helper_ny
    # MEASURED (TradingView, 2026-09-26, CAPITALCOM:US500 daily chart 1999-2026, 2D..60D,
    # offsets 1..4 and offsets across two and three turns of the year). Inside a year the
    # bars are regular. Across the turn of the year the landing depends on how many
    # scheduled days remain of the chart bar's own nD bar: that many days counted from
    # the year's first scheduled day is mirrored across the boundary (a weekend day rounds
    # up), and every whole week of them beyond the first moves the landing two more weeks
    # back. So 60D one bar back on 2003-01-02 (59 days remain of the first bar) is the
    # bar of 2002-03-26, the fourth bar from the end of 2002, and on 2003-01-14 (49 days
    # remain) the bar of 2002-06-18; the walk continues from the landing a bar length at
    # a time.
    __test_helper_eurusd(monkeypatch, "D", ny(2003, 1, 1, 17))
    assert time("60D", timeframe_bars_back=1) == ny(2002, 3, 25, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(2003, 1, 12, 17))
    assert time("60D", timeframe_bars_back=1) == ny(2002, 3, 25, 17)
    assert time("20D", timeframe_bars_back=1) == ny(2002, 11, 4, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(2003, 1, 13, 17))
    assert time("60D", timeframe_bars_back=1) == ny(2002, 6, 17, 17)
    assert time("20D", timeframe_bars_back=1) == ny(2002, 12, 2, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(2003, 1, 27, 17))
    assert time("20D", timeframe_bars_back=1) == ny(2002, 12, 30, 17)
    # The mirror: 2002 starts on Tuesday, so from Monday 2002-01-07 (three days remain of
    # the 7D bar) the third scheduled day, Thursday January 3, mirrors to Saturday
    # December 29, which rounds up to Monday the 31st -- the bar of Friday 2001-12-28.
    # 2003 starts on Wednesday: from Tuesday 2003-01-07 the mirror is Sunday December 29,
    # rounding up to Monday the 30th, the last 7D bar of 2002.
    __test_helper_eurusd(monkeypatch, "D", ny(2002, 1, 6, 17))
    assert time("7D", timeframe_bars_back=1) == ny(2001, 12, 27, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(2003, 1, 6, 17))
    assert time("7D", timeframe_bars_back=1) == ny(2002, 12, 29, 17)
    # Before a year starting on Monday the mirror of its first days is the weekend, which
    # rounds up to January 1 itself: 7D one bar back on Monday 2007-01-08 is the current
    # bar, and the walk continues from the day after 2006's last scheduled day, so two
    # bars back is the bar of 2006-12-20, skipping the one-day bar of December 29.
    __test_helper_eurusd(monkeypatch, "D", ny(2007, 1, 7, 17))
    assert time("7D", timeframe_bars_back=1) == ny(2006, 12, 31, 17)
    assert time("7D", timeframe_bars_back=2) == ny(2006, 12, 19, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(2018, 1, 1, 17))
    assert time("3D", timeframe_bars_back=1) == ny(2017, 12, 31, 17)
    assert time("3D", timeframe_bars_back=2) == ny(2017, 12, 24, 17)
    # Before a year starting on Saturday the mirror lands two days early: 2D one bar
    # back on Monday 2011-01-03 is the bar of 2010-12-27, on Tuesday the 4th the bar of
    # December 29.
    __test_helper_eurusd(monkeypatch, "D", ny(2011, 1, 2, 17))
    assert time("2D", timeframe_bars_back=1) == ny(2010, 12, 26, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(2011, 1, 3, 17))
    assert time("2D", timeframe_bars_back=1) == ny(2010, 12, 28, 17)
    # A walk that reaches the start of the previous year crosses again by the same rule:
    # 60D five bars back on 2001-01-11 is the first bar of 1999, six bars back the bar of
    # 1998-09-10.
    __test_helper_eurusd(monkeypatch, "D", ny(2001, 1, 10, 17))
    assert time("60D", timeframe_bars_back=5) == ny(1998, 12, 31, 17)
    assert time("60D", timeframe_bars_back=6) == ny(1998, 9, 9, 17)
    # The chart bar's position inside its own bar decides the landing, not the distance
    # walked: 14D three bars back from the second bar of 2010 (2010-02-01) lands where one
    # bar back from the first does, two bars further on.
    __test_helper_eurusd(monkeypatch, "D", ny(2010, 1, 3, 17))
    assert time("14D", timeframe_bars_back=1) == ny(2009, 11, 10, 17)
    __test_helper_eurusd(monkeypatch, "D", ny(2010, 1, 31, 17))
    assert time("14D", timeframe_bars_back=3) == ny(2009, 11, 30, 17)
    # A seven-day template has no weekend to mirror and no weeks to pay for: 10D one bar
    # back on 2019-01-01 is the bar of 2018-12-17.
    __test_helper_btcusd(monkeypatch, "D", ny(2018, 12, 31, 17))
    assert time("10D", timeframe_bars_back=1) == ny(2018, 12, 16, 17)

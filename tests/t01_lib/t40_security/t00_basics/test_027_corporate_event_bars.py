"""
@pyne

The bar a dividend, a split and an earnings report shows on
"""
from pynecore.lib import (
    barmerge, close, dividends, earnings, plot, request, script, splits, syminfo, time
)


@script.indicator(title="Corporate Event Bars", shorttitle="CEB")
def main():
    sym = "NASDAQ:AAPL"
    plot(time, "time")
    plot(request.earnings(sym, earnings.actual, gaps=barmerge.gaps_on), "eps_off")
    plot(request.earnings(sym, earnings.actual, gaps=barmerge.gaps_on,
                          lookahead=barmerge.lookahead_on), "eps_on")
    plot(request.earnings(sym, earnings.estimate), "estimate_filled")
    plot(request.dividends(sym, dividends.gross, gaps=barmerge.gaps_on), "div_off")
    plot(request.dividends(sym, dividends.gross, gaps=barmerge.gaps_on,
                           lookahead=barmerge.lookahead_on), "div_on")
    plot(request.dividends(sym, dividends.gross), "div_filled")
    plot(request.dividends(sym, dividends.gross, currency="EUR"), "div_eur")
    plot(request.splits(sym, splits.numerator, gaps=barmerge.gaps_on), "split_num")
    plot(request.splits(sym, splits.denominator, gaps=barmerge.gaps_on), "split_den")
    # The same call in a context of its own process
    plot(request.security(syminfo.tickerid, "D", request.dividends(
        sym, dividends.gross, gaps=barmerge.gaps_on) + close * 0), "div_context")


def __test_helper_syminfo(period, chart):
    """Symbol info of a chart.

    :param period: The chart's timeframe
    :param chart: ``regular`` and ``extended`` stock sessions or ``forex``
    :return: The symbol info
    """
    from datetime import time as dtime
    from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession

    start, end, days = {'regular': (dtime(9, 30), dtime(16), 5), 'extended': (dtime(4), dtime(20), 5),
                        'forex': (dtime(0), dtime(23, 59, 59), 7)}[chart]
    return SymInfo(
        prefix="PYTEST", description="Corporate Events", ticker="CHART", currency="USD",
        period=period, type='forex' if chart == 'forex' else 'stock', mintick=0.01, pricescale=100,
        minmove=1, pointvalue=1, mincontract=1.0, timezone="America/New_York", volumetype="base",
        opening_hours=[SymInfoInterval(day=i, start=start, end=end) for i in range(days)],
        session_starts=[SymInfoSession(day=i, time=start) for i in range(days)],
        session_ends=[SymInfoSession(day=i, time=end) for i in range(days)],
    )


def __test_helper_opens(period, chart):
    """Bar opens of 2026-10-26 (Monday) to 2026-11-13 in New York time.

    :param period: The chart's timeframe
    :param chart: The chart's session, as in ``__test_helper_syminfo``
    :return: The opens as aware datetimes
    """
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    tz = ZoneInfo("America/New_York")
    first, last = {'regular': (570, 960), 'extended': (240, 1200), 'forex': (0, 1440)}[chart]
    opens = []
    for n in range(19):
        day = datetime(2026, 10, 26, tzinfo=tz) + timedelta(days=n)
        if day.weekday() >= 5 or (period == '1W' and day.weekday()):
            continue
        minutes = [first] if period in ('1D', '1W') else range(first, last, int(period))
        opens += [day.replace(hour=m // 60, minute=m % 60) for m in minutes]
    return opens


def __test_helper_run(runner, tmp_path, period, chart, events):
    """Run the script with stored events.

    :param runner: The runner fixture
    :param tmp_path: The test's directory
    :param period: The chart's timeframe
    :param chart: The chart's session
    :param events: The events of ``NASDAQ:AAPL`` by kind; a missing kind has none
    :return: The plots of every bar, the bar's open as ``MM-DD HH:MM`` New York time under ``time``
    """
    from datetime import datetime, time as dtime
    from zoneinfo import ZoneInfo
    from pynecore.core.corporate_events import EVENT_KINDS, CorporateEvents, save_events
    from pynecore.core.ohlcv import OHLCVWriter
    from pynecore.types.ohlcv import OHLCV

    save_events(tmp_path / 'events', CorporateEvents(
        'NASDAQ:AAPL', 'America/New_York', currency='USD', session_open=dtime(9, 30),
        events={kind: events.get(kind, []) for kind in EVENT_KINDS}))

    def feed(name, info, closes):
        """Write a daily feed with a close for every trading day."""
        path = tmp_path / f'{name}.ohlcv'
        with OHLCVWriter(path, '1D') as writer:
            for opened, price in zip(__test_helper_opens('1D', chart), closes, strict=True):
                writer.write(OHLCV(int(opened.timestamp()) * 1000, price, price, price, price, 1.0))
        info.save_toml(path.with_suffix('.toml'))
        return str(path)

    rates = __test_helper_syminfo('1D', chart)
    rates.ticker, rates.basecurrency, rates.currency = 'EURUSD', 'EUR', 'USD'
    security_data = {
        'D': feed('daily', __test_helper_syminfo('1D', chart), [1.0] * 15),
        # The rate of the n-th trading day is n
        'rate': feed('rate', rates, [float(n + 1) for n in range(15)]),
    }
    __test_helper_syminfo(period, chart).save_toml(tmp_path / 'chart.toml')
    bars = [OHLCV(int(opened.timestamp()) * 1000, 1.0, 1.0, 1.0, 1.0, 1.0)
            for opened in __test_helper_opens(period, chart)]
    rows = []
    for _, plots in runner(bars, syminfo_path=tmp_path / 'chart.toml', security_data=security_data,
                           events_dir=tmp_path / 'events').run_iter():
        row = dict(plots)
        row['time'] = datetime.fromtimestamp(row['time'] / 1000, ZoneInfo('America/New_York')) \
            .strftime('%m-%d %H:%M')
        rows.append(row)
    return rows


def __test_helper_shown(rows, name):
    """The bars a plot has a value on.

    :param rows: The plots of every bar
    :param name: The plot
    :return: The values by the bar's open
    """
    return {row['time']: row[name] for row in rows if row[name] == row[name]}


def __test_helper_cases(*cases):
    """Parameters of a timing test.

    :param cases: Tuples of the chart's timeframe, its session and the expected bar opens
    :return: The parametrize decorator
    """
    import pytest
    return pytest.mark.parametrize(
        ('period', 'chart', 'off', 'on'),
        [pytest.param(*case, id=f'{case[0]}_{case[1]}') for case in cases])


# Measured on TradingView (2026-12-31): the 2026-11-02 report of NASDAQ:AAPL, out at 16:30. The
# daily chart's lookahead_on is the one deliberate difference: TradingView shows it on 11-02.
@__test_helper_cases(
    ('5', 'forex', '11-02 16:30', '11-02 16:30'),
    ('5', 'extended', '11-02 16:30', '11-02 16:30'),
    ('60', 'extended', '11-02 16:00', '11-02 16:00'),
    ('60', 'regular', '11-03 09:30', '11-03 09:30'),
    ('1D', 'regular', '11-03 09:30', '11-03 09:30'),
    ('1W', 'regular', '11-09 09:30', '11-02 09:30'),
)
def __test_report_after_close__(runner, tmp_path, period, chart, off, on):
    """A report published after the close shows on the first bar that closes after it"""
    from datetime import date, time as dtime
    from pynecore.core.corporate_events import Earning
    rows = __test_helper_run(runner, tmp_path, period, chart, {
        'earnings': [Earning(date(2026, 11, 2), dtime(16, 30), actual=1.5, estimate=1.4)]})
    assert __test_helper_shown(rows, 'eps_off') == {off: 1.5}
    assert __test_helper_shown(rows, 'eps_on') == {on: 1.5}
    filled = __test_helper_shown(rows, 'estimate_filled')
    assert list(filled) == [row['time'] for row in rows if row['time'] >= off]
    assert set(filled.values()) == {1.4}


# Measured on TradingView (2026-12-31): NYSE:JPM reports at 06:45
@__test_helper_cases(
    ('5', 'forex', '11-02 06:45', '11-02 06:45'),
    ('60', 'regular', '11-02 09:30', '11-02 09:30'),
    ('1D', 'regular', '11-03 09:30', '11-02 09:30'),
)
def __test_report_before_open__(runner, tmp_path, period, chart, off, on):
    """A report published before the open shows on the day's own bars"""
    from datetime import date, time as dtime
    from pynecore.core.corporate_events import Earning
    rows = __test_helper_run(runner, tmp_path, period, chart, {
        'earnings': [Earning(date(2026, 11, 2), dtime(6, 45), actual=1.5, estimate=1.4)]})
    assert __test_helper_shown(rows, 'eps_off') == {off: 1.5}
    assert __test_helper_shown(rows, 'eps_on') == {on: 1.5}


def __test_report_without_a_minute__(runner, tmp_path):
    """A report of a known part of the day shows where its exact minute would on regular bars"""
    from datetime import date
    from pynecore.core.corporate_events import Earning
    rows = __test_helper_run(runner, tmp_path, '60', 'regular', {'earnings': [
        Earning(date(2026, 10, 27), when='before_open', actual=1.0, estimate=1.0),
        Earning(date(2026, 11, 2), when='after_close', actual=2.0, estimate=1.0),
        Earning(date(2026, 11, 5), when='unknown', actual=3.0, estimate=1.0),
    ]})
    assert __test_helper_shown(rows, 'eps_off') == {
        '10-27 09:30': 1.0, '11-03 09:30': 2.0, '11-05 09:30': 3.0}


# Measured on TradingView (2026-12-31): dividends of NASDAQ:AAPL on its own and on EURUSD charts
@__test_helper_cases(
    ('5', 'forex', '11-09 00:00', '11-09 00:00'),
    ('60', 'extended', '11-09 04:00', '11-09 04:00'),
    ('60', 'regular', '11-09 09:30', '11-09 09:30'),
    ('1D', 'regular', '11-10 09:30', '11-09 09:30'),
)
def __test_dividend_and_split_bar__(runner, tmp_path, period, chart, off, on):
    """A dividend and a split show from the midnight of their day"""
    from datetime import date
    from pynecore.core.corporate_events import Dividend, Split
    rows = __test_helper_run(runner, tmp_path, period, chart, {
        'dividends': [Dividend(date(2026, 11, 9), 0.27)], 'splits': [Split(date(2026, 11, 9), 4, 1)]})
    assert __test_helper_shown(rows, 'div_off') == {off: 0.27}
    assert __test_helper_shown(rows, 'div_on') == {on: 0.27}
    assert __test_helper_shown(rows, 'split_num') == {off: 4.0}
    assert __test_helper_shown(rows, 'split_den') == {off: 1.0}


def __test_first_bar_shows_the_last_earlier_event__(runner, tmp_path):
    """The first bar answers with the last event before the chart even with gaps_on"""
    from datetime import date
    from pynecore.core.corporate_events import Dividend
    rows = __test_helper_run(runner, tmp_path, '1D', 'regular', {
        'dividends': [Dividend(date(2026, 5, 11), 0.26), Dividend(date(2026, 8, 10), 0.27)]})
    assert __test_helper_shown(rows, 'div_off') == {'10-26 09:30': 0.27}
    assert [row['div_filled'] for row in rows] == [0.27] * 15


def __test_future_event_stays_hidden__(runner, tmp_path):
    """A declared event whose day has not come does not show on any bar"""
    from datetime import date
    from pynecore.core.corporate_events import Dividend
    rows = __test_helper_run(runner, tmp_path, '1D', 'regular', {
        'dividends': [Dividend(date(2026, 11, 16), 0.27)]})
    assert len(rows) == 15
    for name in ('div_off', 'div_on', 'div_filled'):
        assert __test_helper_shown(rows, name) == {}


def __test_events_of_one_week_read_as_one__(runner, tmp_path):
    """A weekly bar shows the smallest actual, the first estimate and the last dividend"""
    from datetime import date, time as dtime
    from pynecore.core.corporate_events import Dividend, Earning
    rows = __test_helper_run(runner, tmp_path, '1W', 'regular', {
        'earnings': [Earning(date(2026, 11, 3), dtime(7), actual=1.0, estimate=5.0),
                     Earning(date(2026, 11, 5), dtime(7), actual=2.0, estimate=6.0)],
        'dividends': [Dividend(date(2026, 11, 3), 0.1), Dividend(date(2026, 11, 5), 0.2)]})
    assert __test_helper_shown(rows, 'eps_off') == {'11-09 09:30': 1.0}
    assert __test_helper_shown(rows, 'estimate_filled') == {'11-09 09:30': 5.0}
    assert __test_helper_shown(rows, 'div_on') == {'11-02 09:30': 0.2}


def __test_converted_value_keeps_the_rate_of_its_day__(runner, tmp_path):
    """A value kept by gaps_off stays at the exchange rate of the event's own day"""
    from datetime import date
    from pynecore.core.corporate_events import Dividend
    rows = __test_helper_run(runner, tmp_path, '1D', 'regular', {
        'dividends': [Dividend(date(2026, 10, 29), 0.9), Dividend(date(2026, 11, 9), 1.1)]})
    # The rate file's close of the day before the ex-date is the 3rd and the 10th
    expected = [0.9 / 3] * 7 + [1.1 / 10] * 4
    got = [row['div_eur'] for row in rows if row['div_eur'] == row['div_eur']]
    assert got == expected


def __test_security_context_reads_the_events__(runner, tmp_path):
    """A request.security context finds the run's event files from its own process"""
    from datetime import date
    from pynecore.core.corporate_events import Dividend
    rows = __test_helper_run(runner, tmp_path, '60', 'regular', {
        'dividends': [Dividend(date(2026, 11, 9), 0.27)]})
    shown = __test_helper_shown(rows, 'div_context')
    assert set(shown.values()) == {0.27}
    assert min(shown) == '11-10 15:30'

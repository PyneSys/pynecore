"""
@pyne

Corporate events that are downloaded while a live run goes on
"""
from pynecore.lib import barmerge, close, dividends, plot, request, script, syminfo


@script.indicator(title="Live Corporate Events", shorttitle="LCE")
def main():
    sym = "NASDAQ:AAPL"
    plot(request.dividends(sym, dividends.gross, gaps=barmerge.gaps_on), "new")
    plot(request.dividends(sym, dividends.gross), "last")
    # The same call in a context of its own process
    plot(request.security(syminfo.tickerid, "120", request.dividends(sym, dividends.gross) + close * 0),
         "context")


# Every timestamp here is Unix MILLISECONDS.
__test_helper_T0 = 1_796_083_200_000  # 2026-12-01T00:00:00 UTC
__test_helper_HOUR = 3_600_000
# 20 hours of history, then live bars from 20:00 on
__test_helper_HISTORY = 20
__test_helper_HOURS = 32


def __test_helper_bar(hour, is_closed=True):
    """A one-hour bar.

    :param hour: Hours since the first bar
    :param is_closed: Whether the bar has ended
    :return: The bar
    """
    from pynecore.types.ohlcv import OHLCV
    return OHLCV(__test_helper_T0 + hour * __test_helper_HOUR, 1.0, 1.0, 1.0, 1.0, 1.0,
                 is_closed=is_closed)


def __test_helper_store(events_dir, *days):
    """Store the dividends of NASDAQ:AAPL as a download in another process does.

    :param events_dir: Directory of the event files
    :param days: Tuples of the day of December 2026 and the amount
    """
    from datetime import date
    from pynecore.core.corporate_events import CorporateEvents, Dividend, save_events

    save_events(events_dir, CorporateEvents('NASDAQ:AAPL', 'Etc/UTC', events={
        'dividends': [Dividend(date(2026, 12, day), gross) for day, gross in days]}))


def __test_helper_run(script_path, syminfo, tmp_path, changes):
    """Run the script live, and change the event file after some of the updates.

    Every live bar comes as a forming update and a close.

    :param script_path: The script
    :param syminfo: Symbol info of the chart
    :param tmp_path: The test's directory, with the event files in ``events``
    :param changes: What to call after an update, by its ``(hour, is_closed)``
    :return: The plots by ``(hour, is_closed)``
    """
    import itertools
    import sys
    from pathlib import Path
    from pynecore.core.ohlcv import OHLCVWriter
    from pynecore.core.script_runner import LIVE_TRANSITION, ScriptRunner

    sys.modules.pop(Path(script_path).stem, None)
    syminfo.prefix, syminfo.ticker, syminfo.type = 'PYTEST', 'CHART', 'crypto'
    syminfo.period, syminfo.timezone = '60', 'UTC'
    syminfo.opening_hours, syminfo.session_starts, syminfo.session_ends = [], [], []
    feed = tmp_path / 'feed.ohlcv'
    with OHLCVWriter(feed, '60') as writer:
        for hour in range(__test_helper_HOURS):
            writer.write(__test_helper_bar(hour))
    syminfo.save_toml(feed.with_suffix('.toml'))

    history = [__test_helper_bar(hour) for hour in range(__test_helper_HISTORY)]
    live = [__test_helper_bar(hour, closed) for hour in range(__test_helper_HISTORY, __test_helper_HOURS)
            for closed in (False, True)]
    runner = ScriptRunner(
        script_path, itertools.chain(history, [LIVE_TRANSITION], live), syminfo,
        security_data={'120': str(feed)}, live=True, events_dir=tmp_path / 'events',
        last_bar_index=__test_helper_HISTORY - 1, last_bar_time=history[-1].timestamp)
    shown = {}
    for candle, plots in runner.run_iter(yield_ticks=True):
        key = (candle.timestamp - __test_helper_T0) // __test_helper_HOUR, candle.is_closed
        shown[key] = dict(plots)
        if key[0] >= __test_helper_HISTORY and key in changes:
            changes[key]()
    return shown


def __test_helper_with_value(shown, name):
    """The updates a plot has a value on.

    :param shown: The plots by update
    :param name: The plot
    :return: The values by update
    """
    return {key: plots[name] for key, plots in shown.items() if plots[name] == plots[name]}


def __test_event_downloaded_before_its_bar__(script_path, module_key, syminfo, tmp_path):
    """An event stored while the run goes on shows on its own bar, in a context's process too"""
    import sys
    sys.modules.pop(module_key, None)
    __test_helper_store(tmp_path / 'events', (1, 0.25))
    shown = __test_helper_run(script_path, syminfo, tmp_path, {
        (22, True): lambda: __test_helper_store(tmp_path / 'events', (1, 0.25), (2, 0.5))})
    # The ex-date of 12-02 begins with hour 24. The first chart bar shows the earlier event.
    assert __test_helper_with_value(shown, 'new') == {
        (0, True): 0.25, (24, False): 0.5, (24, True): 0.5}
    assert {shown[key]['last'] for key in shown if key[0] < 24} == {0.25}
    assert {shown[key]['last'] for key in shown if key[0] >= 24} == {0.5}
    assert shown[(23, True)]['context'] == 0.25
    assert shown[(26, True)]['context'] == 0.5


def __test_event_downloaded_after_its_bar__(script_path, module_key, syminfo, tmp_path):
    """A late event shows on the first bar after its download, and a bar never changes midway"""
    import sys
    sys.modules.pop(module_key, None)
    __test_helper_store(tmp_path / 'events', (1, 0.25))
    shown = __test_helper_run(script_path, syminfo, tmp_path, {
        (26, False): lambda: __test_helper_store(tmp_path / 'events', (1, 0.25), (2, 0.5))})
    assert __test_helper_with_value(shown, 'new') == {
        (0, True): 0.25, (27, False): 0.5, (27, True): 0.5}
    assert shown[(26, True)]['last'] == 0.25
    assert shown[(27, False)]['last'] == 0.5


def __test_renewed_file_without_news_shows_nothing__(script_path, module_key, syminfo, tmp_path):
    """A download that brings no new event does not show the last one again"""
    import sys
    sys.modules.pop(module_key, None)
    __test_helper_store(tmp_path / 'events', (1, 0.25))
    shown = __test_helper_run(script_path, syminfo, tmp_path, {
        (26, True): lambda: __test_helper_store(tmp_path / 'events', (1, 0.3))})
    assert __test_helper_with_value(shown, 'new') == {(0, True): 0.25}
    assert shown[(26, True)]['last'] == 0.25
    assert shown[(27, True)]['last'] == 0.3


def __test_spoiled_or_deleted_file_does_not_stop_the_run__(
        script_path, module_key, syminfo, tmp_path, caplog):
    """A live run goes on with the events it has, and takes over the repaired file"""
    import logging
    import sys
    from pynecore.core.corporate_events import events_path
    sys.modules.pop(module_key, None)
    events_dir = tmp_path / 'events'
    path = events_path(events_dir, 'NASDAQ:AAPL')
    __test_helper_store(events_dir, (1, 0.25))

    def repair():
        """Write the file anew."""
        path.unlink(missing_ok=True)
        __test_helper_store(events_dir, (1, 0.25), (2, 0.5))

    with caplog.at_level(logging.WARNING, logger='pynecore.core.corporate_events'):
        shown = __test_helper_run(script_path, syminfo, tmp_path, {
            (21, True): lambda: path.write_text('version = ', encoding='utf-8'),
            (23, True): path.unlink,
            (26, True): repair})
    assert {shown[key]['last'] for key in shown if key[0] <= 26} == {0.25}
    assert {shown[key]['last'] for key in shown if key[0] > 26} == {0.5}
    warnings = [r for r in caplog.records if r.name == 'pynecore.core.corporate_events']
    assert len(warnings) == 1, "one warning for one spoiled file"
    assert str(path) in warnings[0].getMessage()

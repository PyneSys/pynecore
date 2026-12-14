"""
@pyne

Intraday grids on corrected session dates
"""
from pynecore.lib import barmerge, plot, request, script, syminfo, time


@script.indicator(title="Corrected Session Grid", shorttitle="CSG")
def main():
    plot(time("30"), "t30")
    plot(time("60"), "t60")
    plot(request.security(syminfo.tickerid, "30", time), "off_t30")
    plot(request.security(syminfo.tickerid, "60", time), "off_t60")
    plot(request.security(syminfo.tickerid, "30", time, lookahead=barmerge.lookahead_on), "on_t30")
    plot(request.security(syminfo.tickerid, "60", time, lookahead=barmerge.lookahead_on), "on_t60")


# The ``lookahead_off`` columns of the first day read context history from before the
# chart's first bar, which TradingView has and the test feed does not.
__test_helper_HISTORY_COLUMNS = ("off_t30", "off_t60")
__test_helper_FIRST_FULL_DAY = "2025-11-26"


def __test_helper_run(runner, csv_reader, tmp_path, batched):
    """Run the script on the TradingView TVC:VIX 15 bars of 2025-11-25 .. 2025-11-28.

    :param runner: The ``runner`` fixture.
    :param csv_reader: The ``csv_reader`` fixture.
    :param tmp_path: The ``tmp_path`` fixture.
    :param batched: Hand the runner a chart bar window, which arms the historical
        developing batch of the ``lookahead_on`` contexts.
    :return: ``(chart bar, plot values)`` per chart bar.
    """
    import shutil
    from pathlib import Path

    from pynecore.core.ohlcv import ChartBarWindow, OHLCVWriter

    syminfo_path = Path(__file__).parent / "data" / "test_109_corrected_session_grid.toml"
    with csv_reader("test_109_corrected_session_grid.csv", subdir="data") as cr:
        bars = list(cr)
    # The same-symbol contexts aggregate the chart's own feed file
    path = tmp_path / "chart15.ohlcv"
    with OHLCVWriter(path, "15") as w:
        for bar in bars:
            w.write(bar)
    shutil.copy(syminfo_path, path.with_suffix(".toml"))
    kwargs = {"chart_data_path": path}
    feed = iter(bars)
    if batched:
        window = ChartBarWindow(path, bars[0].timestamp, bars[-1].timestamp)
        kwargs.update(last_bar_index=len(bars) - 1, last_bar_time=bars[-1].timestamp,
                      chart_bar_window=window)
        feed = window.bars()
    extras = {bar.timestamp: bar.extra_fields for bar in bars}
    return [(candle, dict(values), extras[candle.timestamp])
            for candle, values in runner(feed, syminfo_path=syminfo_path,
                                         **kwargs).run_iter()]


def __test_helper_check(rows):
    """Every grid column equals TradingView's on every chart bar.

    :param rows: The rows of one run.
    """
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ct = ZoneInfo("America/Chicago")
    compared = 0
    for candle, values, expected in rows:
        day = datetime.fromtimestamp(candle.timestamp / 1000, ct).strftime("%Y-%m-%d")
        for column, want in expected.items():
            if column in __test_helper_HISTORY_COLUMNS and day < __test_helper_FIRST_FULL_DAY:
                continue
            got = values[column]
            assert got == want, (
                f"{datetime.fromtimestamp(candle.timestamp / 1000, ct)}: {column} = "
                f"{datetime.fromtimestamp(got / 1000, ct)}, TradingView "
                f"{datetime.fromtimestamp(want / 1000, ct)}")
            compared += 1
    assert compared == 872, f"compared {compared} values"


def __test_corrected_session_keeps_the_grid__(runner, csv_reader, tmp_path, log):
    """A holiday trading through the weekday pause keeps one intraday grid, as on TradingView.

    TVC:VIX trades 02:15-08:26 and 08:30-15:16 CT, with a grid origin at each open.
    Its 2025-11-27 holiday session runs 02:15-10:30 without the pause, and
    TradingView runs the 30 and 60 grids on from 02:15 (30: 08:15, 08:45; 60:
    08:15, 09:15) for ``time(tf)`` and same-symbol ``request.security``. The
    early-close 2025-11-28 keeps the pause and restarts both at 08:30. The bar stamps
    used the weekday origins on every date, so the holiday's 30 grid restarted at
    08:30. MEASURED on TVC:VIX 15 (2025-06 .. 2026-12): after the fix every grid
    column matches on all 20364 bars; this file holds four days of that export.
    """
    __test_helper_check(__test_helper_run(runner, csv_reader, tmp_path, batched=False))


def __test_corrected_session_keeps_the_grid_batched__(runner, csv_reader, tmp_path, log):
    """The developing batch stamps a corrected session's periods like the bar closes do.

    With the context bar closes already on the corrected grid and the stamps still
    on the weekday one, the batch published no round for the holiday's 08:30 chart
    bar and the run stopped with I0004 "the developing batch published no round".
    """
    __test_helper_check(__test_helper_run(runner, csv_reader, tmp_path, batched=True))

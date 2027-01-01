"""
@pyne

Live security at a session open

Contexts of another stock on a live one-minute chart, over a night: what they read while
the day's first bar has not closed yet, and in a minute without a trade.
"""
from pynecore.lib import barmerge, close, plot, request, script


@script.indicator(title="Live session open", shorttitle="LSO")
def main():
    plot(request.security("EXCH:STK", "2", close), "two")
    plot(request.security("EXCH:STK", "2", close, gaps=barmerge.gaps_on), "two_gaps")
    plot(request.security("EXCH:STK", "60", close), "hour")
    plot(request.security("EXCH:QUIET", "1", close), "quiet")
    plot(request.security("EXCH:QUIET", "1", close, gaps=barmerge.gaps_on), "quiet_gaps")


import pytest  # noqa: E402


@pytest.mark.parametrize('live', [pytest.param(False, id='backtest'),
                                  pytest.param(True, id='live')])
def __test_value_of_the_last_session_lives_on_after_the_open__(
        script_path, module_key, tmp_path, live):
    """Until a context's next bar closes, its last value lives on, over the night as well.

    The 2-minute slot before the 09:30 open (09:28) and the hourly one trade nothing, and
    the quiet stock trades nothing at 15:57-15:59 and 09:30-09:31 either. A live run waited
    for those bars and then read ``na``. ``gaps_on`` gives a value only where a bar closed.
    """
    from ._stock_market import SHORTEST_WAIT_SECONDS, ny, run, stock_syminfo

    rows, took = run(
        script_path, module_key, tmp_path, live=live, chart=stock_syminfo("CHART", "1"),
        chart_opens=[ny(14, 15, 57), ny(14, 15, 58), ny(14, 15, 59),
                     ny(15, 9, 30), ny(15, 9, 31), ny(15, 9, 32), ny(15, 9, 33)],
        history=3,
        feeds={
            "STK:2": {ny(14, 15, 54): 1554.0, ny(14, 15, 56): 1556.0, ny(14, 15, 58): 1558.0,
                      ny(15, 9, 30): 930.0, ny(15, 9, 32): 932.0},
            "STK:60": {ny(14, 13, 30): 1330.0, ny(14, 14, 30): 1430.0, ny(14, 15, 30): 1530.0},
            # The first bar after the history proves that nothing traded at 15:59
            "QUIET:1": {ny(14, 15, 50): 1550.0, ny(15, 9, 32): 932.0, ny(15, 9, 33): 933.0},
        })

    assert [r["two"] for r in rows] == [1556.0, 1556.0, 1558.0, 1558.0, 930.0, 930.0, 932.0]
    assert [r["two_gaps"] for r in rows] == [1556.0, None, 1558.0, None, 930.0, None, 932.0]
    assert [r["hour"] for r in rows] == [1430.0, 1430.0] + 5 * [1530.0]
    assert [r["quiet"] for r in rows] == 5 * [1550.0] + [932.0, 933.0]
    assert [r["quiet_gaps"] for r in rows] == [1550.0, None, None, None, None, 932.0, 933.0]
    assert took < SHORTEST_WAIT_SECONDS

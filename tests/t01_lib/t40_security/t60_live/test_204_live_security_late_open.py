"""
@pyne

Live security on a day that opens late

Contexts of a stock that opens at 11:00 instead of 09:30, on a feed that counts its bars
from that open: its hourly bars are 11:00 and 12:00, not the usual 10:30 and 11:30.
"""
from pynecore.lib import array, close, plot, request, script


@script.indicator(title="Live late open", shorttitle="LLO")
def main():
    plot(request.security("EXCH:STK", "60", close), "hour")
    plot(request.security("EXCH:STK", "20", close), "last")
    vals = request.security_lower_tf("EXCH:STK", "20", close)
    plot(array.size(vals), "n")
    plot(array.last(vals), "newest")


import pytest  # noqa: E402


def __test_helper_late_syminfo(ticker, period):
    """The stock opening at 11:00 on Wednesday the 15th"""
    from datetime import date, time

    from pynecore.core.syminfo import SymInfoInterval

    from ._stock_market import stock_syminfo

    info = stock_syminfo(ticker, period)
    info.session_corrections = {
        date(2025, 1, 15): (SymInfoInterval(day=2, start=time(11), end=time(16)),)}
    return info


@pytest.mark.parametrize('live', [pytest.param(False, id='backtest'),
                                  pytest.param(True, id='live')])
def __test_bars_counted_from_a_late_open_arrive_in_time__(script_path, module_key, tmp_path, live):
    """A bar counted from the late open is read by the chart bar it closes in.

    A live run went by the usual hours, where no bar closes at 12:00, and read the 11:00 bar
    half an hour late.
    """
    from ._stock_market import SHORTEST_WAIT_SECONDS, ny, run

    rows, took = run(
        script_path, module_key, tmp_path, live=live, chart=__test_helper_late_syminfo("CHART", "30"),
        chart_opens=[ny(14, 15), ny(14, 15, 30), ny(15, 11), ny(15, 11, 30), ny(15, 12),
                     ny(15, 12, 30), ny(15, 13)],
        history=2, syminfo_of=__test_helper_late_syminfo,
        feeds={
            "STK:60": {ny(14, 14, 30): 1430.0, ny(14, 15, 30): 1530.0, ny(15, 11): 1100.0,
                       ny(15, 12): 1200.0, ny(15, 13): 1300.0},
            "STK:20": {ny(14, 14, 50): 1450.0, ny(14, 15, 10): 1510.0, ny(14, 15, 30): 1530.0,
                       ny(14, 15, 50): 1550.0, ny(15, 11): 1100.0, ny(15, 11, 20): 1120.0,
                       ny(15, 11, 40): 1140.0, ny(15, 12): 1200.0, ny(15, 12, 20): 1220.0,
                       ny(15, 12, 40): 1240.0, ny(15, 13): 1300.0, ny(15, 13, 20): 1320.0},
        })

    assert [r["hour"] for r in rows] == [1430.0, 1530.0, 1530.0, 1100.0, 1100.0, 1200.0, 1200.0]
    newest = [1510.0, 1550.0, 1100.0, 1140.0, 1200.0, 1240.0, 1300.0]
    assert [r["last"] for r in rows] == newest
    assert [r["newest"] for r in rows] == newest
    assert [r["n"] for r in rows] == [2, 2, 1, 2, 1, 2, 1]
    assert took < SHORTEST_WAIT_SECONDS


@pytest.mark.parametrize('live', [pytest.param(False, id='backtest'),
                                  pytest.param(True, id='live')])
def __test_bar_of_the_hours_before_a_late_open_is_not_waited_for__(
        script_path, module_key, tmp_path, live):
    """The chart bar closing at 11:30 does not wait for an hourly bar that opens at 10:30.

    The hourly feed ends the evening before, so nothing proves that the bar is missing: a
    live run spent its whole wait on it.
    """
    from ._stock_market import SHORTEST_WAIT_SECONDS, ny, run

    rows, took = run(
        script_path, module_key, tmp_path, live=live, chart=__test_helper_late_syminfo("CHART", "30"),
        chart_opens=[ny(14, 15), ny(14, 15, 30), ny(15, 11)],
        history=2, syminfo_of=__test_helper_late_syminfo,
        feeds={
            "STK:60": {ny(14, 14, 30): 1430.0, ny(14, 15, 30): 1530.0},
            "STK:20": {ny(14, 15, 10): 1510.0, ny(14, 15, 50): 1550.0, ny(15, 11): 1100.0, ny(15, 11, 20): 1120.0},
        })

    assert [r["hour"] for r in rows] == [1430.0, 1530.0, 1530.0]
    assert took < SHORTEST_WAIT_SECONDS

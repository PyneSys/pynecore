"""
@pyne

Live lower timeframe within a stock's session

Lower-timeframe contexts of a stock on a live daily chart, whose bar opens and closes with
the session, not at midnight.
"""
from pynecore.lib import array, barmerge, close, plot, request, script


@script.indicator(title="Live LTF session", shorttitle="LLS")
def main():
    plot(request.security("EXCH:STK", "60", close), "last")
    plot(request.security("EXCH:STK", "60", close, lookahead=barmerge.lookahead_on), "first")
    vals = request.security_lower_tf("EXCH:STK", "60", close)
    plot(array.size(vals), "n")
    plot(array.sum(vals), "sum")


import pytest  # noqa: E402


@pytest.mark.parametrize('live', [pytest.param(False, id='backtest'),
                                  pytest.param(True, id='live')])
def __test_daily_stock_bar_holds_its_whole_session__(script_path, module_key, tmp_path, live):
    """A daily stock bar reads its session's last intrabar, and all seven in the array.

    The bar opens at 09:30 and closes at 16:00 with the half-hour bar of 15:30. A live run
    took the bar's open for its end and read the day's first intrabar.
    """
    from ._stock_market import SHORTEST_WAIT_SECONDS, ny, run, stock_syminfo

    days = (13, 14, 15, 16)
    rows, took = run(
        script_path, module_key, tmp_path, live=live, chart=stock_syminfo("CHART", "1D"),
        chart_opens=[ny(day, 9, 30) for day in days], history=2,
        feeds={"STK:60": {ny(day, 9 + i, 30): day * 100.0 + i for day in days for i in range(7)}})

    assert [r["last"] for r in rows] == [1306.0, 1406.0, 1506.0, 1606.0]
    assert [r["first"] for r in rows] == [1300.0, 1400.0, 1500.0, 1600.0]
    assert [r["n"] for r in rows] == [7, 7, 7, 7]
    assert [r["sum"] for r in rows] == [day * 700.0 + 21.0 for day in days]
    assert took < SHORTEST_WAIT_SECONDS

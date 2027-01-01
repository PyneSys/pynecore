"""
@pyne

Live lower timeframe off the chart's grid

Two-minute intrabars on a live 3-minute chart: every other chart bar closes inside an
intrabar, which then belongs to the next chart bar.
"""
from pynecore.lib import array, close, plot, request, script


@script.indicator(title="Live LTF off grid", shorttitle="LLOG")
def main():
    vals = request.security_lower_tf("EXCH:STK", "2", close)
    plot(array.size(vals), "n")
    plot(array.first(vals), "first")
    plot(array.last(vals), "last")
    steps = request.security_lower_tf("EXCH:STK", "2", close - close[1])
    plot(array.last(steps), "step")


import pytest  # noqa: E402


@pytest.mark.parametrize('live', [pytest.param(False, id='backtest'),
                                  pytest.param(True, id='live')])
def __test_straddling_intrabar_joins_the_chart_bar_it_closes_in__(
        script_path, module_key, tmp_path, live):
    """An intrabar that straddles a chart close is in the next chart bar's array only.

    The intrabar of 09:32 closes at 09:34. In the array of the chart bar that closes at
    09:33 its close would be a price from the future, and a live run put it there.
    """
    from ._stock_market import SHORTEST_WAIT_SECONDS, ny, run, stock_syminfo

    rows, took = run(
        script_path, module_key, tmp_path, live=live, chart=stock_syminfo("CHART", "3"),
        chart_opens=[ny(15, 9, 30 + 3 * i) for i in range(6)], history=3,
        feeds={"STK:2": {ny(15, 9, 30 + 2 * i): float(i * i) for i in range(9)}})

    assert [r["n"] for r in rows] == [1, 2, 1, 2, 1, 2]
    assert [r["first"] for r in rows] == [0.0, 1.0, 9.0, 16.0, 36.0, 49.0]
    assert [r["last"] for r in rows] == [0.0, 4.0, 9.0, 25.0, 36.0, 64.0]
    assert [r["step"] for r in rows] == [None, 3.0, 5.0, 9.0, 11.0, 15.0]
    assert took < SHORTEST_WAIT_SECONDS

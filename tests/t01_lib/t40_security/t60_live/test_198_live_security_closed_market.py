"""
@pyne

Live security of a closed market

Contexts of a stock on a live round-the-clock hourly chart, through the stock's night.
"""
from pynecore.lib import array, barmerge, close, plot, request, script


@script.indicator(title="Live closed market", shorttitle="LCM")
def main():
    plot(request.security("EXCH:STK", "60", close), "same")
    plot(request.security("EXCH:STK", "30", close), "last")
    plot(request.security("EXCH:STK", "30", close, lookahead=barmerge.lookahead_on), "first")
    plot(array.size(request.security_lower_tf("EXCH:STK", "30", close)), "n")


import pytest  # noqa: E402


@pytest.mark.parametrize('live', [pytest.param(False, id='backtest'),
                                  pytest.param(True, id='live')])
def __test_closed_market_is_not_waited_for__(script_path, module_key, tmp_path, syminfo, live):
    """Through a stock's night its value stays, and no chart bar waits for a bar of it.

    The feed ends with the session, so nothing ever proves that a night bar is missing: a
    live run that asked for one spent its whole wait on it.
    """
    from ._stock_market import SHORTEST_WAIT_SECONDS, ny, run

    syminfo.period = "60"
    rows, took = run(
        script_path, module_key, tmp_path, live=live, chart=syminfo,
        chart_opens=[ny(14, hour) for hour in range(13, 24)], history=2,
        feeds={"STK:30": {ny(14, 9, 30) + i * 1_800_000: float(i) for i in range(13)},
               "STK:60": {ny(14, 9, 30) + i * 3_600_000: float(i) for i in range(7)}})

    assert [r["same"] for r in rows] == [3.0, 4.0] + 9 * [6.0]
    assert [r["last"] for r in rows] == [8.0, 10.0] + 9 * [12.0]
    assert [r["first"] for r in rows] == [7.0, 9.0, 11.0] + 8 * [12.0]
    assert [r["n"] for r in rows] == [2, 2, 2] + 8 * [0]
    assert took < SHORTEST_WAIT_SECONDS

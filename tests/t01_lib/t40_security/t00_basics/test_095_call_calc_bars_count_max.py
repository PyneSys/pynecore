"""
@pyne

Several ``calc_bars_count`` limits combine by their maximum
"""
import pytest

from pynecore.lib import bar_index, close, input, plot, request, script, syminfo, timeframe


@script.indicator(title="Call Calc Bars Count Max", shorttitle="CCBCM", calc_bars_count=6)
def main(first=input.int(4, "First"), second=input.int(8, "Second"),
         hidden=input.int(20, "Hidden"), on=input.bool(False, "On")):
    a = request.security(syminfo.tickerid, timeframe.period, close, calc_bars_count=first)
    b = request.security(syminfo.tickerid, timeframe.period, close, calc_bars_count=second)
    c = close
    if on:
        c = request.security(syminfo.tickerid, timeframe.period, close, calc_bars_count=hidden)
    plot(bar_index, "bi")
    plot(a + b + c, "sum")


def __test_helper_chart_bars():
    """Thirty rising hourly bars."""
    from pynecore.types.ohlcv import OHLCV
    bars = []
    for i in range(30):
        c = 100.0 + i
        bars.append(OHLCV(timestamp=1_735_689_600_000 + i * 3_600_000,
                          open=c, high=c + 1.0, low=c - 1.0, close=c, volume=1.0))
    return bars


@pytest.mark.parametrize('first,second,expected', [
    pytest.param(4, 8, 8, id='larger_call_second'),
    pytest.param(8, 4, 8, id='larger_call_first'),
    pytest.param(3, 5, 6, id='declaration_larger'),
    pytest.param(7, 2, 7, id='call_larger_than_declaration'),
])
def __test_largest_count_wins__(runner, log, first, second, expected):
    """The script calculates the largest of the declared and the chart-feed call counts.

    MEASURED on TradingView (BINANCE:BTCUSDT 30, 2026-12-08): two global calls of 42 and
    100 calculate 100 bars, a declaration of 100 with a call of 42 and a declaration of
    42 with a call of 100 both calculate 100. A call behind an ``if`` (its count 20 here,
    its branch off) adds nothing.
    """
    import os
    os.environ['PYNE_SAVE_SCRIPT_TOML'] = '0'
    bars = __test_helper_chart_bars()
    r = runner(bars, last_bar_index=len(bars) - 1,
               inputs={"first": first, "second": second})
    rows = [(candle.timestamp, dict(plots)) for candle, plots in r.run_iter()]
    assert [ts for ts, _ in rows] == [bar.timestamp for bar in bars[-expected:]]
    assert [row["bi"] for _, row in rows] == [float(i) for i in range(expected)]
    assert [row["sum"] for _, row in rows] == [3 * bar.close for bar in bars[-expected:]]
    log.info(f"{expected} bars calculated")

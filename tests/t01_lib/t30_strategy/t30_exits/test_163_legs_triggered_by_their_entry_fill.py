"""
@pyne

Exit legs their entry's fill triggers at once run stops first, each kind nearest first

The fill price is already beyond both levels, so both legs fill at that price. The order is the
one of the bar-open gap batch, not the order of the calls.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29), two exits of one entry in either
order: 17720 of 17720 market entries and 17740 of 17740 stop entries inside the bar.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Legs Triggered By Their Entry Fill",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main(mode=input.int(1, "Mode"), intrabar=input.bool(False, "Intrabar")):
    if bar_index == 1:
        if intrabar:
            strategy.order('E', strategy.long, 6, stop=110.0)
        else:
            strategy.order('E', strategy.long, 6)
        if mode == 1:
            strategy.exit('X', 'E', qty=1, limit=106.0)
            strategy.exit('Y', 'E', qty=2, limit=107.0)
        if mode == 2:
            strategy.exit('X', 'E', qty=1, limit=107.0)
            strategy.exit('Y', 'E', qty=2, limit=106.0)
        if mode == 3:
            strategy.exit('X', 'E', qty=1, limit=107.0)
            strategy.exit('Y', 'E', qty=2, stop=114.0)
        if mode == 4:
            strategy.exit('X', 'E', qty=1, stop=114.0)
            strategy.exit('Y', 'E', qty=2, limit=107.0)
        if mode == 5:
            strategy.exit('X', 'E', qty=1, stop=114.0)
            strategy.exit('Y', 'E', qty=2, stop=113.0)
        if mode == 6:
            strategy.exit('X', 'E', qty=1, stop=113.0)
            strategy.exit('Y', 'E', qty=2, stop=114.0)


def __test_helper_run(runner, rows, **inputs):
    """Run ``main`` over ``(open, high, low, close)`` rows and return the closed trades."""
    bars = [OHLCV(timestamp=1704067200000 + i * 1800000, open=o, high=h, low=lo, close=c, volume=10.0)
            for i, (o, h, lo, c) in enumerate(rows)]
    trades = []
    for _candle, _plot, new_closed in runner(bars, inputs=inputs).run_iter():
        trades.extend(new_closed)
    return trades


def __test_helper_flat(price, count):
    """``count`` bars that do not move off ``price``."""
    return [(price, price, price, price)] * count


@pytest.mark.parametrize('intrabar', [False, True], ids=['at_the_open', 'inside_the_bar'])
@pytest.mark.parametrize('mode, expected', [
    pytest.param(1, ['Y', 'X'], id='limits_farther_issued_first'),
    pytest.param(2, ['X', 'Y'], id='limits_nearer_issued_first'),
    pytest.param(3, ['Y', 'X'], id='limit_issued_before_stop'),
    pytest.param(4, ['X', 'Y'], id='stop_issued_before_limit'),
    pytest.param(5, ['Y', 'X'], id='stops_farther_issued_first'),
    pytest.param(6, ['X', 'Y'], id='stops_nearer_issued_first'),
])
def __test_triggered_legs_fill_stops_first_and_nearest_first__(runner, mode, expected, intrabar):
    """
    E fills at 110, beyond both exits: they fill there in the order of the gap batch.
    """
    start = 100.0 if intrabar else 110.0
    rows = [*__test_helper_flat(100.0, 2), (start, 111.0, start, 111.0), *__test_helper_flat(111.0, 1)]
    trades = __test_helper_run(runner, rows, mode=mode, intrabar=intrabar)
    assert [t.exit_id for t in trades] == expected
    assert [round(t.exit_price, 5) for t in trades] == [110.0, 110.0]

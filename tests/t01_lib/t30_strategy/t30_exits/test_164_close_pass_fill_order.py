"""
@pyne

The close pass fills stops first, then limits, each kind from the level nearest the close

Under ``process_orders_on_close`` two exits whose levels the close is beyond fill at the close
in the order of the bar-open gap batch, not in the order of the calls.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29), the entry filling in the same pass
and an older entry, 17718 of 17718 cycles each.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Close Pass Fill Order",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
    process_orders_on_close=True,
)
def main(mode=input.int(1, "Mode"), older=input.bool(False, "Older")):
    if bar_index == (0 if older else 1):
        strategy.order('E', strategy.long, 6)
    if bar_index == 1:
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


@pytest.mark.parametrize('older', [False, True], ids=['entry_of_this_pass', 'older_entry'])
@pytest.mark.parametrize('mode, expected', [
    pytest.param(1, ['Y', 'X'], id='limits_farther_issued_first'),
    pytest.param(2, ['X', 'Y'], id='limits_nearer_issued_first'),
    pytest.param(3, ['Y', 'X'], id='limit_issued_before_stop'),
    pytest.param(4, ['X', 'Y'], id='stop_issued_before_limit'),
    pytest.param(5, ['Y', 'X'], id='stops_farther_issued_first'),
    pytest.param(6, ['X', 'Y'], id='stops_nearer_issued_first'),
])
def __test_close_pass_fills_stops_first_and_nearest_first__(runner, mode, expected, older):
    """
    The close of 110 is beyond both exits: both fill there on the bar that issued them.
    """
    trades = __test_helper_run(runner, __test_helper_flat(110.0, 4), mode=mode, older=older)
    assert [(t.exit_id, round(t.exit_price, 5), t.exit_bar_index) for t in trades] == [
        (exit_id, 110.0, 1) for exit_id in expected]

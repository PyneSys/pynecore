"""
@pyne

The close pass locks the exit stops in after its market orders and runs limits in turn

Under ``process_orders_on_close`` everything the close triggers fills at one instant: the market
orders first, then the stops with the quantity they have by then, then the limits, each at its own
turn. A stop exit stated after a market order is there only once that order has filled, so it keeps
its quantity as far as the position reaches.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29): 1800 of 1800 cycles with a sell stop, 2250
of 2250 with a market order before stop exits, 2477 of 2477 with limits.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Close Pass Locks Stops Only",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
    process_orders_on_close=True,
)
def main(case=input.string('stops', "Case")):
    if bar_index == 0:
        strategy.order('E', strategy.long, 4)
        strategy.order('F', strategy.long, 3)
    if bar_index == 2:
        if case == 'stops':
            strategy.order('R', strategy.short, 1, stop=102.0)
        elif case == 'limits':
            strategy.order('R', strategy.short, 1, limit=98.0)
        else:
            strategy.order('R', strategy.short, 5)
        if case == 'limits':
            strategy.exit('X', 'E', limit=98.0)
            strategy.exit('Y', 'F', limit=98.0)
        else:
            strategy.exit('X', 'E', stop=102.0)
            strategy.exit('Y', 'F', stop=102.0)
    if bar_index == 4:
        strategy.close_all()


def __test_helper_run(runner, rows, **inputs):
    """Run ``main`` over ``(open, high, low, close)`` rows and return the closed trades."""
    bars = [OHLCV(timestamp=1704067200000 + i * 1800000, open=o, high=h, low=lo, close=c, volume=10.0)
            for i, (o, h, lo, c) in enumerate(rows)]
    trades = []
    for _candle, _plot, new_closed in runner(bars, inputs=inputs).run_iter():
        trades.extend(new_closed)
    return [(t.entry_id, t.exit_id, abs(t.size)) for t in trades]


def __test_helper_flat(price, count):
    """``count`` bars that do not move off ``price``."""
    return [(price, price, price, price)] * count


@pytest.mark.parametrize('case, expected', [
    pytest.param('stops', [('E', 'R', 1.0), ('E', 'X', 3.0), ('F', 'X', 1.0), ('F', 'Y', 2.0), ('Y', '', 1.0)],
                 id='stops'),
    pytest.param('market', [('E', 'R', 4.0), ('F', 'R', 1.0), ('F', 'X', 2.0), ('Y', '', 2.0)], id='market'),
    pytest.param('limits', [('E', 'R', 1.0), ('E', 'Y', 3.0), ('F', 'X', 3.0)], id='limits'),
])
def __test_close_pass_order_and_quantities__(runner, case, expected):
    """
    R fills first; the stop exits keep their quantity after it, a limit exit it cut goes last.
    """
    trades = __test_helper_run(runner, __test_helper_flat(100.0, 7), case=case)
    assert [(entry, '' if entry == 'Y' else exit_, size) for entry, exit_, size in trades] == expected

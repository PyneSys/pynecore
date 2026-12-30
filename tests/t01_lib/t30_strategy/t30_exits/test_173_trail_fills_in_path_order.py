"""
@pyne

Trailing exits fill in the order the price reaches their stops, fixed levels included

A trailing stop stands still while the price runs towards it, so it takes its turn among the fixed
levels of that stretch and among the other trailing stops, whichever was placed first.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29): a fixed stop above a trailing one fills
first on 1107 of 1107 cycles, two trails the open arms with offsets of 5 and 8 ticks fill the nearer
first on 16 of 16, two trails of a stop entry inside the bar on 2324 of 2324.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Trail Fills In Path Order",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main(case=input.string('fixed', "Case")):
    if case != 'entry':
        if bar_index == 0:
            strategy.order('E', strategy.long, 4)
            strategy.order('F', strategy.long, 3)
        if bar_index == 1:
            strategy.exit('X', 'E', trail_price=101.0, trail_offset=200000)
            if case == 'fixed':
                strategy.exit('Y', 'F', stop=99.5)
            else:
                strategy.exit('Y', 'F', trail_price=101.0, trail_offset=100000)
    elif bar_index == 1:
        strategy.order('E', strategy.long, 4, stop=101.0)
        strategy.exit('X', 'E', qty=1, trail_points=50000, trail_offset=200000)
        strategy.exit('Y', 'E', qty=3, trail_points=50000, trail_offset=100000)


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


@pytest.mark.parametrize('case, bar, expected', [
    pytest.param('fixed', (100.0, 101.0, 98.0, 98.0), [('E', 'Y', 3.0), ('E', 'X', 1.0), ('F', 'X', 3.0)],
                 id='fixed_stop_above'),
    pytest.param('open', (101.0, 105.0, 98.0, 105.0), [('E', 'Y', 3.0), ('E', 'X', 1.0), ('F', 'X', 3.0)],
                 id='two_offsets_from_open'),
    pytest.param('entry', (100.0, 102.0, 99.0, 99.0), [('E', 'Y', 3.0), ('E', 'X', 1.0)],
                 id='two_offsets_from_entry'),
])
def __test_nearer_stop_fills_first__(runner, case, bar, expected):
    """
    Y, whose stop the falling price reaches first, fills before the earlier placed trail X.
    """
    rows = [*__test_helper_flat(100.0, 2), bar, *__test_helper_flat(bar[3], 1)]
    assert __test_helper_run(runner, rows, case=case) == expected

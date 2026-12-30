"""
@pyne

An order of a reduce group shrinks the exit of the entry it closes only once

The sell stop R and the exit X of entry E share one ``oca.reduce`` group. R closes 1 of E, which both
the group and the smaller entry would take off X. TradingView takes it off once: X closes the 3 left.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29), 1261 of 1261 cycles with stops and 926 of
926 with trailing exits.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Oca Reduce Shrinks Exit Once",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main(trail=input.bool(False, "Trail")):
    if bar_index == 0:
        strategy.order('E', strategy.long, 4)
        strategy.order('F', strategy.long, 3)
    if bar_index == 1:
        strategy.order('R', strategy.short, 1, stop=99.0, oca_name='G', oca_type=strategy.oca.reduce)
        if trail:
            strategy.exit('X', 'E', trail_price=102.0, trail_offset=100000, oca_name='G')
            strategy.exit('Y', 'F', trail_price=102.0, trail_offset=100000, oca_name='H')
        else:
            strategy.exit('X', 'E', stop=98.0, oca_name='G')
            strategy.exit('Y', 'F', stop=98.0, oca_name='H')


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


@pytest.mark.parametrize('trail, bars, expected', [
    pytest.param(False, [(100.0, 100.0, 97.0, 97.0)], [('E', 'R', 1.0), ('E', 'Y', 3.0), ('F', 'X', 3.0)],
                 id='stop'),
    pytest.param(True, [(100.0, 100.0, 99.0, 99.0), (99.0, 103.0, 99.0, 103.0), (103.0, 103.0, 101.0, 101.0)],
                 [('E', 'R', 1.0), ('E', 'X', 3.0), ('F', 'Y', 3.0)], id='trailing'),
])
def __test_group_and_entry_cut_the_exit_once__(runner, trail, bars, expected):
    """
    After R has sold 1 of the 4 of E, its exit X still closes 3 and nothing is left open.
    """
    rows = [*__test_helper_flat(100.0, 2), *bars]
    assert __test_helper_run(runner, rows, trail=trail) == expected

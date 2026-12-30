"""
@pyne

A trail that moves queues behind everything resting, the trails it moves with by placement

Trailing exits moved by the same stretch of the path keep the order they were placed in, also where a
sell order had cut one of them before. A fixed stop placed after a trailing exit fills before it once
the trail has moved onto that level.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29): the trails in 13 of 13 variants, moved by
the bar open on 1197 of 1197 cycles, the fixed stop on 48 of 48.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Moved Trail Place In Queue",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main(case=input.string('cut', "Case")):
    if bar_index == 0:
        strategy.order('E', strategy.long, 4)
        strategy.order('F', strategy.long, 3)
    if case == 'cut':
        if bar_index == 1:
            strategy.exit('X', 'E', trail_price=102.0, trail_offset=100000)
            strategy.exit('Y', 'F', trail_price=102.0, trail_offset=100000)
        if bar_index == 2:
            strategy.order('R', strategy.short, 1)
    elif case == 'open' and bar_index == 1:
        strategy.exit('X', 'E', trail_price=99.0, trail_offset=0)
        strategy.exit('Y', 'F', trail_price=99.0, trail_offset=0)
        strategy.order('R', strategy.short, 1)
    elif bar_index == 1:
        strategy.exit('X', 'E', trail_price=99.0, trail_offset=100000)
        strategy.exit('Y', 'F', stop=99.5)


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


@pytest.mark.parametrize('case, bars, expected', [
    pytest.param('cut', [(100.0,) * 4, (100.0,) * 4, (100.0, 103.0, 100.0, 103.0), (103.0, 103.0, 101.0, 101.0)],
                 [('E', 'R', 1.0), ('E', 'X', 3.0), ('F', 'Y', 3.0)], id='two_trails_one_cut'),
    pytest.param('open', [(101.0, 101.0, 100.0, 100.0)],
                 [('E', 'R', 1.0), ('E', 'X', 3.0), ('F', 'Y', 3.0)], id='two_trails_moved_by_open'),
    pytest.param('fixed', [(100.0, 100.5, 100.0, 100.5), (100.5, 100.5, 99.0, 99.0)],
                 [('E', 'Y', 3.0), ('E', 'X', 1.0), ('F', 'X', 3.0)], id='trail_onto_fixed_stop'),
])
def __test_moved_trail_queues_anew__(runner, case, bars, expected):
    """
    Two trails moved together fill as placed; one moved onto a resting stop fills after it.
    """
    rows = [*__test_helper_flat(100.0, 2), *bars]
    assert __test_helper_run(runner, rows, case=case) == expected

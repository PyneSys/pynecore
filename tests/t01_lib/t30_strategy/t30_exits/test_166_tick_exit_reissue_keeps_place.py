"""
@pyne

An exit re-issued with the same tick distance keeps its place in the queue

A ``profit=``, ``loss=`` or ``trail_points=`` distance resolves to a price level, but a re-issue is
compared by the distance as the script stated it: an unchanged one leaves the order where it is.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29), the exits re-issued on every bar: 3948 of
3948 cycles with ``profit=`` and 3988 of 3988 with ``loss=``.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Tick Exit Reissue Keeps Place",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main(kind=input.string('profit', "Kind")):
    if bar_index == 0:
        strategy.order('E', strategy.long, 4)
        strategy.order('F', strategy.long, 3)
    if bar_index == 1 or bar_index == 2:
        if kind == 'profit':
            strategy.exit('X', 'E', profit=200)
        elif kind == 'loss':
            strategy.exit('X', 'E', loss=200)
        else:
            strategy.exit('X', 'E', trail_points=200, trail_offset=0)
    if bar_index == 1:
        if kind == 'profit':
            strategy.exit('Y', 'F', profit=200)
        elif kind == 'loss':
            strategy.exit('Y', 'F', loss=200)
        else:
            strategy.exit('Y', 'F', trail_points=200, trail_offset=0)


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


@pytest.mark.parametrize('kind, bar', [
    pytest.param('profit', (100.0, 103.0, 100.0, 103.0), id='profit'),
    pytest.param('loss', (100.0, 100.0, 97.0, 97.0), id='loss'),
    pytest.param('trail', (100.0, 103.0, 100.0, 101.0), id='trail'),
])
def __test_unchanged_tick_distance_keeps_the_place__(runner, kind, bar):
    """
    X, stated again on the next bar, still fills before Y on the level they share.
    """
    rows = [*__test_helper_flat(100.0, 3), bar, *__test_helper_flat(bar[3], 1)]
    assert __test_helper_run(runner, rows, kind=kind) == [('E', 'X', 4.0), ('F', 'Y', 3.0)]

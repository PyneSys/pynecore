"""
@pyne

A cut on a shared level leaves the exit stops there whole and requeues the limits

A sell order R and the exits of two entries share one level inside the bar, R placed first. Its fill
takes 1 from entry E. The stop exits of the level are locked in with their quantity, so X closes 4,
reaching into F, and Y sells 1 more than is left. The limit exits run at their own turn: X is cut to 3
and goes behind Y.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29), 1622 of 1622 cycles with stops and
1956 of 1956 with limits.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Level Locks Stops Only",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main(stops=input.bool(True, "Stops")):
    if bar_index == 0:
        strategy.order('E', strategy.long, 4)
        strategy.order('F', strategy.long, 3)
    if bar_index == 1:
        if stops:
            strategy.order('R', strategy.short, 1, stop=98.0)
            strategy.exit('X', 'E', stop=98.0)
            strategy.exit('Y', 'F', stop=98.0)
        else:
            strategy.order('R', strategy.short, 1, limit=102.0)
            strategy.exit('X', 'E', limit=102.0)
            strategy.exit('Y', 'F', limit=102.0)
    if bar_index == 3:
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


@pytest.mark.parametrize('stops, bar, expected', [
    pytest.param(True, (100.0, 100.0, 97.0, 97.0),
                 [('E', 'R', 1.0), ('E', 'X', 3.0), ('F', 'X', 1.0), ('F', 'Y', 2.0), ('Y', '', 1.0)],
                 id='stops'),
    pytest.param(False, (100.0, 103.0, 100.0, 103.0),
                 [('E', 'R', 1.0), ('E', 'Y', 3.0), ('F', 'X', 3.0)], id='limits'),
])
def __test_level_batch_locks_stops_and_cuts_limits__(runner, stops, bar, expected):
    """
    After R takes 1 of E, the stops close 4 and 3 in order, the limits 3 and 3 with X last.
    """
    rows = [*__test_helper_flat(100.0, 2), bar, *__test_helper_flat(bar[3], 3)]
    trades = __test_helper_run(runner, rows, stops=stops)
    assert [(entry, '' if entry == 'Y' else exit_, size) for entry, exit_, size in trades] == expected

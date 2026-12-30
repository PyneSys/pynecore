"""
@pyne

A cut on a stretch that still moves the trail does not cost the exit its place

The sell limit R takes 1 of E and cuts its trailing exit X. Where the same rise goes on to move the
trailing stops, X still fills before the later placed Y. Where an earlier bar had been higher, the
stops stay where they are and X goes behind Y.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29), 1632 of 1632 and 68 of 68 cycles.
"""
import pytest

from pynecore.lib import bar_index, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Trail Cut While It Moves",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main():
    if bar_index == 0:
        strategy.order('E', strategy.long, 4)
        strategy.order('F', strategy.long, 3)
    if bar_index == 1:
        strategy.exit('X', 'E', trail_price=99.0, trail_offset=300000)
        strategy.exit('Y', 'F', trail_price=99.0, trail_offset=300000)
    if bar_index == 2:
        strategy.order('R', strategy.short, 1, limit=102.0)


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


@pytest.mark.parametrize('high, expected', [
    pytest.param(101.5, [('E', 'R', 1.0), ('E', 'X', 3.0), ('F', 'Y', 3.0)], id='stops_move'),
    pytest.param(104.0, [('E', 'R', 1.0), ('E', 'Y', 3.0), ('F', 'X', 3.0)], id='stops_stay'),
])
def __test_cut_trail_keeps_its_place_while_moving__(runner, high, expected):
    """
    The rise to 103 moves the stops only when no earlier bar was higher, and X then stays first.
    """
    rows = [*__test_helper_flat(100.0, 2), (101.5, high, 101.5, 101.5),
            (101.5, 103.0, 101.5, 103.0), (103.0, 103.0, 98.0, 98.0)]
    assert __test_helper_run(runner, rows) == expected

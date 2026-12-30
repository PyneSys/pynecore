"""
@pyne

A bar opening beyond several exits fills the stops first, then the limits

Each kind fills from the level nearest the open outwards, but a stop goes before a limit
even when the limit rests nearer.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29): two entries whose legs gap
through the stop of one and the limit of the other, 94 of 94 gaps.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Gap Fills Stops Before Limits",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main(limit_first=input.bool(True, "Limit first")):
    if bar_index == 0:
        strategy.order('A', strategy.long, 1)
        strategy.order('B', strategy.long, 2)
    if bar_index == 1:
        if limit_first:
            strategy.exit('XB', 'B', limit=100.5)
        strategy.exit('XA', 'A', stop=102.0)
        if not limit_first:
            strategy.exit('XB', 'B', limit=100.5)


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


@pytest.mark.parametrize('limit_first', [True, False], ids=['limit_issued_first', 'stop_issued_first'])
def __test_gapped_stop_fills_before_a_nearer_limit__(runner, limit_first):
    """
    An open at 101 fills the stop at 102 before the limit at 100.5.
    """
    rows = [*__test_helper_flat(100.0, 2), *__test_helper_flat(101.0, 2)]
    trades = __test_helper_run(runner, rows, limit_first=limit_first)
    assert [(t.exit_id, abs(t.size), round(t.exit_price, 5)) for t in trades] == [
        ('XA', 1.0, 101.0), ('XB', 2.0, 101.0)]

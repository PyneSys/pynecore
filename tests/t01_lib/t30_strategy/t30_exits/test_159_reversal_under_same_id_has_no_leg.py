"""
@pyne

A reversal under the entry's own id hands no exit leg to the reversed position

An order pending under an open id can reverse the position. The position it opens under the
same id gets no leg off the standing ``strategy.exit`` call.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29): a long and an opposite stop
order under one id, one ``strategy.exit`` with ticks issued before the reversal.
"""
import pytest

from pynecore.lib import bar_index, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Reversal Under Same Id Has No Leg",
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
        strategy.order('E', strategy.long, 1)
    if bar_index == 1:
        strategy.order('E', strategy.short, 5, stop=95.0)
        strategy.exit('X', 'E', profit=500000, loss=500000)
    if bar_index == 5:
        strategy.cancel_all()
        strategy.close_all()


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


def __test_reversed_position_waits_for_the_next_exit_call__(runner):
    """
    The short opened at 95 passes both 90 and 100 unclosed until ``close_all``.
    """
    rows = [*__test_helper_flat(100.0, 2), (100.0, 100.0, 94.0, 94.0), (94.0, 94.0, 89.0, 94.0),
            (94.0, 101.0, 94.0, 94.0), *__test_helper_flat(94.0, 3)]
    trades = __test_helper_run(runner, rows)
    shorts = [(t.exit_id, t.exit_bar_index) for t in trades if t.size < 0]
    assert shorts and set(shorts) == {('Close position order', 6)}, shorts

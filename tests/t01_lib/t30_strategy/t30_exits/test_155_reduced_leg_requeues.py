"""
@pyne

An exit leg cut to what its entry still holds moves behind the resting orders

A close that is not the entry's own exit leg takes quantity off the entry. Its leg, sized
by nothing, ``qty`` or ``qty_percent``, then covers at most the remainder, and it queues
behind the orders already resting on its level, like a re-issue with a new quantity.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29): long 3 and long 1.5 under one
id with their legs on one level, 0.5 shed by ``strategy.order`` or ``strategy.close``.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Reduced Leg Requeues",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main(sizing=input.string("rest", "Sizing"), reissue=input.bool(False, "Reissue")):
    if bar_index == 0:
        strategy.order('E', strategy.long, 6)
    if bar_index == 1:
        strategy.order('E', strategy.long, 3)
        strategy.order('F', strategy.long, 10)
    if bar_index == 2 or (reissue and bar_index > 2):
        if sizing == "qty":
            strategy.exit('X', 'E', qty=6, stop=95.0)
        elif sizing == "percent":
            strategy.exit('X', 'E', qty_percent=100, stop=95.0)
        else:
            strategy.exit('X', 'E', stop=95.0)
    if bar_index == 3:
        strategy.order('R', strategy.short, 1)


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


@pytest.mark.parametrize('sizing', ['rest', 'qty', 'percent'])
@pytest.mark.parametrize('reissue', [False, True], ids=['issued_once', 'reissued'])
def __test_reduced_leg_fills_last_and_only_the_remainder__(runner, sizing, reissue):
    """
    After 1 of the first entry's 6 is shed, the untouched leg of 3 fills before the 5 left.

    Rows close under FIFO: 3 off the first entry, then its remaining 2 and the second's 3.
    F, held beside them without an exit, keeps its 10.
    """
    rows = [*__test_helper_flat(100.0, 6), (100.0, 100.0, 94.0, 94.0), *__test_helper_flat(94.0, 1)]
    trades = __test_helper_run(runner, rows, sizing=sizing, reissue=reissue)
    assert [(t.exit_id, abs(t.size)) for t in trades] == [
        ('R', 1.0), ('X', 3.0), ('X', 2.0), ('X', 3.0)]

"""
@pyne

A from_entry exit covers later adds of its id until one entry of the id is closed

A partial leg keeps the call alive; an entry closed completely, by anything, ends it for the adds
filling later. The legs of an add share its quantity as the calls state it.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29), 18 probe variants of adds filling
after a call issued once.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Named Exit Covers Adds Until Entry Closes",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main(mode=input.int(1, "Mode")):
    if bar_index == 0:
        strategy.order('E', strategy.long, 4 if mode >= 5 else 2)
    if bar_index == 1:
        if mode == 1:
            strategy.exit('X', 'E', qty=1, profit=1000000)
        elif mode == 5:
            strategy.exit('X', 'E', qty_percent=25, profit=1000000)
            strategy.exit('Y', 'E', profit=1000000)
        elif mode == 6:
            strategy.exit('X', qty_percent=25, profit=1000000)
            strategy.exit('Y', profit=1000000)
        else:
            strategy.order('E', strategy.long, 3)
    if bar_index == 2 and 1 < mode < 5:
        strategy.exit('X', 'E', profit=1000000)
    if bar_index == 3:
        if mode == 2 or mode == 3:
            strategy.order('R', strategy.short, 2)
        if mode == 4:
            strategy.order('R', strategy.short, 2, stop=98.0)
            strategy.order('E', strategy.long, 4, limit=95.0)
        elif mode >= 5:
            strategy.order('E', strategy.long, 8)
        elif mode != 2:
            strategy.order('E', strategy.long, 4)
    if bar_index == 4 and mode == 2:
        strategy.order('E', strategy.long, 4)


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


__test_helper_target = (100.0, 111.0, 100.0, 100.0)


@pytest.mark.parametrize('mode, path, expected', [
    pytest.param(1, [__test_helper_target, *__test_helper_flat(100.0, 3)],
                 [('X', 1.0, 110.0), ('X', 1.0, 110.0)], id='after_a_partial_leg'),
    pytest.param(2, __test_helper_flat(100.0, 4), [('R', 2.0, 100.0), ('X', 3.0, 110.0)],
                 id='after_an_entry_closed'),
    pytest.param(3, __test_helper_flat(100.0, 4),
                 [('R', 2.0, 100.0), ('X', 3.0, 110.0), ('X', 4.0, 110.0)],
                 id='at_the_instant_an_entry_closed'),
    pytest.param(4, [*__test_helper_flat(100.0, 2), (100.0, 100.0, 97.0, 97.0), (97.0, 97.0, 94.0, 100.0)],
                 [('R', 2.0, 98.0), ('X', 3.0, 110.0)], id='pending_when_an_entry_closed'),
])
def __test_add_is_covered_until_an_entry_of_the_id_closed__(runner, mode, path, expected):
    """
    The last bar reaches every target: an add filling after an entry closed stays open.
    """
    rows = [*__test_helper_flat(100.0, 2), *path, __test_helper_target, *__test_helper_flat(100.0, 1)]
    trades = __test_helper_run(runner, rows, mode=mode)
    assert [(t.exit_id, abs(t.size), round(t.exit_price, 5)) for t in trades] == expected


@pytest.mark.parametrize('mode', [5, 6], ids=['named', 'unnamed'])
def __test_calls_share_an_add__(runner, mode):
    """
    X takes 25 % of every entry and Y the rest: 1 + 3 of the first 4, 2 + 6 of the add of 8.
    """
    rows = [*__test_helper_flat(100.0, 6), __test_helper_target, *__test_helper_flat(100.0, 1)]
    closed = {'X': 0.0, 'Y': 0.0}
    for t in __test_helper_run(runner, rows, mode=mode):
        closed[t.exit_id] += abs(t.size)
    assert closed == {'X': 3.0, 'Y': 9.0}

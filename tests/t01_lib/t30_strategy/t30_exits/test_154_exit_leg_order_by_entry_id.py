"""
@pyne

An exit without from_entry orders its legs by the hash of the entry id

TradingView walks the entry ids of a ``strategy.exit`` without ``from_entry`` in the
iteration order of a Java ``HashMap`` (16 buckets), and the entries of one id oldest
first. With every leg on one level that is the order they fill in.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29): two entries of different
quantity closed on one level, eight id pairs, whichever entry filled first.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Exit Leg Order By Entry Id",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main(first=input.string("A", "First"), second=input.string("B", "Second")):
    if bar_index == 0:
        strategy.order(first, strategy.long, 1)
    if bar_index == 1:
        strategy.order(second, strategy.long, 2)
    if bar_index == 2:
        strategy.exit('X', stop=95.0)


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


@pytest.mark.parametrize('first, second', [
    ('P', 'B'), ('a', 'B'), ('Buy 2', 'Buy 1'), ('L2', 'L10'), ('Long', 'Short'), ('E', 'F'),
    ('B', 'E'), ('B', 'Z'),
])
@pytest.mark.parametrize('swapped', [False, True], ids=['filled_in_order', 'filled_swapped'])
def __test_legs_on_one_level_fill_in_hash_order_of_the_ids__(runner, first, second, swapped):
    """
    The leg of the id in the lower hash bucket fills first, whichever entry is older.

    The older entry holds 1 and the younger 2, and rows close under FIFO: the leg of 1 in
    front closes the rows 1, 2; the leg of 2 in front splits the younger entry into 1, 1, 1.
    """
    ids = (second, first) if swapped else (first, second)
    rows = [*__test_helper_flat(100.0, 3), (100.0, 100.0, 94.0, 94.0), *__test_helper_flat(94.0, 1)]
    trades = __test_helper_run(runner, rows, first=ids[0], second=ids[1])
    assert [abs(t.size) for t in trades] == ([1.0, 1.0, 1.0] if swapped else [1.0, 2.0])

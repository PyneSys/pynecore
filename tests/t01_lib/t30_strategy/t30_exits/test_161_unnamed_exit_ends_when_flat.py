"""
@pyne

An exit without from_entry lives until the position is flat, whatever closed it

A leg of the call that leaves something open does not end it. Once the position is flat, or
reversed, a later entry gets no leg until the script issues the exit again. A buy entry filling
at the same open as the selling order that closes the long fills before it, so the position is
never flat there and the entry is covered.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29), the position closed by
``strategy.order``, ``close_all``, a reversal and the call's own legs.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Unnamed Exit Ends When Flat",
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
        strategy.order('E', strategy.long, 2)
    if bar_index == 1:
        if mode == 5:
            strategy.order('F', strategy.long, 3)
        strategy.exit('X', profit=1000000)
    if bar_index == 2:
        if mode == 1 or mode == 3:
            strategy.order('R', strategy.short, 2)
        if mode == 2:
            strategy.close_all()
        if mode == 3:
            strategy.order('G', strategy.long, 3)
        if mode == 4:
            strategy.entry('S', strategy.short, 3)
    if bar_index == 3 and mode != 3 and mode != 4:
        strategy.order('G', strategy.long, 3)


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


@pytest.mark.parametrize('mode, expected', [
    pytest.param(1, [('R', 2.0, 100.0)], id='closed_by_an_order'),
    pytest.param(2, [('Close position order', 2.0, 100.0)], id='closed_by_close_all'),
    pytest.param(3, [('R', 2.0, 100.0), ('X', 3.0, 110.0)], id='entry_at_the_same_instant'),
    pytest.param(4, [('S', 2.0, 100.0)], id='reversed'),
])
def __test_unnamed_exit_ends_with_the_position__(runner, mode, expected):
    """
    The entry after the flat stays open; only one filling before the closing order has a target.
    """
    rows = [*__test_helper_flat(100.0, 5), (100.0, 111.0, 89.0, 100.0), *__test_helper_flat(100.0, 1)]
    trades = __test_helper_run(runner, rows, mode=mode)
    assert [(t.exit_id, abs(t.size), round(t.exit_price, 5)) for t in trades] == expected


def __test_unnamed_exit_outlives_its_first_leg__(runner):
    """
    E is closed at its target while F stays open; G, ordered after that, still gets a leg.
    """
    rows = [*__test_helper_flat(100.0, 2), (104.0, 111.0, 104.0, 106.0), *__test_helper_flat(106.0, 2),
            (106.0, 117.0, 106.0, 106.0), *__test_helper_flat(106.0, 1)]
    trades = __test_helper_run(runner, rows, mode=5)
    assert [(t.exit_id, abs(t.size), round(t.exit_price, 5)) for t in trades] == [
        ('X', 2.0, 110.0), ('X', 3.0, 114.0), ('X', 3.0, 116.0)]

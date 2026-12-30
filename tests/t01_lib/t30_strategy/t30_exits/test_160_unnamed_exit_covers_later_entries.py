"""
@pyne

An exit without from_entry covers every entry that fills while the call lives

A leg is issued for each fill from the call's own arguments, whatever the entry's id and side,
also when the order the call was issued for is cancelled. ``strategy.cancel(id)`` ends the call.
On an entry a ``from_entry`` exit also covers, that exit takes its quantity first and the call
gets what it leaves.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29), over 30 probe variants of a call
issued once beside a pending order, and 2026-12-30, 138 cycles per variant: an exit of 4000,
one with ``from_entry`` of 3000 and one for the rest beside an entry of 10000 close 3000, 4000
and 3000 on one level.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Unnamed Exit Covers Later Entries",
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
        if mode != 8:
            strategy.order('E', strategy.long, 4, limit=50.0)
        if mode == 2:
            strategy.exit('X', qty=1, limit=110.0)
        elif mode == 3:
            strategy.exit('X', qty_percent=25, limit=110.0)
        elif mode == 4:
            strategy.exit('X', profit=1000000)
        elif mode == 5:
            strategy.exit('X', limit=90.0)
        else:
            strategy.exit('X', limit=110.0)
    if bar_index == 1:
        strategy.cancel('E')
        if mode == 6:
            strategy.cancel('X')
        strategy.order('G', strategy.short if mode == 5 else strategy.long, 4)
        if mode == 7:
            strategy.exit('Y', 'G', qty=1, limit=120.0)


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
    pytest.param(1, [('X', 4.0, 110.0)], id='whole_entry'),
    pytest.param(2, [('X', 1.0, 110.0)], id='qty'),
    pytest.param(3, [('X', 1.0, 110.0)], id='qty_percent'),
    pytest.param(4, [('X', 4.0, 112.0)], id='ticks_from_its_own_fill'),
    pytest.param(5, [('X', 4.0, 90.0)], id='short_entry'),
    pytest.param(6, [], id='call_cancelled'),
    pytest.param(7, [('X', 3.0, 110.0)], id='entry_with_its_own_exit'),
    pytest.param(8, [], id='nothing_open_or_pending_at_the_call'),
])
def __test_unnamed_exit_covers_an_entry_of_another_id__(runner, mode, expected):
    """
    G, ordered after the call and after E was cancelled, is closed by the call's leg.
    """
    path = (102.0, 102.0, 89.0, 90.0) if mode == 5 else (102.0, 113.0, 102.0, 102.0)
    rows = [*__test_helper_flat(100.0, 2), *__test_helper_flat(102.0, 1), path,
            *__test_helper_flat(path[3], 1)]
    trades = __test_helper_run(runner, rows, mode=mode)
    assert [(t.exit_id, abs(t.size), round(t.exit_price, 5)) for t in trades] == expected

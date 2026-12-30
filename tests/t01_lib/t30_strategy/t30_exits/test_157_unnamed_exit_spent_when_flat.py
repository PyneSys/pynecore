"""
@pyne

An exit without from_entry is spent once it has closed the whole position

The leg such a call holds for an entry still pending lives until a leg of the call takes
the position to flat. An entry filling after that stays open until the script issues the
exit again.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29), a pending add of another id
filling before and after the call's leg, and two pending entries placed from flat.
"""
import pytest

from pynecore.lib import bar_index, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Unnamed Exit Spent When Flat",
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
        strategy.order('G', strategy.long, 2, limit=90.0)
        strategy.exit('X', limit=110.0)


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


@pytest.mark.parametrize('path, expected', [
    pytest.param([(100.0, 111.0, 100.0, 100.0), (100.0, 100.0, 89.0, 90.0)], [('E', 1.0)],
                 id='filled_when_flat'),
    pytest.param([(100.0, 100.0, 89.0, 90.0), (90.0, 111.0, 90.0, 100.0)],
                 [('E', 1.0), ('G', 2.0)], id='filled_while_open'),
])
def __test_unnamed_exit_covers_a_pending_entry_until_flat__(runner, path, expected):
    """
    The pending G is closed at 110 when it fills beside E, not when E was closed first.
    """
    rows = [*__test_helper_flat(100.0, 2), *path, (100.0, 111.0, 100.0, 100.0),
            *__test_helper_flat(100.0, 1)]
    trades = __test_helper_run(runner, rows)
    assert [(t.entry_id, abs(t.size)) for t in trades] == expected
    assert all(t.exit_id == 'X' for t in trades)

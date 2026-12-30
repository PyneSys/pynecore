"""
@pyne

Closing part of an id drops the exit legs of the entries the close did not reach

``strategy.close(id, qty)`` settles the entries of the id oldest first. The legs of the
entries it left whole are gone until something puts them back: an exit call for the entry,
the cancel of one, a fill that cuts the entry, or the leg's trail starting or moving (see
test_184). The legs of other ids stay. A margin call does the same.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29): two or three entries of one id
with their legs on one level, less a part of the first, all of it, or more than it.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Partial Close Drops Legs",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main(closed=input.float(1.0, "Closed"), reissue=input.bool(False, "Reissue")):
    if bar_index == 0:
        strategy.order('E', strategy.long, 2)
        strategy.order('B', strategy.long, 16)
    if bar_index == 1:
        strategy.order('E', strategy.long, 8)
    if bar_index == 2 or (reissue and bar_index == 4):
        strategy.exit('X', 'E', stop=95.0)
        strategy.exit('Y', 'B', stop=95.0)
    if bar_index == 3:
        strategy.close('E', qty=closed)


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


@pytest.mark.parametrize('closed, reissue, covered', [
    pytest.param(1.0, False, 1.0, id='part_of_first'),
    pytest.param(2.0, False, 0.0, id='all_of_first'),
    pytest.param(3.0, False, 7.0, id='into_second'),
    pytest.param(1.0, True, 9.0, id='reissued'),
])
def __test_partial_close_keeps_only_the_leg_it_stopped_in__(runner, closed, reissue, covered):
    """
    X covers just the entry the close stopped in, Y keeps covering the other id.

    E holds 2 and 8, B holds 16; every leg rests at 95.
    """
    rows = [*__test_helper_flat(100.0, 6), (100.0, 100.0, 94.0, 94.0), *__test_helper_flat(94.0, 1)]
    trades = __test_helper_run(runner, rows, closed=closed, reissue=reissue)
    by_exit = {'X': 0.0, 'Y': 0.0}
    for trade in trades:
        if trade.exit_id in by_exit:
            by_exit[trade.exit_id] += abs(trade.size)
    assert by_exit == {'X': covered, 'Y': 16.0}

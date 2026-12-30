"""
@pyne

The fill of a market order leaves its OCA group alone

Only an order stated with a stop or a limit cancels or reduces the rest of its group, also
when the bar opens beyond its level and it fills at the open.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29): ``strategy.order`` and
``strategy.entry`` market orders sharing an oca.cancel or oca.reduce group with a resting
stop, against the same order stated with a level.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "OCA Market Fill",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main(kind=input.string("cancel", "Kind"), command=input.string("order", "Command"),
         priced=input.bool(False, "Priced")):
    if bar_index == 0:
        strategy.order('E', strategy.long, 5)
    if bar_index == 1:
        strategy.order('S', strategy.short, 2, stop=95.0, oca_name='G',
                       oca_type=strategy.oca.cancel if kind == "cancel" else strategy.oca.reduce)
        if priced:
            strategy.order('M', strategy.long, 1, stop=101.0, oca_name='G',
                           oca_type=strategy.oca.cancel if kind == "cancel" else strategy.oca.reduce)
        elif command == "entry":
            strategy.entry('M', strategy.long, 1, oca_name='G',
                           oca_type=strategy.oca.cancel if kind == "cancel" else strategy.oca.reduce)
        else:
            strategy.order('M', strategy.long, 1, oca_name='G',
                           oca_type=strategy.oca.cancel if kind == "cancel" else strategy.oca.reduce)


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


@pytest.mark.parametrize('kind, command, priced, sold', [
    ('cancel', 'order', False, 2.0), ('cancel', 'entry', False, 2.0),
    ('reduce', 'order', False, 2.0), ('reduce', 'entry', False, 2.0),
    ('cancel', 'order', True, 0.0), ('reduce', 'order', True, 1.0),
])
def __test_only_a_priced_fill_acts_on_the_group__(runner, kind, command, priced, sold):
    """
    M buys 1 at the open of 102; the stop S of its group still sells 2 unless M had a level.
    """
    rows = [*__test_helper_flat(100.0, 2), *__test_helper_flat(102.0, 2), (102.0, 102.0, 94.0, 94.0),
            *__test_helper_flat(94.0, 1)]
    trades = __test_helper_run(runner, rows, kind=kind, command=command, priced=priced)
    assert sum(abs(t.size) for t in trades) == sold
    assert all(t.exit_id == 'S' for t in trades)

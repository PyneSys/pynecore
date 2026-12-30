"""
@pyne

A market order neither cuts nor drops the triggered stop exits stated after it

The orders of a bar take effect in the order the script states them. The next open fills the market
order R and triggers the stops X (of E) and Y (of F). Stated after R, they keep their quantity as far
as the position reaches; stated before it, X is cut and goes behind Y. An exit that merely repeats
the resting one keeps its quantity too, but loses its place to the cut.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29): 1798 of 1798 and 2475 of 2475 cycles for
the two orders of statements, 2248 of 2248 for a market order that closes all of E, 7 of 7 for the
repeated exits.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Market Order Before Stated Stops",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main(case=input.string('before', "Case")):
    if bar_index == 0:
        strategy.order('E', strategy.long, 4)
        strategy.order('F', strategy.long, 3)
    if case == 'repeated' and bar_index == 1:
        strategy.exit('X', 'E', stop=98.0)
        strategy.exit('Y', 'F', stop=98.0)
    if bar_index == 2:
        if case == 'after':
            strategy.exit('X', 'E', stop=98.0)
            strategy.exit('Y', 'F', stop=98.0)
        strategy.order('R', strategy.short, 5 if case == 'whole_entry' else 1)
        if case != 'after':
            strategy.exit('X', 'E', stop=98.0)
            strategy.exit('Y', 'F', stop=98.0)
    if bar_index == 4:
        strategy.close_all()


def __test_helper_run(runner, rows, **inputs):
    """Run ``main`` over ``(open, high, low, close)`` rows and return the closed trades."""
    bars = [OHLCV(timestamp=1704067200000 + i * 1800000, open=o, high=h, low=lo, close=c, volume=10.0)
            for i, (o, h, lo, c) in enumerate(rows)]
    trades = []
    for _candle, _plot, new_closed in runner(bars, inputs=inputs).run_iter():
        trades.extend(new_closed)
    return [(t.entry_id, t.exit_id, abs(t.size)) for t in trades]


def __test_helper_flat(price, count):
    """``count`` bars that do not move off ``price``."""
    return [(price, price, price, price)] * count


@pytest.mark.parametrize('case, expected', [
    pytest.param('before', [('E', 'R', 1.0), ('E', 'X', 3.0), ('F', 'X', 1.0), ('F', 'Y', 2.0), ('Y', '', 1.0)],
                 id='before'),
    pytest.param('after', [('E', 'R', 1.0), ('E', 'Y', 3.0), ('F', 'X', 3.0)], id='after'),
    pytest.param('whole_entry', [('E', 'R', 4.0), ('F', 'R', 1.0), ('F', 'X', 2.0), ('Y', '', 2.0)],
                 id='whole_entry'),
    pytest.param('repeated', [('E', 'R', 1.0), ('E', 'Y', 3.0), ('F', 'X', 3.0), ('X', '', 1.0)], id='repeated'),
])
def __test_statement_order_decides_the_cut__(runner, case, expected):
    """
    R stated before the exits leaves their 4 and 3 whole, stated after them it cuts X to 3.
    """
    rows = [*__test_helper_flat(100.0, 3), (97.0, 97.0, 97.0, 97.0), *__test_helper_flat(97.0, 3)]
    trades = __test_helper_run(runner, rows, case=case)
    assert [(entry, '' if entry in ('X', 'Y') else exit_, size) for entry, exit_, size in trades] == expected

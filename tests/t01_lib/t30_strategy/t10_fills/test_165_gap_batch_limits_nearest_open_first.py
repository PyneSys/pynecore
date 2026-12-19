"""
@pyne

Gapped-through limit exits fill nearest the open first

When a bar opens beyond several limit exits at once, the one whose level lies nearest the
open fills first: a sell limit at the higher level before one at a lower level, a buy limit
at the lower level first. It holds when the gap crossed both levels and when both were
already beyond the close the script placed them on.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, two pyramid entries with one limit exit
each, 1 or 2 ticks apart, the levels beyond the placement close, behind it or one of
each): 4535/4535 bar-open fills, longs and shorts.
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Gap Batch Limits Nearest Open First",
    overlay=True,
    initial_capital=100000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=2,
)
def main(short=input.bool(False, "Short"), behind=input.bool(False, "Behind")):
    side = strategy.short if short else strategy.long
    if bar_index == 0:
        strategy.entry('A', side, qty=1)
    if bar_index == 1:
        strategy.entry('B', side, qty=1)
    if bar_index == 2:
        away = (-1.0 if short else 1.0) * (-1.0 if behind else 1.0)
        strategy.exit('XA', 'A', limit=100.0 + away)
        strategy.exit('XB', 'B', limit=100.0 + 2.0 * away)
    if bar_index == 4:
        strategy.close_all()


def __test_helper_bars(gap_open):
    flat = (100.0, 100.0, 100.0, 100.0)
    gapped = (gap_open, gap_open, gap_open, gap_open)
    rows = [flat, flat, flat, gapped, gapped, gapped]
    for i, (o, h, lo, c) in enumerate(rows):
        yield OHLCV(timestamp=1704067200000 + i * 300000, open=o, high=h, low=lo, close=c,
                    volume=10.0)


@pytest.mark.parametrize('short, behind, first', [
    pytest.param(False, False, 'XB', id='long_gap_through_both'),
    pytest.param(False, True, 'XA', id='long_both_behind_the_close'),
    pytest.param(True, False, 'XB', id='short_gap_through_both'),
    pytest.param(True, True, 'XA', id='short_both_behind_the_close'),
])
def __test_limit_nearest_the_open_fills_first__(runner, short, behind, first):
    """
    The limit exit nearest the open fills first and closes the oldest trade under FIFO.

    A and B are entered at 100; XA rests 1 and XB 2 points from the close 100, beyond it
    or behind it. Bar 3 opens at 105 (long) or 95 (short), beyond both levels.
    """
    run = runner(__test_helper_bars(95.0 if short else 105.0),
                 inputs={"short": short, "behind": behind})
    trades = []
    for _candle, _plot, new_closed in run.run_iter():
        trades.extend(new_closed)

    second = 'XA' if first == 'XB' else 'XB'
    shape = [(t.entry_id, t.exit_id) for t in trades]
    assert shape == [('A', first), ('B', second)], shape

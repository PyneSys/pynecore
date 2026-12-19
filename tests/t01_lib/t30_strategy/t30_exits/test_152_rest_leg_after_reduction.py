"""
@pyne

A no-qty exit leg closes only what its entry still holds

When quantity is shed off an entry by a close that is not its own exit leg, the entry's
no-qty leg closes only the remainder: on the bar of the reduction too, and after the
script re-issues the call.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 665/665 cycles each): long A 10000 and
long B 10000, then 3000 shed FIFO by an unbound ``strategy.order`` or by
``strategy.close("A", qty = 3000)``: A's no-qty take-profit closes 7000, never the
original 10000. A margin call sheds the same way (How to use Leverage and Margin in
PineScript, CAPITALCOM:EURUSD 30m, 2025-01-29 07:00 UTC, the take-profit filling on the
margin call's bar).
"""
import pytest

from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Rest Leg After Reduction",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=2,
    margin_long=0,
    margin_short=0,
)
def main(reducer=input.string("order", "Reducer"), reissue=input.bool(True, "Reissue")):
    if bar_index == 0:
        strategy.entry('A', strategy.long, qty=10)
    if bar_index == 1:
        strategy.entry('B', strategy.long, qty=10)
    if bar_index == 2:
        if reducer == "order":
            strategy.order('R', strategy.short, qty=3)
        else:
            strategy.close('A', qty=3)
    if bar_index == 2 or (reissue and bar_index > 2):
        strategy.exit('XA', 'A', limit=110.0)
        strategy.exit('XB', 'B', limit=200.0)
    if bar_index == 6:
        strategy.close_all()


def __test_helper_bars(hit_bar):
    flat = (100.0, 100.0, 100.0, 100.0)
    hit = (100.0, 111.0, 100.0, 105.0)
    rows = [hit if i == hit_bar else flat for i in range(9)]
    for i, (o, h, lo, c) in enumerate(rows):
        yield OHLCV(timestamp=1704067200000 + i * 300000, open=o, high=h, low=lo, close=c,
                    volume=10.0)


@pytest.mark.parametrize('reducer', ['order', 'close'])
@pytest.mark.parametrize('reissue, hit_bar', [
    pytest.param(False, 3, id='same_bar_as_reduction'),
    pytest.param(True, 4, id='after_reissue'),
])
def __test_rest_leg_closes_the_remainder__(runner, reducer, reissue, hit_bar):
    """
    After 3 of A's 10 are shed, A's no-qty take-profit closes 7 and B keeps its 10.

    The reduction fills at the open of bar 3. On bar 3 the limit 110 is reached before
    any re-issue; on bar 4 the call was re-issued on bar 3. Closing A's original 10 would
    take 3 of B's rows under FIFO.
    """
    run = runner(__test_helper_bars(hit_bar), inputs={"reducer": reducer, "reissue": reissue})
    trades = []
    for _candle, _plot, new_closed in run.run_iter():
        trades.extend(new_closed)

    shape = [(t.entry_id, t.exit_id, round(abs(t.size), 6)) for t in trades]
    reduced_by = 'R' if reducer == 'order' else 'Close entry(s) order A'
    assert shape == [
        ('A', reduced_by, 3.0), ('A', 'XA', 7.0), ('B', 'Close position order', 10.0),
    ], shape

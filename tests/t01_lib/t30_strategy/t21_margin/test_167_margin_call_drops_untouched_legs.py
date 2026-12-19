"""
@pyne

A margin call drops the exit legs of the entries it did not cut

After a margin call the exit legs of every entry the call left untouched are gone; the
legs of the entry it cut stay, closing what is left of it. The script's next issue of the
``strategy.exit`` call covers the untouched entries again.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 10% margin, a long of 4x the equity plus
a pyramid add of 5.5x, 5.95x or 5.99x, FIFO margin calls cutting the first entry only, the
take-profit issued once before the fills or once after the add): PyneCore reproduces the
1359, 1462, 1470 and 1812 trades of the four probes, and How to use Leverage and Margin in
PineScript (the call re-issued every bar) 4188 of 4188 trades.
"""
from pynecore.lib import bar_index, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Margin Call Drops Untouched Legs",
    overlay=True,
    initial_capital=1000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=2,
    margin_long=50,
    margin_short=50,
)
def main():
    if bar_index == 0:
        strategy.entry('A', strategy.long, qty=10)
    if bar_index == 1:
        strategy.entry('B', strategy.long, qty=9)
    if bar_index == 2:
        strategy.exit('XA', 'A', limit=103.0)
        strategy.exit('XB', 'B', limit=102.0)
    if bar_index == 6:
        strategy.close_all()


def __test_helper_bars():
    rows = [
        (100.0, 100.0, 100.0, 100.0),
        (100.0, 100.0, 100.0, 100.0),
        (100.0, 100.0, 100.0, 100.0),
        (100.0, 100.0, 94.0, 95.0),
        (95.0, 102.5, 95.0, 102.5),
        (102.5, 103.5, 102.5, 103.0),
        (103.0, 103.0, 103.0, 103.0),
        (103.0, 103.0, 103.0, 103.0),
    ]
    for i, (o, h, lo, c) in enumerate(rows):
        yield OHLCV(timestamp=1704067200000 + i * 300000, open=o, high=h, low=lo, close=c,
                    volume=10.0)


def __test_untouched_entry_leg_is_gone_after_margin_call__(runner):
    """
    After a margin call cut only A, B's take-profit never fills and A's closes the rest.

    A (10) and B (9) are long at 100 on 50% margin with 1000 equity. At the low 94 the
    position needs 893 against 886, and the margin call cuts A alone. B's limit 102 is
    reached on bar 4 and A's 103 on bar 5: only XA fills, B leaves with the close_all.
    """
    run = runner(__test_helper_bars())
    trades = []
    for _candle, _plot, new_closed in run.run_iter():
        trades.extend(new_closed)

    shape = [(t.entry_id, t.exit_id or t.exit_comment, round(abs(t.size), 6),
              round(t.exit_price, 2)) for t in trades]
    assert shape == [
        ('A', 'Margin call', 0.5956, 94.0),
        ('A', 'XA', 9.4044, 103.0),
        ('B', 'Close position order', 9.0, 103.0),
    ], shape

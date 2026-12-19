"""
@pyne

An ANY margin call settles the entry of the trade it cut

Under ``close_entries_rule='ANY'`` a margin call cuts every open trade, and its live order
later cuts each new trade once. Pyramided entries share an id, so each cut must come off
the entry of the trade it hit, not off the oldest entry of that id: otherwise the no-qty
exit legs are capped off the wrong entries and a trade closes in two rows.

MEASURED on the wild `Turtle Trader Strategy` (BINANCE:BTCUSDT 30m, 2025-01-09 14:00): the
live margin-call order cuts 0.00032 off the pyramid add filled on that bar, and TradingView
then closes the older add's 0.00057 in one row (2313 of 2313 trades).
"""
from pynecore.lib import bar_index, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Targeted Margin Cut Settles Its Trade",
    overlay=True,
    initial_capital=1000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=3,
    margin_long=50,
    margin_short=50,
    close_entries_rule="ANY",
)
def main():
    if bar_index == 0:
        strategy.entry('P', strategy.long, qty=10)
    if bar_index == 1:
        strategy.entry('P', strategy.long, qty=9)
    if bar_index == 4:
        strategy.entry('P', strategy.long, qty=2)
    if bar_index == 5:
        strategy.exit('X', 'P', limit=105.0)
    if bar_index == 8:
        strategy.close_all()


def __test_helper_bars():
    rows = [
        (100.0, 100.0, 100.0, 100.0),
        (100.0, 100.0, 100.0, 100.0),
        (100.0, 100.0, 100.0, 100.0),
        (100.0, 100.0, 94.0, 95.0),
        (98.0, 100.0, 98.0, 100.0),
        (100.0, 100.0, 100.0, 100.0),
        (100.0, 100.0, 100.0, 100.0),
        (100.0, 106.0, 100.0, 105.0),
        (105.0, 105.0, 105.0, 105.0),
        (105.0, 105.0, 105.0, 105.0),
    ]
    for i, (o, h, lo, c) in enumerate(rows):
        yield OHLCV(timestamp=1704067200000 + i * 300000, open=o, high=h, low=lo, close=c,
                    volume=10.0)


def __test_each_add_closes_in_one_row__(runner):
    """
    Each of the three adds of P loses the margin-call size and then closes in one row.

    P 10 and P 9 are long at 100 on 50% margin with 1000 equity; the low 94 margin-calls
    0.5956 off each. The third add (2, filled at the bar 5 open) is cut by the live
    margin-call order. The take-profit issued on bar 5 then closes each add's remainder:
    debiting the oldest add for every cut would split the first two adds into two rows.
    """
    run = runner(__test_helper_bars())
    trades = []
    for _candle, _plot, new_closed in run.run_iter():
        trades.extend(new_closed)

    shape = [(t.entry_bar_index, t.exit_id or t.exit_comment, round(abs(t.size), 6),
              round(t.exit_price, 2)) for t in trades]
    assert shape == [
        (1, 'Margin call', 0.5956, 94.0),
        (2, 'Margin call', 0.5956, 94.0),
        (5, 'Margin call', 0.5956, 100.0),
        (1, 'X', 9.4044, 105.0),
        (2, 'X', 8.4044, 105.0),
        (5, 'X', 1.4044, 105.0),
    ], shape

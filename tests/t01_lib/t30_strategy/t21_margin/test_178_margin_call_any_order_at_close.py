"""
@pyne

The live ``close_entries_rule='ANY'`` margin call order under ``process_orders_on_close``

The order a margin call keeps open under ``ANY`` cuts every trade opened later (see
``test_156_margin_call_any_live_order.py``). An entry filled in the closing pass of a bar is
cut in that same pass, at the same close: L14 and L20 lose their share where they opened.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 10% margin, 2026-12-30): every trade below is
a row of the strategy tester's list for these bars.
"""
from pynecore.lib import bar_index, close, math, script, strategy, string


@script.strategy(
    "Margin Call ANY At Close",
    overlay=True,
    initial_capital=100000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=9,
    margin_long=10,
    margin_short=10,
    close_entries_rule="ANY",
    process_orders_on_close=True,
)
def main():
    size = math.floor(strategy.equity * 9.99 / close / 4)
    if bar_index < 4:
        strategy.entry('E' + string.tostring(bar_index), strategy.long, qty=size)
    if bar_index == 14 or bar_index == 20:
        strategy.entry('L' + string.tostring(bar_index), strategy.long, qty=math.floor(size * 0.1))
    if bar_index == 28:
        strategy.close('E1')
    if bar_index == 35:
        strategy.close_all()


def __test_any_order_cuts_an_entry_at_its_own_close__(runner, csv_reader):
    """The live ANY margin call cuts an entry the closing pass filled at that same close."""
    from ._measured_trades import closed_trades

    assert closed_trades(runner, csv_reader, 'margin_call_ladder_ohlcv.csv', bars=36) == [
        (4, 'E0', 1.09648, 1.09582, 35101.2),
        (4, 'E1', 1.09695, 1.09582, 35101.2),
        (4, 'E2', 1.09741, 1.09582, 35101.2),
        (4, 'E3', 1.09703, 1.09582, 35101.2),
        (14, 'L14', 1.09653, 1.09653, 22662),
        (20, 'L20', 1.09617, 1.09617, 22606),
        (28, 'E1', 1.09695, 1.09451, 192818.8),
        (35, 'E0', 1.09648, 1.09345, 192672.8),
        (35, 'E2', 1.09741, 1.09345, 193199.8),
        (35, 'E3', 1.09703, 1.09345, 192687.8),
    ]

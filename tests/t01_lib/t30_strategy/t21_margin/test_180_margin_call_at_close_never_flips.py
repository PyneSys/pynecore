"""
@pyne

Orders placed on a bar whose close a margin call then cuts

The script's orders of a bar are sized before the margin call at its close. TradingView fills
them at that size, so its ``close_all`` and ``close`` open a trade in the other direction with
the quantity the margin call took (254.8 on bar 2, 192.4 on bar 8) and its reversal opens
5193.6 instead of 5000. That is a TradingView bug: a close only closes here, and a reversal
opens the quantity it asked for.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 10% margin, 2026-12-30): its list holds the
rows up to bar 7 as they stand below; the later sizes differ by the profit of its extra trades.
"""
from pynecore.lib import array, bar_index, math, script, strategy
from pynecore.types import Persistent


@script.strategy(
    "Margin Call At Close Never Flips",
    overlay=True,
    initial_capital=92000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    margin_long=10,
    margin_short=10,
    slippage=1,
)
def main():
    at: Persistent[list[int]] = array.from_items(0, 6, 15)
    unit: Persistent[list[float]] = array.from_items(
        0.110735, 0.110764, 0.110166,
    )
    side: Persistent[list[int]] = array.from_items(-1, 1, 1)
    k: Persistent[int] = 0
    step: Persistent[int] = -1
    if step < 0 and k < array.size(at):
        if bar_index == array.get(at, k):
            step = 0
    if step == 0:
        size = math.floor((strategy.equity + 0.7) / array.get(unit, k) * 10 + 1) / 10
        strategy.entry('E', strategy.long if array.get(side, k) > 0 else strategy.short, qty=size)
    if step == 1:
        if k == 0:
            strategy.close_all()
        if k == 1:
            strategy.close('E')
        if k == 2:
            strategy.entry('R', strategy.short, qty=5000)
    if step == 4:
        strategy.close_all()
    if step >= 0:
        step += 1
    if step == 5:
        step = -1
        k += 1


def __test_orders_behind_a_margin_call_at_the_close_do_not_flip__(runner, csv_reader):
    """A close or reversal behind a margin call at the close opens nothing extra."""
    from ._measured_trades import closed_trades

    assert closed_trades(runner, csv_reader, 'margin_call_single_ohlcv.csv', bars=22) == [
        (1, 'E', 1.09899, 1.09965, 254.8),
        (1, 'E', 1.09899, 1.09976, 25.6),
        (2, 'E', 1.09899, 1.09964, 830538.3),
        (7, 'E', 1.10197, 1.10133, 25.6),
        (7, 'E', 1.10197, 1.10145, 192.4),
        (8, 'E', 1.10197, 1.10145, 825507.6),
        (16, 'E', 1.09986, 1.09965, 25.6),
        (16, 'E', 1.09986, 1.09972, 193.6),
        (17, 'E', 1.09986, 1.09968, 826091.0),
        (20, 'R', 1.09968, 1.09889, 5000.0),
    ]

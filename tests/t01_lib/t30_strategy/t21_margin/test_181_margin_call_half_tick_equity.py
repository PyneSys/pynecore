"""
@pyne

A margin call keeps an equity of half a tick as it is

The position opened on bar 31 has an equity of 19740.762155, half a tick of EURUSD. TradingView
takes it unrounded from the margin of 19741.1683788 and rounds the difference to 10 significant
digits. That lacks 36.9997 lots, so 36 count and 14.4 contracts go; an equity rounded down to
the tick would lack 37 and sell 14.8.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 10% margin, 2026-12-30): every trade below is
a row of the strategy tester's list for these bars.
"""
from pynecore.lib import array, bar_index, math, script, strategy
from pynecore.types import Persistent


@script.strategy(
    "Margin Call Half Tick Equity",
    overlay=True,
    initial_capital=20000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    margin_long=10,
    margin_short=10,
)
def main():
    unit: Persistent[list[float]] = array.from_items(
        0.109945, 0.110813, 0.110754, 0.110287, 0.110481, 0.11004, 0.11069, 0.110506,
        0.109975, 0.110315, 0.110121, 0.109922,
    )
    gap: Persistent[list[float]] = array.from_items(
        0.004, 0.004, 0.02, 0.02, 0.07, 0.07, 0.15, 0.15, 0.25, 0.25, 0.4, 0.4,
    )
    k = math.floor(bar_index / 3)
    if k < array.size(unit):
        if bar_index % 3 == 0:
            size = math.floor((strategy.equity + array.get(gap, k)) / array.get(unit, k) * 10 + 1) / 10
            strategy.entry('E', strategy.long if k % 2 == 0 else strategy.short, qty=size)
        if bar_index % 3 == 1:
            strategy.close_all()


def __test_half_a_tick_of_equity_stays__(runner, csv_reader):
    """The lots of a margin call are counted from the unrounded equity of half a tick."""
    from ._measured_trades import closed_trades

    assert closed_trades(runner, csv_reader, 'margin_call_single_ohlcv.csv', bars=36) == [
        (1, 'E', 1.099, 1.09895, 1),
        (2, 'E', 1.099, 1.09963, 181908.2),
        (4, 'E', 1.1012, 1.10183, 1),
        (5, 'E', 1.1012, 1.10148, 181517.5),
        (7, 'E', 1.10196, 1.10134, 0.8),
        (8, 'E', 1.10196, 1.10146, 181155.7),
        (10, 'E', 1.101, 1.10117, 0.4),
        (11, 'E', 1.101, 1.10081, 181101.8),
        (13, 'E', 1.10058, 1.10011, 2.4),
        (14, 'E', 1.10058, 1.10012, 181093.7),
        (16, 'E', 1.09985, 1.0999, 2.8),
        (17, 'E', 1.09985, 1.09969, 181062.1),
        (19, 'E', 1.09925, 1.0984, 5.6),
        (20, 'E', 1.09925, 1.09888, 180258.5),
        (22, 'E', 1.0989, 1.09946, 5.2),
        (23, 'E', 1.0989, 1.09944, 179955.4),
        (25, 'E', 1.09885, 1.09875, 9.2),
        (26, 'E', 1.09885, 1.09932, 179937.6),
        (28, 'E', 1.09853, 1.09895, 9.2),
        (29, 'E', 1.09853, 1.09894, 180149.6),
        (31, 'E', 1.09824, 1.09791, 14.4),
        (32, 'E', 1.09824, 1.09792, 179792.4),
        (34, 'E', 1.09801, 1.09812, 14.8),
        (35, 'E', 1.09801, 1.09724, 179594.1),
    ]

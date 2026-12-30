"""
@pyne

A short's margin call the margin of its own fill price refuses

A buy order fills above the checkpoint price by the slippage, so what is left of the short may
need more margin at the fill price than the account holds: TradingView then refuses the margin
call. One refused at the close of a bar gets a second turn at the next open.

The sizes put each position a few cents over its margin. The shorts of bars 15 and 28 close on
their high, where the call is refused; it fills at the open of bars 16 and 29.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 10% margin, 2026-12-30): every trade below is
a row of the strategy tester's list for these bars.
"""
from pynecore.lib import array, bar_index, math, script, strategy
from pynecore.types import Persistent


@script.strategy(
    "Margin Call Refused By Its Fill",
    overlay=True,
    initial_capital=92000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    margin_long=10,
    margin_short=10,
    slippage=1,
)
def main():
    at: Persistent[list[int]] = array.from_items(0, 6, 14, 20, 27, 33, 39)
    unit: Persistent[list[float]] = array.from_items(
        0.110735, 0.110764, 0.110216, 0.110225, 0.110325, 0.110774, 0.110105,
    )
    gap: Persistent[list[float]] = array.from_items(0.7, 0.7, 0.1, 0.7, 0.1, 0.7, 0.7)
    side: Persistent[list[int]] = array.from_items(-1, 1, -1, -1, -1, 1, 1)
    k: Persistent[int] = 0
    step: Persistent[int] = -1
    if step < 0 and k < array.size(at):
        if bar_index == array.get(at, k):
            step = 0
    if step == 0:
        size = math.floor((strategy.equity + array.get(gap, k)) / array.get(unit, k) * 10 + 1) / 10
        strategy.entry('E', strategy.long if array.get(side, k) > 0 else strategy.short, qty=size)
    if step == 4:
        strategy.close_all()
    if step >= 0:
        step += 1
    if step == 5:
        step = -1
        k += 1


def __test_refused_margin_call_waits_for_the_next_open__(runner, csv_reader):
    """A short's margin call its fill price cannot carry fills at the next open instead."""
    from ._measured_trades import closed_trades

    assert closed_trades(runner, csv_reader, 'margin_call_single_ohlcv.csv') == [
        (1, 'E', 1.09899, 1.09965, 254.8),
        (1, 'E', 1.09899, 1.09976, 25.6),
        (2, 'E', 1.09899, 1.10102, 40725.2),
        (5, 'E', 1.09899, 1.10149, 789813.1),
        (7, 'E', 1.10197, 1.10133, 25.6),
        (7, 'E', 1.10197, 1.10145, 188),
        (8, 'E', 1.10197, 1.10115, 3947.6),
        (11, 'E', 1.10197, 1.1008, 807865.4),
        (16, 'E', 1.09963, 1.09986, 3.6),
        (16, 'E', 1.09963, 1.09991, 1281.6),
        (19, 'E', 1.09963, 1.09926, 806167.1),
        (21, 'E', 1.09862, 1.09892, 248.4),
        (21, 'E', 1.09862, 1.09896, 25.2),
        (22, 'E', 1.09862, 1.09947, 15459.6),
        (25, 'E', 1.09862, 1.09886, 794361.4),
        (29, 'E', 1.09852, 1.09895, 3.6),
        (29, 'E', 1.09852, 1.09901, 1605.6),
        (32, 'E', 1.09852, 1.09793, 805897.8),
        (34, 'E', 1.09802, 1.09693, 25.6),
        (34, 'E', 1.09802, 1.09724, 187.6),
        (35, 'E', 1.09802, 1.09613, 20407.6),
        (38, 'E', 1.09802, 1.09678, 787903.8),
        (40, 'E', 1.09736, 1.09694, 25.6),
        (40, 'E', 1.09736, 1.09711, 186.8),
        (41, 'E', 1.09736, 1.09657, 8940.8),
    ]

"""
@pyne

The order a margin call leaves behind when its fill still lacks margin

TradingView judges the account again after each trade a margin call closed, at the price the
fill paid (slippage included) and before the gain of that trade is booked. A shortfall of at
least one lot leaves an order of four times the cover, filled at the bar's next checkpoint
even when the account is above its margin again by then.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 10% margin, 2026-12-30): every trade below is
a row of the strategy tester's list for these bars.
"""
from pynecore.lib import bar_index, close, math, script, strategy, string


@script.strategy(
    "Margin Call Follow Up Order",
    overlay=True,
    initial_capital=100000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=9,
    margin_long=10,
    margin_short=10,
    slippage=3,
)
def main():
    size = math.floor(strategy.equity * 9.95 / close / 8)
    if bar_index < 8:
        strategy.entry('E' + string.tostring(bar_index), strategy.long, qty=size)
    if bar_index == 14 or bar_index == 20:
        strategy.entry('L' + string.tostring(bar_index), strategy.long, qty=math.floor(size * 0.1))
    if bar_index == 28:
        strategy.close('E1')
    if bar_index == 35:
        strategy.close_all()


def __test_follow_up_order_fills_at_the_next_checkpoint__(runner, csv_reader):
    """A margin call short after its own fill leaves an order for the bar's next checkpoint."""
    from ._measured_trades import closed_trades

    assert closed_trades(runner, csv_reader, 'margin_call_ladder_ohlcv.csv') == [
        (12, 'E0', 1.0965, 1.09634, 218),
        (12, 'E0', 1.0965, 1.09672, 238.4),
        (19, 'E0', 1.0965, 1.09597, 9407.6),
        (28, 'E0', 1.0965, 1.09442, 17492),
        (29, 'E0', 1.0965, 1.09446, 86075),
        (29, 'E1', 1.09697, 1.09446, 27365),
        (36, 'E1', 1.09697, 1.09341, 86075),
        (36, 'E2', 1.09742, 1.09341, 113508),
        (36, 'E3', 1.09705, 1.09341, 113399),
        (36, 'E4', 1.0971, 1.09341, 113409),
        (36, 'E5', 1.09714, 1.09341, 113436),
        (36, 'E6', 1.09679, 1.09341, 113187),
        (36, 'E7', 1.09689, 1.09341, 113277),
    ]

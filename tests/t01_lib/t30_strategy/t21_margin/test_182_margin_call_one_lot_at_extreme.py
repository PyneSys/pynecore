"""
@pyne

A margin call of one share fills at the bar's extreme, not at the close

TradingView covers a shortfall below one lot of a whole-lot symbol with one lot, and it does so
at the worst price of the bar, also when the close leaves the account short as well.

MEASURED on TradingView (NASDAQ:AAPL 30m, 50% margin, 2027-01-01): the accounts, positions, bars
and margin calls below are rows of a probe's list of trades.
"""
import pytest

from pynecore.lib import bar_index, close, open, script, strategy, volume  # noqa: A004


@script.strategy(
    "Margin Call One Lot",
    overlay=True,
    initial_capital=1,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    margin_long=50,
    margin_short=50,
)
def main():
    if bar_index == 0:
        strategy.entry('T', strategy.long)
    elif bar_index == 1:
        strategy.close_all()
    elif bar_index == 3:
        strategy.entry('A', strategy.long if close[1] > open[1] else strategy.short, qty=volume)


@pytest.mark.parametrize("equity, direction, qty, prices, call", [
    pytest.param(8818.52, 1, 149, (118.25, 118.7, 117.98, 118.08), (117.98, 1.0),
                 id='long_at_the_low'),
    pytest.param(10307.12, -1, 191, (107.43, 107.64, 107.09, 107.62), (107.64, 1.0),
                 id='short_at_the_high'),
])
def __test_one_lot_goes_at_the_extreme__(runner, equity, direction, qty, prices, call):
    """A shortfall below one share is called at the low of a long and the high of a short."""
    from pynecore.types.ohlcv import OHLCV

    # One share bought at 0.01 and sold here only sets the account's size
    tune = round(equity - 1 + 0.01, 2)
    rows = [
        ((0.01,) * 4, 0.0),
        ((0.01,) * 4, 0.0),
        # The color of this bar picks the side of the position
        ((tune, tune + 1, tune - 1, tune + direction), 0.0),
        ((prices[0],) * 4, float(qty)),
        (prices, 0.0),
    ]
    bars = [
        OHLCV(1_704_067_200_000 + i * 1_800_000, o, h, lo, c, v)
        for i, ((o, h, lo, c), v) in enumerate(rows)
    ]
    calls = []
    for _candle, _plot, closed in runner(iter(bars), syminfo_override={
        'type': 'stock', 'mintick': 0.01, 'pricescale': 100, 'minmove': 1, 'mincontract': 1.0,
    }).run_iter():
        calls.extend((round(t.exit_price, 2), abs(t.size)) for t in closed
                     if t.entry_id == 'A' and t.exit_comment == 'Margin call')

    assert calls == [call]

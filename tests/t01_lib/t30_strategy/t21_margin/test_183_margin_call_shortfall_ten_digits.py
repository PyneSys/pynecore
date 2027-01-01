"""
@pyne

A margin call counts its lots from a shortfall rounded to ten digits

TradingView rounds the required margin to 10 significant digits, takes the equity from it and
rounds the difference to 10 digits again, whatever the account's size. It then divides by the
price on the tick grid, as a multiple of the tick.

MEASURED on TradingView (BINANCE:SHIBUSDT 30m, 50% margin, 2027-01-01): the accounts, positions,
bars and margin calls below are rows of a probe's list of trades.
"""
import pytest

from pynecore.lib import bar_index, script, strategy, volume


@script.strategy(
    "Margin Call Ten Digit Shortfall",
    overlay=True,
    initial_capital=0.4,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    margin_long=50,
    margin_short=50,
)
def main():
    if bar_index == 0:
        strategy.entry('T', strategy.long, qty=volume)
    elif bar_index == 1:
        strategy.close_all()
    elif bar_index == 3:
        strategy.entry('A', strategy.short, qty=volume)


@pytest.mark.parametrize("tune_qty, qty, entry, prices, call", [
    pytest.param(12422970.528, 103718.704, 9.88e-6,
                 (9.89e-6, 9.97e-6, 9.87e-6, 9.97e-6), (9.97e-6, 1719.328),
                 id='margin_to_ten_digits'),
    pytest.param(4954001.72, 124983.0, 7.18e-6,
                 (7.18e-6, 7.2e-6, 7.15e-6, 7.17e-6), (7.2e-6, 3220.488),
                 id='price_as_a_multiple_of_the_tick'),
])
def __test_shortfall_counts_lots_on_ten_digits__(runner, tune_qty, qty, entry, prices, call):
    """The called quantity is four times the whole lots of the ten-digit shortfall."""
    from pynecore.types.ohlcv import OHLCV

    rows = [
        # The first trade earns one tick per unit and only sets the account's size
        ((1e-8,) * 4, tune_qty),
        ((1e-8,) * 4, 0.0),
        ((2e-8,) * 4, 0.0),
        ((entry,) * 4, qty),
        ((entry,) * 4, 0.0),
        (prices, 0.0),
    ]
    bars = [
        OHLCV(1_704_067_200_000 + i * 1_800_000, o, h, lo, c, v)
        for i, ((o, h, lo, c), v) in enumerate(rows)
    ]
    calls = []
    for _candle, _plot, closed in runner(iter(bars), syminfo_override={
        'type': 'crypto', 'mintick': 1e-8, 'pricescale': 100000000, 'minmove': 1,
        'mincontract': 0.001,
    }).run_iter():
        calls.extend((round(t.exit_price, 8), round(abs(t.size), 3)) for t in closed
                     if t.entry_id == 'A' and t.exit_comment == 'Margin call')

    assert calls[:1] == [call]

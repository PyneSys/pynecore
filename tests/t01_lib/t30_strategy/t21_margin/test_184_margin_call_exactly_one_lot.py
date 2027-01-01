"""
@pyne

A shortfall of exactly one lot is one lot, whatever noise the equity carries

The short's margin at the high is 13104.28 and its equity 13049.22, so the shortfall of 55.06 is
the margin of one share and four go. The running sums leave 13049.220000000003, a shortfall just
below one share. TradingView rounds it to 10 significant digits before it counts the lots.

MEASURED on TradingView (NASDAQ:AAPL 30m, 50% margin, 2020-08-05 19:30 UTC): the account, the
position, the bar and the margin call are a row of a probe's list of trades.
"""
from pynecore.lib import bar_index, script, strategy


@script.strategy(
    "Margin Call Exactly One Lot",
    overlay=True,
    initial_capital=13118.240000000005,
    default_qty_type=strategy.fixed,
    default_qty_value=238,
    margin_long=50,
    margin_short=50,
)
def main():
    if bar_index == 0:
        strategy.entry('A', strategy.short)


def __test_exactly_one_lot_calls_four__(runner):
    """A shortfall of one lot less float noise calls four shares and not the single lot."""
    from pynecore.types.ohlcv import OHLCV

    rows = [(109.83,) * 4, (109.83,) * 4, (109.7275, 110.1225, 109.69, 110.1075)]
    bars = [
        OHLCV(1_704_067_200_000 + i * 1_800_000, o, h, lo, c, 0.0)
        for i, (o, h, lo, c) in enumerate(rows)
    ]
    calls = []
    for _candle, _plot, closed in runner(iter(bars), syminfo_override={
        'type': 'stock', 'mintick': 0.01, 'pricescale': 100, 'minmove': 1, 'mincontract': 1.0,
    }).run_iter():
        calls.extend((t.exit_comment, round(t.exit_price, 2), abs(t.size)) for t in closed)

    assert calls == [('Margin call', 110.12, 4.0)]

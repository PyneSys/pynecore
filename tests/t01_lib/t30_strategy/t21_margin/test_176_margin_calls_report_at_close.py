"""
@pyne

A margin call at the bar close counts in the report

The margin check that runs after the script, at the bar close, books its liquidation into
TradingView's strategy report like an intrabar one.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 100% margin, 1e8 USD, 2026-12-30): each long
costs the whole equity, so the margin's rounding to 10 significant digits cuts one contract
off some of them. The report of this script on these 200 bars says 6 / 6 / 0; the cut of
bar 11 is at its close, 1.08856.
"""
from pynecore.lib import bar_index, close, math, script, strategy


@script.strategy(
    "Margin Calls Report At Close",
    overlay=True,
    initial_capital=100000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=30,
    margin_long=100,
    margin_short=100,
    process_orders_on_close=True,
)
def main():
    if bar_index < 199:
        if bar_index % 10 == 0:
            strategy.entry('A', strategy.long, qty=math.floor(strategy.equity / close * 10) / 10)
        if bar_index % 10 == 8:
            strategy.close_all(comment='Margin call')
    else:
        strategy.close_all()


def __test_margin_call_at_the_close_counts__(runner, csv_reader):
    """A liquidation of the after-script margin check is in the report's margin calls."""
    from ._margin_calls_report import run_report

    _position, trades, stats = run_report(runner, csv_reader)

    assert len(trades) == 24
    calls = [(t.exit_bar_index, round(t.exit_price, 5)) for t in trades if t.exit_id is None]
    assert calls == [(4, 1.08719), (11, 1.08856), (71, 1.07611), (91, 1.07763), (111, 1.07895),
                     (141, 1.07738)]
    assert (stats.margin_calls, stats.long_margin_calls, stats.short_margin_calls) == (6, 6, 0)

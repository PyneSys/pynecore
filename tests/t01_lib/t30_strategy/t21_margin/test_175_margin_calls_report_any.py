"""
@pyne

The report's margin calls under ``close_entries_rule='ANY'``

A margin call cuts every open trade then, and stays a live order that also cuts the trades
opened later (see ``test_156_margin_call_any_live_order.py``). TradingView's strategy report
counts each of those cuts, and both stages of a bar that liquidates twice.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 10% margin, 2026-12-30): the report of this
script on these 200 bars says 19 / 9 / 10, from 6 liquidation prices on 5 bars.
"""
from pynecore.lib import bar_index, close, math, script, strategy, string


@script.strategy(
    "Margin Calls Report ANY",
    overlay=True,
    initial_capital=100000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=30,
    margin_long=10,
    margin_short=10,
    close_entries_rule="ANY",
)
def main():
    k = bar_index % 40
    direction = strategy.long if math.floor(bar_index / 40) % 2 == 0 else strategy.short
    size = math.floor(strategy.equity * 9.97 / close / 4)
    if bar_index < 199:
        if k < 4:
            strategy.entry('E' + string.tostring(k), direction, qty=size)
        if k == 20:
            strategy.entry('L', direction, qty=math.floor(size * 0.1))
        if k == 28:
            strategy.close('E1', comment='Margin call')
        if k == 35:
            strategy.close_all(comment='Margin call')
    else:
        strategy.close_all()


def __test_margin_calls_count_every_cut_trade__(runner, csv_reader):
    """Every trade an ANY margin call or its live order cuts counts, in both stages of a bar."""
    from ._margin_calls_report import run_report

    _position, trades, stats = run_report(runner, csv_reader)

    assert len(trades) == 42
    calls = {(t.exit_bar_index, t.exit_price) for t in trades if t.exit_id is None}
    assert (len(calls), len({bar for bar, _price in calls})) == (6, 5)
    assert (stats.margin_calls, stats.long_margin_calls, stats.short_margin_calls) == (19, 9, 10)

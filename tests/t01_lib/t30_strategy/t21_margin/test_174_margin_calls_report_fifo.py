"""
@pyne

The report's margin calls are the closed trades, not the liquidations

TradingView's strategy report counts every trade a margin call closes. Under the default
FIFO ``close_entries_rule`` a liquidation that runs over several trades counts once for
each, the Long and Short columns hold their own side, and All is their sum. A close the
script itself comments "Margin call" is not one.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 10% margin, 2026-12-30): the report of this
script on these 200 bars says 13 / 11 / 2, from 11 liquidations, while all of its 85 closed
trades carry the comment "Margin call".
"""
import pytest

from pynecore.lib import bar_index, close, math, script, strategy, string


@script.strategy(
    "Margin Calls Report FIFO",
    overlay=True,
    initial_capital=100000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=30,
    margin_long=10,
    margin_short=10,
)
def main():
    k = bar_index % 40
    direction = strategy.long if math.floor(bar_index / 40) % 2 == 0 else strategy.short
    size = math.floor(strategy.equity * 9.97 / close / 13)
    if bar_index < 199:
        if k < 13:
            strategy.entry('E' + string.tostring(k), direction, qty=size)
        if k == 20:
            strategy.entry('L', direction, qty=math.floor(size * 0.1))
        if k == 28:
            strategy.close('E1', comment='Margin call')
        if k == 35:
            strategy.close_all(comment='Margin call')
    else:
        strategy.close_all()


def __test_margin_calls_count_closed_trades__(runner, csv_reader, tmp_path):
    """The report counts the trades margin calls closed, per side, not the script's comments."""
    import csv
    from pynecore.core.csv_file import CSVWriter
    from pynecore.core.strategy_stats import write_strategy_statistics_csv
    from ._margin_calls_report import run_report

    _position, trades, stats = run_report(runner, csv_reader)

    assert len(trades) == 85
    assert [t.exit_comment for t in trades] == ['Margin call'] * 85
    calls = {(t.exit_bar_index, t.exit_price) for t in trades if t.exit_id is None}
    assert len(calls) == 11
    assert (stats.margin_calls, stats.long_margin_calls, stats.short_margin_calls) == (13, 11, 2)

    writer = CSVWriter(tmp_path / 'strat.csv', headers=('Metric', 'All', 'All %', 'Long', 'Long %', 'Short', 'Short %'))
    writer.open()
    write_strategy_statistics_csv(stats, writer)
    writer.close()
    with open(tmp_path / 'strat.csv', newline='') as f:
        row = next(row for row in csv.reader(f) if row and row[0] == 'Margin calls')
    assert row == ['Margin calls', '13', '', '11', '', '2', '']


@pytest.mark.python_only("patches the trade-list limit of the Python engine")
def __test_margin_calls_survive_trimming__(runner, csv_reader, monkeypatch):
    """The count keeps the margin calls whose trades were trimmed from the list."""
    from pynecore.core import closed_trade_stats
    from ._margin_calls_report import run_report

    monkeypatch.setattr(closed_trade_stats, 'STRATEGY_CLOSED_TRADES_LIMIT', 5)
    position, trades, stats = run_report(runner, csv_reader)

    assert (len(position.closed_trades), len(trades)) == (5, 85)
    assert (stats.margin_calls, stats.long_margin_calls, stats.short_margin_calls) == (13, 11, 2)

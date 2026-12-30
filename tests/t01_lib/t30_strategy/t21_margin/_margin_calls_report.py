"""The bars and the symbol of TradingView's strategy report the margin-call count tests run on."""
from pynecore.core.strategy_stats import calculate_strategy_statistics


def run_report(runner, csv_reader):
    """Run the test's script over the 200 measured CAPITALCOM:EURUSD 30m bars.

    :param runner: The ``runner`` fixture
    :param csv_reader: The ``csv_reader`` fixture
    :return: The position, every closed trade in closing order, the report statistics
    """
    trades = []
    with csv_reader('margin_calls_report_ohlcv.csv', subdir='data') as bars:
        run = runner(bars, syminfo_override={'type': 'forex', 'mincontract': 0.1})
        for _candle, _plot, closed in run.run_iter():
            trades.extend(closed)
    position = run.script.position
    return position, trades, calculate_strategy_statistics(position, run.script.initial_capital)

"""The closed trades of a test's script, in the shape of TradingView's list of trades."""
from itertools import islice


def closed_trades(runner, csv_reader, feed: str, bars: int | None = None) -> list[tuple]:
    """Run the test's script over measured CAPITALCOM:EURUSD 30m bars.

    :param runner: The ``runner`` fixture
    :param csv_reader: The ``csv_reader`` fixture
    :param feed: The OHLCV file in ``data/``
    :param bars: The number of bars to run, None for the whole file
    :return: Exit bar, entry id, entry price, exit price and size of every closed trade
    """
    trades = []
    with csv_reader(feed, subdir='data') as candles:
        run = runner(islice(candles, bars),
                     syminfo_override={'type': 'forex', 'mincontract': 0.1})
        for _candle, _plot, closed in run.run_iter():
            trades.extend(closed)
    return sorted((t.exit_bar_index, t.entry_id, round(t.entry_price, 5), round(t.exit_price, 5),
                   round(abs(t.size), 6)) for t in trades)

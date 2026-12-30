"""The closed trades of one measured probe cycle, in the shape of TradingView's list of trades."""


def cycle_trades(runner, csv_reader, feed: str, cycle: int, on_close: bool = False,
                 **inputs) -> list[tuple]:
    """Run the test's script over the bars of one probe cycle (CAPITALCOM:EURUSD 30m).

    :param runner: The ``runner`` fixture
    :param csv_reader: The ``csv_reader`` fixture
    :param feed: The OHLCV file in ``data/``; its ``cycle`` column numbers the cycles
    :param cycle: The cycle to run
    :param on_close: Run with ``process_orders_on_close``
    :param inputs: Inputs of the script
    :return: Entry bar, entry name, entry price, exit bar, exit name, exit price and signed
             quantity of every closed trade, in the order the trades closed
    """
    with csv_reader(feed, subdir='data') as candles:
        bars = [candle for candle in candles if candle.extra_fields['cycle'] == cycle]
    run = runner(bars, syminfo_override={'type': 'forex', 'mincontract': 0.1}, inputs=inputs,
                 settings={'process_orders_on_close': True} if on_close else None)
    trades = []
    for _candle, _plot, closed in run.run_iter():
        trades.extend(closed)
    return [(t.entry_bar_index, t.entry_comment or t.entry_id, round(t.entry_price, 5),
             t.exit_bar_index, t.exit_comment or t.exit_id, round(t.exit_price, 5),
             t.sign * abs(t.size)) for t in trades]

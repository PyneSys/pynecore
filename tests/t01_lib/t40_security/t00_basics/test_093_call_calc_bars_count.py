"""
@pyne

A chart-feed ``request.security`` call's ``calc_bars_count`` limits the script
"""
from pynecore.lib import (
    array, bar_index, close, input, label, last_bar_index, log, plot, request, script, strategy,
    syminfo, ta, timeframe
)
from pynecore.types import Persistent


@script.strategy(title="Call Calc Bars Count", shorttitle="CCBC", initial_capital=1000000,
                 default_qty_type=strategy.fixed, default_qty_value=1)
def main(choice=input.string("Chart", "Timeframe")):
    def resolve(user_choice):
        return timeframe.period if user_choice == "Chart" else user_choice

    def window():
        return 4 * 2 + 2

    count: Persistent[int] = 0
    count += 1
    log.info("bar {0}", bar_index)
    label.new(bar_index, close, "x")
    if bar_index == 0:
        strategy.entry("L", strategy.long)
    if bar_index == 5:
        strategy.close("L")
    same = request.security(syminfo.tickerid, resolve(choice), close, calc_bars_count=window())
    plot(bar_index, "bi")
    plot(last_bar_index, "lbi")
    plot(count, "count")
    plot(ta.sma(close, 3), "sma")
    plot(same, "same")
    plot(array.size(label.all), "labels")


def __test_helper_chart_bars():
    """Thirty rising hourly bars."""
    from pynecore.types.ohlcv import OHLCV
    bars = []
    for i in range(30):
        c = 100.0 + i
        bars.append(OHLCV(timestamp=1_735_689_600_000 + i * 3_600_000,
                          open=c, high=c + 1.0, low=c - 1.0, close=c, volume=1.0))
    return bars


def __test_chart_feed_call_limits_the_whole_script__(runner, log, monkeypatch):
    """A call on the chart's own feed with calc_bars_count = N runs the script on the last N bars.

    MEASURED on TradingView (BINANCE:BTCUSDT 30, 2026-12-08): a global
    ``request.security(syminfo.tickerid, timeframe.period, close, calc_bars_count = 42)``
    makes the study 42 bars long with ``bar_index`` 0 on the first; a strategy trades
    inside that window only. The count and the timeframe here are known only at run
    time (a nested function, an input), as in HTF Candles & Mini Charts by DGT, so the
    runner probes the first bar first. Nothing of that probe may survive: the ``var``
    counter, the windowed builtin, the label registry, the log and the order book all
    start on the first calculated bar.
    """
    import os
    from pynecore.lib import log as pine_log

    os.environ['PYNE_SAVE_SCRIPT_TOML'] = '0'
    logged: list[str] = []
    monkeypatch.setattr(pine_log.logger, 'info', lambda fmt, *args: logged.append(fmt))
    bars = __test_helper_chart_bars()
    rows = []
    trades = []
    for candle, plots, new_trades in runner(bars, last_bar_index=len(bars) - 1).run_iter():
        rows.append((candle.timestamp, dict(plots)))
        trades.extend(new_trades)

    window = bars[-10:]
    assert [ts for ts, _ in rows] == [bar.timestamp for bar in window]
    assert [row["bi"] for _, row in rows] == [float(i) for i in range(10)]
    assert {row["lbi"] for _, row in rows} == {9.0}
    assert [row["count"] for _, row in rows] == [float(i) for i in range(1, 11)]
    assert [row["labels"] for _, row in rows] == [float(i) for i in range(1, 11)]
    assert [row["same"] for _, row in rows] == [bar.close for bar in window]
    smas = [row["sma"] for _, row in rows]
    assert all(v != v for v in smas[:2])
    assert smas[2:] == [sum(bar.close for bar in window[i - 2:i + 1]) / 3 for i in range(2, 10)]
    assert len(logged) == 10
    assert len(trades) == 1
    assert (trades[0].entry_time, trades[0].exit_time) == (window[1].timestamp, window[6].timestamp)
    log.info("ten bars calculated from zero; nothing of the probe bar survived")

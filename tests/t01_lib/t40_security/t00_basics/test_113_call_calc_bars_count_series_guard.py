"""
@pyne

A chart-feed call behind a series guard limits the script, even one that never runs
"""
from pynecore.lib import bar_index, close, input, na, plot, request, script, syminfo, timeframe


@script.indicator(title="Call Calc Bars Count Series Guard", shorttitle="CCBCSG")
def main(on=input.bool(True, "on")):
    never: float = na(float)
    shown: float = na(float)
    if on:
        if close < 0:
            never = request.security(syminfo.tickerid, timeframe.period, close,
                                     calc_bars_count=10)
    if on:
        shown = request.security(syminfo.tickerid, timeframe.period, close, calc_bars_count=4)
    plot(never, "never")
    plot(shown, "shown")
    plot(bar_index, "bi")


def __test_helper_chart_bars():
    """Thirty rising hourly bars."""
    from pynecore.types.ohlcv import OHLCV
    bars = []
    for i in range(30):
        c = 100.0 + i
        bars.append(OHLCV(timestamp=1_735_689_600_000 + i * 3_600_000,
                          open=c, high=c + 1.0, low=c - 1.0, close=c, volume=1.0))
    return bars


def __test_series_guarded_chart_call_limits_the_script__(runner, log):
    """A chart-feed count behind a series if limits the script; behind input ifs only it does not.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-09): a chart-feed
    ``calc_bars_count = 42`` call behind ``if close < 0`` (TV probe q8), behind
    ``if on`` and then ``if close > 0`` (L1) and behind ``if barstate.islast`` (L10)
    makes the study 42 bars long, though the first never runs; one behind ``if on`` or
    ``if timeframe.isintraday`` alone (k, L7) limits nothing, whether it runs or not.
    Here the never-run call's 10 wins over nothing: the input-guarded 4 runs on every bar
    and is not counted.
    """
    import os

    os.environ['PYNE_SAVE_SCRIPT_TOML'] = '0'
    bars = __test_helper_chart_bars()
    rows = [(candle.timestamp, dict(plots))
            for candle, plots in runner(bars, last_bar_index=len(bars) - 1).run_iter()]

    window = bars[-10:]
    assert [ts for ts, _ in rows] == [bar.timestamp for bar in window]
    assert [row["bi"] for _, row in rows] == [float(i) for i in range(10)]
    assert [row["shown"] for _, row in rows] == [bar.close for bar in window]
    log.info("the never-run series-guarded call limited the script to its 10 bars")

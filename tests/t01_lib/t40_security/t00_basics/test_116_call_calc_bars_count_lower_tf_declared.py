"""
@pyne

Under a declared calc_bars_count a lower-timeframe count still keeps its own last intrabars
"""
from pynecore.lib import array, bar_index, close, high, plot, request, script


@script.indicator(title="Call Calc Bars Count Lower TF Declared", shorttitle="CCBCLTD",
                  calc_bars_count=10)
def main():
    a = request.security_lower_tf("EXCH:A", "15", close, calc_bars_count=4)
    b4 = request.security_lower_tf("EXCH:B", "15", close, calc_bars_count=4)
    b_all = request.security_lower_tf("EXCH:B", "15", high)
    plot(array.size(a), "a_size")
    plot(array.size(b4), "b4_size")
    plot(array.size(b_all), "b_all_size")
    plot(bar_index, "bi")


# Every timestamp here is Unix MILLISECONDS; the chart is 30 bars of 30 minutes
# from 2025-01-01 00:00 UTC (00:00 .. 14:30), each "15" feed 60 bars (00:00 .. 14:45).
__test_helper_ts0 = 1_735_689_600_000
__test_helper_minute = 60_000


def __test_helper_write_feed(tmp_dir, period, minutes, count, prefix="EXCH", ticker="SYM"):
    """Write a 24/7 UTC ``prefix:ticker`` feed of ``count`` rising bars of ``minutes`` from ts0."""
    from datetime import time
    from pynecore.core.ohlcv import OHLCVWriter
    from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession
    from pynecore.types.ohlcv import OHLCV

    path = tmp_dir / f"{prefix}_{ticker}_{period}.ohlcv"
    with OHLCVWriter(path, period) as w:
        for i in range(count):
            c = 100.0 + i
            w.write(OHLCV(timestamp=__test_helper_ts0 + i * minutes * __test_helper_minute,
                          open=c, high=c, low=c, close=c, volume=1.0))
    SymInfo(
        prefix=prefix, description="Call Window Symbol", ticker=ticker,
        currency="USD", period=period, type="crypto",
        mintick=0.01, pricescale=100, minmove=1, pointvalue=1, mincontract=0.0001,
        timezone="UTC", volumetype="base", taker_fee=0.1, maker_fee=0.1,
        opening_hours=[SymInfoInterval(day=i, start=time(0, 0), end=time(23, 59, 59))
                       for i in range(7)],
        session_starts=[SymInfoSession(day=i, time=time(0, 0)) for i in range(7)],
        session_ends=[SymInfoSession(day=i, time=time(23, 59, 59)) for i in range(7)],
    ).save_toml(path.with_suffix(".toml"))
    return str(path)


def __test_lower_tf_count_narrows_a_declared_window__(runner, log):
    """A counted lower-tf feed keeps its last N intrabars inside a wider declared window.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-19, market closed): under
    ``calc_bars_count = 500`` (the last 500 chart bars, 14925 intrabars of "1") a
    ``request.security_lower_tf(syminfo.tickerid, "1", time, calc_bars_count = 5000)``
    served 5000 intrabars and one with 50 served 50; 50 beside a call without a count
    served all 14925. Here the script calculates its last 10 bars (10:00 .. 14:30): the
    counted feed holds 14:00 .. 14:45, the shared one every intrabar of those 10 bars.
    """
    import os
    import tempfile
    from pathlib import Path
    from pynecore.types.ohlcv import OHLCV
    from pynecore.lib import na

    os.environ['PYNE_SAVE_SCRIPT_TOML'] = '0'
    chart = [OHLCV(timestamp=__test_helper_ts0 + i * 30 * __test_helper_minute,
                   open=100.0, high=100.0, low=100.0, close=100.0, volume=1.0)
             for i in range(30)]
    with tempfile.TemporaryDirectory() as td:
        feeds = {f"EXCH:{t}:15": __test_helper_write_feed(Path(td), "15", 15, 60, "EXCH", t)
                 for t in ("A", "B")}
        r = runner(chart, syminfo_override={"period": "30"}, last_bar_index=len(chart) - 1,
                   last_bar_time=chart[-1].timestamp, security_data=feeds)
        rows = [dict(pv) for _candle, pv in r.run_iter()]

    def values(name):
        return [None if na(row[name]) else row[name] for row in rows]

    assert values("bi") == [float(i) for i in range(10)]
    assert values("a_size") == [0.0] * 8 + [2.0, 2.0]
    assert values("b4_size") == [2.0] * 10
    assert values("b_all_size") == [2.0] * 10
    log.info("the count narrows the declared window, a call without one keeps it")

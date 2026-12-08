"""
@pyne

A call's count larger than the script's window widens its feed beyond it
"""
from pynecore.lib import bar_index, close, plot, request, script, ta


@script.indicator(title="Call Calc Bars Count Above Script", shorttitle="CCBCAS",
                  calc_bars_count=4)
def main():
    plot(request.security("EXCH:SYM", "60", bar_index, calc_bars_count=5), "h5_bi")
    plot(request.security("EXCH:SYM", "60", ta.sma(close, 3)), "h_sma")
    plot(request.security("EXCH:OTH", "60", bar_index), "o_bi")
    plot(request.security("EXCH:THR", "60", bar_index, calc_bars_count=1), "t1_bi")
    plot(bar_index, "bi")


# Every timestamp here is Unix MILLISECONDS; the chart is 30 bars of 30 minutes
# from 2025-01-01 00:00 UTC (00:00 .. 14:30).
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


def __test_a_larger_count_widens_its_feed_under_the_script_window__(runner, log):
    """Under a declared calc_bars_count, a call asking for more bars gets them, for its whole feed.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-08, ``calc_bars_count = 50``
    declared): a "240" call alone holds 6 bars (``floor(50 * 30 / 240)``), one with
    ``calc_bars_count = 500`` its last 500 (``ta.sma(close, 20)`` warm on the chart's
    first bar), and a call without a count beside it the same 500. A count under the
    script's window changes nothing. Here the script runs the last 4 chart bars (13:00 ..
    14:30): the "EXCH:SYM" feed keeps 5 hourly bars (10:00 .. 14:00) for both of its
    calls, so the SMA of 3 is warm from the first, the other feeds the script's 2
    (13:00 .. 14:00).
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
        hourly = __test_helper_write_feed(Path(td), "60", 60, 15)
        other = __test_helper_write_feed(Path(td), "60", 60, 15, "EXCH", "OTH")
        third = __test_helper_write_feed(Path(td), "60", 60, 15, "EXCH", "THR")
        r = runner(chart, syminfo_override={"period": "30"}, last_bar_index=len(chart) - 1,
                   last_bar_time=chart[-1].timestamp,
                   security_data={"EXCH:SYM:60": hourly, "EXCH:OTH:60": other,
                                  "EXCH:THR:60": third})
        rows = [dict(pv) for _candle, pv in r.run_iter()]

    def values(name):
        return [None if na(row[name]) else row[name] for row in rows]

    assert values("bi") == [0.0, 1.0, 2.0, 3.0]
    assert values("h5_bi") == [2.0, 3.0, 3.0, 4.0]
    assert values("h_sma") == [111.0, 112.0, 112.0, 113.0]
    assert values("o_bi") == [None, 0.0, 0.0, 1.0]
    assert values("t1_bi") == [None, 0.0, 0.0, 1.0]
    log.info("the counted feed keeps 5 bars, the others the script's 2")

"""
@pyne

Calls that read the same feed share one window, the widest any of them asks for
"""
from pynecore.lib import bar_index, plot, request, script


@script.indicator(title="Call Calc Bars Count Shared Feed", shorttitle="CCBCSF")
def main():
    plot(request.security("EXCH:SYM", "60", bar_index, calc_bars_count=3), "h3_bi")
    plot(request.security("EXCH:SYM", "60", bar_index), "h_bi")
    plot(request.security("EXCH:OTH", "60", bar_index, calc_bars_count=3), "o3_bi")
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


def __test_a_call_without_count_keeps_the_shared_feed_whole__(runner, log):
    """A count beside a call without one on the same feed cuts nothing.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-08, nothing limiting the
    script): ``request.security(syminfo.tickerid, "240", bar_index, calc_bars_count = 42)``
    beside the same call without a count: both hold all 3011 "240" bars. TradingView
    loads one series per feed and every call reading it sees what the widest asks for.
    Here both "EXCH:SYM" "60" calls hold all 15 hourly bars, and another feed's call with
    the same count keeps its own last 3 (12:00 .. 14:00).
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
        r = runner(chart, syminfo_override={"period": "30"}, last_bar_index=len(chart) - 1,
                   last_bar_time=chart[-1].timestamp,
                   security_data={"EXCH:SYM:60": hourly, "EXCH:OTH:60": other})
        rows = [dict(pv) for _candle, pv in r.run_iter()]

    def values(name):
        return [None if na(row[name]) else row[name] for row in rows]

    whole = [None] + [float((i - 1) // 2) for i in range(1, 30)]
    assert values("bi") == [float(i) for i in range(30)]
    assert values("h3_bi") == whole
    assert values("h_bi") == whole
    assert values("o3_bi") == [None] * 25 + [0.0, 0.0, 1.0, 1.0, 2.0]
    log.info("the shared feed is whole, the other feed keeps its own last 3 bars")

"""
@pyne

A lower-timeframe call's calc_bars_count keeps the last intrabars of the feed it shares
"""
from pynecore.lib import array, bar_index, close, na, plot, request, script, ta


@script.indicator(title="Call Calc Bars Count Lower TF", shorttitle="CCBCLT")
def main():
    a = request.security_lower_tf("EXCH:A", "15", close, calc_bars_count=4)
    a_cum = request.security_lower_tf("EXCH:A", "15", ta.cum(1.0), calc_bars_count=4)
    b4 = request.security_lower_tf("EXCH:B", "15", close, calc_bars_count=4)
    b6 = request.security_lower_tf("EXCH:B", "15", ta.cum(1.0), calc_bars_count=6)
    c4 = request.security_lower_tf("EXCH:C", "15", close, calc_bars_count=4)
    c_all = request.security_lower_tf("EXCH:C", "15", ta.cum(1.0))
    d4 = request.security_lower_tf("EXCH:D", "15", close, calc_bars_count=4)
    d_sec = request.security("EXCH:D", "15", close)
    plot(array.size(a), "a_size")
    plot(array.last(a_cum) if array.size(a_cum) > 0 else na, "a_cum_last")
    plot(array.size(b4), "b4_size")
    plot(array.size(b6), "b6_size")
    plot(array.size(c4), "c4_size")
    plot(array.size(c_all), "c_all_size")
    plot(array.size(d4), "d4_size")
    plot(d_sec, "d_sec")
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


def __test_lower_tf_counts_cut_the_shared_feed__(runner, log):
    """A counted lower-tf feed keeps its last N intrabars; an uncounted call keeps it whole.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-19, market closed, one probe
    script per case): ``request.security_lower_tf(syminfo.tickerid, "1", time,
    calc_bars_count = N)`` serves the last min(N, 100000) intrabars of the feed, counted
    back from the last intrabar of the chart's last bar (60 -> 21:00 .. 21:59, the last
    two chart bars; 99999 -> one intrabar less than none). Every call of the feed
    shares one window: 60 and 5000 together both get 5000, 60 beside a call without a
    count (another expression, or a ``request.security`` of the same symbol and
    timeframe) the whole feed. The expression starts cold on the window's first intrabar
    (``ta.cum(1)`` on 60: 1 .. 30 and 31 .. 60). The count never limits the script: every
    chart bar still calculates.
    """
    import os
    import tempfile
    from pathlib import Path
    from pynecore.types.ohlcv import OHLCV

    os.environ['PYNE_SAVE_SCRIPT_TOML'] = '0'
    chart = [OHLCV(timestamp=__test_helper_ts0 + i * 30 * __test_helper_minute,
                   open=100.0, high=100.0, low=100.0, close=100.0, volume=1.0)
             for i in range(30)]
    with tempfile.TemporaryDirectory() as td:
        feeds = {f"EXCH:{t}:15": __test_helper_write_feed(Path(td), "15", 15, 60, "EXCH", t)
                 for t in ("A", "B", "C", "D")}
        r = runner(chart, syminfo_override={"period": "30"}, last_bar_index=len(chart) - 1,
                   last_bar_time=chart[-1].timestamp, security_data=feeds)
        rows = [dict(pv) for _candle, pv in r.run_iter()]

    def values(name):
        return [None if na(row[name]) else row[name] for row in rows]

    assert values("bi") == [float(i) for i in range(30)]
    assert values("a_size") == [0.0] * 28 + [2.0, 2.0]
    assert values("a_cum_last") == [None] * 28 + [2.0, 4.0]
    assert values("b4_size") == [0.0] * 27 + [2.0, 2.0, 2.0]
    assert values("b6_size") == [0.0] * 27 + [2.0, 2.0, 2.0]
    assert values("c4_size") == [2.0] * 30
    assert values("c_all_size") == [2.0] * 30
    assert values("d4_size") == [2.0] * 30
    assert values("d_sec") == [101.0 + 2 * i for i in range(30)]
    log.info("counted feeds keep their last intrabars, uncounted ones stay whole")

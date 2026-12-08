"""
@pyne

A call's own ``calc_bars_count`` limits its context alone
"""
from pynecore.lib import bar_index, close, plot, request, script, syminfo, ta


@script.indicator(title="Call Calc Bars Count Context", shorttitle="CCBCC")
def main():
    plot(request.security("EXCH:SYM", "30", bar_index, calc_bars_count=4), "x_bi")
    plot(request.security("EXCH:SYM", "30", ta.sma(close, 2), calc_bars_count=4), "x_sma")
    plot(request.security("EXCH:SYM", "60", bar_index, calc_bars_count=3), "h_bi")
    plot(request.security(syminfo.tickerid, "60", bar_index, calc_bars_count=3), "own_h_bi")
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


def __test_call_count_cuts_its_own_context__(runner, log):
    """Another feed's call with calc_bars_count = N calculates only its own last N bars.

    MEASURED on TradingView (BINANCE:BTCUSDT 30, 2026-12-08, nothing limiting the
    script): ``request.security("BINANCE:ETHUSDT", timeframe.period, bar_index,
    calc_bars_count = 42)`` holds ``bar_index`` 0..41 on the last 42 chart bars, its
    ``ta.sma(close, 5)`` warms on the fifth of them, and the chart symbol's "60"
    context holds values on the last 82 chart bars. The script itself runs on every
    bar. Here: the "30" contexts keep 4 bars (13:00 .. 14:30), the "60" ones 3 hours
    (12:00 .. 14:00), their 12:00 bar confirmed on the 12:30 chart bar, the chart symbol's
    own "60" context alike.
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
        own = __test_helper_write_feed(Path(td), "30", 30, 30)
        hourly = __test_helper_write_feed(Path(td), "60", 60, 15)
        own_hourly = __test_helper_write_feed(Path(td), "60", 60, 15, "PYTEST", "TEST")
        r = runner(chart, syminfo_override={"period": "30"}, last_bar_index=len(chart) - 1,
                   last_bar_time=chart[-1].timestamp,
                   security_data={"EXCH:SYM:30": own, "EXCH:SYM:60": hourly,
                                  "PYTEST:TEST:60": own_hourly})
        rows = [dict(pv) for _candle, pv in r.run_iter()]

    def values(name):
        return [None if na(row[name]) else row[name] for row in rows]

    assert values("bi") == [float(i) for i in range(30)]
    assert values("x_bi") == [None] * 26 + [0.0, 1.0, 2.0, 3.0]
    assert values("x_sma") == [None] * 27 + [126.5, 127.5, 128.5]
    assert values("h_bi") == [None] * 25 + [0.0, 0.0, 1.0, 1.0, 2.0]
    assert values("own_h_bi") == [None] * 25 + [0.0, 0.0, 1.0, 1.0, 2.0]
    log.info("each context starts cold on its own last bars, the chart runs every bar")

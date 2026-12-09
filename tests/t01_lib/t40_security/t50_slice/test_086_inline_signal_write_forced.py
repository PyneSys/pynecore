"""
@pyne

A late call signalled inline computes its context on every bar
"""
from pynecore.lib import bar_index, input, na, plot, request, script


@script.indicator(title="Inline Signal Write Forced", shorttitle="ISWF")
def main(tf=input.timeframe("60", "tf")):
    late: float = na(float)
    if bar_index > 20:
        late = request.security("EXCH:SYM", tf, bar_index)
    plot(request.security("EXCH:SYM", "60", bar_index), "ref")
    plot(late, "late")


# Every timestamp here is Unix MILLISECONDS; the chart is 30 bars of 30 minutes
# from 2025-01-01 00:00 UTC (00:00 .. 14:30).
__test_helper_ts0 = 1_735_689_600_000
__test_helper_minute = 60_000


def __test_helper_write_feed(tmp_dir):
    """Write a 24/7 UTC ``EXCH:SYM`` feed of 15 rising hourly bars from ts0."""
    from datetime import time
    from pynecore.core.ohlcv import OHLCVWriter
    from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession
    from pynecore.types.ohlcv import OHLCV

    path = tmp_dir / "EXCH_SYM_60.ohlcv"
    with OHLCVWriter(path, "60") as w:
        for i in range(15):
            c = 100.0 + i
            w.write(OHLCV(timestamp=__test_helper_ts0 + i * 60 * __test_helper_minute,
                          open=c, high=c, low=c, close=c, volume=1.0))
    SymInfo(
        prefix="EXCH", description="Inline Signal Symbol", ticker="SYM",
        currency="USD", period="60", type="crypto",
        mintick=0.01, pricescale=100, minmove=1, pointvalue=1, mincontract=0.0001,
        timezone="UTC", volumetype="base",
        opening_hours=[SymInfoInterval(day=i, start=time(0, 0), end=time(23, 59, 59))
                       for i in range(7)],
        session_starts=[SymInfoSession(day=i, time=time(0, 0)) for i in range(7)],
        session_ends=[SymInfoSession(day=i, time=time(23, 59, 59)) for i in range(7)],
    ).save_toml(path.with_suffix(".toml"))
    return str(path)


def __test_late_inline_call_reads_the_whole_context__(runner, log, tmp_path):
    """A call first reached on bar 21, timeframe from an input, reads the context's own bar 10.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-08):
    ``request.security(syminfo.tickerid, tf, bar_index)`` with ``tf`` an input "240",
    under ``if bar_index > 1000``, gives 124 on chart bar 1001, the "240" context's own
    ``bar_index`` there. The call is signalled where it stands, and the child running
    it once tested ``bar_index > 20`` against its own 15 hourly bars: its value stayed
    na on every bar.
    """
    import os
    from pynecore.types.ohlcv import OHLCV
    from pynecore.lib import na as is_na

    os.environ['PYNE_SAVE_SCRIPT_TOML'] = '0'
    chart = [OHLCV(timestamp=__test_helper_ts0 + i * 30 * __test_helper_minute,
                   open=100.0, high=100.0, low=100.0, close=100.0, volume=1.0)
             for i in range(30)]
    r = runner(chart, syminfo_override={"period": "30"}, last_bar_index=len(chart) - 1,
               last_bar_time=chart[-1].timestamp,
               security_data={"EXCH:SYM:60": __test_helper_write_feed(tmp_path)})
    rows = [dict(pv) for _candle, pv in r.run_iter()]

    def values(name):
        return [None if is_na(row[name]) else row[name] for row in rows]

    hourly = [None] + [float((i - 1) // 2) for i in range(1, 30)]
    assert values("ref") == hourly
    assert values("late") == [None] * 21 + hourly[21:]
    log.info("the late call reads the hourly bar_index 10 on chart bar 21, as the ungated one")

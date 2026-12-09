"""
@pyne

A dynamic call reads its feed's window as the static calls or the first dynamic one made it
"""
from pynecore.lib import bar_index, close, input, na, plot, request, script


@script.indicator(title="Call Calc Bars Count Dynamic Window", shorttitle="CCBCDW")
def main(on=input.bool(True, "on"), off=input.bool(False, "off")):
    beside_3: float = na(float)
    beside_5: float = na(float)
    unrun_3: float = na(float)
    unrun_5: float = na(float)
    small_3: float = na(float)
    small_5: float = na(float)
    big_5: float = na(float)
    big_3: float = na(float)
    counted_3: float = na(float)
    counted_all: float = na(float)
    whole_all: float = na(float)
    whole_3: float = na(float)
    first_3: float = na(float)
    later_5: float = na(float)
    if close > 0:
        beside_3 = request.security("EXCH:BESIDE", "60", bar_index, calc_bars_count=3)
    if on:
        beside_5 = request.security("EXCH:BESIDE", "60", bar_index, calc_bars_count=5)
    if close > 0:
        unrun_3 = request.security("EXCH:UNRUN", "60", bar_index, calc_bars_count=3)
    if off:
        unrun_5 = request.security("EXCH:UNRUN", "60", bar_index, calc_bars_count=5)
    if on:
        small_3 = request.security("EXCH:SMALL", "60", bar_index, calc_bars_count=3)
    if on:
        small_5 = request.security("EXCH:SMALL", "60", bar_index, calc_bars_count=5)
    if on:
        big_5 = request.security("EXCH:BIG", "60", bar_index, calc_bars_count=5)
    if on:
        big_3 = request.security("EXCH:BIG", "60", bar_index, calc_bars_count=3)
    if on:
        counted_3 = request.security("EXCH:COUNTED", "60", bar_index, calc_bars_count=3)
    if on:
        counted_all = request.security("EXCH:COUNTED", "60", bar_index)
    if on:
        whole_all = request.security("EXCH:WHOLE", "60", bar_index)
    if on:
        whole_3 = request.security("EXCH:WHOLE", "60", bar_index, calc_bars_count=3)
    if on:
        first_3 = request.security("EXCH:FIRST", "60", bar_index, calc_bars_count=3)
    if close > 0:
        later_5 = request.security("EXCH:FIRST", "60", bar_index, calc_bars_count=5)
    plot(beside_3, "beside_3")
    plot(beside_5, "beside_5")
    plot(unrun_3, "unrun_3")
    plot(unrun_5, "unrun_5")
    plot(small_3, "small_3")
    plot(small_5, "small_5")
    plot(big_5, "big_5")
    plot(big_3, "big_3")
    plot(counted_3, "counted_3")
    plot(counted_all, "counted_all")
    plot(whole_all, "whole_all")
    plot(whole_3, "whole_3")
    plot(first_3, "first_3")
    plot(later_5, "later_5")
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


def __test_dynamic_calls_read_the_window_the_feed_already_has__(runner, log):
    """A call behind input ifs only reads its feed's window and widens nothing.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-09, two
    ``request.security(syminfo.tickerid, "240", bar_index, ...)`` calls, TV probes
    W1..W11): a static call (unguarded or behind a series ``if``) registers its request
    before the first bar and the feed covers the widest static request; a dynamic call
    (behind input ``if``s only) registers nothing. It reads the feed as the static
    requests made it (W2: static 42, dynamic 500 that runs: both the last 42; W1: the
    dynamic 500 never runs: 42; W9: dynamic 42 first, static 500 later: both 500), and
    when no static call names the feed, the first dynamic call that runs creates it with
    its own request (W3: 42 then 500, both 42; W6: 500 then 42, both 500; W7: 42 then none,
    both 42; W8: none then 42, both all). Here the counts are 3 and 5 on "60" feeds of
    15 bars.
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
    names = ("BESIDE", "UNRUN", "SMALL", "BIG", "COUNTED", "WHOLE", "FIRST")
    with tempfile.TemporaryDirectory() as td:
        feeds = {f"EXCH:{name}:60": __test_helper_write_feed(Path(td), "60", 60, 15, "EXCH", name)
                 for name in names}
        r = runner(chart, syminfo_override={"period": "30"}, last_bar_index=len(chart) - 1,
                   last_bar_time=chart[-1].timestamp, security_data=feeds)
        rows = [dict(pv) for _candle, pv in r.run_iter()]

    def values(name):
        return [None if na(row[name]) else row[name] for row in rows]

    # The last 3 hours (12:00 .. 14:00) and the last 5 (10:00 .. 14:00), each confirmed
    # on the chart bar after it opens; all 15 hours from 00:00
    last_3 = [None] * 25 + [float((i - 25) // 2) for i in range(25, 30)]
    last_5 = [None] * 21 + [float((i - 21) // 2) for i in range(21, 30)]
    every = [None] + [float((i - 1) // 2) for i in range(1, 30)]
    assert values("bi") == [float(i) for i in range(30)]
    assert values("beside_3") == last_3
    assert values("beside_5") == last_3
    assert values("unrun_3") == last_3
    assert values("unrun_5") == [None] * 30
    assert values("small_3") == last_3
    assert values("small_5") == last_3
    assert values("big_5") == last_5
    assert values("big_3") == last_5
    assert values("counted_3") == last_3
    assert values("counted_all") == last_3
    assert values("whole_all") == every
    assert values("whole_3") == every
    assert values("first_3") == last_5
    assert values("later_5") == last_5
    log.info("every dynamic call read the window its feed's static or first dynamic call made")

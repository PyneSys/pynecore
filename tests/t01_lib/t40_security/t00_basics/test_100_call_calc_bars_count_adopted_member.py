"""
@pyne

A stable group member started before its own signal keeps the group's count
"""
from pynecore.lib import bar_index, close, plot, request, script


@script.indicator(title="Call Calc Bars Count Adopted Member", shorttitle="CCBCAM")
def main():
    def late():
        return request.security("EXCH:SYM", "60", close, calc_bars_count=3)

    seed = request.security("EXCH:SYM", "60", bar_index, calc_bars_count=3)
    member = 0.0
    if bar_index >= 28:
        member = late()
    plot(seed, "seed_bi")
    plot(member, "member_close")


# Every timestamp here is Unix MILLISECONDS; the chart is 30 bars of 30 minutes
# from 2025-01-01 00:00 UTC (00:00 .. 14:30).
__test_helper_ts0 = 1_735_689_600_000
__test_helper_minute = 60_000


def __test_helper_write_feed(tmp_dir, period, minutes, count):
    """Write a 24/7 UTC ``EXCH:SYM`` feed of ``count`` rising bars of ``minutes`` from ts0."""
    from datetime import time
    from pynecore.core.ohlcv import OHLCVWriter
    from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession
    from pynecore.types.ohlcv import OHLCV

    path = tmp_dir / f"EXCH_SYM_{period}.ohlcv"
    with OHLCVWriter(path, period) as w:
        for i in range(count):
            c = 100.0 + i
            w.write(OHLCV(timestamp=__test_helper_ts0 + i * minutes * __test_helper_minute,
                          open=c, high=c, low=c, close=c, volume=1.0))
    SymInfo(
        prefix="EXCH", description="Call Window Symbol", ticker="SYM",
        currency="USD", period=period, type="crypto",
        mintick=0.01, pricescale=100, minmove=1, pointvalue=1, mincontract=0.0001,
        timezone="UTC", volumetype="base", taker_fee=0.1, maker_fee=0.1,
        opening_hours=[SymInfoInterval(day=i, start=time(0, 0), end=time(23, 59, 59))
                       for i in range(7)],
        session_starts=[SymInfoSession(day=i, time=time(0, 0)) for i in range(7)],
        session_ends=[SymInfoSession(day=i, time=time(23, 59, 59)) for i in range(7)],
    ).save_toml(path.with_suffix(".toml"))
    return str(path)


def __test_an_adopted_member_keeps_the_seed_count__(runner, log):
    """A member adopted into its stable group before it signals reads the group's count.

    Both calls ask for the last 3 "60" bars of the same feed, and the two count
    expressions are part of the stable group key, so they are equal. The member's
    signal stands in a helper called only from bar 28 on, so the chart adopts it
    from the seed at the seed's first read, before the member has ever signalled.
    Every call on the feed is counted and nothing limits the script, so both keep
    the last 3 hourly bars (12:00 .. 14:00): the seed's ``bar_index`` counts
    0 .. 2 from 12:00.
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
        r = runner(chart, syminfo_override={"period": "30"}, last_bar_index=len(chart) - 1,
                   last_bar_time=chart[-1].timestamp, security_data={"EXCH:SYM:60": hourly})
        rows = [dict(pv) for _candle, pv in r.run_iter()]

    def values(name):
        return [None if na(row[name]) else row[name] for row in rows]

    assert values("seed_bi") == [None] * 25 + [0.0, 0.0, 1.0, 1.0, 2.0]
    assert values("member_close") == [0.0] * 28 + [113.0, 114.0]
    log.info("the seed and the adopted member both keep the last 3 hourly bars")

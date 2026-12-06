"""
@pyne

``lookahead_on`` open of the developing period
"""
from pynecore.lib import barmerge, close, open, plot, request, script, syminfo
from pynecore.types import Series


@script.indicator(title="Lookahead On Developing Open", shorttitle="LODO")
def main():
    # The containing day's open under ``lookahead_on``, next to its close, which
    # stays the day as built so far (no lookahead)
    day_open: Series[float] = request.security(
        syminfo.tickerid, "D", open, lookahead=barmerge.lookahead_on)
    day_close: Series[float] = request.security(
        syminfo.tickerid, "D", close, lookahead=barmerge.lookahead_on)
    plot(day_open, "day_open")
    plot(day_close, "day_close")


# Dense hourly 24/7 feed on the day grid, ``open = close = (day + 1) * 1000 + hour``,
# so a day's open (its h00 bar) differs from every later hour of the day. Every
# timestamp here is Unix MILLISECONDS.
__test_helper_T0 = 1_735_689_600_000  # 2025-01-01T00:00:00 UTC, aligned to the day grid
__test_helper_HOUR = 3_600_000
__test_helper_N_DAYS = 4
# The chart starts at day 0 h06, inside the first day, and misses day 2 h00-h02
__test_helper_CHART_START_HOUR = 6
__test_helper_GAP_DAY = 2
__test_helper_GAP_HOURS = 3


def __test_helper_price(day, hour):
    return float((day + 1) * 1000 + hour)


def __test_helper_feed_bars():
    from pynecore.types.ohlcv import OHLCV
    out = []
    for day in range(__test_helper_N_DAYS):
        for hour in range(24):
            p = __test_helper_price(day, hour)
            out.append(OHLCV(timestamp=__test_helper_T0 + (day * 24 + hour) * __test_helper_HOUR,
                             open=p, high=p, low=p, close=p, volume=1.0))
    return out


def __test_helper_chart_bars():
    out = []
    for bar in __test_helper_feed_bars():
        hours = (bar.timestamp - __test_helper_T0) // __test_helper_HOUR
        day, hour = divmod(hours, 24)
        if day == 0 and hour < __test_helper_CHART_START_HOUR:
            continue
        if day == __test_helper_GAP_DAY and hour < __test_helper_GAP_HOURS:
            continue
        out.append(bar)
    return out


def __test_helper_write_feed(tmp_dir):
    from datetime import time
    from pynecore.core.ohlcv import OHLCVWriter
    from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession

    path = tmp_dir / "FEED.ohlcv"
    with OHLCVWriter(path, "60") as w:
        for bar in __test_helper_feed_bars():
            w.write(bar)
    SymInfo(
        prefix="EXCH", description="Lookahead developing open", ticker="LODO",
        currency="USD", period="60", type="crypto",
        mintick=0.01, pricescale=100, minmove=1, pointvalue=1, mincontract=0.0001,
        timezone="UTC", volumetype="base",
        opening_hours=[SymInfoInterval(day=i, start=time(0, 0), end=time(23, 59, 59))
                       for i in range(7)],
        session_starts=[SymInfoSession(day=i, time=time(0, 0)) for i in range(7)],
        session_ends=[SymInfoSession(day=i, time=time(23, 59, 59)) for i in range(7)],
    ).save_toml(path.with_suffix(".toml"))
    return str(path)


def __test_lookahead_on_developing_open_is_the_feed_open__(runner, log):
    """The developing period's ``open`` under ``lookahead_on`` is the feed bar's open.

    A period's open is its first tick: past data from the period start on, so
    reading it is no lookahead. Where the chart's fold misses the period's head
    -- the chart starts inside the period, or chart bars are missing at its start
    -- the fold's first price is a later one; the feed's bar still carries the
    real open, and TradingView shows that one (measured, Wild "Daily Weekly
    Monthly Yearly Opens": a weekly open on a chart starting on a Wednesday is
    the Monday open, 33727/33727 bars). The close stays the day as built so far.
    """
    import sys
    import tempfile
    from pathlib import Path

    sys.modules.pop(Path(__file__).stem, None)

    rows = {}
    with tempfile.TemporaryDirectory() as td:
        feed = __test_helper_write_feed(Path(td))
        r = runner(__test_helper_chart_bars(), syminfo_override={"period": "60"},
                   security_data={"D": feed})
        for candle, pv in r.run_iter():
            hours = (candle.timestamp - __test_helper_T0) // __test_helper_HOUR
            rows[divmod(hours, 24)] = (pv.get("day_open"), pv.get("day_close"))

    assert rows, "the script produced no bars"
    for (day, hour), (day_open, day_close) in sorted(rows.items()):
        assert day_open == __test_helper_price(day, 0), \
            f"day {day} h{hour}: open={day_open} != feed open {__test_helper_price(day, 0)}"
        assert day_close == __test_helper_price(day, hour), \
            f"day {day} h{hour}: close={day_close} != developing close"
    log.info("developing open = feed open on %d bars", len(rows))

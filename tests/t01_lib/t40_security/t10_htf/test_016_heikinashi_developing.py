"""
@pyne

Heikin Ashi state on a developing higher-timeframe bar
"""
from pynecore.lib import (barmerge, close, high, low, open, plot, request, script, syminfo, ta,
                          ticker)
from pynecore.types import Series


@script.indicator(title="Heikin Ashi Developing Daily Bar", shorttitle="HADD")
def main():
    ha = ticker.heikinashi(syminfo.tickerid)
    # Past data only: the developing day's Heikin Ashi open is fixed by the
    # previous day, ``close[1]`` is the previous day, and the EMA reads opens only
    ha_open_on: Series[float] = request.security(ha, "D", open, lookahead=barmerge.lookahead_on)
    ha_close_prev_on: Series[float] = request.security(ha, "D", close[1],
                                                       lookahead=barmerge.lookahead_on)
    ha_open_ema_on: Series[float] = request.security(ha, "D", ta.ema(open, 5),
                                                     lookahead=barmerge.lookahead_on)
    # The rest of the day: TradingView shows the completed day on every chart bar
    ha_high_on: Series[float] = request.security(ha, "D", high, lookahead=barmerge.lookahead_on)
    ha_low_on: Series[float] = request.security(ha, "D", low, lookahead=barmerge.lookahead_on)
    ha_close_on: Series[float] = request.security(ha, "D", close, lookahead=barmerge.lookahead_on)
    # Without lookahead: the last closed day
    ha_open_off: Series[float] = request.security(ha, "D", open)
    ha_close_off: Series[float] = request.security(ha, "D", close)
    plot(ha_open_on, "haOpenOn")
    plot(ha_close_prev_on, "haClosePrevOn")
    plot(ha_open_ema_on, "haOpenEmaOn")
    plot(ha_high_on, "haHighOn")
    plot(ha_low_on, "haLowOn")
    plot(ha_close_on, "haCloseOn")
    plot(ha_open_off, "haOpenOff")
    plot(ha_close_off, "haCloseOff")


# Plots that read past data only: bit-identical to TradingView on every chart bar.
__test_helper_PAST_PLOTS = ("haOpenOn", "haClosePrevOn", "haOpenEmaOn", "haOpenOff", "haCloseOff")
# Plots that would read the rest of the day under ``lookahead_on``.
__test_helper_PEEK_PLOTS = ("haHighOn", "haLowOn", "haCloseOn")
__test_helper_CHART_BARS = 360
__test_helper_DAYS = 60


def __test_heikinashi_developing_day_matches_tradingview__(csv_reader, runner, log):
    """A developing daily Heikin Ashi bar under lookahead_on matches TradingView's past data.

    The probe ran on TradingView, CAPITALCOM:EURUSD @ 240 with a ``"D"`` Heikin Ashi
    context; the fixture holds its last 360 chart bars (60 days, six chart bars each)
    and the 160 daily feed bars ending with them, read from the same run. The context
    runs every chart bar of a day as a developing bar of the same period, so it must
    roll the Heikin Ashi recurrence back to the previous day's close before each
    re-run and commit only the day's close as the next seed. A missing rollback or a
    commit in the wrong order moves the day's open off the previous day's values from
    the second chart bar on.

    The values that read only past data match TradingView bit for bit on every bar.
    TradingView's high, low and close of the day under ``lookahead_on`` are the
    completed day on every chart bar, which is future data. PyneCore does not
    reproduce lookahead: it shows the day as built so far, which equals TradingView
    on the day's closing chart bar.
    """
    from bisect import bisect_right
    from pathlib import Path
    from pynecore.core.ohlcv import OHLCVReader

    data_dir = Path(__file__).parent / "data"
    feed = data_dir / "test_016_heikinashi_developing_D"
    with OHLCVReader(feed.with_suffix(".ohlcv")) as reader:
        days = list(reader)
    day_opens_ms = [bar.timestamp for bar in days]

    rows = []
    with csv_reader("test_016_heikinashi_developing.csv", subdir="data") as cr:
        r = runner(cr, {"period": "240"}, syminfo_path=feed.with_suffix(".toml"),
                   security_data={"CAPITALCOM:EURUSD:D": str(feed)})
        for candle, pv in r.run_iter():
            day = days[bisect_right(day_opens_ms, candle.timestamp) - 1]
            rows.append((candle, pv, day))

    assert len(rows) == __test_helper_CHART_BARS, f"ran {len(rows)} chart bars"

    bad = []
    day_high = day_low = 0.0
    closing_bars = peek_differs = 0
    for i, (candle, pv, day) in enumerate(rows):
        tv = candle.extra_fields
        for name in __test_helper_PAST_PLOTS:
            if pv.get(name) != tv[name]:
                bad.append(f"bar {i} {name}: tv={tv[name]!r} pyne={pv.get(name)!r}")

        # The day as built so far: its feed open, the chart bars' extremes, the
        # current close, and the day's Heikin Ashi open (checked above)
        first_of_day = i == 0 or rows[i - 1][2] is not day
        day_high = candle.high if first_of_day else max(day_high, candle.high)
        day_low = candle.low if first_of_day else min(day_low, candle.low)
        ha_open = tv["haOpenOn"]
        ha_close = (day.open + day_high + day_low + candle.close) / 4.0
        built = {"haHighOn": max(day_high, ha_open, ha_close),
                 "haLowOn": min(day_low, ha_open, ha_close),
                 "haCloseOn": ha_close}
        closes_day = i == len(rows) - 1 or rows[i + 1][2] is not day
        closing_bars += closes_day
        for name in __test_helper_PEEK_PLOTS:
            if pv.get(name) != built[name]:
                bad.append(f"bar {i} {name}: built so far={built[name]!r} "
                           f"pyne={pv.get(name)!r}")
            if closes_day and pv.get(name) != tv[name]:
                bad.append(f"bar {i} {name} closes the day: tv={tv[name]!r} "
                           f"pyne={pv.get(name)!r}")
            peek_differs += built[name] != tv[name]

    if bad:
        raise AssertionError(f"{len(bad)} mismatches: " + "; ".join(bad[:8]))
    assert closing_bars == __test_helper_DAYS, f"{closing_bars} closed days"
    # Without bars where TradingView's peek differs from the day so far, the
    # rollback of the high, low and close would go unchecked
    assert peek_differs > 500, f"only {peek_differs} peek values differ from the day so far"
    log.info("Heikin Ashi developing day matches TradingView on %d bars", len(rows))

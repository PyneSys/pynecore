"""
@pyne

``lookahead_on`` weeks and months whose first scheduled day is a holiday
"""
import pytest

from pynecore.lib import barmerge, close, plot, request, script, syminfo, time
from pynecore.types import Series


@script.indicator(title="Lookahead On Holiday Opened Period", shorttitle="LOHP")
def main():
    src: Series[float] = close
    m0 = request.security(syminfo.tickerid, "M", time, lookahead=barmerge.lookahead_on)
    m1 = request.security(syminfo.tickerid, "M", src[1], lookahead=barmerge.lookahead_on)
    m2 = request.security(syminfo.tickerid, "M", src[2], lookahead=barmerge.lookahead_on)
    w0 = request.security(syminfo.tickerid, "W", time, lookahead=barmerge.lookahead_on)
    w1 = request.security(syminfo.tickerid, "W", src[1], lookahead=barmerge.lookahead_on)
    w2 = request.security(syminfo.tickerid, "W", src[2], lookahead=barmerge.lookahead_on)
    plot(m0, "m0")
    plot(m1, "m1")
    plot(m2, "m2")
    plot(w0, "w0")
    plot(w1, "w1")
    plot(w2, "w2")


# A US stock on a 30-minute chart, 2024-07-01 .. 2024-10-11, whose first day opens both
# a month and a week. Labor Day, September 2, is the first weekday of its month and the
# Monday of its week, so the September bar and that week's bar open on September 3.
__test_helper_holidays = ("2024-07-04", "2024-09-02")
__test_helper_half_hour = 1_800_000


def __test_helper_symbol(tf):
    """The symbol info of a US stock traded 09:30-16:00 New York time.

    :param tf: The feed's timeframe.
    :return: The :class:`~pynecore.core.syminfo.SymInfo`.
    """
    from datetime import time as dtime
    from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession

    return SymInfo(
        prefix="PYTEST", description="Holiday Opened Period", ticker="TEST",
        currency="USD", period=tf, type="stock",
        mintick=0.01, pricescale=100, minmove=1, pointvalue=1, mincontract=1,
        timezone="America/New_York", volumetype="base",
        opening_hours=[SymInfoInterval(day=i, start=dtime(9, 30), end=dtime(16, 0))
                       for i in range(5)],
        session_starts=[SymInfoSession(day=i, time=dtime(9, 30)) for i in range(5)],
        session_ends=[SymInfoSession(day=i, time=dtime(16, 0)) for i in range(5)],
    )


def __test_helper_chart():
    """The chart's bars, with the trading date of each.

    :return: List of ``(date, OHLCV)``; the n-th bar closes at ``100 + n``.
    """
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    from pynecore.types.ohlcv import OHLCV

    day = datetime(2024, 7, 1, 9, 30, tzinfo=ZoneInfo("America/New_York"))
    bars = []
    while (day.month, day.day) <= (10, 11):
        if day.weekday() < 5 and day.date().isoformat() not in __test_helper_holidays:
            first = int(day.timestamp() * 1000)
            for i in range(13):
                price = 100.0 + len(bars)
                bars.append((day.date(), OHLCV(
                    timestamp=first + i * __test_helper_half_hour, open=price, high=price,
                    low=price, close=price, volume=1.0)))
        day += timedelta(days=1)
    return bars


def __test_helper_periods(bars, tf):
    """Group the chart into the feed's periods.

    The feed closes a quarter above the chart's last bar, as an exchange's official
    close differs from its last 30-minute close.

    :param bars: The chart, from ``__test_helper_chart``.
    :param tf: ``"M"`` or ``"W"``.
    :return: ``(feed bars, period index of each chart bar)``.
    """
    from pynecore.types.ohlcv import OHLCV

    feed, index, last_key = [], [], None
    for date, bar in bars:
        key = (date.year, date.month) if tf == "M" else tuple(date.isocalendar())[:2]
        if key != last_key:
            feed.append([bar.timestamp, bar.open, bar.close])
            last_key = key
        feed[-1][2] = bar.close
        index.append(len(feed) - 1)
    return [OHLCV(timestamp=ts, open=first, high=last + 0.25, low=first, close=last + 0.25,
                  volume=1.0) for ts, first, last in feed], index


def __test_helper_check(runner, batched, monkeypatch=None):
    """Every chart bar reads its period's open and the feed's two previous closes.

    :param runner: The ``runner`` fixture.
    :param batched: Hand the runner a chart bar window, which arms the historical
        developing batch.
    :param monkeypatch: The ``monkeypatch`` fixture to run with
        ``PYNE_ALLOW_LOOKAHEAD`` on, or ``None`` to run without it.
    """
    import sys
    import tempfile
    from pathlib import Path

    from pynecore.core.ohlcv import ChartBarWindow, OHLCVWriter
    from pynecore.types.na import NA

    if monkeypatch is not None:
        from pynecore.core import script_runner, security
        monkeypatch.setattr(security, "ALLOW_LOOKAHEAD", True)
        monkeypatch.setattr(script_runner, "ALLOW_LOOKAHEAD", True)
    sys.modules.pop(Path(__file__).stem, None)
    chart = __test_helper_chart()
    bars = [bar for _, bar in chart]
    periods = {tf: __test_helper_periods(chart, tf) for tf in ("M", "W")}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        feeds = {}
        for tf, (feed, _) in periods.items():
            path = tmp / f"LOHP{tf}.ohlcv"
            with OHLCVWriter(path, f"1{tf}") as w:
                for bar in feed:
                    w.write(bar)
            __test_helper_symbol(tf).save_toml(path.with_suffix(".toml"))
            feeds[tf] = str(path)
        chart_symbol = tmp / "chart30.toml"
        __test_helper_symbol("30").save_toml(chart_symbol)
        kwargs = {"syminfo_path": chart_symbol, "security_data": feeds}
        source = bars
        if batched:
            path = tmp / "chart30.ohlcv"
            with OHLCVWriter(path, "30") as w:
                for bar in bars:
                    w.write(bar)
            window = ChartBarWindow(path, bars[0].timestamp, bars[-1].timestamp)
            kwargs.update(last_bar_index=len(bars) - 1, last_bar_time=bars[-1].timestamp,
                          chart_bar_window=window)
            source = window.bars()
        r = runner(source, **kwargs)
        rows = [dict(pv) for _, pv in r.run_iter()]

    assert len(rows) == len(bars)
    for n, row in enumerate(rows):
        for tf, (feed, index) in periods.items():
            p, name = index[n], tf.lower()
            want = [float(feed[p].timestamp)]
            want += [feed[p - k].close if p >= k else None for k in (1, 2)]
            got = [None if isinstance(v, NA) or v != v else v
                   for v in (row[f"{name}{k}"] for k in range(3))]
            assert got == want, f"{chart[n][0]} bar {n}, {tf}: got {got}, expected {want}"


def __test_lookahead_on_holiday_opened_period__(runner, log):
    """A period opened by a holiday is stamped and closed by the feed's own bar.

    The scheduled start of September 2024 is Labor Day, a day without a bar. A step
    stamped with it found no feed bar: the month closed with the chart's last close
    instead of the official one, and the feed's September bar was read in as an extra
    month. MEASURED on "CM_Pivot Points_M-W-D-4H-1H_Filtered" (NASDAQ:AAPL 30), whose
    monthly pivots are bit-exact against TradingView on all 22787 bars.
    """
    __test_helper_check(runner, batched=False)


def __test_lookahead_on_holiday_opened_period_batched__(runner, log):
    """The developing batch takes a holiday-opened period from the feed too."""
    __test_helper_check(runner, batched=True)


@pytest.mark.python_only("PYNE_ALLOW_LOOKAHEAD is a PyneCore measurement mode")
def __test_allow_lookahead_holiday_opened_period__(runner, monkeypatch, log):
    """``PYNE_ALLOW_LOOKAHEAD`` enters a holiday-opened period on its first chart bar.

    The scheduled start lies before the feed's bar, so the measurement mode stayed on
    the previous period for the whole month.
    """
    __test_helper_check(runner, batched=False, monkeypatch=monkeypatch)

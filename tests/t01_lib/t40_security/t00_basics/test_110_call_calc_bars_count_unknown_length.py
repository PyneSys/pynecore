"""
@pyne

A run of unknown length keeps every counted context's whole feed
"""
import pytest
from pynecore.lib import bar_index, close, na, plot, request, script


@script.indicator(title="Call Calc Bars Count Unknown Length", shorttitle="CCBCUL",
                  calc_bars_count=10)
def main():
    early: float = na(float)
    late: float = na(float)
    if close > 0:
        early = request.security("EXCH:SYM", "60", bar_index, calc_bars_count=3)
    if bar_index > 20:
        late = request.security("EXCH:SYM", "60", bar_index, calc_bars_count=5)
    plot(early, "early")
    plot(late, "late")
    plot(bar_index, "bi")


# Every timestamp here is Unix MILLISECONDS; the chart is 30 bars of 30 minutes
# from 2025-01-01 00:00 UTC (00:00 .. 14:30), the feed 15 bars of an hour.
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
        prefix="EXCH", description="Unknown Length Symbol", ticker="SYM",
        currency="USD", period="60", type="crypto",
        mintick=0.01, pricescale=100, minmove=1, pointvalue=1, mincontract=0.0001,
        timezone="UTC", volumetype="base",
        opening_hours=[SymInfoInterval(day=i, start=time(0, 0), end=time(23, 59, 59))
                       for i in range(7)],
        session_starts=[SymInfoSession(day=i, time=time(0, 0)) for i in range(7)],
        session_ends=[SymInfoSession(day=i, time=time(23, 59, 59)) for i in range(7)],
    ).save_toml(path.with_suffix(".toml"))
    return str(path)


@pytest.mark.python_only("runs the CPython engine without a known last bar index")
def __test_no_feed_window_without_a_known_chart_length__(runner, log, monkeypatch, tmp_path):
    """Without a ``last_bar_index`` the counts cut no feed, as the chart runs every bar.

    A count reaches back from the chart's last bar, so it can only be placed when the
    run knows that bar before it starts; the probe that learns the calls' requests runs
    only then. Before, a run with ``last_bar_time`` but no ``last_bar_index`` calculated
    every chart bar while each counted context was still cut to the declared window,
    from whichever call was prepared first: both calls read only the feed's last 5 bars.
    """
    from pynecore.lib import na as is_na
    from pynecore.types.ohlcv import OHLCV

    monkeypatch.setenv('PYNE_SAVE_SCRIPT_TOML', '0')
    chart = [OHLCV(timestamp=__test_helper_ts0 + i * 30 * __test_helper_minute,
                   open=100.0, high=100.0, low=100.0, close=100.0, volume=1.0)
             for i in range(30)]
    r = runner(iter(chart), syminfo_override={"period": "30"}, last_bar_time=chart[-1].timestamp,
               security_data={"EXCH:SYM:60": __test_helper_write_feed(tmp_path)})
    rows = [dict(pv) for _candle, pv in r.run_iter()]

    def values(name):
        return [None if is_na(row[name]) else row[name] for row in rows]

    whole_feed = [None] + [float((i - 1) // 2) for i in range(1, 30)]
    assert values("bi") == [float(i) for i in range(30)]
    assert values("early") == whole_feed
    assert values("late") == [None] * 21 + whole_feed[21:]
    log.info("every chart bar ran and both contexts read the whole feed")

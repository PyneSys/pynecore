"""
@pyne

Under --timeframe calc_bars_count counts the aggregated chart's bars
"""
import pytest

from pynecore.lib import (
    bar_index, close, input, last_bar_index, na, plot, request, script, strategy, syminfo,
    timeframe
)


@script.strategy(title="Call Calc Bars Count Aggregated Chart", shorttitle="CCBCAC",
                 use_bar_magnifier=True)
def main(tf=input.timeframe("60", "tf"), limit=input.int(0, "limit")):
    early: float = na(float)
    late: float = na(float)
    if close > 0:
        early = request.security("EXCH:SYM", "60", bar_index, calc_bars_count=3)
    if bar_index > 20:
        late = request.security("EXCH:SYM", tf, bar_index, calc_bars_count=5)
    same = request.security(syminfo.tickerid, timeframe.period, close, calc_bars_count=limit)
    if bar_index == 2:
        strategy.entry("L", strategy.long)
    plot(early, "early")
    plot(late, "late")
    plot(same, "same")
    plot(bar_index, "bi")
    plot(last_bar_index, "lbi")


# Every timestamp here is Unix MILLISECONDS; the chart is 30 bars of 30 minutes from
# 2025-01-01 00:00 UTC (00:00 .. 14:30), aggregated from 60 bars of 15 minutes.
__test_helper_ts0 = 1_735_689_600_000
__test_helper_minute = 60_000


def __test_helper_write_feed(path, period, minutes, count):
    """Write a 24/7 UTC feed of ``count`` rising bars of ``minutes`` from ts0 to ``path``."""
    from datetime import time
    from pynecore.core.ohlcv import OHLCVWriter
    from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession
    from pynecore.types.ohlcv import OHLCV

    with OHLCVWriter(path, period) as w:
        for i in range(count):
            c = 100.0 + i
            w.write(OHLCV(timestamp=__test_helper_ts0 + i * minutes * __test_helper_minute,
                          open=c, high=c, low=c, close=c, volume=1.0))
    SymInfo(
        prefix="EXCH", description="Aggregated Chart Symbol", ticker="SYM",
        currency="USD", period=period, type="crypto",
        mintick=0.01, pricescale=100, minmove=1, pointvalue=1, mincontract=0.0001,
        timezone="UTC", volumetype="base",
        opening_hours=[SymInfoInterval(day=i, start=time(0, 0), end=time(23, 59, 59))
                       for i in range(7)],
        session_starts=[SymInfoSession(day=i, time=time(0, 0)) for i in range(7)],
        session_ends=[SymInfoSession(day=i, time=time(23, 59, 59)) for i in range(7)],
    ).save_toml(path.with_suffix(".toml"))
    return str(path)


@pytest.mark.parametrize("use_bar_magnifier", [
    pytest.param(False, id="aggregated"),
    pytest.param(True, id="bar_magnifier"),
])
def __test_counts_reach_back_over_aggregated_chart_bars__(runner, log, monkeypatch, tmp_path,
                                                         use_bar_magnifier):
    """Feed windows and the script window are placed on the 30-minute bars ``-tf`` builds.

    ``--timeframe 30`` on a 15-minute feed runs the script on aggregated bars, with or
    without the bar magnifier. Before, the probe of the calls' requests was skipped
    there while their counts still cut the feeds, so the call prepared first kept its
    own window (3 hourly bars instead of the 5 the later call asks for); the chart's
    ``last_bar_index`` was the 15-minute feed's (59), and a count limiting the script
    reached back over 15-minute bars from there, leaving no bar to calculate.
    """
    from pynecore.core.ohlcv import ChartBarWindow
    from pynecore.lib import na as is_na

    monkeypatch.setenv('PYNE_SAVE_SCRIPT_TOML', '0')
    chart_path = __test_helper_write_feed(tmp_path / "CHART_15.ohlcv", "15", 15, 60)
    hourly = __test_helper_write_feed(tmp_path / "EXCH_SYM_60.ohlcv", "60", 60, 15)
    last_sub = __test_helper_ts0 + 59 * 15 * __test_helper_minute

    def run(inputs):
        window = ChartBarWindow(chart_path, __test_helper_ts0, last_sub)
        r = runner(iter([]), syminfo_override={"period": "30"}, last_bar_index=59,
                   last_bar_time=last_sub, magnifier_iter=window.bars(),
                   magnifier_source_tf="15", chart_bar_window=window, inputs=inputs,
                   settings={"use_bar_magnifier": use_bar_magnifier},
                   security_data={"EXCH:SYM:60": hourly})
        return [dict(pv) for _candle, pv, _trades in r.run_iter()]

    def values(rows, name):
        return [None if is_na(row[name]) else row[name] for row in rows]

    rows = run(None)
    last_5 = [None] * 21 + [float((i - 21) // 2) for i in range(21, 30)]
    assert values(rows, "early") == last_5
    assert values(rows, "late") == last_5
    assert values(rows, "bi") == [float(i) for i in range(30)]
    assert values(rows, "lbi") == [29.0] * 30

    limited = run({"limit": 4})
    assert values(limited, "bi") == [0.0, 1.0, 2.0, 3.0]
    assert values(limited, "lbi") == [3.0] * 4
    assert values(limited, "same") == [153.0, 155.0, 157.0, 159.0]
    log.info("windows counted in aggregated bars, the probe ran under --timeframe")

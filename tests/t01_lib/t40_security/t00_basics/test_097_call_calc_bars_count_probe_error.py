"""
@pyne

A bar outside a call's calc_bars_count window that raises limits the script all the same
"""
import pytest

from pynecore.errorcodes import ScriptRuntimeError
from pynecore.lib import bar_index, close, log, plot, request, runtime, script, syminfo, timeframe


@script.indicator(title="Call Calc Bars Count Probe Error", shorttitle="CCBCPE")
def main():
    log.info("bar {0}", bar_index)
    if close < 50.0:
        runtime.error("low close")
    same = request.security(syminfo.tickerid, timeframe.period, close, calc_bars_count=10)
    other = request.security("EXCH:SYM", "60", bar_index)
    if close > 1000.0:
        runtime.error("high close")
    plot(bar_index, "bi")
    plot(same, "same")
    plot(other, "other")


# Every timestamp here is Unix MILLISECONDS; the chart is hourly from 2025-01-01 00:00 UTC.
__test_helper_ts0 = 1_735_689_600_000
__test_helper_hour = 3_600_000


def __test_helper_write_feed(tmp_dir, count):
    """Write a 24/7 UTC ``EXCH:SYM`` hourly feed of ``count`` bars from ts0."""
    from datetime import time
    from pynecore.core.ohlcv import OHLCVWriter
    from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession
    from pynecore.types.ohlcv import OHLCV

    path = tmp_dir / "EXCH_SYM_60.ohlcv"
    with OHLCVWriter(path, "60") as w:
        for i in range(count):
            w.write(OHLCV(timestamp=__test_helper_ts0 + i * __test_helper_hour,
                          open=500.0, high=500.0, low=500.0, close=500.0, volume=1.0))
    SymInfo(
        prefix="EXCH", description="Probe Error Symbol", ticker="SYM",
        currency="USD", period="60", type="crypto",
        mintick=0.01, pricescale=100, minmove=1, pointvalue=1, mincontract=0.0001,
        timezone="UTC", volumetype="base", taker_fee=0.1, maker_fee=0.1,
        opening_hours=[SymInfoInterval(day=i, start=time(0, 0), end=time(23, 59, 59))
                       for i in range(7)],
        session_starts=[SymInfoSession(day=i, time=time(0, 0)) for i in range(7)],
        session_ends=[SymInfoSession(day=i, time=time(23, 59, 59)) for i in range(7)],
    ).save_toml(path.with_suffix(".toml"))
    return str(path)


def __test_helper_run(runner, monkeypatch, tmp_path, closes, logged):
    """Run the script on ``closes``, collecting the lines it logs into ``logged``.

    PyneCore hands the logger the format and its arguments, a compiled backend the
    formatted line, so the line is collected formatted, as ``PineLogFormatter`` does.
    """
    from pynecore.lib import log as pine_log, string as pine_string
    from pynecore.types.ohlcv import OHLCV

    monkeypatch.setenv('PYNE_SAVE_SCRIPT_TOML', '0')
    monkeypatch.setattr(pine_log.logger, 'info', lambda fmt, *args: logged.append(
        pine_string.format(fmt, *args) if args else fmt))
    bars = [OHLCV(timestamp=__test_helper_ts0 + i * __test_helper_hour,
                  open=c, high=c + 1.0, low=c - 1.0, close=c, volume=1.0)
            for i, c in enumerate(closes)]
    other = __test_helper_write_feed(tmp_path, len(bars))
    rows = []
    r = runner(bars, syminfo_override={"period": "60"}, last_bar_index=len(bars) - 1,
               last_bar_time=bars[-1].timestamp, security_data={"EXCH:SYM:60": other})
    for candle, plots in r.run_iter():
        rows.append((candle.timestamp, dict(plots)))
    return bars, rows


def __test_error_before_the_call_outside_the_window__(runner, log, monkeypatch, tmp_path):
    """Early bars raising before the call still leave the script limited to the last 10 bars.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-08): with
    ``calc_bars_count = 42`` and ``runtime.error`` on every bar older than 30 days, the
    study is 42 bars long and raises nothing, the error standing before the call or after
    it. The first bar raises before its call signals, so only the probe of the last bar
    can tell the count; that probe calculates one bar, and the other feed's context of
    the real run must still hold the whole window, not the probe's one-bar cut.
    """
    logged: list[str] = []
    bars, rows = __test_helper_run(runner, monkeypatch, tmp_path,
                                   [10.0 + i for i in range(20)] + [100.0 + i for i in range(10)],
                                   logged)
    window = bars[-10:]
    assert [ts for ts, _ in rows] == [bar.timestamp for bar in window]
    assert [row["bi"] for _, row in rows] == [float(i) for i in range(10)]
    assert [row["same"] for _, row in rows] == [bar.close for bar in window]
    assert [row["other"] for _, row in rows] == [float(i) for i in range(10)]
    assert logged == [f"bar {i}" for i in range(10)]
    log.info("ten bars calculated, the early bars' error never reached")


def __test_error_after_the_call_outside_the_window__(runner, log, monkeypatch, tmp_path):
    """Early bars raising after the call still leave the script limited to the last 10 bars."""
    logged: list[str] = []
    bars, rows = __test_helper_run(runner, monkeypatch, tmp_path,
                                   [2000.0 + i for i in range(20)] + [100.0 + i for i in range(10)],
                                   logged)
    window = bars[-10:]
    assert [ts for ts, _ in rows] == [bar.timestamp for bar in window]
    assert [row["bi"] for _, row in rows] == [float(i) for i in range(10)]
    assert [row["other"] for _, row in rows] == [float(i) for i in range(10)]
    assert logged == [f"bar {i}" for i in range(10)]
    log.info("ten bars calculated, the early bars' error never reached")


def __test_error_inside_the_window_is_the_real_runs__(runner, log, monkeypatch, tmp_path):
    """An error on the first calculated bar is raised by the real run, after that bar's log line."""
    logged: list[str] = []
    with pytest.raises(ScriptRuntimeError) as info:
        __test_helper_run(runner, monkeypatch, tmp_path, [2000.0 + i for i in range(30)], logged)
    assert "high close" in str(info.value)
    assert logged == ["bar 0"]
    log.info("raised by the real run on the first calculated bar: %s", info.value)

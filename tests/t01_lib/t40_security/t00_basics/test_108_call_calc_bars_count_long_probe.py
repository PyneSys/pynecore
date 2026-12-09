"""
@pyne

A probe that runs many bars leaves nothing behind
"""
import pytest

from pynecore.lib import (
    array, bar_index, close, input, label, last_bar_index, log, na, plot, request, runtime,
    script, strategy, syminfo, ta, timeframe
)
from pynecore.types import Persistent


@script.strategy(title="Call Calc Bars Count Long Probe", shorttitle="CCBCLP",
                 initial_capital=1000000, default_qty_type=strategy.fixed, default_qty_value=1)
def main(tf=input.timeframe("60", "tf"), fail_at=input.int(-1, "fail at")):
    count: Persistent[int] = 0
    count += 1
    log.info("bar {0}", bar_index)
    label.new(bar_index, close, "x")
    if bar_index == fail_at:
        runtime.error("probe bar")
    if bar_index == 0:
        strategy.entry("L", strategy.long)
    if bar_index == 5:
        strategy.close("L")
    same = request.security(syminfo.tickerid, timeframe.period, close, calc_bars_count=10)
    late: float = na(float)
    if bar_index > 20:
        late_tf = tf
        if close > 0:
            late_tf = late_tf + ""
        late = request.security("EXCH:SYM", late_tf, close, calc_bars_count=4)
    plot(bar_index, "bi")
    plot(last_bar_index, "lbi")
    plot(count, "count")
    plot(ta.sma(close, 3), "sma")
    plot(same, "same")
    plot(late, "late")
    plot(array.size(label.all), "labels")


# Every timestamp here is Unix MILLISECONDS; the chart is 30 rising hourly bars from
# 2025-01-01 00:00 UTC.
__test_helper_ts0 = 1_735_689_600_000
__test_helper_hour = 3_600_000


def __test_helper_bars():
    """Thirty rising hourly bars."""
    from pynecore.types.ohlcv import OHLCV
    return [OHLCV(timestamp=__test_helper_ts0 + i * __test_helper_hour,
                  open=100.0 + i, high=101.0 + i, low=99.0 + i, close=100.0 + i, volume=1.0)
            for i in range(30)]


def __test_helper_write_feed(tmp_dir):
    """Write a 24/7 UTC ``EXCH:SYM`` feed of 30 hourly bars from ts0."""
    from datetime import time
    from pynecore.core.ohlcv import OHLCVWriter
    from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession

    path = tmp_dir / "EXCH_SYM_60.ohlcv"
    with OHLCVWriter(path, "60") as w:
        for bar in __test_helper_bars():
            w.write(bar)
    SymInfo(
        prefix="EXCH", description="Long Probe Symbol", ticker="SYM",
        currency="USD", period="60", type="crypto",
        mintick=0.01, pricescale=100, minmove=1, pointvalue=1, mincontract=0.0001,
        timezone="UTC", volumetype="base",
        opening_hours=[SymInfoInterval(day=i, start=time(0, 0), end=time(23, 59, 59))
                       for i in range(7)],
        session_starts=[SymInfoSession(day=i, time=time(0, 0)) for i in range(7)],
        session_ends=[SymInfoSession(day=i, time=time(23, 59, 59)) for i in range(7)],
    ).save_toml(path.with_suffix(".toml"))
    return str(path)


def __test_helper_run(runner, monkeypatch, tmp_path, inputs=None):
    """Run the script on the thirty bars; return the bars, the rows, the trades, the log
    lines and the number of bars each probe ran."""
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.lib import log as pine_log

    monkeypatch.setenv('PYNE_SAVE_SCRIPT_TOML', '0')
    logged: list[str] = []
    monkeypatch.setattr(pine_log.logger, 'info', lambda fmt, *args: logged.append(fmt))
    probed: list[int] = []
    probe = ScriptRunner._probe_calc_bars

    def recording_probe(self):
        probe(self)
        probed.append(self.bar_index + 1)

    monkeypatch.setattr(ScriptRunner, '_probe_calc_bars', recording_probe)
    bars = __test_helper_bars()
    rows = []
    trades = []
    r = runner(bars, syminfo_override={"period": "60"}, last_bar_index=len(bars) - 1,
               last_bar_time=bars[-1].timestamp, inputs=inputs,
               security_data={"EXCH:SYM:60": __test_helper_write_feed(tmp_path)})
    for candle, plots, new_trades in r.run_iter():
        rows.append((candle.timestamp, dict(plots)))
        trades.extend(new_trades)
    return bars, rows, trades, logged, probed


@pytest.mark.python_only("spies on the CPython engine's calc_bars_count probe")
def __test_a_long_probe_leaks_nothing_into_the_run__(runner, log, monkeypatch, tmp_path):
    """Twenty-two muted probe bars leave no state, drawing, log line or order behind.

    The chart-feed call limits the script to its last 10 bars; the call whose timeframe
    is rebound under a nested ``if`` inside its own ``if`` first runs on bar 21, and only
    running it tells its request, so the probe goes on until then, muted as on its first
    bar. The ``var`` counter, the windowed builtin, the label registry, the log and the
    order book must all start on the first calculated bar, as after a probe of one bar
    (``test_093_call_calc_bars_count``).
    """
    bars, rows, trades, logged, probed = __test_helper_run(runner, monkeypatch, tmp_path)

    window = bars[-10:]
    assert probed == [22]
    assert [ts for ts, _ in rows] == [bar.timestamp for bar in window]
    assert [row["bi"] for _, row in rows] == [float(i) for i in range(10)]
    assert {row["lbi"] for _, row in rows} == {9.0}
    assert [row["count"] for _, row in rows] == [float(i) for i in range(1, 11)]
    assert [row["labels"] for _, row in rows] == [float(i) for i in range(1, 11)]
    assert [row["same"] for _, row in rows] == [bar.close for bar in window]
    smas = [row["sma"] for _, row in rows]
    assert all(v != v for v in smas[:2])
    assert smas[2:] == [sum(bar.close for bar in window[i - 2:i + 1]) / 3 for i in range(2, 10)]
    assert all(row["late"] != row["late"] for _, row in rows)
    assert len(logged) == 10
    assert len(trades) == 1
    assert (trades[0].entry_time, trades[0].exit_time) == (window[1].timestamp, window[6].timestamp)
    log.info("ten bars calculated from zero after a probe of 22 bars")


@pytest.mark.python_only("spies on the CPython engine's calc_bars_count probe")
def __test_a_later_probe_bar_that_raises_ends_the_probe__(runner, log, monkeypatch, tmp_path):
    """An error on probe bar 12 ends the probe quietly; the last bar is then probed alone.

    The error is outside the window the chart-feed call limits the script to, so the run
    never reaches it, as on TradingView, which knows the count before any bar runs
    (``test_097_call_calc_bars_count_probe_error``). The probe stops at the error, before
    the call whose timeframe is rebound under a nested ``if`` signals; what it recorded
    stands.
    """
    bars, rows, trades, logged, probed = __test_helper_run(
        runner, monkeypatch, tmp_path, inputs={"fail_at": 12})

    window = bars[-10:]
    assert probed == [1]
    assert [ts for ts, _ in rows] == [bar.timestamp for bar in window]
    assert [row["count"] for _, row in rows] == [float(i) for i in range(1, 11)]
    assert len(logged) == 10
    assert len(trades) == 1
    log.info("the probe ended at its error, the run calculated its ten bars")

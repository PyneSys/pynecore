"""
@pyne

Guarded calls on one feed share the widest window, run or not
"""
import pytest

from pynecore.lib import bar_index, close, input, na, plot, request, script, syminfo, timeframe


@script.indicator(title="Call Calc Bars Count Guarded", shorttitle="CCBCG")
def main(on=input.bool(True, "on")):
    both_3: float = na(float)
    both_5: float = na(float)
    late_3: float = na(float)
    late_5: float = na(float)
    never_3: float = na(float)
    never_5: float = na(float)
    alone_3: float = na(float)
    alone_all: float = na(float)
    after_3: float = na(float)
    after_5: float = na(float)
    same_3: float = na(float)
    if close > 0:
        both_3 = request.security("EXCH:BOTH", "60", bar_index, calc_bars_count=3)
    if close > 0:
        both_5 = request.security("EXCH:BOTH", "60", bar_index, calc_bars_count=5)
    if close > 0:
        late_3 = request.security("EXCH:LATE", "60", bar_index, calc_bars_count=3)
    if bar_index > 20:
        late_5 = request.security("EXCH:LATE", "60", bar_index, calc_bars_count=5)
    if close > 0:
        never_3 = request.security("EXCH:NEVER", "60", bar_index, calc_bars_count=3)
    if close < 0:
        never_5 = request.security("EXCH:NEVER", "60", bar_index, calc_bars_count=5)
    if bar_index > 20:
        alone_3 = request.security("EXCH:ALONE", "60", bar_index, calc_bars_count=3)
    if close > 0:
        alone_all = request.security("EXCH:ALONE", "60", bar_index)
    if bar_index > 10:
        after_3 = request.security("EXCH:AFTER", "60", bar_index, calc_bars_count=3)
    if bar_index > 20:
        after_5 = request.security("EXCH:AFTER", "60", bar_index, calc_bars_count=5)
    if on:
        same_3 = request.security(syminfo.tickerid, timeframe.period, bar_index,
                                  calc_bars_count=3)
    plot(both_3, "both_3")
    plot(both_5, "both_5")
    plot(late_3, "late_3")
    plot(late_5, "late_5")
    plot(never_3, "never_3")
    plot(never_5, "never_5")
    plot(alone_3, "alone_3")
    plot(alone_all, "alone_all")
    plot(after_3, "after_3")
    plot(after_5, "after_5")
    plot(same_3, "same_3")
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


def __test_guarded_calls_share_the_widest_window__(runner, log):
    """Calls on one feed share its widest window whether and whenever their ``if`` runs.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-08, two
    ``request.security(syminfo.tickerid, "240", bar_index, ...)`` calls, the
    ``calc_bars_count = 42`` one first, each in its own ``if``): beside a 500 call that
    runs on every bar, only from bar 1001 or never, the 42 call holds the last 500
    "240" bars, and so does the 500 call wherever it runs; both from bar 1001 (42) and
    2000 (500) alike; a 42 call from bar 1001 beside one without a count on every bar:
    both hold all 3012 bars. TradingView registers the calls before any bar runs.
    Here the counts are 3 and 5 on five "60" feeds of 15 bars: each smaller-count call
    comes first and would keep only its own last 3 bars if its window were fixed before
    the other call's request was known. The chart-feed call behind an input ``if`` does
    not limit the script: it is a dynamic call (TV probes k, L7, L17, L25), while one
    behind a series ``if`` would (test_113_call_calc_bars_count_series_guard.py).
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
        feeds = {f"EXCH:{name}:60": __test_helper_write_feed(Path(td), "60", 60, 15, "EXCH", name)
                 for name in ("BOTH", "LATE", "NEVER", "ALONE", "AFTER")}
        r = runner(chart, syminfo_override={"period": "30"}, last_bar_index=len(chart) - 1,
                   last_bar_time=chart[-1].timestamp, security_data=feeds)
        rows = [dict(pv) for _candle, pv in r.run_iter()]

    def values(name):
        return [None if na(row[name]) else row[name] for row in rows]

    # The last 5 hours (10:00 .. 14:00), each confirmed on the chart bar after it opens
    last_5 = [None] * 21 + [float((i - 21) // 2) for i in range(21, 30)]
    whole_from_21 = [None] * 21 + [float((i - 1) // 2) for i in range(21, 30)]
    assert values("bi") == [float(i) for i in range(30)]
    assert values("both_3") == last_5
    assert values("both_5") == last_5
    assert values("late_3") == last_5
    assert values("late_5") == last_5
    assert values("never_3") == last_5
    assert values("never_5") == [None] * 30
    assert values("alone_3") == whole_from_21
    assert values("alone_all") == [None] + [float((i - 1) // 2) for i in range(1, 30)]
    assert values("after_3") == last_5
    assert values("after_5") == last_5
    assert values("same_3") == [float(i) for i in range(30)]
    log.info("every guarded call reads its feed's widest window, the script runs on all bars")


@pytest.mark.python_only("spies on the CPython engine's calc_bars_count probe")
def __test_requests_known_before_the_first_bar_keep_the_probe_to_one_bar__(runner, log,
                                                                         monkeypatch):
    """Guarded calls on feeds and counts known at module level are probed on one bar.

    Every call here names its symbol, timeframe and count literally, so each request
    is known before the first bar, however late or never its ``if`` runs: the probe
    has nothing to wait for and stops after its first bar.
    """
    import tempfile
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    monkeypatch.setenv('PYNE_SAVE_SCRIPT_TOML', '0')
    probed: list[int] = []
    probe = ScriptRunner._probe_calc_bars

    def recording_probe(self):
        probe(self)
        probed.append(self.bar_index + 1)

    monkeypatch.setattr(ScriptRunner, '_probe_calc_bars', recording_probe)
    chart = [OHLCV(timestamp=__test_helper_ts0 + i * 30 * __test_helper_minute,
                   open=100.0, high=100.0, low=100.0, close=100.0, volume=1.0)
             for i in range(30)]
    with tempfile.TemporaryDirectory() as td:
        feeds = {f"EXCH:{name}:60": __test_helper_write_feed(Path(td), "60", 60, 15, "EXCH", name)
                 for name in ("BOTH", "LATE", "NEVER", "ALONE", "AFTER")}
        r = runner(chart, syminfo_override={"period": "30"}, last_bar_index=len(chart) - 1,
                   last_bar_time=chart[-1].timestamp, security_data=feeds)
        rows = [dict(pv) for _candle, pv in r.run_iter()]

    assert probed == [1]
    assert len(rows) == 30
    log.info("one probe bar for requests all known before the first bar")

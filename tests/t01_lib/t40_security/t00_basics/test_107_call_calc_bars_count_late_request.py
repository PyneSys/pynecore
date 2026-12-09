"""
@pyne

A call's request widens its feed however late its signal runs
"""
import pytest

from pynecore.lib import bar_index, close, input, na, plot, request, script


@script.indicator(title="Call Calc Bars Count Late Request", shorttitle="CCBCLR")
def main(tf=input.timeframe("60", "tf")):
    def wide():
        return 5

    def late_call():
        return request.security("EXCH:FN", "60", bar_index, calc_bars_count=5)

    def idle_call():
        return request.security("EXCH:IDLE", "60", bar_index, calc_bars_count=5)

    def dead_call():
        return request.security("EXCH:DEAD", "60", bar_index, calc_bars_count=5)

    n: int = wide()
    n = n + 0
    by_input_3: float = na(float)
    by_input_5: float = na(float)
    in_fn_3: float = na(float)
    in_fn_5: float = na(float)
    by_body_3: float = na(float)
    by_body_5: float = na(float)
    idle_3: float = na(float)
    idle_5: float = na(float)
    dead_3: float = na(float)
    open_3: float = na(float)
    open_all: float = na(float)
    in_branch_3: float = na(float)
    in_branch_5: float = na(float)
    rebound_3: float = na(float)
    rebound_5: float = na(float)
    if close > 0:
        by_input_3 = request.security("EXCH:TF", "60", bar_index, calc_bars_count=3)
    if bar_index > 20:
        by_input_5 = request.security("EXCH:TF", tf, bar_index, calc_bars_count=5)
    if close > 0:
        in_fn_3 = request.security("EXCH:FN", "60", bar_index, calc_bars_count=3)
    if bar_index > 20:
        in_fn_5 = late_call()
    if close > 0:
        by_body_3 = request.security("EXCH:BODY", "60", bar_index, calc_bars_count=3)
    if bar_index > 20:
        by_body_5 = request.security("EXCH:BODY", "60", bar_index, calc_bars_count=n)
    if close > 0:
        idle_3 = request.security("EXCH:IDLE", "60", bar_index, calc_bars_count=3)
    if close < 0:
        idle_5 = idle_call()
    if close > 0:
        dead_3 = request.security("EXCH:DEAD", "60", bar_index, calc_bars_count=3)
    if close > 0:
        open_3 = request.security("EXCH:OPEN", "60", bar_index, calc_bars_count=3)
    if bar_index > 20:
        open_all = request.security("EXCH:OPEN", tf, bar_index)
    if close > 0:
        in_branch_3 = request.security("EXCH:BRANCH", "60", bar_index, calc_bars_count=3)
    if bar_index > 20:
        m = n + 0
        in_branch_5 = request.security("EXCH:BRANCH", "60", bar_index, calc_bars_count=m)
    if close > 0:
        rebound_3 = request.security("EXCH:REBOUND", "60", bar_index, calc_bars_count=3)
    if bar_index > 20:
        p = n + 0
        if close > 0:
            p = p + 0
        rebound_5 = request.security("EXCH:REBOUND", "60", bar_index, calc_bars_count=p)
    plot(by_input_3, "by_input_3")
    plot(by_input_5, "by_input_5")
    plot(in_fn_3, "in_fn_3")
    plot(in_fn_5, "in_fn_5")
    plot(by_body_3, "by_body_3")
    plot(by_body_5, "by_body_5")
    plot(idle_3, "idle_3")
    plot(idle_5, "idle_5")
    plot(dead_3, "dead_3")
    plot(open_3, "open_3")
    plot(open_all, "open_all")
    plot(in_branch_3, "in_branch_3")
    plot(in_branch_5, "in_branch_5")
    plot(rebound_3, "rebound_3")
    plot(rebound_5, "rebound_5")


# Every timestamp here is Unix MILLISECONDS; the chart is 30 bars of 30 minutes
# from 2025-01-01 00:00 UTC (00:00 .. 14:30).
__test_helper_ts0 = 1_735_689_600_000
__test_helper_minute = 60_000


def __test_helper_write_feed(tmp_dir, ticker):
    """Write a 24/7 UTC ``EXCH:ticker`` feed of 15 rising hourly bars from ts0."""
    from datetime import time
    from pynecore.core.ohlcv import OHLCVWriter
    from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession
    from pynecore.types.ohlcv import OHLCV

    path = tmp_dir / f"EXCH_{ticker}_60.ohlcv"
    with OHLCVWriter(path, "60") as w:
        for i in range(15):
            c = 100.0 + i
            w.write(OHLCV(timestamp=__test_helper_ts0 + i * 60 * __test_helper_minute,
                          open=c, high=c, low=c, close=c, volume=1.0))
    SymInfo(
        prefix="EXCH", description="Late Request Symbol", ticker=ticker,
        currency="USD", period="60", type="crypto",
        mintick=0.01, pricescale=100, minmove=1, pointvalue=1, mincontract=0.0001,
        timezone="UTC", volumetype="base",
        opening_hours=[SymInfoInterval(day=i, start=time(0, 0), end=time(23, 59, 59))
                       for i in range(7)],
        session_starts=[SymInfoSession(day=i, time=time(0, 0)) for i in range(7)],
        session_ends=[SymInfoSession(day=i, time=time(23, 59, 59)) for i in range(7)],
    ).save_toml(path.with_suffix(".toml"))
    return str(path)


@pytest.mark.python_only("spies on the CPython engine's calc_bars_count probe")
def __test_late_requests_widen_their_feed__(runner, log, monkeypatch, tmp_path):
    """A request first signalled on bar 21 widens its feed from the first bar, a dead one never.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-08, a
    ``request.security(syminfo.tickerid, "240", bar_index, calc_bars_count = 42)`` call
    under ``close > 0`` and a 500 call under ``bar_index > 1000``): both hold the last 500
    "240" bars when the 500 call takes its timeframe from an input (c6), stands in a
    function (c7) or takes its count from a value computed in the body (c8); a 500 call in
    a function nothing calls leaves the 42 call its 42 bars (c11). TradingView registers
    the request of every call of reachable code before any bar runs. Inferred from those,
    not measured: a 500 call in a function called only behind an ``if`` that never runs
    (``idle``), and a call without a count with an input timeframe from bar 1001 beside
    the 42 call (``open``, all history, as c4 measured with a literal timeframe).
    Here the counts are 3 and 5 on eight "60" feeds of 15 bars. The function's call is
    known before the first bar; the entry registers the request of the call with the
    input timeframe, of the one with the body count and of the one with a count bound
    once inside its own ``if`` (TV probe R1) on the first bar, ahead of their ``if``
    (``test_111_call_calc_bars_count_registered_request``). A count rebound under a nested
    ``if`` inside the call's own ``if`` (``rebound``) is known only by running them: the
    probe runs the first 22 bars, until that call has signalled, and its request still
    widens the feed from the first bar.
    """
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
    feeds = {f"EXCH:{name}:60": __test_helper_write_feed(tmp_path, name)
             for name in ("TF", "FN", "BODY", "IDLE", "DEAD", "OPEN", "BRANCH", "REBOUND")}
    r = runner(chart, syminfo_override={"period": "30"}, last_bar_index=len(chart) - 1,
               last_bar_time=chart[-1].timestamp, security_data=feeds)
    rows = [dict(pv) for _candle, pv in r.run_iter()]

    def values(name):
        return [None if na(row[name]) else row[name] for row in rows]

    # The last 5 hours (10:00 .. 14:00) and the last 3 (12:00 .. 14:00), each confirmed
    # on the chart bar after it opens
    last_5 = [None] * 21 + [float((i - 21) // 2) for i in range(21, 30)]
    last_3 = [None] * 25 + [float((i - 25) // 2) for i in range(25, 30)]
    whole = [None] + [float((i - 1) // 2) for i in range(1, 30)]
    assert probed == [22]
    for name in ("by_input", "in_fn", "by_body", "idle", "in_branch", "rebound"):
        assert values(f"{name}_3") == last_5, name
    assert values("by_input_5") == last_5
    assert values("in_fn_5") == last_5
    assert values("by_body_5") == last_5
    assert values("in_branch_5") == last_5
    assert values("rebound_5") == last_5
    assert values("idle_5") == [None] * 30
    assert values("dead_3") == last_3
    assert values("open_3") == whole
    assert values("open_all") == [None] * 21 + whole[21:]
    log.info("every reachable request widens its feed, the dead one does not; probe of 22 bars")

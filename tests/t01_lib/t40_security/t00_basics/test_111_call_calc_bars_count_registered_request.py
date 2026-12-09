"""
@pyne

The entry registers a call's request ahead of the statement it stands in
"""
import pytest

from pynecore.lib import bar_index, close, input, na, plot, request, script, ticker


@script.indicator(title="Call Calc Bars Count Registered Request", shorttitle="CCBCRR")
def main(tf=input.timeframe("60", "tf"), width=input.int(5, "width")):
    def wide():
        return 5

    def never(t):
        return request.security("EXCH:CHAIN", t, bar_index, calc_bars_count=5)

    def deep(t, w):
        r: float = na(float)
        if close < 0:
            q = w + 0
            r = request.security("EXCH:DEEP", t, bar_index, calc_bars_count=q)
        return r

    n: int = wide()
    n = n + 0
    never_3: float = na(float)
    never_5: float = na(float)
    late_3: float = na(float)
    late_5: float = na(float)
    body_3: float = na(float)
    body_5: float = na(float)
    chain_3: float = na(float)
    chain_5: float = na(float)
    ha_3: float = na(float)
    ha_5: float = na(float)
    branch_3: float = na(float)
    branch_5: float = na(float)
    deep_3: float = na(float)
    deep_5: float = na(float)
    twice_3: float = na(float)
    twice_5: float = na(float)
    if close > 0:
        never_3 = request.security("EXCH:NEVER", "60", bar_index, calc_bars_count=3)
    if close < 0:
        never_5 = request.security("EXCH:NEVER", tf, bar_index, calc_bars_count=5)
    if close > 0:
        late_3 = request.security("EXCH:LATE", "60", bar_index, calc_bars_count=3)
    if bar_index > 20:
        late_5 = request.security("EXCH:LATE", tf, bar_index, calc_bars_count=5)
    if close > 0:
        body_3 = request.security("EXCH:BODY", "60", bar_index, calc_bars_count=3)
    if close < 0:
        body_5 = request.security("EXCH:BODY", "60", bar_index, calc_bars_count=n)
    if close > 0:
        chain_3 = request.security("EXCH:CHAIN", "60", bar_index, calc_bars_count=3)
    if close < 0:
        chain_5 = never(tf)
    if close > 0:
        ha_3 = request.security(ticker.heikinashi("EXCH:HA"), "60", bar_index, calc_bars_count=3)
    if close < 0:
        ha_5 = request.security(ticker.heikinashi("EXCH:HA"), tf, bar_index, calc_bars_count=5)
    if close > 0:
        branch_3 = request.security("EXCH:BRANCH", "60", bar_index, calc_bars_count=3)
    if close < 0:
        k = width + 0
        branch_5 = request.security("EXCH:BRANCH", tf, bar_index, calc_bars_count=k)
    if close > 0:
        deep_3 = request.security("EXCH:DEEP", "60", bar_index, calc_bars_count=3)
    if close < 0:
        deep_5 = deep(tf, width)
    if close > 0:
        twice_3 = request.security("EXCH:TWICE", "60", bar_index, calc_bars_count=3)
    if close < 0:
        j = width + 0
        j = j + 0
        twice_5 = request.security("EXCH:TWICE", tf, bar_index, calc_bars_count=j)
    plot(never_3, "never_3")
    plot(never_5, "never_5")
    plot(late_3, "late_3")
    plot(late_5, "late_5")
    plot(body_3, "body_3")
    plot(body_5, "body_5")
    plot(chain_3, "chain_3")
    plot(chain_5, "chain_5")
    plot(ha_3, "ha_3")
    plot(ha_5, "ha_5")
    plot(branch_3, "branch_3")
    plot(branch_5, "branch_5")
    plot(deep_3, "deep_3")
    plot(deep_5, "deep_5")
    plot(twice_3, "twice_3")
    plot(twice_5, "twice_5")


# Every timestamp here is Unix MILLISECONDS; the chart is 30 bars of 30 minutes
# from 2025-01-01 00:00 UTC (00:00 .. 14:30).
__test_helper_ts0 = 1_735_689_600_000
__test_helper_minute = 60_000


def __test_helper_write_feed(tmp_dir, ticker_name):
    """Write a 24/7 UTC ``EXCH:ticker_name`` feed of 15 rising hourly bars from ts0."""
    from datetime import time
    from pynecore.core.ohlcv import OHLCVWriter
    from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession
    from pynecore.types.ohlcv import OHLCV

    path = tmp_dir / f"EXCH_{ticker_name}_60.ohlcv"
    with OHLCVWriter(path, "60") as w:
        for i in range(15):
            c = 100.0 + i
            w.write(OHLCV(timestamp=__test_helper_ts0 + i * 60 * __test_helper_minute,
                          open=c, high=c, low=c, close=c, volume=1.0))
    SymInfo(
        prefix="EXCH", description="Registered Request Symbol", ticker=ticker_name,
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
def __test_requests_known_at_the_entry_widen_their_feed_from_a_one_bar_probe__(
        runner, log, monkeypatch, tmp_path):
    """A request whose values the entry knows widens its feed even if its call never runs.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-08, TV probe v13): a
    ``request.security(syminfo.tickerid, "240", bar_index, calc_bars_count = 42)`` call
    under ``close > 0`` holds the last 500 "240" bars beside a 500 call taking
    ``tf = input.timeframe("240")`` under ``close < 0``, which never runs; it does too
    when the 500 call runs from bar 1001 (c6) or takes its count from a value computed in
    the body (c8). TradingView registers the request of every static call
    before any bar runs. Inferred from those, not measured: the same through a function
    taking the timeframe as a parameter, called only under ``close < 0`` (``chain``), and
    on a Heikin Ashi symbol (``ha``). MEASURED (2026-12-09, TV probe R1): a 42 call
    under ``close > 0`` holds the last 500 "240" bars beside a call under ``close < 0``
    whose ``calc_bars_count = k`` is bound inside that ``if`` (``k = len + 0``,
    ``len = input.int(500)``): ``branch``; inferred from it, the same bound inside a
    function's own ``if`` (``deep``). MEASURED (TV probe R7): the same with ``k`` rebound
    in a straight line, ``k := k + 0`` (``twice``). Here the counts are 3 and 5 on eight
    "60" feeds of 15 bars. The entry registers each request on the probe's first bar, ahead of the
    ``if`` holding the call, so the probe is one bar long.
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
             for name in ("NEVER", "LATE", "BODY", "CHAIN", "HA", "BRANCH", "DEEP",
                                  "TWICE")}
    r = runner(chart, syminfo_override={"period": "30"}, last_bar_index=len(chart) - 1,
               last_bar_time=chart[-1].timestamp, security_data=feeds)
    rows = [dict(pv) for _candle, pv in r.run_iter()]

    def values(name):
        return [None if na(row[name]) else row[name] for row in rows]

    # The last 5 hours (10:00 .. 14:00), each confirmed on the chart bar after it opens
    last_5 = [None] * 21 + [float((i - 21) // 2) for i in range(21, 30)]
    assert probed == [1]
    for name in ("never", "late", "body", "chain", "ha", "branch", "deep", "twice"):
        assert values(f"{name}_3") == last_5, name
    assert values("late_5") == last_5
    for name in ("never", "body", "chain", "ha", "branch", "deep", "twice"):
        assert values(f"{name}_5") == [None] * 30, name
    log.info("every registered request widens its feed after a probe of one bar")

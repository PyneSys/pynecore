"""
@pyne

``PYNE_ALLOW_LOOKAHEAD`` on a cross-symbol context
"""
import pytest

from pynecore.lib import barmerge, close, plot, request, script
from pynecore.types import Series


@script.indicator(title="Lookahead Measure Cross Symbol", shorttitle="LMCS")
def main():
    # A cross-symbol daily context with a session, read on a 24/7 chart
    day_close: Series[float] = request.security(
        "EXCH:XS", "D", close, lookahead=barmerge.lookahead_on)
    plot(day_close, "day_close")


# Every timestamp here is Unix MILLISECONDS.
__test_helper_T0 = 1_736_121_600_000  # 2025-01-06T00:00:00 UTC, a Monday
__test_helper_MIN = 60_000
__test_helper_DAY = 1_440 * __test_helper_MIN
__test_helper_CHART_STEP = 30 * __test_helper_MIN
__test_helper_CHART_DAYS = 7  # Monday through Sunday
__test_helper_FEED_DAYS = 5  # Monday through Friday
# The context's session: 14:30-21:00 UTC on weekdays; a daily bar is stamped at its open
__test_helper_SESSION_OPEN = (14 * 60 + 30) * __test_helper_MIN
__test_helper_SESSION_CLOSE = 21 * 60 * __test_helper_MIN


def __test_helper_feed_open(day):
    return __test_helper_T0 + day * __test_helper_DAY + __test_helper_SESSION_OPEN


def __test_helper_feed_close(day):
    return __test_helper_T0 + day * __test_helper_DAY + __test_helper_SESSION_CLOSE


def __test_helper_price(day):
    return 100.0 + day


def __test_helper_write_feed(tmp_dir):
    from datetime import time
    from pynecore.core.ohlcv import OHLCVWriter
    from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession
    from pynecore.types.ohlcv import OHLCV

    path = tmp_dir / "XS.ohlcv"
    with OHLCVWriter(path, "1D") as w:
        for day in range(__test_helper_FEED_DAYS):
            p = __test_helper_price(day)
            w.write(OHLCV(timestamp=__test_helper_feed_open(day), open=p - 50.0,
                          high=p, low=p - 50.0, close=p, volume=1.0))
    SymInfo(
        prefix="EXCH", description="Cross symbol with a session", ticker="XS",
        currency="USD", period="1D", type="index",
        mintick=0.01, pricescale=100, minmove=1, pointvalue=1, mincontract=1,
        timezone="UTC", volumetype="base",
        opening_hours=[SymInfoInterval(day=i, start=time(14, 30), end=time(21, 0))
                       for i in range(5)],
        session_starts=[SymInfoSession(day=i, time=time(14, 30)) for i in range(5)],
        session_ends=[SymInfoSession(day=i, time=time(21, 0)) for i in range(5)],
    ).save_toml(path.with_suffix(".toml"))
    return str(path)


def __test_helper_chart_bars():
    from pynecore.types.ohlcv import OHLCV
    n = __test_helper_CHART_DAYS * __test_helper_DAY // __test_helper_CHART_STEP
    return [OHLCV(timestamp=__test_helper_T0 + i * __test_helper_CHART_STEP, open=1.0,
                  high=1.0, low=1.0, close=1.0, volume=1.0)
            for i in range(n)]


def __test_helper_run(runner, monkeypatch, allow_lookahead):
    import sys
    import tempfile
    from pathlib import Path
    from pynecore.core import script_runner, security

    monkeypatch.setattr(security, "ALLOW_LOOKAHEAD", allow_lookahead)
    monkeypatch.setattr(script_runner, "ALLOW_LOOKAHEAD", allow_lookahead)
    sys.modules.pop(Path(__file__).stem, None)
    with tempfile.TemporaryDirectory() as td:
        feed = __test_helper_write_feed(Path(td))
        r = runner(__test_helper_chart_bars(), syminfo_override={"period": "30"},
                   security_data={"EXCH:XS": feed})
        return [(c.timestamp, pv.get("day_close")) for c, pv in r.run_iter()]


def __test_helper_is_na(value):
    from pynecore.types.na import NA
    return isinstance(value, NA) or value != value


@pytest.mark.python_only("PYNE_ALLOW_LOOKAHEAD is a PyneCore measurement mode")
def __test_allow_lookahead_reads_the_containing_feed_bar__(runner, monkeypatch, log):
    """``PYNE_ALLOW_LOOKAHEAD`` serves the containing feed bar, as TradingView does.

    ``PYNE_ALLOW_LOOKAHEAD`` serves a cross-symbol ``lookahead_on`` context's
    containing feed bar on every chart bar, as TradingView does.

    The containing period is the context's last feed bar opening at or before the
    chart bar, so a 24/7 chart bar outside the context's session reads the last
    session's bar. MEASURED on the Wild "DecisionPoint Volume Swenlin Trading
    Oscillator" (NYSE ``AVVN``/``DVCN`` daily on BINANCE:BTCUSDT 30): with this
    rule the measurement run matched TradingView on 33732/33732 bars, the
    no-lookahead run did not, so the harness can tell the row repaints.
    """
    from bisect import bisect_right

    rows = __test_helper_run(runner, monkeypatch, True)
    opens = [__test_helper_feed_open(d) for d in range(__test_helper_FEED_DAYS)]
    assert rows, "the script produced no bars"
    for ts, value in rows:
        idx = bisect_right(opens, ts) - 1
        if idx < 0:
            assert __test_helper_is_na(value), f"{ts}: {value} before the first feed bar"
        else:
            assert value == __test_helper_price(idx), \
                f"{ts}: {value} != containing feed bar close {__test_helper_price(idx)}"
    log.info("containing feed bar on %d bars", len(rows))


@pytest.mark.python_only("PYNE_ALLOW_LOOKAHEAD is a PyneCore measurement mode")
def __test_default_mode_reads_no_unclosed_bar__(runner, monkeypatch, log):
    """By default no chart bar reads a feed bar that closes after it.

    Without the switch no chart bar reads a feed bar that has not closed by the
    chart bar's close."""
    rows = __test_helper_run(runner, monkeypatch, False)
    assert rows, "the script produced no bars"
    leaked = []
    for ts, value in rows:
        if __test_helper_is_na(value):
            continue
        day = int(value - 100.0)
        if __test_helper_feed_close(day) > ts + __test_helper_CHART_STEP:
            leaked.append((ts, value))
    assert not leaked, f"unclosed feed bars read: {leaked[:5]}"
    log.info("no unclosed bar read on %d bars", len(rows))

"""
@pyne

Without a counted higher-timeframe call no calc_bars_count probe runs
"""
import pytest
from pynecore.lib import array, bar_index, close, plot, request, script


@script.indicator(title="Call Calc Bars Count Probe Gate", shorttitle="CCBCPG")
def main():
    plot(request.security("EXCH:SYM", "60", bar_index), "h_bi")
    plot(array.size(request.security_lower_tf("EXCH:LOW", "15", close, calc_bars_count=4)),
         "low_size")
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


@pytest.mark.python_only("spies on the CPython engine's calc_bars_count probe")
def __test_no_probe_without_a_counted_htf_call__(runner, log, monkeypatch):
    """A call without a count and a counted lower-timeframe call run the script once, unprobed.

    The probe that learns the calls' requests costs a muted first bar and a second run.
    Only a call on a higher or equal timeframe with a ``calc_bars_count`` can widen a feed
    or limit the script; a lower-timeframe call ignores its own count.
    """
    import os
    import tempfile
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    os.environ['PYNE_SAVE_SCRIPT_TOML'] = '0'
    probed: list[bool] = []
    probe = ScriptRunner._probe_calc_bars

    def recording_probe(self):
        probed.append(True)
        probe(self)

    monkeypatch.setattr(ScriptRunner, '_probe_calc_bars', recording_probe)
    chart = [OHLCV(timestamp=__test_helper_ts0 + i * 30 * __test_helper_minute,
                   open=100.0, high=100.0, low=100.0, close=100.0, volume=1.0)
             for i in range(30)]
    with tempfile.TemporaryDirectory() as td:
        hourly = __test_helper_write_feed(Path(td), "60", 60, 15)
        low = __test_helper_write_feed(Path(td), "15", 15, 60, "EXCH", "LOW")
        r = runner(chart, syminfo_override={"period": "30"}, last_bar_index=len(chart) - 1,
                   last_bar_time=chart[-1].timestamp,
                   security_data={"EXCH:SYM:60": hourly, "EXCH:LOW:15": low})
        rows = [dict(pv) for _candle, pv in r.run_iter()]

    assert probed == []
    assert [row["bi"] for row in rows] == [float(i) for i in range(30)]
    assert [row["h_bi"] for row in rows][1:] == [float((i - 1) // 2) for i in range(1, 30)]
    assert [row["low_size"] for row in rows] == [2.0] * 30
    log.info("no probe ran, the script ran once over every bar")

"""
@pyne

A context requested inside a helper runs none of the helper's chart-only code
"""
from pynecore.lib import array, bar_index, close, high, plot, request, script, syminfo, ta
from pynecore.types import Persistent, Series


@script.indicator(title="Slice Helper", shorttitle="SLH")
def main():
    # Filled on the chart's bars only: the context's own closes stand above 60.
    highs: Persistent[list[float]] = array.new_float(0)
    if close < 60.0:
        array.push(highs, high)

    def level(src, length):
        average: Series[float] = ta.sma(src, length)
        higher = request.security(syminfo.tickerid, "60", average)
        # Nothing the request needs. On the context's bars the array is empty,
        # so the index is out of range there.
        first = array.get(highs, 0)
        return higher, first - average

    fast, fast_gap = level(close, 2)
    slow, slow_gap = level(close, 3)
    plot(fast, "fast")
    plot(slow, "slow")
    plot(fast_gap + slow_gap + bar_index, "gap")


# Every timestamp here is Unix MILLISECONDS.
__test_helper_t0 = 1_735_689_600_000  # 2025-01-01T00:00:00 UTC, on the 1h and 5m grids
__test_helper_hour = 3_600_000
__test_helper_step = 300_000  # 5 minutes
__test_helper_hours = 12


def __test_helper_hour_close(hour):
    """The close of one bar of the ``60`` feed."""
    return 100.0 + (hour % 5) * 2.0


def __test_helper_write_feed(tmp_dir):
    """Write the ``60`` feed the higher-timeframe contexts read.

    :param tmp_dir: Directory to write into.
    :return: Path to the written ``.ohlcv`` file, as a string.
    """
    from datetime import time
    from pynecore.core.ohlcv import OHLCVWriter
    from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession
    from pynecore.types.ohlcv import OHLCV

    path = tmp_dir / "SLH60.ohlcv"
    with OHLCVWriter(path, "60") as w:
        for hour in range(__test_helper_hours):
            c = __test_helper_hour_close(hour)
            w.write(OHLCV(timestamp=__test_helper_t0 + hour * __test_helper_hour,
                          open=c, high=c + 1.0, low=c - 1.0, close=c, volume=1.0))
    SymInfo(
        prefix="PYTEST", description="Slice Helper", ticker="TEST",
        currency="USD", period="60", type="crypto",
        mintick=0.01, pricescale=100, minmove=1, pointvalue=1, mincontract=0.0001,
        timezone="UTC", volumetype="base",
        opening_hours=[SymInfoInterval(day=i, start=time(0, 0), end=time(23, 59, 59))
                       for i in range(7)],
        session_starts=[SymInfoSession(day=i, time=time(0, 0)) for i in range(7)],
        session_ends=[SymInfoSession(day=i, time=time(23, 59, 59)) for i in range(7)],
    ).save_toml(path.with_suffix(".toml"))
    return str(path)


def __test_helper_chart_bars():
    """The chart's own 5-minute bars, every close below 60."""
    from pynecore.types.ohlcv import OHLCV

    bars = []
    for i in range(__test_helper_hours * 12):
        c = 40.0 + (i % 17) * 0.25
        bars.append(OHLCV(timestamp=__test_helper_t0 + i * __test_helper_step,
                          open=c - 0.1, high=c + 0.5, low=c - 0.5, close=c, volume=1.0))
    return bars


def __test_helper_run(runner):
    """Run the script and give its rows."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        feed = __test_helper_write_feed(Path(td))
        run = runner(__test_helper_chart_bars(), security_data={"60": feed})
        return [dict(plots) for _candle, plots in run.run_iter()]


def __test_a_helper_context_computes_only_its_expression__(runner):
    """An index error of the helper's chart-only code never happens in the context

    TradingView computes a requested expression from what it depends on. The rest
    of the helper reads an array that only chart bars fill, so running it on the
    context's bars raises and ends the run.
    """
    rows = __test_helper_run(runner)
    assert len(rows) == __test_helper_hours * 12

    compared = 0
    for i, row in enumerate(rows):
        closed = (i + 1) // 12
        for name, length in (("fast", 2), ("slow", 3)):
            if closed < length:
                continue
            closes = [__test_helper_hour_close(hour) for hour in range(closed - length, closed)]
            assert abs(row[name] - sum(closes) / length) < 1e-9, f"bar {i} {name}: {row[name]}"
            compared += 1
    assert compared == (len(rows) - 23) + (len(rows) - 35)
    assert rows[-1]["gap"] == rows[-1]["gap"], "the chart lost the helper's other value"

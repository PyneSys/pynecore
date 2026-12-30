"""
@pyne

``PYNE_SECURITY_TRACE`` names a missing feed by its ``--security`` key
"""
from pynecore.lib import close, input, plot, request, script, syminfo


@script.indicator(title="Missing Trace Symbol", shorttitle="MTS")
def main(
    tf=input.timeframe("60", "Timeframe"),
):
    # The chart's own instrument written as "": the static context is normalized
    # when its signal is built, the input-driven one only when it resolves at run time.
    fixed = request.security("", "120", close)
    chosen = request.security("", tf, close)
    plot(fixed, "fixed")
    plot(chosen, "chosen")
    # The bare ticker, which TradingView reads as its default listing
    bare_fixed = request.security(syminfo.ticker, "120", close)
    bare_chosen = request.security(syminfo.ticker, tf, close)
    plot(bare_fixed, "bare fixed")
    plot(bare_chosen, "bare chosen")


__test_helper_t0 = 1_735_689_600_000  # 2025-01-01T00:00:00 UTC, Unix MILLISECONDS
__test_helper_step = 300_000  # the chart's 5 minutes


def __test_helper_chart_bars():
    """Four hours of 5-minute chart bars."""
    from pynecore.types.ohlcv import OHLCV
    bars = []
    for i in range(48):
        c = 50.0 + (i % 7)
        bars.append(OHLCV(timestamp=__test_helper_t0 + i * __test_helper_step,
                          open=c, high=c + 1.0, low=c - 1.0, close=c, volume=1.0))
    return bars


def __test_helper_write_feed(tmp_dir, period, minutes):
    """Write one higher-timeframe feed with its 24/7 UTC ``.toml`` sidecar.

    :param tmp_dir: Directory to write into.
    :param period: The feed's timeframe string.
    :param minutes: The feed's bar length in minutes.
    :return: The feed path as a string.
    """
    from datetime import time
    from pynecore.core.ohlcv import OHLCVWriter
    from pynecore.core.syminfo import SymInfo, SymInfoInterval, SymInfoSession
    from pynecore.types.ohlcv import OHLCV

    path = tmp_dir / ("MTS" + period + ".ohlcv")
    with OHLCVWriter(path, period) as w:
        for i in range(240 // minutes):
            c = 100.0 + i
            w.write(OHLCV(timestamp=__test_helper_t0 + i * minutes * 60_000,
                          open=c, high=c + 1.0, low=c - 1.0, close=c, volume=1.0))
    SymInfo(
        prefix="PYTEST", description="Missing Trace Symbol", ticker="TEST",
        currency="USD", period=period, type="crypto",
        mintick=0.01, pricescale=100, minmove=1, pointvalue=1, mincontract=0.0001,
        timezone="UTC", volumetype="base",
        opening_hours=[SymInfoInterval(day=i, start=time(0, 0), end=time(23, 59, 59))
                       for i in range(7)],
        session_starts=[SymInfoSession(day=i, time=time(0, 0)) for i in range(7)],
        session_ends=[SymInfoSession(day=i, time=time(23, 59, 59)) for i in range(7)],
    ).save_toml(path.with_suffix(".toml"))
    return str(path)


def __test_helper_traced_run(runner, trace, security_data=None):
    """Run the script once with the trace on and return the trace rows.

    :param runner: The ``runner`` fixture.
    :param trace: The trace file path.
    :param security_data: The ``--security`` mapping of the run.
    :return: The trace rows, in first-read order.
    """
    import json
    import os
    import sys
    from pathlib import Path

    trace.unlink(missing_ok=True)
    sys.modules.pop(Path(__file__).stem, None)
    os.environ['PYNE_SAVE_SCRIPT_TOML'] = '0'
    os.environ['PYNE_SECURITY_TRACE'] = str(trace)
    try:
        for _candle, _plot in runner(__test_helper_chart_bars(),
                                     security_data=security_data).run_iter():
            pass
    finally:
        os.environ.pop('PYNE_SECURITY_TRACE', None)
    return [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]


def __test_a_missing_chart_symbol_context_is_traced_by_its_security_key__(runner, tmp_path, log):
    """A missing context written as ``""`` is traced as the chart's qualified symbol

    A runtime-resolved context keeps the script's empty symbol in its signal, but
    the data lookup searches the chart's ``PREFIX:TICKER``, so only that spelling is
    a ``--security`` key that provisions it (Footprint strategy, a ``"1S"``
    ``request.security_lower_tf("", ...)`` whose discovery never converged). The
    keys the trace names must turn both contexts into provisioned ones.
    """
    trace = tmp_path / "trace.jsonl"
    rows = __test_helper_traced_run(runner, trace)
    assert [(row["symbol"], row["timeframe"], row["missing"]) for row in rows] == [
        ("PYTEST:TEST", "120", True),
        ("PYTEST:TEST", "60", True),
        ("PYTEST:TEST", "120", True),
        ("PYTEST:TEST", "60", True),
    ]

    feeds = {f"{symbol}:{timeframe}":
             __test_helper_write_feed(tmp_path, timeframe, int(timeframe))
             for symbol, timeframe in {(row["symbol"], row["timeframe"]) for row in rows}}
    rows = __test_helper_traced_run(runner, trace, feeds)
    assert [(row["timeframe"], row["missing"]) for row in rows] == [("120", False),
                                                                    ("60", False)] * 2
    log.info("every chart-symbol context traced by the key that provisions them")


def __test_a_missing_bare_ticker_context_keeps_the_requested_spelling__(runner, tmp_path, log):
    """A missing context requested by the bare ticker says so in ``requested``

    TradingView resolves the bare ticker to its default listing (FX_IDC:EURUSD on a
    CAPITALCOM:EURUSD chart), so a data vendor has to tell it from a request for the
    chart's own instrument, which the searched pair names either way.
    """
    rows = __test_helper_traced_run(runner, tmp_path / "trace.jsonl")
    assert [row["requested"] == "TEST" for row in rows] == [False, False, True, True]
    log.info("the bare ticker's requests are told apart from the chart instrument's")

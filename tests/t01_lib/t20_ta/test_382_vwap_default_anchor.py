"""
@pyne

The default anchor of ``ta.vwap`` is ``timeframe.change("1D")``, from the first bar on.

MEASURED on TradingView (BINANCE:BTCUSDT 240 and its "60" context, 2026-12-03,
20354/20354 bars after the fix):

* the first bar starts the accumulation even when it is not a session open (the
  chart opens at 2017-08-17 04:00): ``ta.vwap(hlc3)`` there is the bar's ``hlc3``;
* a trading day whose opening bars are missing (2018-02-09, first bar 08:00 after an
  exchange outage) resets on its first bar, not on the absent 00:00 bar.
"""
from pynecore.lib import hlc3, plot, script, ta


@script.indicator("VWAP Default Anchor", overlay=True)
def main():
    plot(ta.vwap(hlc3), "vwap")
    plot(hlc3, "hlc3")


def __test_helper_syminfo():
    from pynecore.core.syminfo import SymInfo
    from pynecore.providers.ccxt import CCXTProvider
    # noinspection PyProtectedMember
    opening_hours, session_starts, session_ends = CCXTProvider._create_24_7_sessions()
    return SymInfo(
        prefix="TEST", description="Test", ticker="TEST", currency="USD",
        period='240', type="crypto", mintick=0.01, pricescale=100,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="base",
        mincontract=0.0001,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


def __test_helper_run(script_path, module_key, bars):
    """Run ``main`` over ``bars`` and return the plotted rows."""
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner

    sys.modules.pop(module_key, None)
    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_syminfo())
    return [item[1] for item in runner.run_iter()]


# noinspection PyShadowingNames
def __test_vwap_default_anchor_first_bar_and_gap_day__(script_path, module_key):
    """
    The default-anchor VWAP starts on the first bar and resets on a gap day's first bar.

    * day 1 opens at 04:00 (no 00:00 bar): the first bar already carries the VWAP;
    * day 2 lacks its 00:00 and 04:00 bars: 08:00 resets the VWAP to its own hlc3.
    """
    from pynecore.types.ohlcv import OHLCV

    hour = 3_600_000
    day1 = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    times = [day1 + h * hour for h in (4, 8, 12, 16, 20)] + \
            [day1 + 24 * hour + h * hour for h in (8, 12)]
    bars = [OHLCV(timestamp=t, open=100.0 + i, high=102.0 + i, low=99.0 + i,
                  close=101.0 + i, volume=10.0 + i)
            for i, t in enumerate(times)]
    rows = __test_helper_run(script_path, module_key, bars)

    assert rows[0]['vwap'] == rows[0]['hlc3'], f"first bar: {rows[0]!r}"
    pv = sum(rows[i]['hlc3'] * bars[i].volume for i in range(5))
    vol = sum(bars[i].volume for i in range(5))
    assert abs(rows[4]['vwap'] - pv / vol) < 1e-9, f"day 1 close: {rows[4]!r}"
    assert rows[5]['vwap'] == rows[5]['hlc3'], f"gap day reset: {rows[5]!r}"

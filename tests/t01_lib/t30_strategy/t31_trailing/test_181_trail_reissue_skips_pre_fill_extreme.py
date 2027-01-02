"""
@pyne

Regression test: a trailing exit issued again keeps an extreme before its entry out of the stop.

A limit entry can fill after the bar has been at its high or low. The trail starts at the fill,
and issuing the same exit again on that bar leaves its stop where the walk took it. Every case
is one trade of NASDAQ:AAPL 30m with the prices TradingView gave it (2027-01-02, 5148 trades,
813 of which differed when the bar's own extreme was taken in).
"""
import pytest

from pynecore.lib import bar_index, close, script, strategy, syminfo, volume


@script.strategy(
    "Trail Reissue Skips Pre Fill Extreme",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
)
def main():
    # The volume of bar 0 carries the side: 1 long, 2 short
    if bar_index == 0:
        if volume == 1:
            strategy.entry('E', strategy.long, limit=close - 8 * syminfo.mintick)
        else:
            strategy.entry('E', strategy.short, limit=close + 8 * syminfo.mintick)
    strategy.exit('X', 'E', trail_points=0, trail_offset=50)


def __test_helper_syminfo():
    from pynecore.core.syminfo import SymInfo
    from pynecore.providers.ccxt import CCXTProvider
    # noinspection PyProtectedMember
    opening_hours, session_starts, session_ends = CCXTProvider._create_24_7_sessions()
    return SymInfo(
        prefix="TEST", description="Test", ticker="TEST", currency="USD",
        period='30', type="stock", mintick=0.01, pricescale=100,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="base",
        mincontract=1,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


# side (1 long, 2 short), close of the issue bar, next bars, entry, exit bar and price
__test_helper_cases = [
    pytest.param(2, 77.255,
                 [(77.26, 77.4275, 77.1525, 77.4275),
                  (77.6625, 78.0425, 77.4275, 78.015)],
                 77.34, 2, 77.84, id='short_after_the_low'),
    pytest.param(1, 77.8625,
                 [(77.8675, 77.9375, 77.425, 77.7875),
                  (77.78, 77.7975, 77.2225, 77.3625)],
                 77.78, 2, 77.29, id='long_after_the_high'),
]


@pytest.mark.parametrize('side, issue_close, bars, entry, exit_bar, expected', __test_helper_cases)
def __test_trail_reissue_skips_pre_fill_extreme__(script_path, module_key, side, issue_close,
                                                  bars, entry, exit_bar, expected):
    """A trail issued again on its entry bar exits where TradingView exits."""
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    rows = [
        ((issue_close,) * 4, side),
        *((bar, 0) for bar in bars),
        ((bars[-1][3],) * 4, 0),
    ]
    ohlcv = [
        OHLCV(timestamp=1_704_067_200_000 + i * 1_800_000, open=o, high=h, low=l, close=c,
              volume=float(v))
        for i, ((o, h, l, c), v) in enumerate(rows)
    ]
    runner = ScriptRunner(Path(script_path), iter(ohlcv), __test_helper_syminfo())
    trades = []
    for _candle, _plot, new_closed in runner.run_iter():
        trades.extend(new_closed)

    assert trades, "the trade did not close"
    assert abs(trades[0].entry_price - entry) < 1e-9, trades[0].entry_price
    assert trades[0].exit_bar_index == exit_bar
    assert abs(trades[0].exit_price - expected) < 1e-9, trades[0].exit_price

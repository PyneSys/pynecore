"""
@pyne

Regression test: a trail armed at a close between two ticks starts from the nearest tick.

A trailing exit issued on a bar that closes beyond its activation level is armed at that
close. The prices the trail follows afterwards count as the last whole tick reached, but the
close that arms it counts as its nearest tick. Every case is one bar of NASDAQ:AAPL 30m with
the exit price TradingView gave it (2027-01-02, 7595 trades per probe).
"""
import pytest

from pynecore.lib import bar_index, close, script, strategy, syminfo, volume


@script.strategy(
    "Trail Armed At Half Tick Close",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
)
def main():
    # The volume carries the case: 1 long or 2 short on bar 0, the trail offset on bar 1
    if bar_index == 0:
        if volume == 1:
            strategy.entry('E', strategy.long)
        else:
            strategy.entry('E', strategy.short)
    if bar_index == 1:
        if strategy.position_size > 0:
            strategy.exit('X', 'E', trail_price=close - 5 * syminfo.mintick, trail_offset=volume)
        else:
            strategy.exit('X', 'E', trail_price=close + 5 * syminfo.mintick, trail_offset=volume)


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


# side (1 long, 2 short), offset, close of the issue bar, next bar's OHLC, exit price
__test_helper_cases = [
    pytest.param(1, 0, 77.2775, (77.2775, 77.5025, 77.2475, 77.4475), 77.28,
                 id='long_fills_at_the_open'),
    pytest.param(2, 0, 79.615, (79.6125, 79.6125, 79.4725, 79.55625), 79.61,
                 id='short_fills_at_the_open'),
    pytest.param(1, 1, 74.805, (74.795, 74.8875, 74.4025, 74.8575), 74.80,
                 id='long_with_offset_fills_at_the_open'),
    pytest.param(2, 1, 76.9825, (76.985, 76.985, 76.55, 76.91), 76.99,
                 id='short_with_offset_fills_at_the_open'),
    pytest.param(1, 1, 77.2775, (77.2775, 77.5025, 77.2475, 77.4475), 77.27,
                 id='long_with_offset_fills_at_its_stop'),
]


@pytest.mark.parametrize('side, offset, issue_close, bar, expected', __test_helper_cases)
def __test_trail_armed_at_half_tick_close__(script_path, module_key, side, offset, issue_close,
                                            bar, expected):
    """A trail armed at a close between two ticks exits where TradingView exits."""
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    flat = (issue_close,) * 4
    rows = [(flat, side), (flat, offset), (bar, 1), ((bar[3],) * 4, 1)]
    bars = [
        OHLCV(timestamp=1_704_067_200_000 + i * 1_800_000, open=o, high=h, low=l, close=c,
              volume=float(v))
        for i, ((o, h, l, c), v) in enumerate(rows)
    ]
    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_syminfo())
    trades = []
    for _candle, _plot, new_closed in runner.run_iter():
        trades.extend(new_closed)

    assert len(trades) == 1, f"expected one closed trade, got {len(trades)}"
    assert trades[0].exit_bar_index == 2
    assert abs(trades[0].exit_price - expected) < 1e-9, trades[0].exit_price

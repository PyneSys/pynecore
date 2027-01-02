"""
@pyne

Regression test: a trail issued with a market entry starts from the price the entry filled at.

The first price such a trail sees is the fill price of its entry, slippage included, and not
the bar open. An open at or beyond the stop that leaves fills the exit right there. Every case
is one bar of NASDAQ:AAPL 30m with the prices TradingView gave it (2027-01-02, 7596 trades per
probe).
"""
import pytest

from pynecore.lib import bar_index, close, script, strategy, syminfo, volume


@script.strategy(
    "Trail Starts At Entry Fill",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    slippage=3,
)
def main():
    # The volume of bar 0 carries the case: the trail offset + 1, plus 100 for a short
    if bar_index == 0:
        offset = volume % 100 - 1
        if volume < 100:
            strategy.entry('E', strategy.long)
            strategy.exit('X', 'E', trail_price=close - 5 * syminfo.mintick, trail_offset=offset)
        else:
            strategy.entry('E', strategy.short)
            strategy.exit('X', 'E', trail_price=close + 5 * syminfo.mintick, trail_offset=offset)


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


# side (1 long, 2 short), offset, close of the issue bar, next bars, entry, exit bar and price
__test_helper_cases = [
    pytest.param(1, 7, 68.795,
                 [(68.7875, 69.3375, 67.795, 68.0625)], 68.82, 1, 69.23,
                 id='long_exits_behind_the_high'),
    pytest.param(2, 7, 68.72,
                 [(68.705, 69.3625, 68.415, 69.0325)], 68.68, 1, 68.52,
                 id='short_exits_behind_the_low'),
    pytest.param(2, 7, 74.5275, [(74.5225, 74.625, 74.3625, 74.6025)], 74.49, 1, 74.59,
                 id='short_exits_behind_its_fill'),
    pytest.param(1, 7, 74.6725, [(74.675, 74.6775, 74.5925, 74.6225)], 74.71, 1, 74.61,
                 id='long_exits_behind_its_fill'),
    pytest.param(1, 2, 68.795,
                 [(68.7875, 69.3375, 67.795, 68.0625)], 68.82, 1, 68.76,
                 id='long_open_is_beyond_the_stop'),
    pytest.param(2, 2, 68.72,
                 [(68.705, 69.3625, 68.415, 69.0325)], 68.68, 1, 68.74,
                 id='short_open_is_beyond_the_stop'),
    pytest.param(1, 0, 74.94, [(74.8725, 75.2325, 74.27, 74.845)], 74.9, 1, 74.84,
                 id='only_the_fill_reaches_the_level'),
]


@pytest.mark.parametrize('side, offset, issue_close, bars, entry, exit_bar, expected',
                         __test_helper_cases)
def __test_trail_starts_at_entry_fill__(script_path, module_key, side, offset, issue_close, bars,
                                        entry, exit_bar, expected):
    """A trail issued with a market entry exits where TradingView exits."""
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    rows = [
        ((issue_close,) * 4, offset + 1 + (100 if side == 2 else 0)),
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

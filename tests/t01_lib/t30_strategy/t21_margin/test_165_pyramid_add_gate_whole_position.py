"""
@pyne

Pyramid add judged on the whole position at placement

An entry adding to an open position of its own side is refused at its placement when the
margin of the whole resulting position (the held part valued at the close) exceeds the
equity, even when the add alone fits and the next open would make room for it.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m): How to use Leverage and Margin in
PineScript (3000% sizing at 1.667% margin) admits 106 and refuses 503 pyramid adds,
609/609 against the whole position and 106/609 against the add alone, in both the float
and the tick regime.
"""
import pytest

from pynecore.lib import script, strategy, bar_index


@script.strategy(
    "Pyramid Add Gate Whole Position",
    overlay=True,
    initial_capital=1000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=2,
    margin_long=100,
    margin_short=100,
)
def main():
    if bar_index == 0:
        strategy.entry('L1', strategy.long, qty=6)
    if bar_index == 1:
        strategy.entry('L2', strategy.long, qty=4.1)
    if bar_index == 3:
        strategy.close_all()


def __test_helper_make_syminfo(mintick):
    from pynecore.core.syminfo import SymInfo
    from pynecore.providers.ccxt import CCXTProvider
    # noinspection PyProtectedMember
    opening_hours, session_starts, session_ends = CCXTProvider._create_24_7_sessions()
    return SymInfo(
        prefix="TEST", description="Test", ticker="TEST", currency="USD",
        period='1', type="crypto", mintick=mintick, pricescale=round(1 / mintick),
        minmove=1, pointvalue=1, timezone="UTC", volumetype="base",
        mincontract=0.0001,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


def __test_helper_run(script_path, module_key, rows, mintick):
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000, open=o, high=h, low=l, close=c, volume=100.0)
        for i, (o, h, l, c) in enumerate(rows)
    ]
    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_make_syminfo(mintick))
    trades = []
    for _candle, _plot, new_closed in runner.run_iter():
        trades.extend(new_closed)
    return trades


@pytest.mark.parametrize('mintick', [
    pytest.param(0.01, id='float_regime'),
    pytest.param(1e-6, id='tick_regime'),
])
def __test_add_refused_when_whole_position_exceeds_equity__(script_path, module_key, mintick):
    """
    A pyramid add whose whole position needs more margin than the equity never fills.

    Equity 1000, L1 holds 6 at 100. L2 (4.1) alone needs 410, the whole position 1010 at
    the placement close 100. The next open at 95 would fit the fill (600 + 389.5), so only
    the placement gate keeps L2 out; a mintick of 1e-6 puts the 1000 USD equity at 1e9
    ticks, the tick regime.
    """
    flat = (100.0, 100.0, 100.0, 100.0)
    low = (95.0, 95.0, 95.0, 95.0)
    rows = [flat, flat, low, low, low, low]
    trades = __test_helper_run(script_path, module_key, rows, mintick)

    shape = [(t.entry_id, round(abs(t.size), 6), round(t.entry_price, 2)) for t in trades]
    assert shape == [('L1', 6.0, 100.0)], shape

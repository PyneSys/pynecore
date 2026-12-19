"""
@pyne

Pyramid add judged at its fill on the placement account

At its fill a pyramid add is judged against the account as it stood when the script placed
it: the equity and the held position's margin at that close, plus the add's own margin at
the fill price.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 100% margin, 4 x 4080 market adds sized
0 to 1.2 USD under the placement-close limit, longs and shorts, 1e5 and 5e3 capital):
this law decides 16320/16320 fills; the whole position at the fill price against the
equity there decides the shorts 2968/4080 and 4068/4080, as both their margin and their
loss grow with the price.
"""
import pytest

from pynecore.lib import script, strategy, bar_index


@script.strategy(
    "Pyramid Add Fill Placement Funds",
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
        strategy.entry('S1', strategy.short, qty=6)
    if bar_index == 1:
        strategy.entry('S2', strategy.short, qty=3.95)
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
def __test_short_add_fills_on_placement_funds__(script_path, module_key, mintick):
    """
    A short add whose open moves against the position fills on its placement funds.

    Equity 1000, S1 holds 6 short at 100, S2 (3.95) placed at the close 100. At the open
    101 the placement account needs 600 + 398.95 = 998.95 of the 1000; the whole position
    at the open needs 1004.95, more than the equity both at the close and at the open.
    Once filled, the margin call at that open trims the oldest trade, as on TradingView.
    """
    flat = (100.0, 100.0, 100.0, 100.0)
    up = (101.0, 101.0, 101.0, 101.0)
    rows = [flat, flat, up, up, up, up]
    trades = __test_helper_run(script_path, module_key, rows, mintick)

    shape = [(t.entry_id, t.exit_comment or None, round(abs(t.size), 6), round(t.entry_price, 2))
             for t in trades]
    assert shape == [
        ('S1', 'Margin call', 0.4336, 100.0),
        ('S1', None, 5.5664, 100.0),
        ('S2', None, 3.95, 101.0),
    ], shape

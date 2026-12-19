"""
@pyne

A margin call at the bar's first extreme is booked before a trailing exit on the next segment

A short entered at the open of an open -> high -> low bar is short of margin at the high.
TradingView liquidates part of it there, and the trailing exit that activates on the way down
closes only the rest. The trailing leg must not walk the second segment (high -> low) before
the margin-call checkpoint at the high.
MEASURED on the wild `Hybrid: RSI + Breakout + Dashboard` (CAPITALCOM:EURUSD 30m, a 100% equity
short with a near-zero `trail_points` / `trail_offset`): 2025-01-08 08:00 liquidates 550
contracts at the high and trails out the remaining 96234.8 one tick below the open, on 343/343
such bars.
"""
from pynecore.lib import script, strategy, bar_index


@script.strategy(
    "Margin Call At First Extreme Precedes Trailing Exit",
    overlay=True,
    initial_capital=100000,
    margin_short=100,
)
def main():
    if bar_index == 0:
        strategy.entry('S', strategy.short, qty=1000)
    strategy.exit('X', from_entry='S', trail_points=0.001, trail_offset=0.001)
    return {"psize": strategy.position_size}


def __test_helper_make_syminfo():
    from pynecore.core.syminfo import SymInfo
    from pynecore.providers.ccxt import CCXTProvider
    # noinspection PyProtectedMember
    opening_hours, session_starts, session_ends = CCXTProvider._create_24_7_sessions()
    return SymInfo(
        prefix="TEST", description="Test", ticker="TEST", currency="USD",
        period='1', type="crypto", mintick=0.01, pricescale=100,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="base",
        mincontract=0.0001,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


# noinspection PyShadowingNames
def __test_margin_call_at_high_before_trailing_exit__(script_path, module_key):
    """
    The short is cut at the high first, and the trailing exit closes only the rest.
    """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    rows = [
        (100.00, 100.00, 100.00, 100.00),
        # open -> high -> low: the high (1.00 away) is nearer the open than the low (2.00)
        (100.00, 101.00, 98.00, 99.00),
        (99.00, 99.00, 99.00, 99.00),
    ]
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000, open=o, high=h, low=l, close=c, volume=100.0)
        for i, (o, h, l, c) in enumerate(rows)
    ]
    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_make_syminfo())
    trades = []
    for _candle, _plot, new_closed in runner.run_iter():
        trades.extend(new_closed)

    assert [(trade.exit_id or trade.exit_comment, round(trade.exit_price, 6))
            for trade in trades] == [('Margin call', 101.0), ('X', 99.99)]
    cut, rest = trades
    assert cut.size < 0 and rest.size < 0
    assert abs(cut.size + rest.size + 1000.0) < 1e-9
    assert not runner.script.position.open_trades

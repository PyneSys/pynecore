"""
@pyne

Unchanged exit re-issue on a shared price level

An unchanged ``strategy.exit`` re-issue keeps its place ahead of an order that joined
its price level later, also when the bar GAPS through the level.

MEASURED on TradingView (NASDAQ:AAPL D, 2026-12-29): leg A alone on a level and re-issued
on every bar, leg B issued once and joining it; 18 of 18 opens beyond the level that came
after such a re-issue fill A before B, the same as with nothing or both re-issued.
"""
from pynecore.lib import bar_index, script, strategy


@script.strategy(
    "Exit Unchanged Re-issue Shared Level",
    overlay=True,
    initial_capital=100000,
    default_qty_type=strategy.fixed,
    default_qty_value=2,
    pyramiding=1,
)
def main():
    if bar_index == 0:
        strategy.entry('L', strategy.long)
    if bar_index >= 1:
        strategy.exit('A', from_entry='L', qty=1, stop=95.0)
    if bar_index == 3:
        strategy.exit('B', from_entry='L', qty=1, stop=95.0)


def __test_helper_syminfo():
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


def __test_helper_run(script_path, module_key, rows):
    """Run ``main`` over ``rows`` and return the closed trades."""
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)
    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000, open=o, high=h, low=lo, close=c, volume=100.0)
        for i, (o, h, lo, c) in enumerate(rows)
    ]
    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_syminfo())
    trades = []
    for _candle, _plot, new_closed in runner.run_iter():
        trades.extend(new_closed)
    return trades


# noinspection PyShadowingNames
def __test_exit_unchanged_reissue_keeps_its_place_on_shared_level__(script_path, module_key):
    """
    On a gap bar the leg re-issued unchanged fills ahead of the leg that joined its level.

    * bar 1: 'L' fills at 100, 2 units; 'A' (qty 1, stop 95) rests alone on its level.
    * bar 3: 'A' is re-issued, then 'B' (qty 1, stop 95) is issued ONCE and lands
      on the same level behind it.
    * bar 4: 'A' is re-issued unchanged while 'B' shares its level.
    * bar 5: opens at 90, below the level: 'A' fills first, then 'B'.
    """
    rows = [
        # open,  high,  low,   close
        (100.0, 100.5, 99.5, 100.0),  # bar 0 - entry signal
        (100.0, 100.5, 99.5, 100.0),  # bar 1 - 'L' fills @100, 'A' placed
        (100.0, 100.5, 99.5, 100.0),  # bar 2 - 'A' re-issued unchanged
        (100.0, 100.5, 99.5, 100.0),  # bar 3 - 'A' re-issued, 'B' placed on its level
        (100.0, 100.5, 99.5, 100.0),  # bar 4 - 'A' re-issued next to 'B'
        (90.0, 90.5, 89.5, 90.0),     # bar 5 - gaps down through 95
        (90.0, 90.5, 89.5, 90.0),     # bar 6 - tail
    ]
    trades = __test_helper_run(script_path, module_key, rows)

    assert [trade.exit_id for trade in trades] == ['A', 'B'], (
        f"the re-issued leg must keep its place ahead of the later one, "
        f"got {[trade.exit_id for trade in trades]!r}"
    )
    for trade in trades:
        assert trade.exit_bar_index == 5, f"{trade.exit_id} exit bar {trade.exit_bar_index}"
        assert abs(trade.exit_price - 90.0) < 1e-9, f"{trade.exit_id} exit price {trade.exit_price}"
        assert abs(abs(trade.size) - 1.0) < 1e-9, f"{trade.exit_id} size {trade.size}"

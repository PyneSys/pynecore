"""
@pyne

Regression test: a short's ``trail_price`` rounds DOWN, and an issue bar closing ON it arms the trail.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, an entry every 20 bars and
``strategy.exit(trail_price=avg * 0.9993)``, 616 trades): the activation fills
land on the tick BELOW an off-grid level, mirroring the long side (see
``test_064_trail_price_rounds_away_long.py``). Three entry bars of that probe
closed exactly on the rounded level while the exit was issued at their close;
TradingView carried an armed stop out of each and filled it at the next bar's
open, so a close ON the level has reached it. ``trail_offset=-5`` gave the trade
list of ``trail_offset=0``.
"""
from pynecore.lib import bar_index, script, strategy


@script.strategy(
    "Trail Price Rounds Away Short",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
)
def main():
    if (bar_index == 0 or bar_index == 3) and strategy.position_size == 0:
        strategy.entry('S', strategy.short)
    if strategy.position_size < 0:
        # Trade 1 trails with offset 0, trade 2 with a negative offset
        offset = 0 if bar_index < 3 else -50
        strategy.exit('X', 'S', trail_price=strategy.position_avg_price - 1.004,
                      trail_offset=offset)


def _make_syminfo():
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


def __test_trail_price_rounds_down_and_close_on_level_arms__(script_path, module_key):
    """
    The short trails arm at 98.99, the off-grid 98.996 rounded down.

    * bar 0 / bar 3: entry signal, filled at the next bar's open, 100.00.
    * bar 1: the entry bar closes exactly on 98.99 while the exit is issued:
      the trail arms there and bar 2, opening at 99.20 above the carried stop,
      fills at that open. Not arming at the close lets bar 2's falling leg arm
      and fill at 98.99 instead.
    * bar 5: the path falls through the level; trade 2 (offset -50) fills on
      the arming tick, 98.99. Rounding the level up would fill at 99.00, a stop
      50 ticks below the water mark at 98.50 or lower.
    """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    rows = [
        # open,   high,   low,    close
        (100.00, 100.00, 100.00, 100.00),  # bar 0 - entry signal
        (100.00, 100.10, 98.90, 98.99),    # bar 1 - entry fill, closes ON 98.99
        (99.20, 99.30, 98.50, 98.80),      # bar 2 - opens above the armed stop
        (100.00, 100.00, 100.00, 100.00),  # bar 3 - second entry signal
        (100.00, 100.20, 99.90, 100.10),   # bar 4 - entry fill, exit issued
        (99.50, 99.60, 98.00, 98.50),      # bar 5 - falls through 98.996: arm + fill
        (98.50, 98.60, 98.40, 98.50),      # bar 6 - tail
    ]
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000, open=o, high=h, low=l, close=c, volume=100.0)
        for i, (o, h, l, c) in enumerate(rows)
    ]

    runner = ScriptRunner(Path(script_path), iter(bars), _make_syminfo())
    trades = []
    for _candle, _plot, new_closed in runner.run_iter():
        trades.extend(new_closed)

    assert len(trades) == 2, f"expected two closed trades, got {len(trades)}"
    first, second = trades
    assert first.exit_bar_index == 2 and abs(first.exit_price - 99.20) < 1e-9, (
        f"the trail armed at the bar 1 close must fill at the bar 2 open, 99.20, "
        f"got {first.exit_price} on bar {first.exit_bar_index}"
    )
    assert second.exit_bar_index == 5 and abs(second.exit_price - 98.99) < 1e-9, (
        f"the fill must land on the activation level rounded down, 98.99, "
        f"got {second.exit_price} on bar {second.exit_bar_index}"
    )

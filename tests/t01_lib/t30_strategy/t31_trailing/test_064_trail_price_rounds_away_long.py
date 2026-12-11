"""
@pyne

Regression test: a long's ``trail_price`` rounds UP, and a negative ``trail_offset`` trails as 0.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, an entry every 20 bars and
``strategy.exit(trail_price=avg * 1.0007)``, 623 trades): the activation fills
land on the tick ABOVE an off-grid level, the way a ``trail_points`` level and a
long's take-profit limit round, on 623 of 623 trades. Rounding it down, like a
long's stop, missed 507 of them by one tick. The same probe with
``trail_offset=-5`` gave the trade list of ``trail_offset=0`` trade for trade:
the stop never sits above the water mark. The Wild script Strategy
Template[Benson] (``trail_offset=-avg * 0.05``) exposed both. A probe issuing
``trail_price=close`` from the entry-fill bar (1211 trades) showed that a close
exactly ON the level arms the trail there: TradingView filled every trade whose
next bar opened below the level at that open, not at the level.
"""
from pynecore.lib import bar_index, script, strategy


@script.strategy(
    "Trail Price Rounds Away Long",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
)
def main():
    if (bar_index == 0 or bar_index == 3 or bar_index == 6) and strategy.position_size == 0:
        strategy.entry('L', strategy.long)
    if strategy.position_size > 0:
        # Trade 1 trails with offset 0, trades 2 and 3 with a negative offset
        offset = 0 if bar_index < 3 else -50
        strategy.exit('X', 'L', trail_price=strategy.position_avg_price + 1.004,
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


def __test_trail_price_rounds_up_and_negative_offset_trails_as_zero__(script_path, module_key):
    """
    The long trails arm at 101.01, the off-grid 101.004 rounded up.

    * bar 0 / bar 3: entry signal, filled at the next bar's open, 100.00.
    * bar 1 / bar 4: exit issued with ``trail_price`` 101.004 (off the 0.01 grid).
    * bar 2 / bar 5: the path rises through the level to 101.50 and arms the
      trail. Trade 1 (offset 0) fills on the arming tick, 101.01; rounding the
      level down would fill at 101.00. Trade 2 (offset -50) fills there too; a
      stop 50 ticks above the water mark would fill at 101.51 or 101.50.
    * bar 7: the third entry bar closes exactly on 101.01 while the exit is
      issued: the trail arms there and bar 8, opening at 100.80 below the
      carried stop, fills at that open. Not arming at the close lets bar 8's
      rising leg arm and fill at 101.01 instead.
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
        (100.00, 100.20, 99.90, 100.10),   # bar 1 - entry fill, exit issued
        (100.50, 101.50, 100.40, 100.60),  # bar 2 - pierces 101.004: arm + fill
        (100.00, 100.00, 100.00, 100.00),  # bar 3 - second entry signal
        (100.00, 100.20, 99.90, 100.10),   # bar 4 - entry fill, exit issued
        (100.50, 101.50, 100.40, 100.60),  # bar 5 - pierces 101.004: arm + fill
        (100.00, 100.00, 100.00, 100.00),  # bar 6 - third entry signal
        (100.00, 101.05, 99.95, 101.01),   # bar 7 - entry fill, closes ON 101.01
        (100.80, 101.20, 100.70, 100.90),  # bar 8 - opens below the armed stop
        (100.90, 101.00, 100.80, 100.90),  # bar 9 - tail
    ]
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000, open=o, high=h, low=l, close=c, volume=100.0)
        for i, (o, h, l, c) in enumerate(rows)
    ]

    runner = ScriptRunner(Path(script_path), iter(bars), _make_syminfo())
    trades = []
    for _candle, _plot, new_closed in runner.run_iter():
        trades.extend(new_closed)

    assert len(trades) == 3, f"expected three closed trades, got {len(trades)}"
    for trade, exit_bar in zip(trades[:2], (2, 5)):
        assert trade.exit_bar_index == exit_bar, (
            f"the trail must arm and fill on bar {exit_bar}, got bar {trade.exit_bar_index}"
        )
        assert abs(trade.exit_price - 101.01) < 1e-9, (
            f"the fill must land on the activation level rounded up, 101.01, "
            f"got {trade.exit_price}"
        )
    third = trades[2]
    assert third.exit_bar_index == 8 and abs(third.exit_price - 100.80) < 1e-9, (
        f"the trail armed at the bar 7 close must fill at the bar 8 open, 100.80, "
        f"got {third.exit_price} on bar {third.exit_bar_index}"
    )

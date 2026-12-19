"""
@pyne

Regression test: a changed ``trail_offset`` keeps the armed trail and moves its stop behind the same water mark.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, ``process_orders_on_close``, an
entry every 40 bars and ``strategy.exit(trail_price=avg * 1.0008, trail_offset=...)``
re-issued every bar with the offset alternating 10 / 25 ticks, 428 trades): a
re-issue that only changes the offset keeps the armed leg and its water mark, and
the stop is set the new offset behind that mark, looser as well as tighter. A stop
the smaller offset moves past the close fills at the close of the re-issue bar.
The probe matched 428/428 trades this way; re-arming the leg from the close on
every offset change (the old rule) missed 78. The Wild script Super 8 - 30M BTC
(``trail_offset = 0.003 * high / syminfo.mintick``) exposed it on
CAPITALCOM:EURUSD 30.
"""
from pynecore.lib import bar_index, script, strategy


@script.strategy(
    "Trail Offset Change Keeps Water Mark",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    process_orders_on_close=True,
)
def main():
    if (bar_index == 0 or bar_index == 3) and strategy.position_size == 0:
        strategy.entry('L', strategy.long)
    # 50 ticks issued on even bars, 10 on odd ones
    offset = 50 if bar_index % 2 == 0 else 10
    strategy.exit('X', 'L', trail_price=101.0, trail_offset=offset)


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


def __test_trail_offset_change_keeps_water_mark__(script_path, module_key):
    """
    A smaller offset fills at the re-issue close, a larger one loosens the carried stop.

    * bar 0: entry, filled at the close (100.00); the leg is issued with 50 ticks.
    * bar 1: rises to 101.60 and arms the trail (stop 101.10), closes at 101.30.
      The close re-issues it with 10 ticks: the stop moves to 101.50, past the
      close, and fills at the close, 101.30. Re-arming from the close would fill
      at 101.20 on bar 2; without the close fill bar 2 would gap through at its
      open.
    * bar 3: second entry at the close (100.00), issued with 10 ticks.
    * bar 4: arms, water mark 101.60, stop 101.50; closes at 101.55 and the 50-tick
      re-issue loosens the stop to 101.10.
    * bar 5: opens at 101.45 and falls to 101.00: the fill is 101.10. A stop that
      only tightens would fill at the 101.45 open, re-arming from the close at
      101.05.
    """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    rows = [
        # open,   high,   low,    close
        (100.00, 100.00, 100.00, 100.00),  # bar 0 - entry filled at the close
        (100.20, 101.60, 100.10, 101.30),  # bar 1 - arms; 10-tick re-issue fills at the close
        (101.30, 101.40, 100.90, 101.00),  # bar 2 - fill bar of the old rule
        (100.00, 100.00, 100.00, 100.00),  # bar 3 - second entry filled at the close
        (100.20, 101.60, 100.10, 101.55),  # bar 4 - arms; 50-tick re-issue loosens the stop
        (101.45, 101.50, 101.00, 101.20),  # bar 5 - falls through the loosened stop
        (101.20, 101.30, 101.10, 101.20),  # bar 6 - tail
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
    assert first.exit_bar_index == 1 and abs(first.exit_price - 101.30) < 1e-9, (
        f"the 10-tick re-issue must fill at the bar 1 close, 101.30, "
        f"got {first.exit_price} on bar {first.exit_bar_index}"
    )
    assert second.exit_bar_index == 5 and abs(second.exit_price - 101.10) < 1e-9, (
        f"the 50-tick re-issue must loosen the stop to 101.10 behind the 101.60 water mark, "
        f"got {second.exit_price} on bar {second.exit_bar_index}"
    )

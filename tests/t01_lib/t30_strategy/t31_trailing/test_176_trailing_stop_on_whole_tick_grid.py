"""
@pyne

Regression test: a trailing stop is rounded to the whole tick grid, not like ``math.round_to_mintick``.

Below a mintick of 1 the Pine builtin ``math.round_to_mintick`` keeps the integer part
apart and divides by ``1 / mintick`` last, which at mintick 1e-5 lands one ulp above the
nearest double of many tick prices (1.14712 -> 1.1471200000000001). TradingView's engine
does not round a trailing stop that way: on CAPITALCOM:EURUSD four trailing strategies of
the Wild corpus (Amazing Crossover System, RSI versus SMA, Strategy Code Example - Risk
Management, Price Divergence Strategy) lost their exact quantities and net profit when the
stop followed the builtin, and were bit-exact again on ``units * minmove / pricescale``.
"""
from pynecore.lib import bar_index, script, strategy


@script.strategy(
    "Trailing Stop On Whole Tick Grid",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
)
def main():
    if bar_index == 0:
        strategy.entry('S', strategy.short)
    if strategy.position_size < 0:
        strategy.exit('X', 'S', trail_points=1, trail_offset=10)


def __test_helper_syminfo():
    from pynecore.core.syminfo import SymInfo
    from pynecore.providers.ccxt import CCXTProvider
    # noinspection PyProtectedMember
    opening_hours, session_starts, session_ends = CCXTProvider._create_24_7_sessions()
    return SymInfo(
        prefix="TEST", description="Test", ticker="TEST", currency="USD",
        period='1', type="forex", mintick=0.00001, pricescale=100000,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="base",
        mincontract=0.01,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


def __test_short_trail_fills_on_a_high_exactly_at_the_grid_stop__(script_path, module_key):
    """
    A short's trailing stop at 1.14712 fills on a high of exactly 1.14712.

    * bar 0: entry signal; bar 1: short filled at 1.15, exit issued (activation one tick
      below the entry, offset 10 ticks).
    * bar 2: the trail arms at the open and follows the low down to 1.14702, so the stop
      is ``1.14702 + 10 ticks`` = 1.14712 on the grid.
    * bar 3: the high touches exactly 1.14712 and fills the stop. The builtin's rounding,
      1.1471200000000001, sits above that high and lets the short survive to bar 4.
    """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    rows = [
        # open,   high,    low,     close
        (1.15000, 1.15000, 1.15000, 1.15000),  # bar 0 - entry signal
        (1.15000, 1.15010, 1.14990, 1.15000),  # bar 1 - entry fill, exit issued
        (1.14800, 1.14800, 1.14702, 1.14705),  # bar 2 - arms, water mark 1.14702
        (1.14706, 1.14712, 1.14704, 1.14708),  # bar 3 - high exactly on the stop
        (1.14710, 1.14730, 1.14705, 1.14720),  # bar 4 - pierces any stop
        (1.14720, 1.14720, 1.14720, 1.14720),  # bar 5 - tail
    ]
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000, open=o, high=h, low=l, close=c, volume=100.0)
        for i, (o, h, l, c) in enumerate(rows)
    ]

    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_syminfo())
    trades = []
    for _candle, _plot, new_closed in runner.run_iter():
        trades.extend(new_closed)

    assert len(trades) == 1, f"expected one closed trade, got {len(trades)}"
    assert trades[0].exit_bar_index == 3, (
        f"the stop on the grid must fill on bar 3, got bar {trades[0].exit_bar_index}"
    )
    assert abs(trades[0].exit_price - 1.14712) < 1e-12, (
        f"the fill must land on the stop, 1.14712, got {trades[0].exit_price}"
    )

"""
@pyne

A take-profit an entry fill activated mid-bar waits for the fill-limits verification too.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-16, 8122 one-bar limit
entries with a take-profit 0..5 ticks away placed together, N = 2): an exit leg
activated by its entry's fill obeys the same law as a resting limit -- it fills
at its level where the path trades N ticks past it, also when that point is the
bar open reached again on the way back from the first extreme, and at an open
already N ticks past on a later bar.
"""
from pynecore.lib import bar_index, script, strategy


@script.strategy(
    "Fill Limits Assumption Bracket",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    backtest_fill_limits_assumption=2,
)
def main():
    if bar_index == 0:
        strategy.entry('L', strategy.long, limit=100.0)
        strategy.exit('X', 'L', limit=100.10)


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


def __test_helper_summary(trades):
    return [(t.entry_bar_index, round(t.entry_price, 8), t.exit_bar_index, round(t.exit_price, 8))
            for t in trades]


# noinspection PyShadowingNames
def __test_activated_take_profit_skips_a_close_short_of_n_ticks__(script_path, module_key):
    """A take-profit activated mid-bar skips a close 1 tick past it; an open 2 past fills it.

    * bar 1: high first (100.05 -> 100.08), then down to 99.90: the entry fills at
      100.00 and activates the take-profit 100.10. The closing ascent ends at
      100.11, one tick past -- no exit.
    * bar 2: opens at 100.12, two ticks past -- the exit fills at the open.
    """
    rows = [
        # open,  high,   low,    close
        (100.50, 100.60, 100.40, 100.50),  # bar 0 - orders placed
        (100.05, 100.08, 99.90, 100.11),  # bar 1 - entry; close 1 tick past the TP
        (100.12, 100.20, 100.05, 100.15),  # bar 2 - open 2 ticks past: exit
        (100.15, 100.20, 100.10, 100.15),  # bar 3 - tail
    ]
    trades = __test_helper_run(script_path, module_key, rows)
    assert __test_helper_summary(trades) == [(1, 100.0, 2, 100.12)], (
        f"got {__test_helper_summary(trades)!r}")


# noinspection PyShadowingNames
def __test_activated_take_profit_at_the_open_fills_at_its_level__(script_path, module_key):
    """A take-profit whose verification level is the bar open fills at its level on the way back.

    * bar 1: opens at 100.12, low first: the entry fills at 100.00 on the way down
      to 99.95 and activates the take-profit 100.10 (verified at 100.12). The way
      back up reaches 100.12 -- the open -- continuously, so the exit fills at its
      level 100.10, not at the open as a gap would.
    """
    rows = [
        # open,  high,   low,    close
        (100.50, 100.60, 100.40, 100.50),  # bar 0 - orders placed
        (100.12, 100.40, 99.95, 100.30),  # bar 1 - entry, then the TP at the open level
        (100.30, 100.40, 100.20, 100.30),  # bar 2 - tail
    ]
    trades = __test_helper_run(script_path, module_key, rows)
    assert __test_helper_summary(trades) == [(1, 100.0, 1, 100.1)], (
        f"got {__test_helper_summary(trades)!r}")

"""
@pyne

``backtest_fill_limits_assumption`` makes a limit wait until price trades N ticks past it.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-16): one-bar limit orders
placed -10..+29 ticks from the close, N = 0, 1, 2 and 3, 8122 orders each, entries
and ``strategy.exit`` take-profits alike, no exception. With T the level moved N
ticks in the favourable direction: an open at or past T fills at the open; a path
that reaches T (T included) fills at the limit level; a price past the level by
fewer than N ticks fills nothing, and an open 1..N-1 ticks past the level is no gap
fill -- the path still has to reach T, and the fill is the level.
"""
from pynecore.lib import bar_index, script, strategy


@script.strategy(
    "Fill Limits Assumption",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    backtest_fill_limits_assumption=2,
)
def main():
    if bar_index == 0:
        strategy.entry('L', strategy.long, limit=100.0)
        strategy.exit('X', 'L', limit=101.0)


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
def __test_limit_fills_only_once_price_is_n_ticks_past__(script_path, module_key):
    """A limit 1 tick past its level stays open; exactly N ticks past fills it at the level.

    * bar 1: the low is 99.99, one tick under the buy limit 100.00 -- no fill.
    * bar 2: the low is 99.98, two ticks under -- the entry fills at 100.00.
    * bar 3: the high is 101.01, one tick over the take-profit 101.00 -- no exit.
    * bar 4: the high is 101.02 -- the take-profit fills at 101.00.
    """
    rows = [
        # open,  high,   low,    close
        (100.50, 100.60, 100.40, 100.50),  # bar 0 - orders placed
        (100.30, 100.40, 99.99, 100.20),  # bar 1 - 1 tick past the entry level
        (100.20, 100.30, 99.98, 100.10),  # bar 2 - 2 ticks past: entry
        (100.50, 101.01, 100.40, 100.90),  # bar 3 - 1 tick past the take-profit
        (100.90, 101.02, 100.80, 101.00),  # bar 4 - 2 ticks past: exit
        (101.00, 101.10, 100.90, 101.00),  # bar 5 - tail
    ]
    trades = __test_helper_run(script_path, module_key, rows)
    assert __test_helper_summary(trades) == [(2, 100.0, 4, 101.0)], (
        f"got {__test_helper_summary(trades)!r}")


# noinspection PyShadowingNames
def __test_open_fills_at_itself_only_from_n_ticks_past__(script_path, module_key):
    """An open 1 tick past the level fills at the level; an open N ticks past fills at the open.

    * bar 1: opens at 99.99, one tick under the buy limit, and dips to 99.98 -- the
      entry fills at its level 100.00, not at the open.
    * bar 2: opens at 101.02, two ticks over the take-profit 101.00 -- the exit
      fills at the open.
    """
    rows = [
        # open,  high,   low,    close
        (100.50, 100.60, 100.40, 100.50),  # bar 0 - orders placed
        (99.99, 100.05, 99.98, 100.00),  # bar 1 - open 1 tick past, path 2 ticks
        (101.02, 101.10, 101.00, 101.05),  # bar 2 - open 2 ticks past the take-profit
        (101.05, 101.10, 101.00, 101.05),  # bar 3 - tail
    ]
    trades = __test_helper_run(script_path, module_key, rows)
    assert __test_helper_summary(trades) == [(1, 100.0, 2, 101.02)], (
        f"got {__test_helper_summary(trades)!r}")

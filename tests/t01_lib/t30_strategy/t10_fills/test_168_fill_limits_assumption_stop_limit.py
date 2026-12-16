"""
@pyne

A stop-limit's limit, triggered mid-bar, waits for the fill-limits verification too.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-16, 8121 one-bar stop-limit
orders, stop 20 ticks from the limit, N = 2 against N = 0): once the stop
triggers, the limit fills only where the price trades N ticks past it, at the
limit level, or at an open that is already N ticks past.
"""
from pynecore.lib import bar_index, script, strategy


@script.strategy(
    "Fill Limits Assumption Stop-Limit",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    backtest_fill_limits_assumption=2,
)
def main():
    if bar_index == 0:
        strategy.entry('S', strategy.short, stop=99.80, limit=100.00)
    if bar_index == 3:
        strategy.close('S')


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
def __test_triggered_stop_limit_waits_n_ticks_past_its_limit__(script_path, module_key):
    """A triggered sell stop-limit skips a close 1 tick over its limit, fills at an open 2 over.

    * bar 1: opens at its high 100.01 and falls to 99.79, triggering the stop 99.80;
      the closing ascent ends at 100.01, one tick over the limit 100.00 -- no fill.
    * bar 2: opens at 100.05, past the verification level 100.02 -- fills at the open.
    * bar 3: ``strategy.close`` -- the trade closes at the bar 4 open.
    """
    rows = [
        # open,  high,   low,    close
        (100.50, 100.60, 100.40, 100.50),  # bar 0 - stop-limit placed
        (100.01, 100.01, 99.79, 100.01),  # bar 1 - stop triggers, close 1 tick past
        (100.05, 100.10, 100.00, 100.05),  # bar 2 - open 5 ticks past: entry
        (100.05, 100.10, 100.00, 100.05),  # bar 3 - close signal
        (100.00, 100.10, 99.95, 100.00),  # bar 4 - close fills at the open
    ]
    trades = __test_helper_run(script_path, module_key, rows)
    assert __test_helper_summary(trades) == [(2, 100.05, 4, 100.0)], (
        f"got {__test_helper_summary(trades)!r}")


# noinspection PyShadowingNames
def __test_triggered_stop_limit_at_the_open_fills_at_its_level__(script_path, module_key):
    """A stop-limit whose verification level is the bar open fills at its limit on the way back.

    TradingView, 2025-02-27 20:00 on CAPITALCOM:EURUSD 30 (and 15 more such bars):
    the short opens 2 ticks over its limit, triggers its stop on the way down and
    fills at the limit, not at the open.

    * bar 1: opens at 100.02, low first: the stop 99.80 triggers on the way down to
      99.79; the way back up reaches 100.02 -- the open -- continuously, so the
      entry fills at its limit 100.00.
    * bar 3: ``strategy.close`` -- the trade closes at the bar 4 open.
    """
    rows = [
        # open,  high,   low,    close
        (100.50, 100.60, 100.40, 100.50),  # bar 0 - stop-limit placed
        (100.02, 100.40, 99.79, 99.90),  # bar 1 - stop, then the limit at the open level
        (99.90, 100.00, 99.80, 99.90),  # bar 2
        (99.90, 100.00, 99.80, 99.90),  # bar 3 - close signal
        (99.95, 100.00, 99.80, 99.90),  # bar 4 - close fills at the open
    ]
    trades = __test_helper_run(script_path, module_key, rows)
    assert __test_helper_summary(trades) == [(1, 100.0, 4, 99.95)], (
        f"got {__test_helper_summary(trades)!r}")

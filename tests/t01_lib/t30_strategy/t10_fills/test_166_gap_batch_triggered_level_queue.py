"""
@pyne

A bar-open gap fills each exit in the queue of the level the gap TRIGGERED.

MEASURED on TradingView (BINANCE:BTCUSDT 240, 2022-05-26 16:00, SSL Hybrid + QQE
Strategy): three short exits share one stop (``strategy.position_avg_price``) and
have take-profit limits in the reverse order of their issue. The bar opens above
the stop, and the three fill in the stop's queue order, each closing its own entry
under FIFO. Ranking an exit by its first level in the book (the lowest one, the
limit of a short exit) would fill them in reverse and split the oldest entry
between them.
"""
from pynecore.lib import bar_index, script, strategy


@script.strategy(
    "Gap Batch Triggered Level Queue",
    overlay=True,
    initial_capital=100000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=2,
)
def main():
    if bar_index == 0:
        strategy.entry('E1', strategy.short, qty=2)
        strategy.entry('E2', strategy.short, qty=1)
    if bar_index >= 1:
        strategy.exit('X1', from_entry='E1', stop=105.0, limit=90.0)
        strategy.exit('X2', from_entry='E2', stop=105.0, limit=80.0)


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
def __test_gap_fills_exits_in_the_triggered_stop_queue__(script_path, module_key):
    """
    Exits sharing a gapped-through stop fill in that stop's queue order.

    * bar 1: 'E1' (2) and 'E2' (1) fill short at 100; 'X1' then 'X2' rest on the
      shared stop 105, their limits at 90 and 80.
    * bar 3: opens at 110, above the stop. 'X1' fills first and closes 'E1' whole,
      then 'X2' closes 'E2'.
    """
    rows = [
        # open,  high,  low,   close
        (100.0, 100.5, 99.5, 100.0),  # bar 0 - entry signals
        (100.0, 100.5, 99.5, 100.0),  # bar 1 - entries fill @100, exits placed
        (100.0, 100.5, 99.5, 100.0),  # bar 2 - exits re-issued
        (110.0, 110.5, 109.5, 110.0),  # bar 3 - gaps up through 105
        (110.0, 110.5, 109.5, 110.0),  # bar 4 - tail
    ]
    trades = __test_helper_run(script_path, module_key, rows)

    assert [(t.entry_id, t.exit_id, abs(t.size)) for t in trades] == [
        ('E1', 'X1', 2.0), ('E2', 'X2', 1.0)], (
        f"got {[(t.entry_id, t.exit_id, t.size) for t in trades]!r}")
    for trade in trades:
        assert trade.exit_bar_index == 3, f"{trade.exit_id} exit bar {trade.exit_bar_index}"
        assert abs(trade.exit_price - 110.0) < 1e-9, f"{trade.exit_id} exit {trade.exit_price}"

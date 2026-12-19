"""
@pyne

Regression test: with ``process_orders_on_close`` a trail the re-issue arms at the close fills at that close.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, ``process_orders_on_close``, an
entry every 10 bars and ``strategy.exit(trail_price=close, trail_offset=0)``
issued from the bar after the fill, 2448 trades): the re-issue arms the leg at
the close with its stop on the close, and TradingView fills it at that close on
every trade. Carrying it to the next bar's open matched none of them.
"""
from pynecore.lib import bar_index, close, script, strategy


@script.strategy(
    "Trail Armed At Close Fills At Close",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    process_orders_on_close=True,
)
def main():
    if bar_index == 0 and strategy.position_size == 0:
        strategy.entry('L', strategy.long)
    if strategy.position_size > 0:
        strategy.exit('X', 'L', trail_price=close, trail_offset=0)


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


def __test_trail_armed_at_close_fills_at_close__(script_path, module_key):
    """
    The leg issued on bar 1 arms at the 100.40 close and fills there, not at the bar 2 open.

    * bar 0: entry, filled at the close (100.00).
    * bar 1: the leg is issued with ``trail_price`` 100.40, the bar's close, and an
      offset of 0: armed at the close with its stop on it, it fills at 100.40.
      Carrying it to bar 2 would fill at the 100.30 open.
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
        (100.10, 100.50, 100.00, 100.40),  # bar 1 - leg issued, armed and filled at the close
        (100.30, 100.40, 100.20, 100.30),  # bar 2 - fill bar of the old rule
        (100.30, 100.40, 100.20, 100.30),  # bar 3 - tail
    ]
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000, open=o, high=h, low=l, close=c, volume=100.0)
        for i, (o, h, l, c) in enumerate(rows)
    ]

    runner = ScriptRunner(Path(script_path), iter(bars), _make_syminfo())
    trades = []
    for _candle, _plot, new_closed in runner.run_iter():
        trades.extend(new_closed)

    assert len(trades) == 1, f"expected one closed trade, got {len(trades)}"
    trade = trades[0]
    assert trade.exit_bar_index == 1 and abs(trade.exit_price - 100.40) < 1e-9, (
        f"the leg armed at the bar 1 close must fill at that close, 100.40, "
        f"got {trade.exit_price} on bar {trade.exit_bar_index}"
    )

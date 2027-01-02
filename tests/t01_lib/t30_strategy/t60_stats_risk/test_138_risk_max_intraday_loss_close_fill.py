"""
@pyne

Regression test: ``strategy.risk.max_intraday_loss`` after a fill at the bar close.

With ``process_orders_on_close`` an entry can take the day past the limit at its own fill.
Measured on TradingView with NASDAQ:AAPL 30m (2027-01-02, 1664 trades). The bars here are made
up: 10 contracts, a limit of 50, and every fill costs 6 (5 commission, 1 slippage).
"""
from pynecore.lib import plot, script, strategy, volume


@script.strategy(
    "Max Intraday Loss Close Fill",
    overlay=True,
    initial_capital=10000,
    default_qty_type=strategy.fixed,
    default_qty_value=10,
    commission_type=strategy.commission.cash_per_order,
    commission_value=5,
    slippage=10,
    process_orders_on_close=True,
)
def main():
    strategy.risk.max_intraday_loss(50, strategy.cash)
    # The volume of a bar is the order it places
    if volume == 1:
        strategy.entry('L', strategy.long)
    if volume == 3:
        strategy.close_all()
    plot(strategy.position_size, 'size')


def __test_helper_syminfo():
    from pynecore.core.syminfo import SymInfo
    from pynecore.providers.ccxt import CCXTProvider
    # noinspection PyProtectedMember
    opening_hours, session_starts, session_ends = CCXTProvider._create_24_7_sessions()
    return SymInfo(
        prefix="TEST", description="Test", ticker="TEST", currency="USD",
        period='30', type="stock", mintick=0.01, pricescale=100,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="base",
        mincontract=1,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


def __test_helper_run(script_path, module_key, days):
    """Run the script over the bars of each day; return its trades and the position it saw."""
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    ohlcv = [
        OHLCV(timestamp=1_704_067_200_000 + day * 86_400_000 + i * 1_800_000,
              open=o, high=h, low=l, close=c, volume=float(v))
        for day, bars in enumerate(days) for i, (o, h, l, c, v) in enumerate(bars)
    ]
    runner = ScriptRunner(Path(script_path), iter(ohlcv), __test_helper_syminfo())
    trades, sizes = [], []
    for _candle, plot_data, new_closed in runner.run_iter():
        trades.extend((t.entry_bar_index, round(t.entry_price, 6), t.exit_bar_index,
                       round(t.exit_price, 6), abs(t.size)) for t in new_closed)
        sizes.append(plot_data['size'])
    return trades, sizes


def __test_max_intraday_loss_close_fill__(script_path, module_key):
    """A close fill past the limit closes at the next open and blocks only the day it filled."""
    trades, sizes = __test_helper_run(script_path, module_key, [
        # The first trade loses 47, the second entry takes the day to 53
        [(100, 100, 100, 100, 1), (100, 100, 96.5, 96.5, 3), (96.5, 96.5, 96.5, 96.5, 1)],
        [(99, 99, 99, 99, 1), (99, 99, 99, 99, 3)],
    ])
    assert trades == [(0, 100.1, 1, 96.4, 10), (2, 96.6, 3, 98.9, 10), (3, 99.1, 4, 98.9, 10)]
    assert sizes == [0, 10, 0, 0, 10]

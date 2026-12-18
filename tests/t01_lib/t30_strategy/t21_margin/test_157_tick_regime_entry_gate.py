"""
@pyne

The big-money entry gate switches on equity TICKS, not money

TradingView judges an entry on its integer tick grid once the amount reaches 1e9
ticks. On BINANCE:BTCUSDT (mintick 0.01) that is 1e7 USD, so a money and a tick
threshold could not be told apart there; on CAPITALCOM:EURUSD (mintick 1e-5) 1e5 USD
is already 1e10 ticks.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, `UT Bot v2 - ATR Trailing Stop`,
100 % percent_of_equity, 2026-02-19 15:00 UTC): the long reversal of 92732.0 contracts at
the 1.17648 close costs 10909734336 ticks, 3.7e-5 USD inside an equity of
10909734339.7 ticks. The cost rounded to its 10-tick grid is 10909734340, above the
equity, so TradingView closes the short and opens nothing, where a float comparison
opens the long.
"""
from pynecore.lib import script, strategy, bar_index


@script.strategy(
    "Tick Regime Entry Gate",
    overlay=True,
    initial_capital=109097.34337,
    default_qty_type=strategy.percent_of_equity,
    default_qty_value=100,
)
def main():
    if bar_index == 0:
        strategy.entry('L', strategy.long)
    return {"psize": strategy.position_size}


def __test_helper_make_syminfo():
    from pynecore.core.syminfo import SymInfo
    from pynecore.providers.ccxt import CCXTProvider
    # noinspection PyProtectedMember
    opening_hours, session_starts, session_ends = CCXTProvider._create_24_7_sessions()
    return SymInfo(
        prefix="TEST", description="Test", ticker="EURUSD", currency="USD",
        period='1', type="forex", mintick=0.00001, pricescale=100000,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="tick",
        mincontract=0.1,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


def __test_helper_run(script_path, module_key, rows):
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000, open=o, high=h, low=l, close=c, volume=100.0)
        for i, (o, h, l, c) in enumerate(rows)
    ]
    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_make_syminfo())
    sizes = []
    for _candle, plot, _new_closed in runner.run_iter():
        sizes.append(round(plot["psize"], 6))
    return sizes


def __test_tick_ceiling_above_equity_rejects_the_entry__(script_path, module_key):
    """
    A 1e5 USD account on a 1e-5 tick refuses an entry the float comparison would fit.

    * bar 0: the default-sized long is placed at the 1.17648 close: the 10-digit
      budget 109097.3434 floors to 92732.0 contracts, 10909734336 cost ticks.
    * the equity, 10909734337 ticks, stays below the cost rounded to its 10-tick
      grid, 10909734340, so the long never opens; the float margin check alone
      (109097.34336 <= 109097.34337) would open it.
    """
    rows = [(1.17648, 1.17648, 1.17648, 1.17648)] * 4
    sizes = __test_helper_run(script_path, module_key, rows)
    assert sizes == [0.0, 0.0, 0.0, 0.0], sizes

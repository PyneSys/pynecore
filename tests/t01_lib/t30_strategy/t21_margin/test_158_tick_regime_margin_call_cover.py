"""
@pyne

A margin call in the tick regime is sized from the tick shortfall

From 1e9 equity ticks upward TradingView's margin call compares the truncated equity
tick count with the margin rounded to 10 ticks (from 1e10 margin ticks), and sizes
the liquidation from that tick shortfall. On CAPITALCOM:EURUSD (mintick 1e-5) a 1e5
USD account is already in that regime.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, `Trailing Take Profit Trailing Stop
Loss`, 2025-12-22 08:00 UTC): the long reversal of 87365.1 contracts filled at 1.17289 on
an equity of 102468.010064 is liquidated by 13 x 4 lots (5.2 contracts): the tick
shortfall 1.64204 USD covers 13.9999 lots where the float shortfall 1.642075 covers
14.0002.
"""
from pynecore.lib import script, strategy, bar_index


@script.strategy(
    "Tick Regime Margin Call Cover",
    overlay=True,
    initial_capital=100000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    margin_short=50,
)
def main():
    if bar_index == 0:
        strategy.entry('S', strategy.short, qty=170001.2)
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
    trades = []
    sizes = []
    for _candle, plot, new_closed in runner.run_iter():
        trades.extend(new_closed)
        sizes.append(round(plot["psize"], 6))
    return trades, sizes


def __test_cover_comes_from_the_tick_shortfall__(script_path, module_key):
    """
    The short gapped against at 1.17677 is cut by 20005 x 4 lots, not 20004 x 4.

    * bar 1: 170001.2 contracts short fill at 1.17 (margin 50 %, 99450.7 of 1e5).
    * bar 2: the open 1.17677 leaves the account short of margin. Truncated equity
      ticks against the margin rounded to 10 ticks give 20005.0006 cover lots; the
      float shortfall gives 20004.9999.
    """
    rows = [
        # open,   high,    low,     close
        (1.17,    1.17,    1.17,    1.17),     # bar 0 - short placed
        (1.17,    1.17,    1.17,    1.17),     # bar 1 - short fills
        (1.17677, 1.17677, 1.17677, 1.17677),  # bar 2 - margin call at the open
        (1.17677, 1.17677, 1.17677, 1.17677),  # bar 3
    ]
    trades, sizes = __test_helper_run(script_path, module_key, rows)

    shape = [(t.entry_id, t.exit_bar_index, round(t.size, 6)) for t in trades]
    assert shape == [('S', 2, -8002.0)], shape
    assert sizes == [0.0, -170001.2, -161999.2, -161999.2], sizes

"""
@pyne

A same-bar add behind a refused reversal nets into the opposite position

When two market entries of one direction are placed on one bar against an open position
of the other direction, the first reverses and the second is an ADD of the side the first
opens. If the reversal is refused at the next open, the add does not turn into a reversal
of its own: it nets into the position, closing it and opening only `qty - |position|`.
MEASURED on CAPITALCOM:EURUSD 30m (pyramiding=10, 100% percent_of_equity): 541/541 longs
and 568/568 shorts, and the wild `Master Trend Strategy v1.0` reversals of 2025-09-30
23:30 and 2025-10-01 03:00 UTC (longs of 103.7 and 279.5 against 83862.8 and 83669 short).
"""
from pynecore.lib import script, strategy, bar_index


@script.strategy(
    "Same Bar Add Nets After Refused Reversal",
    overlay=True,
    initial_capital=1000,
    default_qty_type=strategy.percent_of_equity,
    default_qty_value=100,
    pyramiding=10,
)
def main():
    if bar_index == 0:
        strategy.entry('S', strategy.short, qty=10)
    if bar_index == 2:
        strategy.entry('La', strategy.long)
        strategy.entry('Lb', strategy.long)
    return {"psize": strategy.position_size}


def __test_helper_make_syminfo():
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


# noinspection PyShadowingNames
def __test_add_behind_refused_reversal_nets_into_position__(script_path, module_key):
    """
    The second of two same-bar longs closes a short and opens only `qty - |short|`.

    A 10 short is open at 100. At the 99.50 close each long is sized at the 1005 equity
    (10.1005 contracts). The next open of 99.51 refuses the reversing first long (a
    10.1005 long costs 1005.1 against 1004.9), and the second nets: 10.1005 - 10 long.
    """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    rows = [
        (100.00, 100.00, 100.00, 100.00),
        (100.00, 100.00, 99.50, 99.60),
        (99.60, 99.60, 99.50, 99.50),
        (99.51, 99.51, 99.51, 99.51),
        (99.51, 99.51, 99.51, 99.51),
    ]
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

    assert sizes == [0.0, -10.0, -10.0, 0.1005, 0.1005]
    assert [(trade.entry_id, trade.exit_id, trade.size, trade.exit_price)
            for trade in trades] == [('S', 'Lb', -10.0, 99.51)]
    assert [(trade.entry_id, trade.size)
            for trade in runner.script.position.open_trades] == [('Lb', 0.1005)]

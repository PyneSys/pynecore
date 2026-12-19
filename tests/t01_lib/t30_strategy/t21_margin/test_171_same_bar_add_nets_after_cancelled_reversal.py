"""
@pyne

A same-bar add stays an add when the reversal ahead of it is cancelled on that bar

When two market entries of one direction are placed on one bar against an open position
of the other direction, the second is an ADD of the side the first opens. If the script
then cancels the first with `strategy.cancel`, the add does not become a reversal: it nets
into the position and only reduces it.
MEASURED on CAPITALCOM:EURUSD 30m (pyramiding=10, a 10 short, longs of 15 and 5, the 15
cancelled): the short is reduced to 5 on 6120/6120 cycles.
"""
from pynecore.lib import script, strategy, bar_index


@script.strategy(
    "Same Bar Add Nets After Cancelled Reversal",
    overlay=True,
    initial_capital=100000,
    pyramiding=10,
)
def main():
    if bar_index == 0:
        strategy.entry('S', strategy.short, qty=10)
    if bar_index == 2:
        strategy.entry('La', strategy.long, qty=15)
        strategy.entry('Lb', strategy.long, qty=5)
        strategy.cancel('La')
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
def __test_add_behind_cancelled_reversal_nets_into_position__(script_path, module_key):
    """
    The 5 long left after its cancelled 15 long reduces the 10 short to 5.
    """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    rows = [
        (100.00, 100.00, 100.00, 100.00),
        (100.00, 101.00, 99.00, 100.50),
        (100.50, 101.00, 100.00, 100.20),
        (100.30, 100.60, 100.10, 100.40),
        (100.40, 100.40, 100.40, 100.40),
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

    assert sizes == [0.0, -10.0, -10.0, -5.0, -5.0]
    assert [(trade.entry_id, trade.exit_id, trade.size, trade.exit_price)
            for trade in trades] == [('S', 'Lb', -5.0, 100.3)]
    assert [(trade.entry_id, trade.size)
            for trade in runner.script.position.open_trades] == [('S', -5.0)]

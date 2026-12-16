"""
@pyne

A spent ``strategy.close()`` group lives on when it meets as many open entries as it was sized from.

MEASURED on CAPITALCOM:EURUSD 60 (2026-12-16, pyramiding=20): ``slowS`` is entered
several times, then one body places long ``fastL`` 1 (the reversal spends every
entry), short entries under other ids, short ``slowS`` 30 and ``close("slowS")``. A
close sized from N entries closes its quantity, oldest first, when N or more entries
are open at its turn, and dies against fewer: sized from 2 against ``aS`` 20 +
``slowS`` 30 it closes 7 (short 43 left); sized from 3 against the same two it dies
(short 50); sized from 3 against ``aS``, ``bS`` and ``slowS`` it closes 12 (short 63).
The wild `20 years old Turtles strategy` reference on CAPITALCOM:EURUSD 30m hits both.
"""
from pynecore.lib import script, strategy, bar_index


@script.strategy(
    "Close Group Outlives With Open Entries",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
)
def main():
    # Three runs, 10 bars apart, each flattened afterwards:
    # base 0: 2 bound entries, 2 open at the close's turn -> it closes 7
    # base 10: 3 bound entries, 2 open -> it dies
    # base 20: 3 bound entries, 3 open -> it closes 12
    base = -1
    if bar_index < 10:
        base = 0
    elif bar_index < 20:
        base = 10
    elif bar_index < 30:
        base = 20
    if base >= 0:
        k = bar_index - base
        if k == 0:
            strategy.entry('slowS', strategy.short, qty=3)
        if k == 1:
            strategy.entry('slowS', strategy.short, qty=4)
        if k == 2 and base > 0:
            strategy.entry('slowS', strategy.short, qty=5)
        if k == 5:
            strategy.entry('fastL', strategy.long, qty=1)
            strategy.entry('aS', strategy.short, qty=20)
            if base == 20:
                strategy.entry('bS', strategy.short, qty=25)
            strategy.entry('slowS', strategy.short, qty=30)
            strategy.close('slowS')
        if k == 8:
            strategy.close_all()
    return {"pos": strategy.position_size}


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


def __test_close_group_outlives_with_open_entries__(script_path, module_key):
    """ A spent close group closes only when it meets as many entries """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)
    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000,
              open=100.0, high=100.05, low=99.95, close=100.0, volume=100.0)
        for i in range(32)
    ]
    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_make_syminfo())
    positions = []
    trades = []
    for _candle, plot, new_closed in runner.run_iter():
        positions.append(plot["pos"])
        trades.extend(new_closed)

    # The body of bar 5 fills at the open of bar 6.
    assert positions[6] == -43.0
    assert positions[16] == -50.0
    assert positions[26] == -63.0

    # Like TradingView, the close that outlived its position is booked as a round
    # trip opened by the close and closed by the entry it met, oldest first.
    closed_by_slow = [(t.exit_id, t.size) for t in trades
                      if t.entry_id == 'Close entry(s) order slowS' and t.exit_bar_index < 10]
    assert closed_by_slow == [('aS', 7.0)], closed_by_slow

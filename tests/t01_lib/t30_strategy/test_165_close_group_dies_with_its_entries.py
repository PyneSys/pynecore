"""
@pyne

A ``strategy.close()`` sized from two or more entries dies once all of them are spent.

MEASURED on CAPITALCOM:BTCUSD 30m (pyramiding=5, 1000 cycles per probe): the id's
entries are spent by a reversal or a ``strategy.order`` and the id is re-entered
ahead of the close in the same body. The close sheds the new entry when it was
sized from ONE entry, and leaves it open when it was sized from TWO; with only one
of two spent, it sheds its full quantity, the new entry included. The wild
`20 years old Turtles strategy` reference (BINANCE:BTCUSDT 30m) hits it on two bars.
"""
from pynecore.lib import script, strategy, bar_index


@script.strategy(
    "Close Group Dies With Its Entries",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=5,
)
def main():
    # A: one entry, spent by a reversal, then re-entered: the close sheds it.
    if bar_index == 0:
        strategy.entry('A', strategy.long)
    if bar_index == 2:
        strategy.entry('AS', strategy.short)
        strategy.entry('A', strategy.long)
        strategy.close('A')

    # B: two entries, spent by a reversal, then re-entered: the close dies.
    if bar_index == 10:
        strategy.entry('B', strategy.long)
    if bar_index == 11:
        strategy.entry('B', strategy.long)
    if bar_index == 13:
        strategy.entry('BS', strategy.short)
        strategy.entry('B', strategy.long)
        strategy.close('B')
    if bar_index == 16:
        strategy.close_all()

    # C: two entries, only one spent by an order, then re-entered: the close
    # sheds both what is left and the new entry.
    if bar_index == 20:
        strategy.entry('C', strategy.long)
    if bar_index == 21:
        strategy.entry('C', strategy.long)
    if bar_index == 23:
        strategy.order('X', strategy.short, qty=1)
        strategy.entry('C', strategy.long)
        strategy.close('C')

    # D: two entries, both spent by an order, then re-entered: the close dies.
    if bar_index == 30:
        strategy.entry('D', strategy.long)
    if bar_index == 31:
        strategy.entry('D', strategy.long)
    if bar_index == 33:
        strategy.order('Y', strategy.short, qty=2)
        strategy.entry('D', strategy.long)
        strategy.close('D')
    if bar_index == 36:
        strategy.close_all()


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


def _run(script_path, module_key):
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000,
              open=100.0, high=100.05, low=99.95, close=100.0, volume=100.0)
        for i in range(40)
    ]

    runner = ScriptRunner(Path(script_path), iter(bars), _make_syminfo())
    trades = []
    for _candle, _plot, new_closed in runner.run_iter():
        trades.extend(new_closed)
    return trades



def __test_close_sized_from_two_entries_dies_with_them__(script_path, module_key):
    """
    Only the single-entry close (A) and the partly spent group (C) shed the new entry.
    """
    trades = _run(script_path, module_key)
    new_entries = {(t.entry_id, t.entry_bar_index): t.exit_bar_index for t in trades
                   if t.entry_bar_index in (3, 14, 24, 34) and t.sign > 0}

    assert new_entries == {('A', 3): 3, ('B', 14): 17, ('C', 24): 24, ('D', 34): 37}, new_entries

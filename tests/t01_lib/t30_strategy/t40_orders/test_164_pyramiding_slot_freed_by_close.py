"""
@pyne

Pyramiding slots freed by ``strategy.close``

A ``strategy.close(id)`` placed ahead of an entry hands that id's pyramiding slots
over to it; one placed after the entry does not.

The pyramiding gate judges an entry when ``strategy.entry`` runs, against the
binding book as the market closes ALREADY PLACED on the bar leave it. MEASURED on
the wild `20 years old Turtles strategy` reference (BINANCE:BTCUSDT 30m,
``pyramiding=5``, 5576 trades): its body closes "fast L" before it enters
"slow L", and on a bar with five entries open, three of them "fast L",
TradingView fills the "slow L" entry at the very open the close fills at.
"""
from pynecore.lib import script, strategy, bar_index


@script.strategy(
    "Pyramiding Slot Handed Over By Close",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=2,
)
def main():
    if bar_index == 0:
        strategy.entry('A', strategy.long)
    if bar_index == 1:
        strategy.entry('B', strategy.long)
    # The close comes first: A's slot is free for C.
    if bar_index == 3:
        strategy.close('A')
        strategy.entry('C', strategy.long)
    # The entry comes first: both slots (B, C) are still spent when D runs.
    if bar_index == 6:
        strategy.entry('D', strategy.long)
        strategy.close('B')
    if bar_index == 9:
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
        for i in range(12)
    ]

    runner = ScriptRunner(Path(script_path), iter(bars), _make_syminfo())
    trades = []
    for _candle, _plot, new_closed in runner.run_iter():
        trades.extend(new_closed)
    return trades


def __test_close_ahead_of_entry_frees_its_slot__(script_path, module_key):
    """
    C enters on the open A's close fills at; D, placed before B's close, never does.
    """
    trades = _run(script_path, module_key)
    shape = [(t.entry_id, t.entry_bar_index, t.exit_bar_index) for t in trades]

    assert shape == [('A', 1, 4), ('B', 2, 7), ('C', 4, 10)], shape

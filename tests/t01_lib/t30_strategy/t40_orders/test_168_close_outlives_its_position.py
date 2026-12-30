"""
@pyne

A market close whose position an earlier order of the same bar closed takes the next one.

MEASURED on CAPITALCOM:EURUSD 60 (v5 and v6 alike, also under
``process_orders_on_close``): with short 3 open, a ``strategy.close()`` or
``strategy.close_all()`` market order placed AFTER a reversal and a re-entry of the
same bar does not die with the position it was sized from. Its quantity is decided at
its place among the orders of the bar: it takes whatever position the orders placed
before it leave, of any id and at most that position, and it dies when that position
is flat or on its own side. The fills come buys first, so the close buys before the
short re-entry sells: it opens a long under its own name, which the re-entry then
closes, a long round trip against a short opened at the same open. A pending market
``strategy.order`` also moves the position the pyramiding gate reads. The wild `PPO Bull/Bear Divergence to High/Low
Strategy` reference (BINANCE:BTCUSDT 30m, 2026-09-17 15:00) hits it.
"""
from pynecore.lib import script, strategy, bar_index, plot

__test_helper_block = 10


@script.strategy(
    "Close Outlives Its Position",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
)
def main():
    blk = bar_index // 10
    n = bar_index % 10
    if n == 0:
        if blk == 8:
            strategy.entry('Long', strategy.long, qty=3)
        else:
            strategy.entry('Short', strategy.short, qty=3)
    if n == 2:
        if blk == 0:
            strategy.entry('Long', strategy.long, qty=1)
            strategy.entry('Short', strategy.short, qty=5)
            strategy.close('Short')
        elif blk == 1:
            strategy.entry('Long', strategy.long, qty=1)
            strategy.close('Short')
            strategy.entry('Short', strategy.short, qty=5)
        elif blk == 2:
            strategy.entry('Long', strategy.long, qty=1)
            strategy.entry('Other', strategy.short, qty=5)
            strategy.close('Short')
        elif blk == 3:
            strategy.entry('Long', strategy.long, qty=1)
            strategy.entry('Short', strategy.short, qty=5)
            strategy.close('Short', qty=2)
        elif blk == 4:
            strategy.entry('Long', strategy.long, qty=1)
            strategy.entry('Short', strategy.short, qty=5)
            strategy.close_all()
        elif blk == 5:
            strategy.entry('Long', strategy.long, qty=1)
            strategy.entry('Short', strategy.short, qty=1)
            strategy.close('Short')
        elif blk == 6:
            strategy.order('X', strategy.long, qty=3)
            strategy.order('Y', strategy.short, qty=2)
            strategy.close('Short')
        elif blk == 7:
            strategy.order('X', strategy.long, qty=3)
            strategy.entry('Other', strategy.short, qty=5)
            strategy.close('Short')
        elif blk == 8:
            strategy.entry('Short', strategy.short, qty=1)
            strategy.entry('Other', strategy.long, qty=5)
            strategy.close('Long')
    if n == 7:
        strategy.close_all()
    plot(strategy.position_size, "pos")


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


def __test_helper_run(script_path, module_key):
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    sys.modules.pop(module_key, None)

    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    bars = [
        OHLCV(timestamp=base_ts + i * 60_000,
              open=100.0, high=100.05, low=99.95, close=100.0, volume=100.0)
        for i in range(9 * __test_helper_block)
    ]

    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_make_syminfo())
    positions = []
    records = []
    for _candle, plotted, new_closed in runner.run_iter():
        positions.append(plotted["pos"])
        records.extend((t.exit_bar_index, t.entry_id, t.exit_id, t.size) for t in new_closed)
    return positions, records


def __test_close_meets_the_position_left_by_its_batch__(script_path, module_key):
    """
    Position after each scenario's batch bar and the round trips that bar books.
    """
    positions, records = __test_helper_run(script_path, module_key)
    fill_bars = [blk * __test_helper_block + 3 for blk in range(9)]
    assert [positions[bar] for bar in fill_bars] == [-2, -5, -2, -3, -2, 0, 0, -2, 2]

    close_s = 'Close entry(s) order Short'
    expected = [
        [('Short', 'Long', -3), ('Long', 'Short', 1), (close_s, 'Short', 3)],
        [('Short', 'Long', -3), ('Long', 'Short', 1)],
        [('Short', 'Long', -3), ('Long', 'Other', 1), (close_s, 'Other', 3)],
        [('Short', 'Long', -3), ('Long', 'Short', 1), (close_s, 'Short', 2)],
        [('Short', 'Long', -3), ('Long', 'Short', 1), ('Close position order', 'Short', 3)],
        [('Short', 'Long', -3), ('Long', 'Short', 1), (close_s, 'Short', 1)],
        [('Short', 'X', -3), (close_s, 'Y', 2)],
        [('Short', 'X', -3), (close_s, 'Other', 3)],
        [('Long', 'Short', 3), ('Other', 'Short', 1), ('Other', 'Close entry(s) order Long', 3)],
    ]
    for bar, want in zip(fill_bars, expected):
        got = [(entry_id, exit_id, size) for exit_bar, entry_id, exit_id, size in records
               if exit_bar == bar]
        assert got == want, (bar, got)

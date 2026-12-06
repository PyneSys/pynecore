"""
@pyne

Zero-qty entry and an exit leg on a pending entry

An explicit qty of 0 is a zero-lot entry, and a no-qty exit leg follows a pending entry
that has nothing bindable.

MEASURED on CAPITALCOM:EURUSD 60 (102-128 cycles per case, every cycle alike):

- ``strategy.entry`` with qty 0 behaves as a quantity that floors to zero lots: re-issued
  from flat it removes the pending stop entry of the same id, and against an open long a
  qty 0 short closes the long and opens nothing.
- A no-qty ``strategy.exit`` leg bound to a pending reversal whose qty is 0 is still
  issued and moved by every re-issue. When the long is closed first (a market close at
  the open) the reversal's frozen flip opens 1 short under its own id, and the leg covers
  it from that fill: a leg issued only while the entry had qty 0 fires on the fill bar,
  and a leg first issued at once-triggering level and moved away while the entry had
  qty 0 does not.

PyneCore used to drop the qty 0 call (the old order stayed resting at its old qty) and
skip the leg while nothing was bindable (the leg stayed at its old level): the wild
``Real Turtle`` reference (BINANCE:BTCUSDT 30m) went 595 trades against TradingView's
570, then one short stopped out on its own fill bar.
"""
from pynecore.lib import script, strategy, bar_index, close, plot

__test_helper_block = 20


@script.strategy(
    "Zero Qty Entry And Pending Exit Leg",
    overlay=True,
    pyramiding=1,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
)
def main():
    blk = bar_index // 20
    n = bar_index % 20
    lo = close * 0.5
    hi = close * 2
    if n == 0:
        strategy.cancel_all()
        strategy.close_all()
    if blk >= 1 and n == 2:
        strategy.entry('L', strategy.long, qty=1)
    if 7 <= n <= 9:
        sq = 0
        if blk == 5 or (n == 7 and blk != 1 and blk != 3):
            sq = 1
        strategy.entry('S', strategy.short, qty=sq, stop=hi if n == 9 else lo)
        xs = lo
        if blk == 2:
            xs = lo if n == 7 else hi
        elif blk == 4:
            xs = hi if n == 7 else lo
        strategy.exit('XS', 'S', stop=xs)
    if blk >= 2 and n == 9:
        strategy.close('L')
    if 10 <= n < 16 and strategy.position_size < 0:
        strategy.exit('XS', 'S', stop=lo)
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
        for i in range(6 * __test_helper_block)
    ]

    runner = ScriptRunner(Path(script_path), iter(bars), __test_helper_make_syminfo())
    positions = []
    records = []
    for _candle, plotted, new_closed in runner.run_iter():
        positions.append(plotted["pos"])
        records.extend((t.exit_bar_index, t.entry_id, t.exit_id, t.size) for t in new_closed)
    return positions, records


def __test_zero_qty_entry_and_pending_exit_leg__(script_path, module_key):
    """
    Round trips each scenario books on the entry's fill bar and the bar after it.
    """
    positions, records = __test_helper_run(script_path, module_key)
    close_l = 'Close entry(s) order L'
    expected = [
        # qty 1 then qty 0 from flat: the stop entry is gone, nothing ever fills
        ([], []),
        # qty 0 against a long: the long closes, no short opens
        ([('L', 'S', 1)], []),
        # Real Turtle: the leg moved away while the entry had qty 0 does not fire
        ([('L', close_l, 1)], [('S', 'XS', -1)]),
        # a leg issued only while the entry had qty 0 covers the unspent flip
        ([('L', close_l, 1), ('S', 'XS', -1)], []),
        # a leg moved onto a once-triggering level while the entry had qty 0
        ([('L', close_l, 1), ('S', 'XS', -1)], []),
        # control: qty 1 throughout, the short opens 1 plus the unspent flip
        ([('L', close_l, 1), ('S', 'XS', -2)], []),
    ]
    for blk, (want_fill, want_next) in enumerate(expected):
        fill_bar = blk * __test_helper_block + 10
        got_fill = [(entry_id, exit_id, size) for exit_bar, entry_id, exit_id, size in records
                    if exit_bar == fill_bar]
        got_next = [(entry_id, exit_id, size) for exit_bar, entry_id, exit_id, size in records
                    if exit_bar == fill_bar + 1]
        assert got_fill == want_fill, (blk, 'fill bar', got_fill)
        assert got_next == want_next, (blk, 'next bar', got_next)
    assert all(pos == 0.0 for pos in positions[-4:]), positions[-4:]

"""
@pyne

Gapped exit stop after a reversing entry

A ``strategy.exit`` stop that gaps through the same bar open as the entry that
reverses the position is NOT cancelled by that reversal.

MEASURED on TradingView:

* Both stops gap through the open -> the batch fills from the level nearest the
  open. Here the reversing entry rests nearer the gap-down open, so it fills
  first, and the exit then sells its own quantity a SECOND time, opening a fresh
  position under its own exit id (2026-12-20, BINANCE:BTCUSDT 30m 108/108 and
  CAPITALCOM:EURUSD 30m 102/102 per variant, see test_164).
* A leg of the same ``strategy.exit`` issued for a still-PENDING entry of its
  ``from_entry`` id does not join the gap batch: only legs of filled entries
  reopen (wild `PercentX Trend Follower [Trendoscope]`, CAPITALCOM:EURUSD 30m,
  2026-09-07 21:00).
* The exit level first reached INSIDE the bar (18/18) and an exit outlived by a
  MARKET reversal (6/6) are cancelled unfilled instead.
* Closing everything with one ``from_entry``-less ``strategy.exit`` takes the
  entries in the order of their ids, not of their fills (see
  ``_entry_id_places``): "L Stop" comes before "Short", so the leg of the
  exit-opened 1 fills first and closes 1 of the oldest trade. Long 1 reversed to
  short 5 with an exit-opened 1 closes as 1, 4, 1 -- not 5, 1.
"""
from pynecore.lib import bar_index, input, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Gap Batch Exit After Reversal",
    overlay=True,
    initial_capital=100000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=2,
)
def main(pending=input.bool(False, "Pending second entry")):
    if bar_index == 0:
        strategy.entry('Long', strategy.long, qty=1.0)
    if bar_index == 2:
        if pending:
            strategy.entry('Long', strategy.long, stop=110.0, qty=1.0)
        strategy.entry('Short', strategy.short, stop=99.0, qty=5.0)
    if strategy.position_size > 0 and bar_index >= 2:
        if pending:
            strategy.exit(id='L Stop', from_entry='Long', stop=99.5)
        else:
            strategy.exit(id='L Stop', stop=99.5)
    if strategy.position_size < 0 and bar_index >= 4:
        strategy.exit(id='S Stop', stop=100.5)


def _make_syminfo(period: str = '1'):
    from pynecore.core.syminfo import SymInfo
    from pynecore.providers.ccxt import CCXTProvider
    # noinspection PyProtectedMember
    opening_hours, session_starts, session_ends = CCXTProvider._create_24_7_sessions()
    return SymInfo(
        prefix="TEST", description="Test", ticker="TEST", currency="USD",
        period=period, type="crypto", mintick=0.01, pricescale=100,
        minmove=1, pointvalue=1, timezone="UTC", volumetype="base",
        mincontract=0.0001,
        opening_hours=opening_hours, session_starts=session_starts,
        session_ends=session_ends,
    )


def _bars():
    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC, in ms
    # 0-2 flat at 100, 3 gaps down through both stops, 4 flat, 5 gaps back up
    # through the S Stop, 6 flat.
    ohlc = [
        (100.0, 100.0, 100.0, 100.0),
        (100.0, 100.0, 100.0, 100.0),
        (100.0, 100.0, 100.0, 100.0),
        (90.0, 90.5, 89.0, 90.0),
        (90.0, 90.5, 89.5, 90.0),
        (101.0, 102.0, 101.0, 101.0),
        (101.0, 101.5, 100.5, 101.0),
    ]
    return [
        OHLCV(timestamp=base_ts + i * 60_000, open=o, high=h, low=lo, close=c, volume=100.0)
        for i, (o, h, lo, c) in enumerate(ohlc)
    ]


def __test_gap_batch_exit_opens_a_second_leg__(script_path, module_key):
    """The exit that gapped with the reversal adds exposure instead of dying.

    Buggy code path: ``_drop_binding`` cancels the exit leg while the reversal's
    closing half runs, so the position stops at the reversal's own -5.
    """
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner

    sys.modules.pop(module_key, None)

    runner = ScriptRunner(Path(script_path), iter(_bars()), _make_syminfo())
    sizes = []
    for _candle, _plot, _new_closed in runner.run_iter():
        sizes.append(runner.script.position.size)

    assert sizes[3] == -6.0, (
        f"Expected -6 after the gap batch (reversal -5 plus the exit's own 1), "
        f"got {sizes[3]}."
    )
    assert sizes[5] == 0.0


def __test_exit_opened_leg_closes_off_the_oldest_trade__(script_path, module_key):
    """The leg of the entry "L Stop" fills before that of "Short" and splits the older trade."""
    import sys
    from pathlib import Path
    from pynecore.core.script_runner import ScriptRunner

    sys.modules.pop(module_key, None)

    runner = ScriptRunner(Path(script_path), iter(_bars()), _make_syminfo())
    # Only what THIS run closed: the position's own deque outlives the runner.
    rows = []
    for _candle, _plot, new_closed in runner.run_iter():
        rows.extend((t.entry_id, t.exit_id, abs(t.size)) for t in new_closed)
    assert rows == [
        ('Long', 'Short', 1.0),
        ('Short', 'S Stop', 1.0),
        ('Short', 'S Stop', 4.0),
        ('L Stop', 'S Stop', 1.0),
    ], rows


def __test_pending_entry_leg_stays_out_of_the_gap_batch__(runner):
    """Only the filled entry's leg reopens, not the leg waiting for the pending entry.

    Buggy code path: the gap scan fires the pending ``Long`` stop's template leg of
    ``L Stop`` too, which sells one more and leaves the position at -7.
    """
    run = runner(iter(_bars()), inputs={"pending": True})
    sizes = []
    for _candle, _plot, _new_closed in run.run_iter():
        sizes.append(run.script.position.size)

    assert sizes[3] == -6.0, f"Expected -6 (reversal -5 plus one filled leg), got {sizes[3]}."

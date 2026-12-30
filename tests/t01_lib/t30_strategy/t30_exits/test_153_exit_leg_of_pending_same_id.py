"""
@pyne

An order pending under an open id gets its exit leg from its own fill

``strategy.exit(from_entry=id)`` issues one leg per FILLED entry of the id. An order
still pending under that id gets none; its fill inherits a leg off the call, priced from
that fill, unless an entry of the id was closed before it.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-29), two filled entries and a
pending one under one id, the pending one cancelled or filled before or after the first leg closed an entry.
Found on a corpus strategy whose OCA-cancelled "buy stop" kept a leg that closed
another entry (same feed, 2026-05-20 14:00 UTC).
"""
import pytest

from pynecore.lib import bar_index, input, na, script, strategy
from pynecore.types.ohlcv import OHLCV


@script.strategy(
    "Exit Leg Of A Pending Same Id Order",
    overlay=True,
    initial_capital=1000000,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    pyramiding=20,
    margin_long=0,
    margin_short=0,
)
def main(levels=input.bool(True, "Levels"), named=input.bool(True, "Named"),
         cancelled=input.bool(False, "Cancelled"), level=input.bool(False, "Level"),
         replaced=input.bool(False, "Replaced")):
    if bar_index == 0:
        strategy.order('E', strategy.long, 1)
    if bar_index == 1:
        strategy.order('E', strategy.long, 3)
        if not levels:
            strategy.exit('X', 'E', limit=na)
    if bar_index == 2 and levels:
        strategy.order('E', strategy.long, 2, limit=90.0, oca_name='G', oca_type=strategy.oca.cancel)
        if cancelled:
            strategy.order('C', strategy.short, 0.5, stop=103.0, oca_name='G',
                           oca_type=strategy.oca.cancel)
        if replaced:
            strategy.order('H', strategy.long, 1, stop=104.5, oca_name='G',
                           oca_type=strategy.oca.cancel)
        if level:
            strategy.exit('X', qty=1, limit=105.0)
        elif named:
            strategy.exit('X', 'E', profit=500000)
        else:
            strategy.exit('X', profit=500000)
    if bar_index == 3 and replaced:
        strategy.order('E', strategy.long, 2)
    if bar_index == 6:
        strategy.cancel_all()
        strategy.close_all()


def __test_helper_run(runner, rows, **inputs):
    """Run ``main`` over ``(open, high, low, close)`` rows and return the closed trades."""
    bars = [OHLCV(timestamp=1704067200000 + i * 1800000, open=o, high=h, low=lo, close=c, volume=10.0)
            for i, (o, h, lo, c) in enumerate(rows)]
    trades = []
    for _candle, _plot, new_closed in runner(bars, inputs=inputs).run_iter():
        trades.extend(new_closed)
    return trades


def __test_helper_flat(price, count):
    """``count`` bars that do not move off ``price``."""
    return [(price, price, price, price)] * count


__test_helper_closed_by_script = 'Close position order'


@pytest.mark.parametrize('rows, expected', [
    pytest.param(
        [(104.0, 106.0, 104.0, 104.0), (104.0, 110.0, 104.0, 104.0), *__test_helper_flat(104.0, 4)],
        [('X', 1.0, 105.0), ('X', 3.0, 109.0)],
        id='never_filled'),
    pytest.param(
        [(104.0, 106.0, 104.0, 104.0), (104.0, 104.0, 89.0, 90.0), (90.0, 96.0, 90.0, 90.0),
         *__test_helper_flat(90.0, 3)],
        [('X', 1.0, 105.0), (__test_helper_closed_by_script, 3.0, 90.0),
         (__test_helper_closed_by_script, 2.0, 90.0)],
        id='filled_after_an_entry_closed'),
    pytest.param(
        [(104.0, 104.0, 89.0, 90.0), (90.0, 96.0, 90.0, 90.0), *__test_helper_flat(90.0, 4)],
        [('X', 1.0, 95.0), ('X', 1.0, 95.0), (__test_helper_closed_by_script, 2.0, 90.0),
         (__test_helper_closed_by_script, 2.0, 90.0)],
        id='filled_before_an_entry_closed'),
])
def __test_pending_order_of_an_open_id_has_no_leg__(runner, rows, expected):
    """
    Only a fill before the first entry of the id is closed brings the pending order a leg.

    E holds 1 from 100 and 3 from 104 with a target 5 above each fill; 2 more rest at 90.
    Never filled, the pending order closes nothing at the first target. Filled at 90, it
    has a target at 95 only while both entries are open. Rows close under FIFO.
    """
    trades = __test_helper_run(
        runner, [*__test_helper_flat(100.0, 2), (104.0, 104.0, 104.0, 104.0), *rows])
    assert [(t.exit_id, abs(t.size), round(t.exit_price, 5)) for t in trades] == expected


@pytest.mark.parametrize('named', [True, False], ids=['named', 'unnamed'])
def __test_cancelled_order_leaves_no_leg_on_the_open_id__(runner, named):
    """
    An order an OCA fill cancelled closes nothing of the filled entries under its id.

    C sells 0.5 at 103 and cancels the pending E. The first target closes the 0.5 left of the
    first entry, the second target the whole second entry.
    """
    rows = [*__test_helper_flat(100.0, 2), (104.0, 104.0, 104.0, 104.0), (104.0, 104.0, 102.0, 104.0),
            (104.0, 106.0, 104.0, 104.0), (104.0, 110.0, 104.0, 104.0), *__test_helper_flat(104.0, 2)]
    trades = __test_helper_run(runner, rows, named=named, cancelled=True)
    assert [(t.exit_id, abs(t.size), round(t.exit_price, 5)) for t in trades] == [
        ('C', 0.5, 103.0), ('X', 0.5, 105.0), ('X', 3.0, 109.0)]


@pytest.mark.parametrize('rows, expected', [
    pytest.param([(104.0, 106.0, 100.0, 104.0), (104.0, 110.0, 104.0, 104.0)],
                 [('X', 1.0, 105.0), ('X', 3.0, 109.0)], id='never_filled'),
    pytest.param([(104.0, 104.0, 89.0, 90.0), (90.0, 96.0, 90.0, 90.0)],
                 [('X', 1.0, 95.0), ('X', 1.0, 95.0)], id='filled'),
    pytest.param([(104.0, 106.0, 104.0, 104.0), (104.0, 104.0, 89.0, 90.0), (90.0, 96.0, 90.0, 90.0)],
                 [('X', 1.0, 105.0), ('X', 2.0, 95.0)], id='filled_after_an_entry_closed'),
])
def __test_unnamed_leg_of_a_pending_order_waits_for_its_fill__(runner, rows, expected):
    """
    The leg an exit without from_entry holds for the pending order is priced from its fill.

    Never filled, it closes nothing. Filled at 90 its target is 95, also after the first
    entry was closed: such a call lives on. Rows close under FIFO.
    """
    trades = __test_helper_run(
        runner, [*__test_helper_flat(100.0, 2), (104.0, 104.0, 104.0, 104.0), *rows], named=False)
    assert [(t.exit_id, abs(t.size), round(t.exit_price, 5)) for t in trades] == expected


@pytest.mark.parametrize('cancelled, rows, expected', [
    pytest.param(True, [(104.0, 104.0, 102.0, 104.0), (104.0, 106.0, 104.0, 104.0)],
                 [('C', 0.5), ('X', 0.5), ('X', 0.5), ('X', 0.5)], id='cancelled_a_bar_earlier'),
    pytest.param(True, [(104.0, 107.0, 102.0, 104.0), (104.0, 104.0, 104.0, 104.0)],
                 [('C', 0.5), ('X', 0.5), ('X', 0.5), ('X', 0.5)], id='cancelled_on_the_same_bar'),
    pytest.param(False, [(104.0, 106.0, 104.0, 104.0), (104.0, 104.0, 104.0, 104.0)],
                 [('X', 1.0), ('X', 1.0)], id='still_pending'),
])
def __test_leg_of_an_unfilled_order_never_fires_at_its_level__(runner, cancelled, rows, expected):
    """
    With 1 to close per entry at 105, the leg issued for the unfilled order closes nothing.

    C, selling 0.5, leaves 0.5 of the first entry; the second one gives 1 of its 3. Rows
    close under FIFO, the second entry's leg first: the first one's was cut to 0.5.
    """
    trades = __test_helper_run(
        runner, [*__test_helper_flat(100.0, 2), (104.0, 104.0, 104.0, 104.0), *rows],
        cancelled=cancelled, level=True)
    assert [(t.exit_id, abs(t.size)) for t in trades] == expected


def __test_leg_of_a_replaced_order_is_priced_from_the_new_fill__(runner):
    """
    An order cancelled inside the bar and placed again takes its target from its own fill.

    H fills at 104.5 and cancels the pending E while an E from 100 is open. The new E fills at
    104, so 2 of it leave at 109 with the 3 of the second entry, none at the first one's 105.
    """
    rows = [*__test_helper_flat(100.0, 2), (104.0, 104.0, 104.0, 104.0), (104.0, 104.7, 104.0, 104.0),
            (104.0, 106.0, 104.0, 104.0), (104.0, 110.0, 104.0, 104.0), *__test_helper_flat(104.0, 1)]
    closed = {105.0: 0.0, 109.0: 0.0, 109.5: 0.0}
    for t in __test_helper_run(runner, rows, named=False, replaced=True):
        closed[round(t.exit_price, 5)] += abs(t.size)
    assert closed == {105.0: 1.0, 109.0: 5.0, 109.5: 1.0}


def __test_leg_inherited_from_a_call_without_levels_never_fires__(runner):
    """
    A pyramid add covered by an exit call whose levels are all na stays open.

    The inherited leg only holds the add's quantity; it is no market close.
    """
    trades = __test_helper_run(runner, __test_helper_flat(100.0, 9), levels=False)
    assert [(t.exit_id, abs(t.size), t.exit_bar_index) for t in trades] == [
        (__test_helper_closed_by_script, 1.0, 7), (__test_helper_closed_by_script, 3.0, 7)]

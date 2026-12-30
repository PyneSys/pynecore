"""
@pyne

Exits share an entry in turn, and what one of them gives up goes to the next

Several ``strategy.exit`` calls share one entry of 10000: what each of them closes when a call
came before the entry order, when an earlier call is cancelled or restated with another quantity,
and when a market order cuts the entry or another entry is added; and by which side an exit fills
when the price is already beyond more than one of them.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-30): every expected trade is a row of the
strategy tester's list for these bars.
"""
import pytest

from pynecore.lib import bar_index, close, input, na, script, strategy, string
from pynecore.types import Persistent


@script.strategy(
    "Exits Stated Before The Entry, Restated And Cancelled",
    overlay=True,
    initial_capital=1000000,
    pyramiding=5,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    margin_long=100,
    margin_short=100,
)
def main(variant=input.int(0, "Variant"), side=input.int(1, "Side")):
    direction = strategy.long if side > 0 else strategy.short
    opposite = strategy.short if side > 0 else strategy.long
    tag = string.tostring(variant) + ('L' if side > 0 else 'S')

    # Levels the bars never reach
    far_limit = close + side * 0.02
    far_entry = close - side * 0.05
    far_opposite = close + side * 0.05
    # Levels the price is already beyond
    reached_limit = close - side * 0.02
    reached_stop = close + side * 0.02
    reached_trail = close - side * 0.02
    # Levels the bars may reach
    near_limit = close + side * 0.0004
    near_stop = close - side * 0.0004
    level: Persistent[float] = na(float)

    def exit_any(name: str, limit: float, stop: float, qty: float = na):
        return strategy.exit(name, qty=qty, limit=limit, stop=stop, comment_profit=name + 'p',
                             comment_loss=name + 's', comment_trailing=name + 't')

    def exit_of(name: str, entry: str, limit: float, stop: float, qty: float = na):
        return strategy.exit(name, entry, qty=qty, limit=limit, stop=stop, comment_profit=name + 'p',
                             comment_loss=name + 's', comment_trailing=name + 't')

    def exit_ticks(name: str, profit: float, loss: float, trail_points: float, trail_offset: float):
        return strategy.exit(name, profit=profit, loss=loss, trail_points=trail_points,
                             trail_offset=trail_offset, comment_profit=name + 'p',
                             comment_loss=name + 's', comment_trailing=name + 't')

    def exit_trail(name: str, limit: float, stop: float, trail_price: float, qty: float = na):
        return strategy.exit(name, qty=qty, limit=limit, stop=stop, trail_price=trail_price,
                             trail_offset=0, comment_profit=name + 'p', comment_loss=name + 's',
                             comment_trailing=name + 't')

    def enter():
        return strategy.entry('S', direction, 10000, comment=tag)

    def enter_at_stop():
        return strategy.entry('S', direction, 10000, stop=close + side * 0.0003, comment=tag)

    def add(name: str):
        return strategy.entry(name, direction, 5000, comment=tag + 'b')

    def rest_entry():
        return strategy.entry('S', direction, 10000, limit=far_entry, comment=tag)

    def rest_opposite():
        return strategy.entry('Q', opposite, 1000, limit=far_opposite)

    if bar_index == 0:
        if variant == 0:
            rest_opposite()
            level = reached_limit
            exit_any('X', level, na, qty=4000)
        if variant == 1:
            rest_opposite()
            level = reached_limit
            exit_any('X', level, na, qty=4000)
            exit_any('Y', level, na)
        if variant == 2 or variant == 3:
            rest_opposite()
            level = close + side * 0.0008
            exit_any('X', level, na, qty=4000)
        if variant == 4:
            rest_entry()
            exit_any('X', reached_limit, na, qty=4000)
            exit_of('Y', 'S', reached_limit, na)
        if variant == 5:
            rest_entry()
            exit_of('X', 'S', reached_limit, na, qty=4000)
            exit_any('Y', reached_limit, na)
        if variant == 6:
            rest_opposite()
            level = reached_stop
            exit_any('X', na, level, qty=4000)
        if 7 <= variant <= 21 and variant != 19:
            enter()
        if variant == 14:
            add('T')
        if variant == 19:
            rest_opposite()
            exit_any('X', reached_limit, na, qty=4000)
        if variant == 25 or variant == 26:
            enter()
    if bar_index == 1:
        if variant <= 6:
            enter()
        if variant == 0 or variant == 2 or variant == 3:
            exit_any('Y', level, na)
        if variant == 3:
            exit_any('X', level, na, qty=4000)
        if variant == 6:
            exit_any('Y', na, level)
        if variant == 7:
            exit_any('X', far_limit, na)
            exit_ticks('Y', 400, 400, 20, 5)
        if variant == 8:
            exit_any('X', far_limit, na)
            exit_ticks('Y', 40, 400, na, na)
        if variant == 9:
            exit_any('X', far_limit, na)
            exit_any('Y', na, near_stop)
        if variant == 10 or variant == 11 or variant == 14 or variant == 17:
            exit_any('X', far_limit, na, qty=4000)
            exit_any('Y', near_limit, na)
        if variant == 12 or variant == 13:
            level = near_limit
            exit_any('X', level, na, qty=4000)
            exit_any('Y', level, na, qty=3000)
            exit_any('Z', level, na)
        if variant == 15:
            strategy.exit('X', qty=4000, limit=near_limit, oca_name='g', comment_profit='Xp')
            strategy.exit('Y', limit=close + side * 0.0008, oca_name='g', comment_profit='Yp')
        if variant == 16:
            exit_any('X', far_limit, na, qty=4000)
            exit_any('Y', reached_limit, na, qty=3000)
        if variant == 18:
            exit_of('X', 'S', far_limit, na, qty=4000)
            exit_of('Y', 'S', near_limit, na)
        if variant == 19:
            enter()
            add('T')
            exit_of('Y', 'T', reached_limit, na)
        if variant == 20:
            exit_any('X', far_limit, na, qty=4000)
        if variant == 21:
            exit_any('X', far_limit, na)
            exit_any('Y', near_limit, na)
        if variant == 22:
            enter()
            exit_trail('X', reached_limit, reached_stop, reached_trail)
        if variant == 23:
            enter_at_stop()
            exit_trail('X', reached_limit, na, reached_trail)
        if variant == 24:
            enter_at_stop()
            exit_trail('X', na, reached_stop, reached_trail)
        if variant == 25 or variant == 26:
            exit_any('X', far_limit, na)
        if variant == 27:
            enter()
            exit_trail('X', reached_limit, na, reached_trail, qty=4000)
            exit_any('Y', na, reached_stop)
    if bar_index == 2:
        if variant == 9:
            strategy.close('S', qty=3000, comment='cl')
        if variant == 10 or variant == 12:
            strategy.order('R', opposite, 3000, comment='red')
        if variant == 11:
            strategy.order('R', opposite, 7000, comment='red')
        if variant == 13:
            strategy.order('R', opposite, 5000, comment='red')
        if variant == 17 or variant == 18:
            add('S')
        if variant == 20:
            exit_of('Y', 'S', near_limit, na)
            add('T')
        if variant == 21:
            add('T')
        if variant == 25:
            exit_trail('X', reached_limit, na, reached_trail)
        if variant == 26:
            exit_trail('X', na, reached_stop, reached_trail)
    if bar_index == 3:
        if variant == 7 or variant == 8 or variant == 9 or variant == 14:
            strategy.cancel('X')
        if variant == 11 or variant == 21:
            exit_any('X', far_limit, na, qty=1000)
        if variant == 15:
            exit_any('Z', far_limit, na)
        if variant == 16:
            exit_any('X', reached_limit, na, qty=9000)
        if variant == 17:
            exit_any('X', far_limit, na, qty=7000)
        if variant == 18:
            exit_of('X', 'S', far_limit, na, qty=7000)
        if variant == 20:
            exit_any('X', reached_limit, na, qty=4000)
    if bar_index == 6:
        strategy.cancel_all()
        strategy.close_all(comment='end')
    if bar_index == 8:
        strategy.cancel_all()


def __test_helper_run(runner, csv_reader, cycle: int, on_close: bool) -> list[tuple]:
    """The closed trades of the case measured in a cycle of the data file."""
    from ._measured_cycles import cycle_trades

    return cycle_trades(runner, csv_reader, 'test_179_exits_restated_and_cancelled.csv', cycle, on_close,
                        variant=cycle % 28, side=1 if cycle // 28 % 2 == 0 else -1)


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(0, False, [(2, '0L', 1.03535, 2, 'Xp', 1.03535, 4000.0),
                            (2, '0L', 1.03535, 2, 'Yp', 1.03535, 6000.0)], id='limit_already_reached'),
    pytest.param(2, False, [(2, '2L', 1.03626, 2, 'Xp', 1.03626, 4000.0),
                            (2, '2L', 1.03626, 2, 'Yp', 1.03626, 6000.0)], id='limit_in_profit'),
    pytest.param(3, False, [(2, '3L', 1.03133, 3, 'Xp', 1.03233, 4000.0),
                            (2, '3L', 1.03133, 3, 'Yp', 1.03233, 6000.0)], id='restated_after_the_next_exit'),
    pytest.param(6, False, [(2, '6L', 1.02696, 2, 'Xs', 1.02696, 4000.0),
                            (2, '6L', 1.02696, 2, 'Ys', 1.02696, 6000.0)], id='stop_already_reached'),
    pytest.param(1, False, [(2, '1L', 1.03715, 2, 'Xp', 1.03715, 4000.0),
                            (2, '1L', 1.03715, 2, 'Yp', 1.03715, 6000.0)],
                 id='both_exits_before_the_entry_order'),
    pytest.param(0, True, [(1, '0L', 1.03545, 1, 'Xp', 1.03545, 4000.0),
                           (1, '0L', 1.03545, 1, 'Yp', 1.03545, 6000.0)],
                 id='limit_already_reached_on_close'),
    pytest.param(2, True, [(1, '2L', 1.03625, 1, 'Xp', 1.03625, 4000.0),
                           (1, '2L', 1.03625, 1, 'Yp', 1.03625, 6000.0)], id='limit_in_profit_on_close'),
    pytest.param(3, True, [(1, '3L', 1.03132, 3, 'Xp', 1.03233, 4000.0),
                           (1, '3L', 1.03132, 3, 'Yp', 1.03233, 6000.0)],
                 id='restated_after_the_next_exit_on_close'),
    pytest.param(6, True, [(1, '6L', 1.02695, 1, 'Xs', 1.02695, 4000.0),
                           (1, '6L', 1.02695, 1, 'Ys', 1.02695, 6000.0)], id='stop_already_reached_on_close'),
    pytest.param(1, True, [(1, '1L', 1.03714, 1, 'Xp', 1.03714, 4000.0),
                           (1, '1L', 1.03714, 1, 'Yp', 1.03714, 6000.0)],
                 id='both_exits_before_the_entry_order_on_close'),
])
def __test_exit_stated_before_the_entry_order__(runner, csv_reader, cycle, on_close, expected):
    """An exit stated before the entry order keeps its 4000, the next exit gets the other 6000.

    ``X`` is stated one bar before the entry order, while only an order of the opposite side waits;
    ``Y``, without a quantity, comes with the entry order, or in one case right after
    ``X``. Both have the same level.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(4, False, [(2, '4L', 1.02563, 2, 'Yp', 1.02563, 10000.0)],
                 id='unnamed_part_then_named_whole'),
    pytest.param(5, False, [(2, '5L', 1.02676, 2, 'Xp', 1.02676, 4000.0),
                            (2, '5L', 1.02676, 2, 'Yp', 1.02676, 6000.0)], id='named_part_then_unnamed_rest'),
    pytest.param(4, True, [(1, '4L', 1.02562, 1, 'Yp', 1.02562, 10000.0)],
                 id='unnamed_part_then_named_whole_on_close'),
    pytest.param(5, True, [(1, '5L', 1.02677, 1, 'Xp', 1.02677, 4000.0),
                           (1, '5L', 1.02677, 1, 'Yp', 1.02677, 6000.0)],
                 id='named_part_then_unnamed_rest_on_close'),
])
def __test_exit_naming_the_pending_entry__(runner, csv_reader, cycle, on_close, expected):
    """An exit naming the pending entry takes its quantity before an exit naming none.

    Both exits are stated with a resting entry order, which a market order under the same id
    replaces on the next bar. The unnamed exit of 4000 gets nothing beside a named exit of the whole
    entry, although it was stated first; beside a named exit of 4000 the unnamed one closes the
    other 6000. With ``process_orders_on_close`` they fill at the close that fills the entry.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(7, False, [(1, '7L', 1.02962, 4, 'Yt', 1.02984, 10000.0)], id='next_exit_trails'),
    pytest.param(8, False, [(1, '8L', 1.02909, 4, 'Yp', 1.02949, 10000.0)], id='next_exit_has_profit_ticks'),
    pytest.param(37, False, [(1, '9S', 1.0201, 3, 'cl', 1.02065, -3000.0),
                             (1, '9S', 1.0201, 4, 'Ys', 1.0208, -7000.0)],
                 id='next_exit_has_stop_after_partial_close'),
    pytest.param(182, False, [(1, '14L', 1.04718, 5, 'Yp', 1.04689, 10000.0),
                              (1, '14Lb', 1.04718, 5, 'Yp', 1.04689, 5000.0)], id='two_entries'),
    pytest.param(7, True, [(0, '7L', 1.02961, 4, 'Yt', 1.02984, 10000.0)], id='next_exit_trails_on_close'),
    pytest.param(8, True, [(0, '8L', 1.02908, 4, 'Yp', 1.02948, 10000.0)],
                 id='next_exit_has_profit_ticks_on_close'),
    pytest.param(37, True, [(0, '9S', 1.02011, 2, 'cl', 1.02067, -3000.0),
                            (0, '9S', 1.02011, 3, 'Ys', 1.02079, -7000.0)],
                 id='next_exit_has_stop_after_partial_close_on_close'),
    pytest.param(182, True, [(0, '14L', 1.04719, 5, 'Yp', 1.04689, 10000.0),
                             (0, '14Lb', 1.04719, 5, 'Yp', 1.04689, 5000.0)], id='two_entries_on_close'),
])
def __test_cancelled_exit_frees_its_quantity__(runner, csv_reader, cycle, on_close, expected):
    """Cancelling the exit that held the entry hands its quantity to the next exit.

    ``X`` has a limit out of reach and holds the whole entry, or 4000 in the case of two entries;
    ``Y`` was stated after it without a quantity. ``X`` is cancelled two bars later, and ``Y`` closes
    everything that is left when its level is reached.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(269, False, [(1, '17S', 1.08584, 4, 'Yp', 1.08531, -3000.0),
                              (1, '17S', 1.08584, 7, 'end', 1.0852, -7000.0),
                              (3, '17Sb', 1.08566, 7, 'end', 1.0852, -5000.0)], id='first_exit_grows'),
    pytest.param(158, False, [(1, '18S', 1.04812, 4, 'Yp', 1.04757, -3000.0),
                              (1, '18S', 1.04812, 7, 'end', 1.04786, -7000.0),
                              (3, '18Sb', 1.04834, 7, 'end', 1.04786, -5000.0)],
                 id='first_exit_grows_both_name_the_entry'),
    pytest.param(49, False, [(1, '21S', 1.02849, 4, 'Yp', 1.02847, -9000.0),
                             (1, '21S', 1.02849, 4, 'Yp', 1.02847, -1000.0),
                             (3, '21Sb', 1.02891, 4, 'Yp', 1.02847, -3000.0),
                             (3, '21Sb', 1.02891, 7, 'end', 1.02882, -2000.0)],
                 id='first_exit_shrinks_two_entries'),
    pytest.param(269, True, [(0, '17S', 1.08583, 4, 'Yp', 1.08531, -3000.0),
                             (0, '17S', 1.08583, 6, 'end', 1.08519, -7000.0),
                             (2, '17Sb', 1.08568, 6, 'end', 1.08519, -5000.0)],
                 id='first_exit_grows_on_close'),
    pytest.param(158, True, [(0, '18S', 1.04811, 4, 'Yp', 1.04757, -3000.0),
                             (0, '18S', 1.04811, 6, 'end', 1.04785, -7000.0),
                             (2, '18Sb', 1.04833, 6, 'end', 1.04785, -5000.0)],
                 id='first_exit_grows_both_name_the_entry_on_close'),
    pytest.param(49, True, [(0, '21S', 1.0285, 4, 'Yp', 1.02847, -9000.0),
                            (0, '21S', 1.0285, 4, 'Yp', 1.02847, -1000.0),
                            (2, '21Sb', 1.0289, 4, 'Yp', 1.02847, -3000.0),
                            (2, '21Sb', 1.0289, 6, 'end', 1.02884, -2000.0)],
                 id='first_exit_shrinks_two_entries_on_close'),
])
def __test_restated_quantity_moves_the_next_exit__(runner, csv_reader, cycle, on_close, expected):
    """Restating the first exit with another quantity changes what the second exit closes.

    ``X``, out of reach, grows from 4000 to 7000 and leaves ``Y`` 3000 of the first entry and
    nothing of the added 5000. Cut from everything to 1000, it leaves ``Y`` 9000 of the first entry
    and 4000 of the second; those 13000 close the oldest entry first, so 1000 of the second part
    still come off the first entry.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(16, False, [(1, '16L', 1.04003, 2, 'Yp', 1.03974, 3000.0),
                             (1, '16L', 1.04003, 4, 'Xp', 1.04143, 7000.0)],
                 id='first_exit_grows_beyond_the_rest'),
    pytest.param(16, True, [(0, '16L', 1.04002, 1, 'Yp', 1.03973, 3000.0),
                            (0, '16L', 1.04002, 3, 'Xp', 1.04145, 7000.0)],
                 id='first_exit_grows_beyond_the_rest_on_close'),
])
def __test_restated_exit_closes_no_more_than_is_left__(runner, csv_reader, cycle, on_close, expected):
    """An exit restated with more than the entry still holds closes what is left.

    ``Y`` closes 3000 at once while ``X`` of 4000 is out of reach. ``X``, restated with 9000 behind the
    market, closes the other 7000.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(234, False, [(1, '10L', 1.09169, 3, 'red', 1.09223, 3000.0),
                              (1, '10L', 1.09169, 4, 'Yp', 1.09311, 3000.0),
                              (1, '10L', 1.09169, 7, 'end', 1.09411, 4000.0)], id='cut_to_7000'),
    pytest.param(11, False, [(1, '11L', 1.0316, 3, 'red', 1.03088, 7000.0),
                             (1, '11L', 1.0316, 4, 'Yp', 1.03128, 2000.0),
                             (1, '11L', 1.0316, 7, 'end', 1.03402, 1000.0)],
                 id='cut_to_3000_and_first_exit_restated'),
    pytest.param(234, True, [(0, '10L', 1.09171, 2, 'red', 1.09224, 3000.0),
                             (0, '10L', 1.09171, 4, 'Yp', 1.09311, 3000.0),
                             (0, '10L', 1.09171, 6, 'end', 1.09412, 4000.0)], id='cut_to_7000_on_close'),
    pytest.param(11, True, [(0, '11L', 1.03161, 2, 'red', 1.03089, 7000.0),
                            (0, '11L', 1.03161, 4, 'Yp', 1.03128, 2000.0),
                            (0, '11L', 1.03161, 6, 'end', 1.03401, 1000.0)],
                 id='cut_to_3000_and_first_exit_restated_on_close'),
])
def __test_market_order_cuts_the_entry__(runner, csv_reader, cycle, on_close, expected):
    """Of what a market order leaves, the first exit keeps its quantity and the second the rest.

    An opposite ``strategy.order`` of 3000 leaves 7000: ``X`` holds 4000 and ``Y`` closes 3000. One of
    7000 leaves 3000: ``X``, restated with 1000, holds that and ``Y`` closes 2000.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(12, False, [(1, '12L', 1.03448, 2, 'Xp', 1.0339, 4000.0),
                             (1, '12L', 1.03448, 2, 'Yp', 1.0339, 3000.0),
                             (1, '12L', 1.03448, 2, 'Zp', 1.0339, 3000.0),
                             (3, 'red', 1.04134, 7, 'end', 1.04355, -3000.0)], id='then_an_order_of_3000'),
    pytest.param(13, False, [(1, '13L', 1.03808, 2, 'Xp', 1.03973, 4000.0),
                             (1, '13L', 1.03808, 2, 'Yp', 1.03973, 3000.0),
                             (1, '13L', 1.03808, 2, 'Zp', 1.03973, 3000.0),
                             (3, 'red', 1.03947, 7, 'end', 1.03854, -5000.0)], id='then_an_order_of_5000'),
    pytest.param(12, True, [(0, '12L', 1.03449, 2, 'Xp', 1.0339, 4000.0),
                            (0, '12L', 1.03449, 2, 'Yp', 1.0339, 3000.0),
                            (0, '12L', 1.03449, 2, 'Zp', 1.0339, 3000.0),
                            (2, 'red', 1.04135, 6, 'end', 1.04354, -3000.0)],
                 id='then_an_order_of_3000_on_close'),
    pytest.param(13, True, [(0, '13L', 1.03806, 2, 'Xp', 1.03973, 4000.0),
                            (0, '13L', 1.03806, 2, 'Yp', 1.03973, 3000.0),
                            (0, '13L', 1.03806, 2, 'Zp', 1.03973, 3000.0),
                            (2, 'red', 1.03946, 6, 'end', 1.03855, -5000.0)],
                 id='then_an_order_of_5000_on_close'),
])
def __test_exits_at_one_level_fill_in_call_order__(runner, csv_reader, cycle, on_close, expected):
    """Exits stated at one level fill in the order of their calls.

    ``X`` of 4000, ``Y`` of 3000 and ``Z`` for the rest close the whole entry on the bar after they were
    stated. The opposite ``strategy.order`` placed at the close of that bar meets no position and
    opens one with its full quantity.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(15, False, [(1, '15L', 1.03797, 2, 'Xp', 1.0385, 4000.0),
                             (1, '15L', 1.03797, 5, 'Yp', 1.0389, 2000.0),
                             (1, '15L', 1.03797, 7, 'end', 1.03924, 4000.0)], id='two_exits_in_one_group'),
    pytest.param(15, True, [(0, '15L', 1.03798, 2, 'Xp', 1.0385, 4000.0),
                            (0, '15L', 1.03798, 5, 'Yp', 1.0389, 2000.0),
                            (0, '15L', 1.03798, 6, 'end', 1.03925, 4000.0)],
                 id='two_exits_in_one_group_on_close'),
])
def __test_oca_fill_shrinks_the_other_exit__(runner, csv_reader, cycle, on_close, expected):
    """A fill in an OCA group takes its quantity off the group's other exit.

    ``X`` closes 4000. ``Y``, stated for the other 6000 in the same group, then closes 2000. An exit
    outside the group, stated between the two fills and out of reach, changes nothing in that.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(19, False, [(2, '19L', 1.03402, 2, 'Xp', 1.03402, 4000.0),
                             (2, '19L', 1.03402, 2, 'Yp', 1.03402, 5000.0),
                             (2, '19L', 1.03402, 7, 'end', 1.03487, 1000.0),
                             (2, '19Lb', 1.03402, 7, 'end', 1.03487, 5000.0)],
                 id='exit_naming_the_second_entry'),
    pytest.param(20, False, [(1, '20L', 1.03529, 4, 'Xp', 1.03475, 4000.0),
                             (1, '20L', 1.03529, 4, 'Xp', 1.03475, 4000.0),
                             (1, '20L', 1.03529, 6, 'Yp', 1.03541, 2000.0),
                             (3, '20Lb', 1.03502, 6, 'Yp', 1.03541, 4000.0),
                             (3, '20Lb', 1.03502, 7, 'end', 1.03546, 1000.0)],
                 id='exit_covering_both_entries'),
    pytest.param(19, True, [(1, '19L', 1.03394, 1, 'Xp', 1.03394, 4000.0),
                            (1, '19L', 1.03394, 1, 'Yp', 1.03394, 5000.0),
                            (1, '19L', 1.03394, 6, 'end', 1.0349, 1000.0),
                            (1, '19Lb', 1.03394, 6, 'end', 1.0349, 5000.0)],
                 id='exit_naming_the_second_entry_on_close'),
    pytest.param(20, True, [(0, '20L', 1.03528, 3, 'Xp', 1.03476, 4000.0),
                            (0, '20L', 1.03528, 3, 'Xp', 1.03476, 4000.0),
                            (0, '20L', 1.03528, 6, 'Yp', 1.03541, 2000.0),
                            (2, '20Lb', 1.03501, 6, 'Yp', 1.03541, 4000.0),
                            (2, '20Lb', 1.03501, 6, 'end', 1.03547, 1000.0)],
                 id='exit_covering_both_entries_on_close'),
])
def __test_exit_closes_the_oldest_entry_first__(runner, csv_reader, cycle, on_close, expected):
    """The quantity an exit holds of a later entry comes off the oldest entry first.

    In the first case ``Y`` names the second entry and holds its 5000: it closes 5000 of the first. In
    the other one ``X`` holds 4000 of each entry and closes 8000 of the first, and the 6000 ``Y`` holds
    of the first entry close the last 2000 of it and 4000 of the second.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(22, False, [(2, '22L', 1.02824, 2, 'Xs', 1.02824, 10000.0)], id='limit_stop_and_trail'),
    pytest.param(23, False, [(2, '23L', 1.03083, 2, 'Xt', 1.03083, 10000.0)],
                 id='limit_and_trail_of_a_stop_entry'),
    pytest.param(25, False, [(1, '25L', 1.03181, 3, 'Xt', 1.03093, 10000.0)],
                 id='limit_and_trail_on_an_open_position'),
    pytest.param(27, False, [(2, '27L', 1.03078, 2, 'Xt', 1.03078, 4000.0),
                             (2, '27L', 1.03078, 2, 'Ys', 1.03078, 6000.0)],
                 id='limit_and_trail_beside_a_stop'),
    pytest.param(81, False, [(1, '25L', 1.04951, 3, 'Xp', 1.04937, 10000.0)],
                 id='limit_and_trail_opening_short_of_the_trail'),
    pytest.param(52, False, [(5, '24S', 1.0297, 5, 'Xs', 1.0297, -10000.0)],
                 id='stop_and_trail_of_a_stop_entry'),
    pytest.param(26, False, [(1, '26L', 1.02991, 3, 'Xs', 1.03133, 10000.0)],
                 id='stop_and_trail_on_an_open_position'),
    pytest.param(23, True, [(2, '23L', 1.03083, 2, 'Xt', 1.03083, 10000.0)],
                 id='limit_and_trail_of_a_stop_entry_on_close'),
    pytest.param(26, True, [(0, '26L', 1.02992, 2, 'Xs', 1.03132, 10000.0)],
                 id='stop_and_trail_on_an_open_position_on_close'),
    pytest.param(27, True, [(1, '27L', 1.03077, 1, 'Xt', 1.03077, 4000.0),
                            (1, '27L', 1.03077, 1, 'Ys', 1.03077, 6000.0)],
                 id='limit_and_trail_beside_a_stop_on_close'),
    pytest.param(52, True, [(5, '24S', 1.0297, 5, 'Xs', 1.0297, -10000.0)],
                 id='stop_and_trail_of_a_stop_entry_on_close'),
    pytest.param(22, True, [(1, '22L', 1.02826, 1, 'Xs', 1.02826, 10000.0)],
                 id='limit_stop_and_trail_on_close'),
    pytest.param(25, True, [(0, '25L', 1.03182, 2, 'Xt', 1.03094, 10000.0)],
                 id='limit_and_trail_on_an_open_position_on_close'),
])
def __test_exit_with_several_sides_reached__(runner, csv_reader, cycle, on_close, expected):
    """An exit beyond its limit and its stop or trail at once fills by the stop or the trail.

    The comment of the closing trade names the side. An exit with a limit, a stop and a trail behind
    the market fills by the stop, one with a limit and a trail by the trail, also when an entry stop
    fills inside the bar. An exit restated on an open position with a limit and a trail fills by the
    trail when the bar opens at or beyond the trail's stop, and by the limit when it opens short of
    it; at the close it fills by the trail. One with a stop and a trail fills by the stop. The trail
    of one exit also fills before the stop of the other.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected

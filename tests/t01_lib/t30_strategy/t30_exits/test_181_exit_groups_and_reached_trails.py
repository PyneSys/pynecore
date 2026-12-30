"""
@pyne

An OCA fill leaves the other exits their parts of the entry, and a reached trail fills first

Exits of one entry of 10000 that share an ``oca_name``: what the others hold and close after one
of them filled. Exits with a trail the price is already beyond: when they fill beside the stop or
the limit of another exit or their own limit, and where the trail starts.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-30): every expected trade is a row of the
strategy tester's list for these bars.
"""
import pytest

from pynecore.lib import bar_index, close, input, na, script, strategy, string


@script.strategy(
    "Exits In An OCA Group And Trails Already Reached",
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

    # A level the bars never reach
    far_limit = close + side * 0.02
    # Levels the price is already beyond
    reached_limit = close - side * 0.02
    reached_stop = close + side * 0.02
    reached_trail = close - side * 0.02
    # A level the bars may reach
    near_limit = close + side * 0.0008

    def exit_plain(name: str, limit: float, stop: float, qty: float = na):
        return strategy.exit(name, qty=qty, limit=limit, stop=stop, comment_profit=name + 'p',
                             comment_loss=name + 's', comment_trailing=name + 't')

    def exit_group(name: str, limit: float, qty: float = na):
        return strategy.exit(name, qty=qty, limit=limit, oca_name='g', comment_profit=name + 'p',
                             comment_loss=name + 's', comment_trailing=name + 't')

    def exit_trail(name: str, limit: float, trail_offset: float, qty: float = na):
        return strategy.exit(name, qty=qty, limit=limit, trail_price=reached_trail,
                             trail_offset=trail_offset, comment_profit=name + 'p',
                             comment_loss=name + 's', comment_trailing=name + 't')

    def enter():
        return strategy.entry('S', direction, 10000, comment=tag)

    def enter_at_stop():
        return strategy.entry('S', direction, 10000, stop=close + side * 0.0003, comment=tag)

    if bar_index == 0:
        if variant <= 7 or variant >= 15:
            enter()
    if bar_index == 1:
        if variant <= 3:
            exit_group('X', reached_limit, 3000)
            exit_group('Y', far_limit, 3000)
            exit_group('Z', far_limit)
        if variant == 4:
            exit_group('X', reached_limit, 3000)
            exit_group('Y', far_limit, 6000)
            exit_group('Z', far_limit)
        if variant == 5:
            exit_group('X', reached_limit, 3000)
            exit_group('Y', near_limit, 6000)
        if variant == 6 or variant == 7:
            exit_plain('W', far_limit, na, qty=2000)
            exit_group('X', reached_limit, 3000)
            exit_group('Y', near_limit)
        if variant == 8:
            enter()
            exit_trail('X', na, 0, 4000)
            exit_plain('Y', na, reached_stop)
        if variant == 9:
            enter()
            exit_plain('Y', na, reached_stop, qty=6000)
            exit_trail('X', na, 0)
        if variant == 10:
            enter()
            exit_plain('X', reached_limit, na, qty=4000)
            exit_trail('Y', na, 0)
        if variant == 11:
            enter()
            exit_trail('X', na, 5)
        if variant == 12:
            enter_at_stop()
            exit_trail('X', na, 0, 4000)
            exit_plain('Y', na, reached_stop)
        if variant == 13:
            enter_at_stop()
            exit_plain('X', reached_limit, na, qty=4000)
            exit_trail('Y', na, 0)
        if variant == 14:
            enter()
            exit_trail('X', reached_limit, 5)
        if variant == 15:
            exit_trail('X', reached_limit, 5)
        if variant == 16:
            exit_trail('X', na, 0, 4000)
            exit_plain('Y', reached_limit, na)
        if variant == 17:
            strategy.entry('S', direction, 5000, comment=tag + 'b')
    if bar_index == 2:
        if variant == 5:
            strategy.order('R', opposite, 2000, comment='red')
        if variant == 6:
            strategy.cancel('W')
        if variant == 7:
            exit_plain('W', far_limit, na, qty=1000)
        if variant == 17:
            exit_plain('X', far_limit, na, qty=4000)
            exit_plain('Y', near_limit, na)
    if bar_index == 3:
        if variant == 0:
            exit_plain('Z', reached_limit, na)
        if variant == 1:
            exit_plain('Y', reached_limit, na, qty=3000)
        if variant == 2:
            exit_plain('Y', reached_limit, na, qty=3000)
            exit_plain('Z', reached_limit, na)
        if variant == 3:
            exit_plain('Z', reached_limit, na)
            exit_plain('Y', reached_limit, na, qty=3000)
        if variant == 4:
            exit_plain('W', reached_limit, na)
        if variant == 17:
            strategy.close('S', qty=3000, comment='cl')
    if bar_index == 6:
        strategy.cancel_all()
        strategy.close_all(comment='end')
    if bar_index == 8:
        strategy.cancel_all()


def __test_helper_run(runner, csv_reader, cycle: int, on_close: bool) -> list[tuple]:
    """The closed trades of the case measured in a cycle of the data file."""
    from ._measured_cycles import cycle_trades

    return cycle_trades(runner, csv_reader, 'test_181_exit_groups_and_reached_trails.csv', cycle, on_close,
                        variant=cycle % 18, side=1 if cycle // 18 % 2 == 0 else -1)


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(0, False, [(1, '0L', 1.03535, 2, 'Xp', 1.03535, 3000.0),
                            (1, '0L', 1.03535, 4, 'Zp', 1.03508, 4000.0),
                            (1, '0L', 1.03535, 7, 'end', 1.03508, 3000.0)], id='last_exit_restated'),
    pytest.param(3, False, [(1, '3L', 1.03155, 2, 'Xp', 1.03133, 3000.0),
                            (1, '3L', 1.03155, 4, 'Zp', 1.03036, 4000.0),
                            (1, '3L', 1.03155, 4, 'Yp', 1.03036, 3000.0)], id='both_restated_last_one_first'),
    pytest.param(4, False, [(1, '4L', 1.02624, 2, 'Xp', 1.02563, 3000.0),
                            (1, '4L', 1.02624, 7, 'end', 1.02647, 7000.0)], id='new_exit_gets_nothing'),
    pytest.param(1, False, [(1, '1L', 1.03704, 2, 'Xp', 1.03715, 3000.0),
                            (1, '1L', 1.03704, 4, 'Yp', 1.03692, 3000.0),
                            (1, '1L', 1.03704, 7, 'end', 1.03615, 4000.0)], id='middle_exit_restated'),
    pytest.param(2, False, [(1, '2L', 1.03487, 2, 'Xp', 1.03626, 3000.0),
                            (1, '2L', 1.03487, 4, 'Yp', 1.03516, 3000.0),
                            (1, '2L', 1.03487, 4, 'Zp', 1.03516, 4000.0)], id='both_restated_in_order'),
    pytest.param(0, True, [(0, '0L', 1.03529, 1, 'Xp', 1.03545, 3000.0),
                           (0, '0L', 1.03529, 3, 'Zp', 1.03507, 4000.0),
                           (0, '0L', 1.03529, 6, 'end', 1.03507, 3000.0)], id='last_exit_restated_on_close'),
    pytest.param(3, True, [(0, '3L', 1.03153, 1, 'Xp', 1.03132, 3000.0),
                           (0, '3L', 1.03153, 3, 'Zp', 1.03038, 4000.0),
                           (0, '3L', 1.03153, 3, 'Yp', 1.03038, 3000.0)],
                 id='both_restated_last_one_first_on_close'),
    pytest.param(4, True, [(0, '4L', 1.02625, 1, 'Xp', 1.02562, 3000.0),
                           (0, '4L', 1.02625, 6, 'end', 1.02649, 7000.0)],
                 id='new_exit_gets_nothing_on_close'),
    pytest.param(1, True, [(0, '1L', 1.03703, 1, 'Xp', 1.03714, 3000.0),
                           (0, '1L', 1.03703, 3, 'Yp', 1.03691, 3000.0),
                           (0, '1L', 1.03703, 6, 'end', 1.03616, 4000.0)],
                 id='middle_exit_restated_on_close'),
    pytest.param(2, True, [(0, '2L', 1.03486, 1, 'Xp', 1.03625, 3000.0),
                           (0, '2L', 1.03486, 3, 'Yp', 1.03515, 3000.0),
                           (0, '2L', 1.03486, 3, 'Zp', 1.03515, 4000.0)],
                 id='both_restated_in_order_on_close'),
])
def __test_group_partner_keeps_its_part__(runner, csv_reader, cycle, on_close, expected):
    """After an exit of an OCA group filled, the others still hold their parts of the entry.

    ``X`` closes 3000, then exits without a group are stated behind the market. ``Z`` restated closes
    the 4000 it had and ``Y`` its 3000, whether one of them is restated or both, in either order. A new
    exit gets nothing while ``Y`` and ``Z`` hold the remaining 7000 between them.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(41, False, [(1, '5L', 1.02589, 2, 'Xp', 1.02537, 3000.0),
                             (1, '5L', 1.02589, 3, 'red', 1.02528, 2000.0),
                             (1, '5L', 1.02589, 5, 'Yp', 1.02618, 5000.0)], id='market_order_cuts_the_entry'),
    pytest.param(6, False, [(1, '6L', 1.02688, 2, 'Xp', 1.02696, 3000.0),
                            (1, '6L', 1.02688, 5, 'Yp', 1.02775, 7000.0)],
                 id='exit_outside_the_group_cancelled'),
    pytest.param(7, False, [(1, '7L', 1.02962, 2, 'Xp', 1.02901, 3000.0),
                            (1, '7L', 1.02962, 4, 'Yp', 1.0298, 6000.0),
                            (1, '7L', 1.02962, 7, 'end', 1.02959, 1000.0)],
                 id='exit_outside_the_group_shrinks'),
    pytest.param(41, True, [(0, '5L', 1.02587, 1, 'Xp', 1.02538, 3000.0),
                            (0, '5L', 1.02587, 2, 'red', 1.02527, 2000.0),
                            (0, '5L', 1.02587, 5, 'Yp', 1.02618, 5000.0)],
                 id='market_order_cuts_the_entry_on_close'),
    pytest.param(6, True, [(0, '6L', 1.02687, 1, 'Xp', 1.02695, 3000.0),
                           (0, '6L', 1.02687, 5, 'Yp', 1.02775, 7000.0)],
                 id='exit_outside_the_group_cancelled_on_close'),
    pytest.param(7, True, [(0, '7L', 1.02961, 1, 'Xp', 1.029, 3000.0),
                           (0, '7L', 1.02961, 4, 'Yp', 1.0298, 6000.0),
                           (0, '7L', 1.02961, 6, 'end', 1.02961, 1000.0)],
                 id='exit_outside_the_group_shrinks_on_close'),
])
def __test_group_partner_takes_what_becomes_free__(runner, csv_reader, cycle, on_close, expected):
    """After its OCA partner filled, an exit still closes all that a later change leaves it.

    ``X`` closes 3000 and leaves 7000. A market order of 2000 leaves 5000, and ``Y`` of 6000 closes all
    of it. With a further exit ``W`` of 2000 outside the group, ``Y`` closes 7000 once ``W`` is
    cancelled, and 6000 once ``W`` is restated with 1000.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(8, False, [(2, '8L', 1.02993, 2, 'Xt', 1.02993, 4000.0),
                            (2, '8L', 1.02993, 2, 'Ys', 1.02993, 6000.0)], id='trail_stated_before_a_stop'),
    pytest.param(9, False, [(2, '9L', 1.03009, 2, 'Xt', 1.03009, 4000.0),
                            (2, '9L', 1.03009, 2, 'Ys', 1.03009, 6000.0)], id='trail_stated_after_a_stop'),
    pytest.param(10, False, [(2, '10L', 1.03026, 2, 'Yt', 1.03026, 6000.0),
                             (2, '10L', 1.03026, 2, 'Xp', 1.03026, 4000.0)], id='trail_stated_after_a_limit'),
    pytest.param(12, False, [(2, '12L', 1.0338, 2, 'Xt', 1.0338, 4000.0),
                             (2, '12L', 1.0338, 2, 'Ys', 1.0338, 6000.0)],
                 id='stop_entry_trail_before_a_stop'),
    pytest.param(13, False, [(2, '13L', 1.03963, 2, 'Yt', 1.03963, 6000.0),
                             (2, '13L', 1.03963, 2, 'Xp', 1.03963, 4000.0)],
                 id='stop_entry_trail_after_a_limit'),
    pytest.param(8, True, [(1, '8L', 1.02994, 1, 'Xt', 1.02994, 4000.0),
                           (1, '8L', 1.02994, 1, 'Ys', 1.02994, 6000.0)],
                 id='trail_stated_before_a_stop_on_close'),
    pytest.param(9, True, [(1, '9L', 1.0301, 1, 'Xt', 1.0301, 4000.0),
                           (1, '9L', 1.0301, 1, 'Ys', 1.0301, 6000.0)],
                 id='trail_stated_after_a_stop_on_close'),
    pytest.param(10, True, [(1, '10L', 1.03028, 1, 'Yt', 1.03028, 6000.0),
                            (1, '10L', 1.03028, 1, 'Xp', 1.03028, 4000.0)],
                 id='trail_stated_after_a_limit_on_close'),
    pytest.param(12, True, [(2, '12L', 1.0338, 2, 'Xt', 1.0338, 4000.0),
                            (2, '12L', 1.0338, 2, 'Ys', 1.0338, 6000.0)],
                 id='stop_entry_trail_before_a_stop_on_close'),
    pytest.param(13, True, [(2, '13L', 1.03963, 2, 'Yt', 1.03963, 6000.0),
                            (2, '13L', 1.03963, 2, 'Xp', 1.03963, 4000.0)],
                 id='stop_entry_trail_after_a_limit_on_close'),
])
def __test_reached_trail_fills_first__(runner, csv_reader, cycle, on_close, expected):
    """When an entry fills beyond both, a trail closes before another exit's stop or limit.

    The trail comes first whether its call was stated first or second, for a market entry and for a
    stop entry inside the bar.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(16, False, [(1, '16L', 1.04003, 2, 'Yp', 1.03974, 6000.0),
                             (1, '16L', 1.04003, 2, 'Xt', 1.03974, 4000.0)],
                 id='trail_stated_before_a_limit'),
    pytest.param(16, True, [(0, '16L', 1.04002, 1, 'Xt', 1.03973, 4000.0),
                            (0, '16L', 1.04002, 1, 'Yp', 1.03973, 6000.0)],
                 id='trail_stated_before_a_limit_on_close'),
])
def __test_trail_the_open_falls_short_of__(runner, csv_reader, cycle, on_close, expected):
    """A trail the open falls short of fills after another exit's limit, at the close before it.

    The exits are stated on an open position, both already reached: ``X`` trails without an offset, ``Y``
    has a limit. The next bar opens one tick better than the close the trail starts from, and ``Y``
    fills before it. With ``process_orders_on_close`` both fill at that close, the trail first.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(14, False, [(2, '14L', 1.03877, 2, 'Xp', 1.03877, 10000.0)],
                 id='stated_with_the_entry_order'),
    pytest.param(15, False, [(1, '15L', 1.03797, 2, 'Xp', 1.03809, 10000.0)],
                 id='stated_on_an_open_position'),
    pytest.param(14, True, [(1, '14L', 1.03876, 1, 'Xp', 1.03876, 10000.0)],
                 id='stated_with_the_entry_order_on_close'),
    pytest.param(15, True, [(0, '15L', 1.03798, 1, 'Xp', 1.0381, 10000.0)],
                 id='stated_on_an_open_position_on_close'),
])
def __test_limit_fills_before_a_trail_with_offset__(runner, csv_reader, cycle, on_close, expected):
    """An exit beyond its limit and trail price fills by the limit if the trail has an offset.

    The trail starts 5 ticks away from the price at which the limit fills at once.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(11, False, [(2, '11L', 1.03087, 2, 'Xt', 1.03082, 10000.0)], id='offset_of_5_ticks'),
    pytest.param(11, True, [(1, '11L', 1.03088, 2, 'Xt', 1.03083, 10000.0)], id='offset_of_5_ticks_on_close'),
])
def __test_trail_starts_at_the_entry_fill__(runner, csv_reader, cycle, on_close, expected):
    """A trail already reached when the entry fills starts from the price of that fill.

    The offset is 5 ticks. The entry filled at the open of 1.03087 is closed at 1.03082, the one filled
    at the close of 1.03088 at 1.03083, although the next bar opens at 1.03087.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(35, False, [(1, '17S', 1.02138, 4, 'cl', 1.02167, -3000.0),
                             (1, '17S', 1.02138, 4, 'Yp', 1.02091, -3000.0),
                             (1, '17S', 1.02138, 7, 'end', 1.02238, -4000.0),
                             (2, '17Sb', 1.02192, 7, 'end', 1.02238, -5000.0)],
                 id='two_entries_under_one_id'),
    pytest.param(35, True, [(0, '17S', 1.02137, 3, 'cl', 1.02172, -3000.0),
                            (0, '17S', 1.02137, 4, 'Yp', 1.02091, -3000.0),
                            (0, '17S', 1.02137, 6, 'end', 1.02237, -4000.0),
                            (1, '17Sb', 1.02193, 6, 'end', 1.02237, -5000.0)],
                 id='two_entries_under_one_id_on_close'),
])
def __test_partial_close_leaves_the_second_exit_the_rest__(runner, csv_reader, cycle, on_close, expected):
    """After a partial close the first exit keeps its 4000 and the second closes the other 3000.

    ``strategy.close`` takes 3000 off the first of two entries under one id. ``X`` is out of reach; ``Y``,
    without a quantity, closes 3000 of the first entry and nothing of the second.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected

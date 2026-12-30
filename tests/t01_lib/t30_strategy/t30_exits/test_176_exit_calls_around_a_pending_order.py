"""
@pyne

An exit issued before the entry fills goes before the exits issued after it

An exit can be issued while its entry order, or only an order that never fills, is pending. The
order in which the exits were first issued decides which of them closes the entry and how much each
one gets, not their names, their levels or what became of the order that was pending at the time. The
one thing that comes before that order is ``from_entry``: an exit that names the entry goes ahead of
an unnamed one.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-30): every expected trade is a row of the
strategy tester's list for these bars.
"""
import pytest

from pynecore.lib import bar_index, close, input, na, script, strategy, string


@script.strategy(
    "Exit Calls Around A Pending Order",
    overlay=True,
    initial_capital=1000000,
    pyramiding=5,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    margin_long=100,
    margin_short=100,
)
def main(variant=input.int(0, "Variant"), side=input.int(1, "Side")):
    far: float = 0.02
    # The price is already beyond a level called "through": such an exit fills at once
    limit_far = close + side * far
    limit_through = close - side * far
    stop_far = close - side * far
    stop_through = close + side * far
    entry_side = strategy.long if side > 0 else strategy.short
    other_side = strategy.short if side > 0 else strategy.long
    far_opposite = close + side * 0.05
    far_pullback = close - side * 0.05
    tag = string.tostring(variant) + ('L' if side > 0 else 'S')

    def exit_any(exit_id: str, limit: float, stop: float, qty: float = na, qty_percent: float = na):
        return strategy.exit(exit_id, qty=qty, qty_percent=qty_percent, limit=limit, stop=stop,
                             comment_profit=exit_id + 'p', comment_loss=exit_id + 's',
                             comment_trailing=exit_id + 't')

    def exit_from(exit_id: str, from_entry: str, limit: float, stop: float, qty: float = na, qty_percent: float = na):
        return strategy.exit(exit_id, from_entry, qty=qty, qty_percent=qty_percent, limit=limit, stop=stop,
                             comment_profit=exit_id + 'p', comment_loss=exit_id + 's',
                             comment_trailing=exit_id + 't')

    def exit_ticks(exit_id: str, profit: float, loss: float, trail_points: float, trail_offset: float, qty: float = na):
        return strategy.exit(exit_id, qty=qty, profit=profit, loss=loss, trail_points=trail_points,
                             trail_offset=trail_offset,
                             comment_profit=exit_id + 'p', comment_loss=exit_id + 's',
                             comment_trailing=exit_id + 't')

    def far_order():
        return strategy.entry('Q', other_side, 1000, limit=far_opposite)

    def enter(qty: float = 10000):
        return strategy.entry('S', entry_side, qty, comment=tag)

    if bar_index == 0:
        if variant == 0 or variant == 4 or variant == 5 or variant == 6:
            far_order()
            exit_any('Long', limit_through, na)
        if variant == 1:
            far_order()
            exit_any('Short', limit_through, na)
        if variant == 2:
            far_order()
            exit_any('a', limit_through, na)
        if variant == 3:
            far_order()
            exit_any('b', limit_through, na)
        if variant == 7:
            far_order()
            exit_any('X', limit_through, na, qty=4000)
        if variant == 8:
            far_order()
            exit_any('X', limit_through, na)
        if variant == 9:
            far_order()
            exit_any('X', limit_through, na, qty_percent=30)
        if variant == 10:
            far_order()
            exit_any('X', limit_far, stop_far)
        if variant == 15 or variant == 16:
            strategy.entry('S', entry_side, 10000, limit=far_pullback, comment=tag)
            exit_from('X', 'S', limit_through, na)
        if variant == 17:
            strategy.entry('S', entry_side, 6000, limit=far_pullback, comment=tag)
            exit_from('X', 'S', limit_through, na)
        if variant == 18:
            strategy.entry('S', entry_side, 6000, limit=far_pullback, comment=tag)
            exit_any('X', limit_through, na)
        if variant == 19:
            strategy.entry('S', entry_side, 10000, limit=far_pullback, comment=tag)
            exit_any('X', limit_through, na)
        if variant == 20:
            far_order()
            exit_any('X', limit_through, na, qty=3000)
            exit_any('Y', limit_through, na, qty=3000)
        if variant == 22 or variant == 23:
            strategy.entry('A', entry_side, 10000, comment=tag + 'a')
        if variant == 24:
            far_order()
            exit_ticks('X', 50, 50, na, na)
        if variant == 25:
            far_order()
            exit_ticks('X', na, na, 30, 10)
        if variant == 26:
            far_order()
            exit_any('X', limit_far, na, qty=4000)
        if variant == 27:
            far_order()
            exit_any('X', limit_through, stop_through)
    if bar_index == 1:
        if (variant <= 14 or variant == 20) and variant != 6 and variant != 11:
            strategy.cancel('Q')
        if variant == 0 or variant == 6:
            enter()
            exit_any('Short', limit_through, na)
        if variant == 1:
            enter()
            exit_any('Long', limit_through, na)
        if variant == 2:
            enter()
            exit_any('b', limit_through, na)
        if variant == 3:
            enter()
            exit_any('a', limit_through, na)
        if variant == 4:
            enter()
            exit_any('Short', limit_through, na)
            exit_any('Long', limit_through, na)
        if variant == 5:
            enter()
            exit_any('Long', limit_through, na)
            exit_any('Short', limit_through, na)
        if variant == 7 or variant == 9 or variant == 10:
            enter()
            exit_any('Y', limit_through, na)
        if variant == 8:
            enter()
            exit_any('Y', limit_through, na, qty=4000)
        if variant == 11:
            enter()
            exit_any('X', limit_through, na)
            exit_any('Y', na, stop_through)
        if variant == 12:
            enter()
            exit_any('X', limit_through, stop_through)
        if variant == 13:
            enter()
            exit_any('X', limit_far, stop_far)
        if variant == 14:
            strategy.entry('S', entry_side, 10000, stop=close + side * 0.0003, comment=tag)
            exit_any('X', limit_through, stop_through)
        if variant == 15 or variant == 17:
            enter()
            exit_from('Y', 'S', limit_through, na)
        if variant == 16:
            strategy.cancel('S')
            enter()
            exit_from('Y', 'S', limit_through, na)
        if variant == 18 or variant == 19:
            enter()
            exit_any('Y', limit_through, na)
        if variant == 20:
            enter()
            exit_any('Z', limit_through, na)
        if variant == 22 or variant == 23:
            exit_any('X', limit_far, na)
        if variant == 24:
            enter()
            exit_ticks('Y', 80, 80, na, na)
        if variant == 25:
            enter()
            exit_any('Y', limit_far, stop_far)
        if variant == 26:
            enter()
            exit_ticks('Y', na, na, 30, 10)
        if variant == 27:
            enter()
            exit_any('Y', limit_through, stop_through)
    if bar_index == 2:
        if variant == 13:
            exit_any('X', limit_through, stop_through)
        if variant == 22:
            strategy.entry('B', entry_side, 5000, comment=tag + 'b')
            exit_any('Y', limit_through, na)
        if variant == 23:
            strategy.entry('B', entry_side, 5000, comment=tag + 'b')
            exit_from('Y', 'B', limit_through, na)
    if bar_index == 6:
        strategy.cancel_all()
        strategy.close_all(comment='end')
    if bar_index == 8:
        strategy.cancel_all()


def __test_helper_run(runner, csv_reader, cycle, on_close):
    """Closed trades of one measured cycle; its number gives the variant and the side."""
    from ._measured_cycles import cycle_trades

    return cycle_trades(runner, csv_reader, 'test_176_exit_calls_around_a_pending_order.csv', cycle, on_close,
                        variant=cycle % 28, side=1 if cycle // 28 % 2 == 0 else -1)


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(0, False, [(2, '0L', 1.03535, 2, 'Longp', 1.03535, 10000.0)], id='long_then_short'),
    pytest.param(1, False, [(2, '1L', 1.03715, 2, 'Shortp', 1.03715, 10000.0)], id='short_then_long'),
    pytest.param(2, False, [(2, '2L', 1.03626, 2, 'ap', 1.03626, 10000.0)], id='a_then_b'),
    pytest.param(3, False, [(2, '3L', 1.03133, 2, 'bp', 1.03133, 10000.0)], id='b_then_a'),
    pytest.param(4, False, [(2, '4L', 1.02563, 2, 'Longp', 1.02563, 10000.0)],
                 id='first_exit_issued_again_behind_the_second'),
    pytest.param(6, False, [(2, '6L', 1.02696, 2, 'Longp', 1.02696, 10000.0)], id='opposite_order_left_pending'),
    pytest.param(5, False, [(2, '5L', 1.02676, 2, 'Longp', 1.02676, 10000.0)],
                 id='first_exit_issued_again_ahead_of_the_second'),
    pytest.param(0, True, [(1, '0L', 1.03545, 1, 'Longp', 1.03545, 10000.0)], id='long_then_short_on_close'),
    pytest.param(1, True, [(1, '1L', 1.03714, 1, 'Shortp', 1.03714, 10000.0)], id='short_then_long_on_close'),
    pytest.param(2, True, [(1, '2L', 1.03625, 1, 'ap', 1.03625, 10000.0)], id='a_then_b_on_close'),
    pytest.param(3, True, [(1, '3L', 1.03132, 1, 'bp', 1.03132, 10000.0)], id='b_then_a_on_close'),
    pytest.param(4, True, [(1, '4L', 1.02562, 1, 'Longp', 1.02562, 10000.0)],
                 id='first_exit_issued_again_behind_the_second_on_close'),
    pytest.param(6, True, [(1, '6L', 1.02695, 1, 'Longp', 1.02695, 10000.0)],
                 id='opposite_order_left_pending_on_close'),
    pytest.param(5, True, [(1, '5L', 1.02677, 1, 'Longp', 1.02677, 10000.0)],
                 id='first_exit_issued_again_ahead_of_the_second_on_close'),
])
def __test_exit_issued_first_closes_the_entry__(runner, csv_reader, cycle, on_close, expected):
    """Of two exits that would each close the whole entry, the one issued first closes it.

    The first exit is issued beside an opposite order that never fills, the second on the next bar
    together with the entry. Both limits are beyond the price when the entry fills. The names of the
    exits do not matter, nor whether the opposite order is cancelled, nor whether the first exit is issued
    again ahead of the second one or behind it.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(17, False, [(2, '17L', 1.04133, 2, 'Xp', 1.04133, 10000.0)], id='named_exits_larger_size'),
    pytest.param(18, False, [(2, '18L', 1.03681, 2, 'Xp', 1.03681, 10000.0)], id='unnamed_exits_larger_size'),
    pytest.param(15, False, [(2, '15L', 1.03809, 2, 'Xp', 1.03809, 10000.0)], id='named_exits_same_size'),
    pytest.param(16, False, [(2, '16L', 1.03974, 2, 'Xp', 1.03974, 10000.0)], id='named_exits_order_cancelled_first'),
    pytest.param(19, False, [(2, '19L', 1.03402, 2, 'Xp', 1.03402, 10000.0)], id='unnamed_exits_same_size'),
    pytest.param(15, True, [(1, '15L', 1.0381, 1, 'Xp', 1.0381, 10000.0)], id='named_exits_same_size_on_close'),
    pytest.param(16, True, [(1, '16L', 1.03973, 1, 'Xp', 1.03973, 10000.0)],
                 id='named_exits_order_cancelled_first_on_close'),
    pytest.param(17, True, [(1, '17L', 1.04132, 1, 'Xp', 1.04132, 10000.0)], id='named_exits_larger_size_on_close'),
    pytest.param(18, True, [(1, '18L', 1.0368, 1, 'Xp', 1.0368, 10000.0)], id='unnamed_exits_larger_size_on_close'),
    pytest.param(19, True, [(1, '19L', 1.03394, 1, 'Xp', 1.03394, 10000.0)], id='unnamed_exits_same_size_on_close'),
])
def __test_exit_keeps_its_turn_when_the_entry_order_is_replaced__(runner, csv_reader, cycle, on_close, expected):
    """An exit issued for a pending entry order still goes first when that order is replaced.

    A limit entry far from the price is issued with the exit X. The next bar issues the entry again as a
    market order and a second exit Y behind it. X closes all 10000, also when the pending order was one
    of 6000.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(8, False, [(2, '8L', 1.02993, 2, 'Xp', 1.02993, 10000.0)], id='later_exit_states_a_quantity'),
    pytest.param(10, False, [(2, '10L', 1.03026, 7, 'end', 1.03154, 10000.0)],
                 id='first_exit_far_later_one_in_reach'),
    pytest.param(22, False, [(1, '22La', 1.02887, 7, 'end', 1.03006, 10000.0),
                             (3, '22Lb', 1.02932, 7, 'end', 1.03006, 5000.0)],
                 id='entry_added_beside_the_later_exit'),
    pytest.param(24, False, [(2, '24L', 1.03173, 4, 'Xs', 1.03123, 10000.0)], id='tick_distances_first_exit_nearer'),
    pytest.param(53, False, [(2, '25S', 1.03013, 2, 'Xt', 1.0299, -10000.0)], id='first_exit_trails'),
    pytest.param(11, False, [(2, '11L', 1.03087, 2, 'Xp', 1.03087, 10000.0)], id='later_exit_has_its_stop_in_reach'),
    pytest.param(8, True, [(1, '8L', 1.02994, 1, 'Xp', 1.02994, 10000.0)],
                 id='later_exit_states_a_quantity_on_close'),
    pytest.param(10, True, [(1, '10L', 1.03028, 6, 'end', 1.03153, 10000.0)],
                 id='first_exit_far_later_one_in_reach_on_close'),
    pytest.param(22, True, [(0, '22La', 1.02886, 6, 'end', 1.03008, 10000.0),
                            (2, '22Lb', 1.02933, 6, 'end', 1.03008, 5000.0)],
                 id='entry_added_beside_the_later_exit_on_close'),
    pytest.param(24, True, [(1, '24L', 1.03174, 4, 'Xs', 1.03124, 10000.0)],
                 id='tick_distances_first_exit_nearer_on_close'),
    pytest.param(53, True, [(1, '25S', 1.03012, 2, 'Xt', 1.0299, -10000.0)], id='first_exit_trails_on_close'),
    pytest.param(11, True, [(1, '11L', 1.03088, 1, 'Xp', 1.03088, 10000.0)],
                 id='later_exit_has_its_stop_in_reach_on_close'),
])
def __test_later_exit_gets_nothing_behind_a_full_exit__(runner, csv_reader, cycle, on_close, expected):
    """An exit that states no quantity leaves nothing to the exits issued after it.

    It holds the whole entry even while its own level is far away: the later exit does not fill at a
    level the price has reached, and the entry stays open until the first exit or the end of the
    scenario closes it. An entry added later is held the same way. A stop of the later exit gets
    nothing either, although stops fill before limits.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(23, False, [(1, '23La', 1.03029, 3, 'Yp', 1.03118, 5000.0),
                             (1, '23La', 1.03029, 7, 'end', 1.03114, 5000.0),
                             (3, '23Lb', 1.03118, 7, 'end', 1.03114, 5000.0)], id='added_entry_under_another_id'),
    pytest.param(23, True, [(0, '23La', 1.03028, 2, 'Yp', 1.03119, 5000.0),
                            (0, '23La', 1.03028, 6, 'end', 1.03115, 5000.0),
                            (2, '23Lb', 1.03119, 6, 'end', 1.03115, 5000.0)],
                 id='added_entry_under_another_id_on_close'),
])
def __test_exit_naming_an_added_entry_goes_first_on_it__(runner, csv_reader, cycle, on_close, expected):
    """An exit that names an added entry closes its quantity although an unnamed exit came first.

    The unnamed exit X holds the open entry A when B is added with an exit Y for B alone. Y closes the
    5000 of B, booked off A as the oldest entry. An unnamed Y in its place gets nothing
    (``entry_added_beside_the_later_exit``).
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(7, False, [(2, '7L', 1.02901, 2, 'Xp', 1.02901, 4000.0),
                            (2, '7L', 1.02901, 2, 'Yp', 1.02901, 6000.0)], id='quantity_then_rest'),
    pytest.param(9, False, [(2, '9L', 1.03009, 2, 'Xp', 1.03009, 3000.0),
                            (2, '9L', 1.03009, 2, 'Yp', 1.03009, 7000.0)], id='percent_then_rest'),
    pytest.param(20, False, [(2, '20L', 1.03539, 2, 'Zp', 1.03539, 4000.0),
                             (2, '20L', 1.03539, 2, 'Xp', 1.03539, 3000.0),
                             (2, '20L', 1.03539, 2, 'Yp', 1.03539, 3000.0)], id='two_quantities_then_rest'),
    pytest.param(26, False, [(2, '26L', 1.03076, 2, 'Yt', 1.03164, 6000.0),
                             (2, '26L', 1.03076, 7, 'end', 1.03002, 4000.0)], id='far_quantity_then_trailing_rest'),
    pytest.param(7, True, [(1, '7L', 1.029, 1, 'Xp', 1.029, 4000.0),
                           (1, '7L', 1.029, 1, 'Yp', 1.029, 6000.0)], id='quantity_then_rest_on_close'),
    pytest.param(9, True, [(1, '9L', 1.0301, 1, 'Xp', 1.0301, 3000.0),
                           (1, '9L', 1.0301, 1, 'Yp', 1.0301, 7000.0)], id='percent_then_rest_on_close'),
    pytest.param(20, True, [(1, '20L', 1.0354, 1, 'Zp', 1.0354, 4000.0),
                            (1, '20L', 1.0354, 1, 'Xp', 1.0354, 3000.0),
                            (1, '20L', 1.0354, 1, 'Yp', 1.0354, 3000.0)], id='two_quantities_then_rest_on_close'),
    pytest.param(26, True, [(1, '26L', 1.03075, 2, 'Yt', 1.03164, 6000.0),
                            (1, '26L', 1.03075, 6, 'end', 1.03001, 4000.0)],
                 id='far_quantity_then_trailing_rest_on_close'),
])
def __test_exits_share_the_entry_in_the_order_issued__(runner, csv_reader, cycle, on_close, expected):
    """Exits take their quantities in the order issued, and one without a quantity gets the rest.

    The rows of one bar follow the levels, not the calls: of several limits beyond the fill price the
    nearest one fills first.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(12, False, [(2, '12L', 1.03349, 2, 'Xs', 1.03349, 10000.0)], id='issued_with_the_entry'),
    pytest.param(14, False, [(2, '14L', 1.03906, 2, 'Xs', 1.03906, 10000.0)], id='stop_entry_filled_inside_the_bar'),
    pytest.param(27, False, [(2, '27L', 1.03078, 2, 'Xs', 1.03078, 10000.0)],
                 id='issued_before_the_entry_with_a_second_exit'),
    pytest.param(13, False, [(2, '13L', 1.03935, 3, 'Xs', 1.03947, 10000.0)],
                 id='levels_moved_after_the_entry_filled'),
    pytest.param(14, True, [(2, '14L', 1.03906, 2, 'Xs', 1.03906, 10000.0)],
                 id='stop_entry_filled_inside_the_bar_on_close'),
    pytest.param(27, True, [(1, '27L', 1.03077, 1, 'Xs', 1.03077, 10000.0)],
                 id='issued_before_the_entry_with_a_second_exit_on_close'),
    pytest.param(12, True, [(1, '12L', 1.0335, 1, 'Xs', 1.0335, 10000.0)], id='issued_with_the_entry_on_close'),
    pytest.param(13, True, [(1, '13L', 1.03933, 2, 'Xs', 1.03946, 10000.0)],
                 id='levels_moved_after_the_entry_filled_on_close'),
])
def __test_stop_fills_before_limit_of_the_same_exit__(runner, csv_reader, cycle, on_close, expected):
    """An exit whose stop and limit are both beyond the price closes by its stop.

    That is so when the entry fills beyond both, and also when an exit of an open entry is moved to such
    levels.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected

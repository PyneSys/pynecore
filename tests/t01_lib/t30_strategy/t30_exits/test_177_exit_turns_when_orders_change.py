"""
@pyne

The turns of the exits when exits or entry orders are cancelled, issued again or added

Several exits cover one entry, and something changes after the first of them was issued: an exit is
cancelled or gets another quantity, the pending entry order is issued again with another size, or a
further entry fills, in the same direction or against it. An exit keeps the turn of its first call until
it is cancelled, and the quantities are taken off what the entry really filled with.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-30): every expected trade is a row of the
strategy tester's list for these bars.
"""
import pytest

from pynecore.lib import bar_index, close, input, na, script, strategy, string


@script.strategy(
    "Exit Turns When Orders Change",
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

    def far_order():
        return strategy.entry('Q', other_side, 1000, limit=far_opposite)

    def enter(qty: float = 10000):
        return strategy.entry('S', entry_side, qty, comment=tag)

    def exit_trail(exit_id: str, limit: float, stop: float, trail_price: float):
        return strategy.exit(exit_id, limit=limit, stop=stop, trail_price=trail_price, trail_offset=0,
                             comment_profit=exit_id + 'p', comment_loss=exit_id + 's',
                             comment_trailing=exit_id + 't')

    if bar_index == 0:
        if variant == 0:
            enter()
        if variant == 1:
            enter()
        if variant == 2:
            far_order()
            exit_any('X', limit_through, na)
        if variant == 3:
            strategy.entry('S', entry_side, 6000, limit=far_pullback, comment=tag)
            exit_from('X', 'S', limit_through, na)
        if variant == 4:
            enter()
        if variant == 5:
            enter()
        if variant == 6:
            far_order()
            exit_any('X', limit_through, na, qty=4000)
            exit_any('Y', limit_through, na)
        if variant == 7:
            far_order()
            exit_any('X', limit_through, na)
        if variant == 8:
            far_order()
            exit_any('X', limit_through, na)
            exit_any('Y', limit_through, na)
        if variant == 9:
            enter()
        if variant == 10:
            far_order()
            exit_any('X', na, na)
        if variant == 11:
            far_order()
            exit_any('X', limit_through, na, qty_percent=50)
            exit_any('Y', limit_through, na, qty_percent=80)
        if variant == 12:
            far_order()
            exit_any('X', limit_through, na)
        if variant == 13:
            enter()
        if variant == 18:
            strategy.entry('A', other_side, 10000, comment=tag + 'a')
        if variant == 19:
            strategy.entry('A', other_side, 10000, comment=tag + 'a')
        if variant == 20:
            strategy.entry('S', entry_side, 10000, limit=far_pullback, comment=tag)
            exit_from('X', 'S', limit_through, na)
            exit_from('Y', 'S', limit_through, na)
        if variant == 21:
            strategy.entry('S', entry_side, 10000, limit=far_pullback, comment=tag)
            exit_from('X', 'S', limit_through, na, qty=4000)
        if variant == 22:
            strategy.entry('S', entry_side, 6000, limit=far_pullback, comment=tag)
            exit_from('X', 'S', limit_through, na, qty_percent=30)
        if variant == 23:
            strategy.entry('S', entry_side, 6000, limit=far_pullback, comment=tag)
            exit_any('X', limit_through, na, qty_percent=30)
        if variant == 24:
            far_order()
            exit_any('X', limit_through, na, qty=20000)
        if variant == 25:
            strategy.entry('S', entry_side, 15000, limit=far_pullback, comment=tag)
            exit_from('X', 'S', limit_through, na, qty=9000)
            exit_from('Y', 'S', limit_through, na)
        if variant == 26:
            strategy.entry('S', entry_side, 6000, limit=far_pullback, comment=tag)
            exit_from('X', 'S', limit_through, na)
            exit_from('Y', 'S', limit_through, na, qty=3000)
        if variant == 27:
            enter()
    if bar_index == 1:
        if variant == 0:
            exit_from('X', 'S', limit_far, na)
        if variant == 1:
            exit_any('X', limit_far, na)
        if variant == 2:
            enter()
            exit_from('Y', 'S', limit_through, na)
        if variant == 3:
            enter()
            exit_any('Y', limit_through, na)
        if variant == 4:
            exit_any('X', limit_far, na, qty=4000)
            exit_any('Y', limit_far, na)
        if variant == 5:
            exit_any('X', limit_far, na, qty=4000)
            exit_any('Y', limit_far, na)
        if variant == 6:
            enter()
            exit_any('X', limit_through, na, qty=7000)
        if variant == 7:
            enter()
            exit_any('X', limit_through, na, qty=4000)
            exit_any('Y', limit_through, na)
        if variant == 8:
            strategy.cancel('X')
            enter()
            exit_any('X', limit_through, na)
        if variant == 9:
            exit_any('X', limit_far, na, qty=7000)
            exit_any('Y', limit_far, na)
        if variant == 10:
            enter()
            exit_any('Y', limit_through, na)
        if variant == 11:
            enter()
            exit_any('Z', limit_through, na)
        if variant == 12:
            enter()
            strategy.entry('T', entry_side, 5000, comment=tag + 'b')
            exit_any('Y', limit_through, na)
        if variant == 13:
            exit_any('X', limit_far, na, qty=4000)
            exit_any('Y', limit_far, na)
        if variant == 14:
            enter()
            exit_trail('X', limit_through, na, close - side * far)
        if variant == 15:
            enter()
            exit_trail('X', na, stop_through, close - side * far)
        if variant == 16:
            enter()
            exit_any('X', limit_through, stop_through, qty=4000)
            exit_any('Y', limit_through, stop_through)
        if variant == 17:
            strategy.entry('S', entry_side, 10000, limit=close - side * 0.0003, comment=tag)
            exit_any('X', limit_through, stop_through)
        if variant == 18:
            exit_any('X', limit_through, na)
        if variant == 20:
            strategy.cancel('X')
            enter()
            exit_from('X', 'S', limit_through, na)
        if variant == 21:
            enter()
            exit_from('Y', 'S', limit_through, na)
        if variant == 22:
            enter()
            exit_from('Y', 'S', limit_through, na)
        if variant == 23:
            enter()
            exit_any('Y', limit_through, na)
        if variant == 24:
            enter()
            exit_any('Y', limit_through, na)
        if variant == 25:
            enter()
        if variant == 26:
            enter()
            exit_from('Y', 'S', limit_through, na, qty=3000)
        if variant == 27:
            exit_from('X', 'S', limit_far, na, qty=4000)
    if bar_index == 2:
        if variant == 0:
            strategy.entry('S', entry_side, 5000, comment=tag + 'b')
            exit_from('Y', 'S', limit_through, na)
        if variant == 1:
            strategy.entry('S', entry_side, 5000, comment=tag + 'b')
            exit_any('Y', limit_through, na)
        if variant == 13:
            strategy.entry('T', entry_side, 5000, comment=tag + 'b')
            exit_any('Z', limit_through, na)
        if variant == 18:
            enter()
            exit_any('Y', limit_through, na)
        if variant == 19:
            exit_any('X', close - side * far, na)
            enter()
            exit_any('Y', limit_through, na)
        if variant == 27:
            strategy.entry('S', entry_side, 5000, comment=tag + 'b')
            exit_from('Y', 'S', limit_through, na)
    if bar_index == 3:
        if variant == 4:
            exit_any('X', limit_through, na, qty=7000)
        if variant == 5:
            exit_any('X', limit_through, na, qty=7000)
            exit_any('Y', limit_far, na)
        if variant == 9:
            exit_any('X', limit_through, na, qty=4000)
    if bar_index == 6:
        strategy.cancel_all()
        strategy.close_all(comment='end')
    if bar_index == 8:
        strategy.cancel_all()


def __test_helper_run(runner, csv_reader, cycle, on_close):
    """Closed trades of one measured cycle; its number gives the variant and the side."""
    from ._measured_cycles import cycle_trades

    return cycle_trades(runner, csv_reader, 'test_177_exit_turns_when_orders_change.csv', cycle, on_close,
                        variant=cycle % 28, side=1 if cycle // 28 % 2 == 0 else -1)


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(1, False, [(1, '1L', 1.03704, 7, 'end', 1.03615, 10000.0),
                            (3, '1Lb', 1.03712, 7, 'end', 1.03615, 5000.0)], id='same_id_added'),
    pytest.param(12, False, [(2, '12L', 1.03349, 2, 'Xp', 1.03349, 10000.0),
                             (2, '12Lb', 1.03349, 2, 'Xp', 1.03349, 5000.0)], id='two_ids_filled_together'),
    pytest.param(13, False, [(1, '13L', 1.03808, 7, 'end', 1.03854, 10000.0),
                             (3, '13Lb', 1.03947, 7, 'end', 1.03854, 5000.0)], id='other_id_added_behind_two_exits'),
    pytest.param(0, False, [(1, '0L', 1.03535, 7, 'end', 1.03508, 10000.0),
                            (3, '0Lb', 1.03514, 7, 'end', 1.03508, 5000.0)], id='same_id_added_named_exits'),
    pytest.param(1, True, [(0, '1L', 1.03703, 6, 'end', 1.03616, 10000.0),
                           (2, '1Lb', 1.03711, 6, 'end', 1.03616, 5000.0)], id='same_id_added_on_close'),
    pytest.param(12, True, [(1, '12L', 1.0335, 1, 'Xp', 1.0335, 10000.0),
                            (1, '12Lb', 1.0335, 1, 'Xp', 1.0335, 5000.0)], id='two_ids_filled_together_on_close'),
    pytest.param(13, True, [(0, '13L', 1.03806, 6, 'end', 1.03855, 10000.0),
                            (2, '13Lb', 1.03946, 6, 'end', 1.03855, 5000.0)],
                 id='other_id_added_behind_two_exits_on_close'),
    pytest.param(0, True, [(0, '0L', 1.03529, 6, 'end', 1.03507, 10000.0),
                           (2, '0Lb', 1.03513, 6, 'end', 1.03507, 5000.0)], id='same_id_added_named_exits_on_close'),
])
def __test_earlier_exits_hold_an_added_entry_too__(runner, csv_reader, cycle, on_close, expected):
    """Exits that hold a whole entry also hold one added later, and a newer exit gets nothing.

    The newer exit has a limit the price has already reached. It closes neither entry; both stay open to
    the end of the scenario, or are closed by the first exit when that one is in reach too.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(27, False, [(1, '27L', 1.03117, 3, 'Yp', 1.03097, 6000.0),
                             (1, '27L', 1.03117, 3, 'Yp', 1.03097, 1000.0),
                             (1, '27L', 1.03117, 7, 'end', 1.02948, 3000.0),
                             (3, '27Lb', 1.03097, 7, 'end', 1.02948, 5000.0)], id='quantity_then_rest_same_id_added'),
    pytest.param(27, True, [(0, '27L', 1.03116, 2, 'Yp', 1.03098, 6000.0),
                            (0, '27L', 1.03116, 2, 'Yp', 1.03098, 1000.0),
                            (0, '27L', 1.03116, 6, 'end', 1.02949, 3000.0),
                            (2, '27Lb', 1.03098, 6, 'end', 1.02949, 5000.0)],
                 id='quantity_then_rest_same_id_added_on_close'),
])
def __test_exit_takes_its_quantity_from_each_entry__(runner, csv_reader, cycle, on_close, expected):
    """An exit that states a quantity takes it from every entry, and a later one gets the rest.

    X holds 4000 of the open entry and 4000 of the one added to it. Y closes the other 6000 and 1000, both
    booked off the oldest entry, and 8000 stay open to the end of the scenario.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(2, False, [(2, '2L', 1.03626, 2, 'Yp', 1.03626, 10000.0)], id='both_close_everything'),
    pytest.param(2, True, [(1, '2L', 1.03625, 1, 'Yp', 1.03625, 10000.0)], id='both_close_everything_on_close'),
])
def __test_named_exit_goes_before_an_earlier_unnamed_one__(runner, csv_reader, cycle, on_close, expected):
    """When an entry fills, an exit that names it goes before an unnamed one issued earlier.

    X waits without a ``from_entry`` before the entry is ordered, and Y is issued with the entry and names
    it. Each would close everything at a level the price has reached; it is Y that fills.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(8, False, [(2, '8L', 1.02993, 2, 'Yp', 1.02993, 10000.0)], id='unnamed_exits'),
    pytest.param(20, False, [(2, '20L', 1.03539, 2, 'Yp', 1.03539, 10000.0)], id='named_exits_of_a_replaced_order'),
    pytest.param(8, True, [(1, '8L', 1.02994, 1, 'Yp', 1.02994, 10000.0)], id='unnamed_exits_on_close'),
    pytest.param(20, True, [(1, '20L', 1.0354, 1, 'Yp', 1.0354, 10000.0)],
                 id='named_exits_of_a_replaced_order_on_close'),
])
def __test_cancelled_exit_goes_to_the_back__(runner, csv_reader, cycle, on_close, expected):
    """An exit that is cancelled and issued again goes behind the exit issued in between.

    X and Y each close everything and X was issued first. After the cancel and the new call of X it is Y
    that closes the entry.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(10, False, [(2, '10L', 1.03026, 7, 'end', 1.03154, 10000.0)], id='next_bar_exit_in_reach'),
    pytest.param(10, True, [(1, '10L', 1.03028, 6, 'end', 1.03153, 10000.0)], id='next_bar_exit_in_reach_on_close'),
])
def __test_exit_without_levels_holds_the_entry__(runner, csv_reader, cycle, on_close, expected):
    """An exit issued without any level closes nothing, yet later exits do not get the entry.

    The later exit Y has a limit the price has already reached and still does not fill.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(4, False, [(1, '4L', 1.02624, 4, 'Xp', 1.0251, 7000.0),
                            (1, '4L', 1.02624, 7, 'end', 1.02647, 3000.0)], id='only_the_first_exit_again'),
    pytest.param(5, False, [(1, '5L', 1.02663, 4, 'Xp', 1.02727, 7000.0),
                            (1, '5L', 1.02663, 7, 'end', 1.02715, 3000.0)], id='both_exits_again'),
    pytest.param(6, False, [(2, '6L', 1.02696, 2, 'Xp', 1.02696, 7000.0),
                            (2, '6L', 1.02696, 2, 'Yp', 1.02696, 3000.0)], id='before_the_entry_fills'),
    pytest.param(4, True, [(0, '4L', 1.02625, 3, 'Xp', 1.02508, 7000.0),
                           (0, '4L', 1.02625, 6, 'end', 1.02649, 3000.0)], id='only_the_first_exit_again_on_close'),
    pytest.param(5, True, [(0, '5L', 1.02662, 3, 'Xp', 1.02728, 7000.0),
                           (0, '5L', 1.02662, 6, 'end', 1.02713, 3000.0)], id='both_exits_again_on_close'),
    pytest.param(6, True, [(1, '6L', 1.02695, 1, 'Xp', 1.02695, 7000.0),
                           (1, '6L', 1.02695, 1, 'Yp', 1.02695, 3000.0)], id='before_the_entry_fills_on_close'),
])
def __test_exit_issued_again_with_more_closes_more__(runner, csv_reader, cycle, on_close, expected):
    """An exit issued again with a larger quantity closes all of it, ahead of the later exit.

    X is issued with 4000 and Y with the rest, both far away. X issued again with 7000 and a limit the
    price has reached closes 7000, although Y held 6000 of the entry before. The
    same change made before the entry fills leaves Y 3000, which it closes at once.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(7, False, [(2, '7L', 1.02901, 2, 'Xp', 1.02901, 4000.0),
                            (2, '7L', 1.02901, 2, 'Yp', 1.02901, 6000.0)],
                 id='from_everything_before_the_entry_fills'),
    pytest.param(9, False, [(1, '9L', 1.03038, 4, 'Xp', 1.03055, 4000.0),
                            (1, '9L', 1.03038, 7, 'end', 1.0305, 6000.0)], id='from_7000_on_the_open_entry'),
    pytest.param(7, True, [(1, '7L', 1.029, 1, 'Xp', 1.029, 4000.0),
                           (1, '7L', 1.029, 1, 'Yp', 1.029, 6000.0)],
                 id='from_everything_before_the_entry_fills_on_close'),
    pytest.param(9, True, [(0, '9L', 1.03037, 3, 'Xp', 1.03056, 4000.0),
                           (0, '9L', 1.03037, 6, 'end', 1.03048, 6000.0)], id='from_7000_on_the_open_entry_on_close'),
])
def __test_exit_issued_again_with_less_closes_less__(runner, csv_reader, cycle, on_close, expected):
    """An exit issued again with a smaller quantity closes only that much.

    X is cut to 4000 and has a limit the price has reached. The other 6000 are closed by Y when its limit
    is reached as well, and stay open when that is far away.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(31, False, [(2, '3S', 1.02998, 2, 'Xp', 1.02998, -10000.0)], id='from_6000_whole_entry_unnamed'),
    pytest.param(26, False, [(2, '26L', 1.03076, 2, 'Xp', 1.03076, 10000.0)], id='from_6000_whole_entry_named'),
    pytest.param(22, False, [(2, '22L', 1.02824, 2, 'Xp', 1.02824, 3000.0),
                             (2, '22L', 1.02824, 2, 'Yp', 1.02824, 7000.0)], id='from_6000_percent_named'),
    pytest.param(23, False, [(2, '23L', 1.03052, 2, 'Yp', 1.03052, 7000.0),
                             (2, '23L', 1.03052, 2, 'Xp', 1.03052, 3000.0)], id='from_6000_percent_unnamed'),
    pytest.param(21, False, [(2, '21L', 1.03321, 2, 'Xp', 1.03321, 4000.0),
                             (2, '21L', 1.03321, 2, 'Yp', 1.03321, 6000.0)], id='same_size_quantity_then_rest'),
    pytest.param(25, False, [(2, '25L', 1.03107, 2, 'Xp', 1.03107, 9000.0),
                             (2, '25L', 1.03107, 2, 'Yp', 1.03107, 1000.0)], id='from_15000_quantity_then_rest'),
    pytest.param(3, True, [(1, '3L', 1.03132, 1, 'Xp', 1.03132, 10000.0)],
                 id='from_6000_whole_entry_unnamed_on_close'),
    pytest.param(26, True, [(1, '26L', 1.03075, 1, 'Xp', 1.03075, 10000.0)],
                 id='from_6000_whole_entry_named_on_close'),
    pytest.param(22, True, [(1, '22L', 1.02826, 1, 'Xp', 1.02826, 3000.0),
                            (1, '22L', 1.02826, 1, 'Yp', 1.02826, 7000.0)], id='from_6000_percent_named_on_close'),
    pytest.param(23, True, [(1, '23L', 1.03053, 1, 'Yp', 1.03053, 7000.0),
                            (1, '23L', 1.03053, 1, 'Xp', 1.03053, 3000.0)], id='from_6000_percent_unnamed_on_close'),
    pytest.param(21, True, [(1, '21L', 1.03322, 1, 'Xp', 1.03322, 4000.0),
                            (1, '21L', 1.03322, 1, 'Yp', 1.03322, 6000.0)],
                 id='same_size_quantity_then_rest_on_close'),
    pytest.param(25, True, [(1, '25L', 1.03108, 1, 'Xp', 1.03108, 9000.0),
                            (1, '25L', 1.03108, 1, 'Yp', 1.03108, 1000.0)],
                 id='from_15000_quantity_then_rest_on_close'),
])
def __test_shares_follow_the_filled_size__(runner, csv_reader, cycle, on_close, expected):
    """The exits share the quantity the entry filled with, not that of the order it replaced.

    The exit X is issued for a pending limit entry, which the next bar issues again as a market order of
    10000. A percentage counts from the 10000 and an exit without a quantity takes all of it.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(11, False, [(2, '11L', 1.03087, 2, 'Xp', 1.03087, 5000.0),
                             (2, '11L', 1.03087, 2, 'Yp', 1.03087, 5000.0)], id='half_then_80_percent_then_rest'),
    pytest.param(24, False, [(2, '24L', 1.03173, 2, 'Xp', 1.03173, 10000.0)], id='quantity_twice_the_entry'),
    pytest.param(11, True, [(1, '11L', 1.03088, 1, 'Xp', 1.03088, 5000.0),
                            (1, '11L', 1.03088, 1, 'Yp', 1.03088, 5000.0)],
                 id='half_then_80_percent_then_rest_on_close'),
    pytest.param(24, True, [(1, '24L', 1.03174, 1, 'Xp', 1.03174, 10000.0)], id='quantity_twice_the_entry_on_close'),
])
def __test_quantities_beyond_the_entry_are_cut_in_turn__(runner, csv_reader, cycle, on_close, expected):
    """Exits that ask for more than the entry are cut to what the exits before them left."""
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(14, False, [(2, '14L', 1.03877, 2, 'Xt', 1.03877, 10000.0)], id='trail_and_limit'),
    pytest.param(16, False, [(2, '16L', 1.03974, 2, 'Xs', 1.03974, 4000.0),
                             (2, '16L', 1.03974, 2, 'Ys', 1.03974, 6000.0)], id='two_exits_with_stop_and_limit'),
    pytest.param(17, False, [(2, '17L', 1.04102, 2, 'Xs', 1.04102, 10000.0)], id='limit_entry_filled_inside_the_bar'),
    pytest.param(15, False, [(2, '15L', 1.03809, 2, 'Xs', 1.03809, 10000.0)], id='stop_and_trail'),
    pytest.param(14, True, [(1, '14L', 1.03876, 1, 'Xt', 1.03876, 10000.0)], id='trail_and_limit_on_close'),
    pytest.param(17, True, [(2, '17L', 1.04102, 2, 'Xs', 1.04102, 10000.0)],
                 id='limit_entry_filled_inside_the_bar_on_close'),
    pytest.param(15, True, [(1, '15L', 1.0381, 1, 'Xs', 1.0381, 10000.0)], id='stop_and_trail_on_close'),
    pytest.param(16, True, [(1, '16L', 1.03973, 1, 'Xs', 1.03973, 4000.0),
                            (1, '16L', 1.03973, 1, 'Ys', 1.03973, 6000.0)],
                 id='two_exits_with_stop_and_limit_on_close'),
])
def __test_stop_and_trail_fill_before_the_limit__(runner, csv_reader, cycle, on_close, expected):
    """An exit with its stop or trail beyond the fill price closes by that, not by its limit.

    With both a stop and a trail beyond the price it is the stop that fills.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(18, False, [(1, '18La', 1.03659, 3, '18L', 1.0369, -10000.0),
                             (3, '18L', 1.0369, 7, 'end', 1.03574, 10000.0)],
                 id='first_exit_a_bar_before_the_reversal'),
    pytest.param(19, False, [(1, '19La', 1.03431, 3, '19L', 1.03408, -10000.0),
                             (3, '19L', 1.03408, 7, 'end', 1.03487, 10000.0)],
                 id='both_exits_on_the_bar_of_the_reversal'),
    pytest.param(18, True, [(0, '18La', 1.03661, 2, '18L', 1.03689, -10000.0),
                            (2, '18L', 1.03689, 6, 'end', 1.03575, 10000.0)],
                 id='first_exit_a_bar_before_the_reversal_on_close'),
    pytest.param(19, True, [(0, '19La', 1.03432, 2, '19L', 1.03409, -10000.0),
                            (2, '19L', 1.03409, 6, 'end', 1.0349, 10000.0)],
                 id='both_exits_on_the_bar_of_the_reversal_on_close'),
])
def __test_exits_of_the_reversed_position_do_not_carry_over__(runner, csv_reader, cycle, on_close, expected):
    """Exits issued while the opposite position is open do not close the entry that reverses it.

    X and Y name no entry and have limits the new position is already beyond. Both are issued before the
    reversing entry fills; it stays open to the end of the scenario.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected

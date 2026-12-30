"""
@pyne

The shares of an open entry follow every change of the exits before them

Two or three exits share an entry that is already open. When the quantity of one of them changes, when
one is cancelled or when a part of the entry is closed, the exits behind it get what is left now,
although the script does not issue them again. The last test is about an entry that fills beyond the
levels of all its exits.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-30): every expected trade is a row of the
strategy tester's list for these bars.
"""
import pytest

from pynecore.lib import bar_index, close, input, na, script, strategy, string
from pynecore.types import Persistent


@script.strategy(
    "Exit Shares Of An Open Entry",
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
    limit_near = close + side * 0.0004
    stop_near = close - side * 0.0004
    # The level two exits share, kept for the call that changes a quantity
    level: Persistent[float] = na(float)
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

    def enter(qty: float = 10000):
        return strategy.entry('S', entry_side, qty, comment=tag)

    if bar_index == 0:
        if variant != 22 and variant != 23:
            enter()
        if variant == 11:
            strategy.entry('T', entry_side, 5000, comment=tag + 'b')
    if bar_index == 1:
        if variant == 0:
            exit_any('X', limit_far, na, qty=7000)
            exit_any('Y', limit_near, na)
        if variant == 1:
            exit_any('X', limit_far, na)
            exit_any('Y', limit_near, na)
        if variant == 2:
            exit_any('X', limit_far, na, qty=4000)
            exit_any('Y', limit_near, na)
        if variant == 3:
            exit_any('X', limit_far, na)
            exit_any('Y', limit_near, na)
        if variant == 4:
            exit_any('X', limit_far, na, qty=4000)
            exit_any('Y', limit_near, na)
        if variant == 5:
            exit_any('X', limit_through, na, qty=4000)
            exit_any('Y', limit_far, na)
        if variant == 6:
            level = limit_near
            exit_any('X', level, na, qty=4000)
            exit_any('Y', level, na)
        if variant == 7:
            level = limit_near
            exit_any('X', level, na, qty=4000)
            exit_any('Y', level, na, qty=3000)
            exit_any('Z', level, na)
        if variant == 8:
            level = limit_near
            exit_any('X', level, na, qty=4000)
            exit_any('Y', level, na)
        if variant == 9:
            exit_any('X', limit_far, na, qty=4000)
            exit_any('Y', limit_near, na, qty=4000)
            exit_any('Z', limit_near, na)
        if variant == 10:
            exit_any('X', limit_far, na, qty=4000)
            exit_any('Y', limit_near, na, qty=4000)
            exit_any('Z', limit_near, na)
        if variant == 11:
            exit_any('X', limit_far, na, qty=4000)
            exit_any('Y', limit_near, na)
        if variant == 12:
            exit_any('X', limit_far, na, qty=4000)
            exit_any('Y', limit_near, na)
        if variant == 13:
            exit_any('X', limit_far, na, qty=4000)
            exit_any('Y', limit_near, na)
        if variant == 14:
            exit_any('X', limit_far, na, qty=7000)
            exit_any('Y', limit_near, na)
        if variant == 15:
            exit_any('X', limit_far, na, qty_percent=50)
            exit_any('Y', limit_near, na, qty_percent=50)
        if variant == 16:
            exit_from('X', 'S', limit_far, na)
            exit_from('Y', 'S', limit_near, na)
        if variant == 17:
            exit_from('X', 'S', limit_far, na, qty=4000)
            exit_from('Y', 'S', limit_near, na)
        if variant == 18:
            exit_any('X', limit_far, na, qty=4000)
            exit_from('Y', 'S', limit_near, na)
        if variant == 19:
            exit_from('X', 'S', limit_far, na, qty=4000)
            exit_any('Y', limit_near, na)
        if variant == 20:
            exit_any('X', limit_far, stop_near, qty=4000)
            exit_any('Y', limit_near, na)
        if variant == 21:
            exit_any('X', limit_near, na, qty=4000)
            exit_any('Y', limit_far, stop_near)
        if variant == 22:
            enter()
            exit_any('X', limit_through, stop_through, qty=3000)
            exit_any('Y', na, close + side * far / 2, qty=3000)
            exit_any('Z', close - side * far / 4, na)
        if variant == 23:
            strategy.entry('S', entry_side, 10000, stop=close + side * 0.0003, comment=tag)
            exit_any('X', limit_through, stop_through, qty=3000)
            exit_any('Y', na, close + side * far * 1.5, qty=3000)
            exit_any('Z', close - side * far / 4, na)
        if variant == 24:
            exit_any('X', limit_far, na, qty=4000)
            exit_ticks('Y', 400, 400, 20, 5)
        if variant == 25:
            exit_ticks('X', 400, 400, 20, 5, qty=4000)
            exit_any('Y', limit_far, na)
        if variant == 26:
            exit_any('X', limit_far, na)
        if variant == 27:
            exit_from('X', 'S', limit_far, na)
            exit_from('Y', 'S', limit_near, na)
    if bar_index == 2:
        if variant == 0:
            exit_any('X', limit_far, na, qty=4000)
        if variant == 1:
            exit_any('X', limit_far, na, qty=4000)
        if variant == 2:
            strategy.cancel('X')
        if variant == 3:
            strategy.cancel('X')
        if variant == 4:
            exit_any('X', limit_far, na, qty=7000)
        if variant == 6:
            exit_any('X', level, na, qty=5000)
        if variant == 7:
            exit_any('X', level, na, qty=2000)
        if variant == 8:
            exit_any('Y', level, na, qty=2000)
        if variant == 9:
            exit_any('X', limit_far, na, qty=1000)
        if variant == 10:
            exit_any('X', limit_far, na, qty=7000)
        if variant == 11:
            exit_any('X', limit_far, na, qty=7000)
        if variant == 12:
            exit_any('X', na, na)
        if variant == 13:
            strategy.close('S', qty=3000, comment='cl')
        if variant == 14:
            strategy.close('S', qty=3000, comment='cl')
        if variant == 15:
            exit_any('X', limit_far, na, qty_percent=80)
        if variant == 16:
            exit_from('X', 'S', limit_far, na, qty=4000)
        if variant == 17:
            exit_from('X', 'S', limit_far, na, qty=7000)
        if variant == 20:
            exit_any('X', limit_far, stop_near, qty=7000)
        if variant == 24:
            exit_any('X', limit_far, na, qty=7000)
        if variant == 25:
            exit_ticks('X', 400, 400, 20, 5, qty=7000)
        if variant == 26:
            exit_any('Y', limit_near, na)
        if variant == 27:
            strategy.cancel('X')
    if bar_index == 3:
        if variant == 5:
            exit_any('X', limit_through, na, qty=7000)
        if variant == 10:
            exit_any('X', limit_far, na, qty=1000)
        if variant == 13:
            exit_any('X', limit_far, na, qty=7000)
        if variant == 14:
            exit_any('X', limit_far, na, qty=2000)
        if variant == 18:
            exit_any('X', limit_through, na, qty=4000)
        if variant == 19:
            exit_from('X', 'S', limit_through, na, qty=4000)
        if variant == 21:
            exit_any('X', limit_through, na, qty=7000)
        if variant == 26:
            strategy.cancel('X')
    if bar_index == 6:
        strategy.cancel_all()
        strategy.close_all(comment='end')
    if bar_index == 8:
        strategy.cancel_all()


def __test_helper_run(runner, csv_reader, cycle, on_close):
    """Closed trades of one measured cycle; its number gives the variant and the side."""
    from ._measured_cycles import cycle_trades

    return cycle_trades(runner, csv_reader, 'test_178_exit_shares_of_an_open_entry.csv', cycle, on_close,
                        variant=cycle % 28, side=1 if cycle // 28 % 2 == 0 else -1)


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(112, False, [(1, '0L', 1.02948, 3, 'Yp', 1.03105, 6000.0),
                              (1, '0L', 1.02948, 7, 'end', 1.03472, 4000.0)], id='from_7000_to_4000'),
    pytest.param(29, False, [(1, '1S', 1.02995, 3, 'Yp', 1.02923, -6000.0),
                             (1, '1S', 1.02995, 7, 'end', 1.03012, -4000.0)], id='from_everything_to_4000'),
    pytest.param(16, False, [(1, '16L', 1.04003, 3, 'Yp', 1.04127, 6000.0),
                             (1, '16L', 1.04003, 7, 'end', 1.04252, 4000.0)], id='named_from_everything_to_4000'),
    pytest.param(65, False, [(1, '9L', 1.03494, 3, 'Yp', 1.03571, 4000.0),
                             (1, '9L', 1.03494, 3, 'Zp', 1.03571, 5000.0),
                             (1, '9L', 1.03494, 7, 'end', 1.03934, 1000.0)], id='three_exits_from_4000_to_1000'),
    pytest.param(234, False, [(1, '10L', 1.09169, 4, 'Yp', 1.09311, 4000.0),
                              (1, '10L', 1.09169, 4, 'Zp', 1.09311, 5000.0),
                              (1, '10L', 1.09169, 7, 'end', 1.09411, 1000.0)], id='three_exits_to_7000_then_1000'),
    pytest.param(112, True, [(0, '0L', 1.02949, 3, 'Yp', 1.03105, 6000.0),
                             (0, '0L', 1.02949, 6, 'end', 1.03471, 4000.0)], id='from_7000_to_4000_on_close'),
    pytest.param(29, True, [(0, '1S', 1.02997, 3, 'Yp', 1.02923, -6000.0),
                            (0, '1S', 1.02997, 6, 'end', 1.03011, -4000.0)], id='from_everything_to_4000_on_close'),
    pytest.param(16, True, [(0, '16L', 1.04002, 2, 'Yp', 1.04126, 6000.0),
                            (0, '16L', 1.04002, 6, 'end', 1.04251, 4000.0)],
                 id='named_from_everything_to_4000_on_close'),
    pytest.param(65, True, [(0, '9L', 1.03495, 3, 'Yp', 1.03571, 4000.0),
                            (0, '9L', 1.03495, 3, 'Zp', 1.03571, 5000.0),
                            (0, '9L', 1.03495, 6, 'end', 1.03936, 1000.0)],
                 id='three_exits_from_4000_to_1000_on_close'),
    pytest.param(234, True, [(0, '10L', 1.09171, 4, 'Yp', 1.09311, 4000.0),
                             (0, '10L', 1.09171, 4, 'Zp', 1.09311, 5000.0),
                             (0, '10L', 1.09171, 6, 'end', 1.09412, 1000.0)],
                 id='three_exits_to_7000_then_1000_on_close'),
])
def __test_smaller_exit_leaves_more_to_the_later_ones__(runner, csv_reader, cycle, on_close, expected):
    """An exit issued again with a smaller quantity leaves the difference to the later exits.

    X is far away and first, Y and Z are near and issued once. The rows of Y and Z show what X left them;
    what X itself holds stays open to the end of the scenario.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(4, False, [(1, '4L', 1.02624, 4, 'Yp', 1.02602, 3000.0),
                            (1, '4L', 1.02624, 7, 'end', 1.02647, 7000.0)], id='from_4000_to_7000'),
    pytest.param(101, False, [(1, '17S', 1.03911, 3, 'Yp', 1.03926, -3000.0),
                              (1, '17S', 1.03911, 7, 'end', 1.03903, -7000.0)], id='named_from_4000_to_7000'),
    pytest.param(71, False, [(1, '15L', 1.0413, 3, 'Yp', 1.04209, 2000.0),
                             (1, '15L', 1.0413, 7, 'end', 1.04202, 8000.0)], id='from_50_to_80_percent'),
    pytest.param(11, False, [(1, '11L', 1.0316, 3, 'Yp', 1.03128, 3000.0),
                             (1, '11L', 1.0316, 7, 'end', 1.03402, 7000.0),
                             (1, '11Lb', 1.0316, 7, 'end', 1.03402, 5000.0)], id='two_entries_from_4000_to_7000'),
    pytest.param(108, False, [(1, '24S', 1.0237, 5, 'Ys', 1.0277, -3000.0),
                              (1, '24S', 1.0237, 7, 'end', 1.027, -7000.0)], id='later_exit_in_tick_distances'),
    pytest.param(4, True, [(0, '4L', 1.02625, 4, 'Yp', 1.02602, 3000.0),
                           (0, '4L', 1.02625, 6, 'end', 1.02649, 7000.0)], id='from_4000_to_7000_on_close'),
    pytest.param(101, True, [(0, '17S', 1.03912, 3, 'Yp', 1.03926, -3000.0),
                             (0, '17S', 1.03912, 6, 'end', 1.03905, -7000.0)], id='named_from_4000_to_7000_on_close'),
    pytest.param(71, True, [(0, '15L', 1.04131, 3, 'Yp', 1.04209, 2000.0),
                            (0, '15L', 1.04131, 6, 'end', 1.04201, 8000.0)], id='from_50_to_80_percent_on_close'),
    pytest.param(11, True, [(0, '11L', 1.03161, 3, 'Yp', 1.03128, 3000.0),
                            (0, '11L', 1.03161, 6, 'end', 1.03401, 7000.0),
                            (0, '11Lb', 1.03161, 6, 'end', 1.03401, 5000.0)],
                 id='two_entries_from_4000_to_7000_on_close'),
    pytest.param(108, True, [(0, '24S', 1.02369, 5, 'Ys', 1.02769, -3000.0),
                             (0, '24S', 1.02369, 6, 'end', 1.02701, -7000.0)],
                 id='later_exit_in_tick_distances_on_close'),
])
def __test_larger_exit_leaves_less_to_the_later_ones__(runner, csv_reader, cycle, on_close, expected):
    """An exit issued again with a larger quantity takes the difference off the later exits.

    X is far away and first, Y is near and issued once. With two entries open the change counts for both:
    Y closes 3000 of the first and nothing of the second.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(48, False, [(1, '20S', 1.02904, 5, 'Xs', 1.02976, -7000.0),
                             (1, '20S', 1.02904, 5, 'Yp', 1.02873, -3000.0)], id='by_its_stop'),
    pytest.param(245, False, [(1, '21L', 1.08523, 4, 'Xp', 1.08546, 7000.0),
                              (1, '21L', 1.08523, 4, 'Ys', 1.08484, 3000.0)], id='by_its_moved_limit'),
    pytest.param(81, False, [(1, '25L', 1.04951, 4, 'Xt', 1.04967, 7000.0),
                             (1, '25L', 1.04951, 7, 'end', 1.04815, 3000.0)], id='by_its_trail'),
    pytest.param(48, True, [(0, '20S', 1.02903, 5, 'Xs', 1.02976, -7000.0),
                            (0, '20S', 1.02903, 5, 'Yp', 1.02873, -3000.0)], id='by_its_stop_on_close'),
    pytest.param(245, True, [(0, '21L', 1.08522, 3, 'Xp', 1.08547, 7000.0),
                             (0, '21L', 1.08522, 4, 'Ys', 1.08484, 3000.0)], id='by_its_moved_limit_on_close'),
    pytest.param(81, True, [(0, '25L', 1.0495, 4, 'Xt', 1.04967, 7000.0),
                            (0, '25L', 1.0495, 6, 'end', 1.0481, 3000.0)], id='by_its_trail_on_close'),
])
def __test_larger_exit_closes_its_new_quantity__(runner, csv_reader, cycle, on_close, expected):
    """An exit issued again with a larger quantity closes that quantity when its level is reached.

    X goes from 4000 to 7000. The 3000 left are closed by Y at its own level, or stay open to the end.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(5, False, [(1, '5L', 1.02663, 2, 'Xp', 1.02676, 4000.0),
                            (1, '5L', 1.02663, 7, 'end', 1.02715, 6000.0)], id='larger_quantity_on_the_open_entry'),
    pytest.param(8, False, [(1, '8L', 1.02909, 2, 'Xp', 1.03034, 4000.0),
                            (1, '8L', 1.02909, 2, 'Yp', 1.03034, 6000.0)], id='position_already_flat'),
    pytest.param(5, True, [(0, '5L', 1.02662, 1, 'Xp', 1.02677, 4000.0),
                           (0, '5L', 1.02662, 6, 'end', 1.02713, 6000.0)],
                 id='larger_quantity_on_the_open_entry_on_close'),
    pytest.param(8, True, [(0, '8L', 1.02908, 2, 'Xp', 1.03034, 4000.0),
                           (0, '8L', 1.02908, 2, 'Yp', 1.03034, 6000.0)], id='position_already_flat_on_close'),
])
def __test_filled_exit_does_not_fill_again__(runner, csv_reader, cycle, on_close, expected):
    """An exit that has filled closes nothing more when it is issued again.

    X closed 4000 and is issued again with 7000 at a level the price has reached: the 6000 left stay open
    to the end of the scenario. In the other case both exits have filled, and Y is issued again while
    there is no position.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(6, False, [(1, '6L', 1.02688, 4, 'Xp', 1.02735, 5000.0),
                            (1, '6L', 1.02688, 4, 'Yp', 1.02735, 5000.0)], id='two_exits_both_changed'),
    pytest.param(7, False, [(1, '7L', 1.02962, 4, 'Yp', 1.0294, 3000.0),
                            (1, '7L', 1.02962, 4, 'Xp', 1.0294, 2000.0),
                            (1, '7L', 1.02962, 4, 'Zp', 1.0294, 5000.0)], id='three_exits_middle_one_unchanged'),
    pytest.param(260, False, [(1, '8S', 1.09351, 4, 'Xp', 1.0933, -4000.0),
                              (1, '8S', 1.09351, 4, 'Yp', 1.0933, -2000.0),
                              (1, '8S', 1.09351, 7, 'end', 1.09331, -4000.0)], id='later_exit_changed'),
    pytest.param(6, True, [(0, '6L', 1.02687, 4, 'Xp', 1.02735, 5000.0),
                           (0, '6L', 1.02687, 4, 'Yp', 1.02735, 5000.0)], id='two_exits_both_changed_on_close'),
    pytest.param(7, True, [(0, '7L', 1.02961, 4, 'Yp', 1.0294, 3000.0),
                           (0, '7L', 1.02961, 4, 'Xp', 1.0294, 2000.0),
                           (0, '7L', 1.02961, 4, 'Zp', 1.0294, 5000.0)],
                 id='three_exits_middle_one_unchanged_on_close'),
    pytest.param(260, True, [(0, '8S', 1.09352, 4, 'Xp', 1.0933, -4000.0),
                             (0, '8S', 1.09352, 4, 'Yp', 1.0933, -2000.0),
                             (0, '8S', 1.09352, 6, 'end', 1.0933, -4000.0)], id='later_exit_changed_on_close'),
])
def __test_changed_exit_fills_behind_the_unchanged_ones__(runner, csv_reader, cycle, on_close, expected):
    """On one level the exits whose quantity changed fill behind those that kept theirs.

    The change of X also changes the exit that takes the rest. With three exits Y keeps its 3000 and fills
    first; X and Z follow in the order they were issued. When only Y changes, X fills first.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(30, False, [(1, '2S', 1.02971, 3, 'Yp', 1.02908, -10000.0)], id='quantity_cancelled'),
    pytest.param(3, False, [(1, '3L', 1.03155, 3, 'Yp', 1.03172, 10000.0)], id='full_exit_cancelled'),
    pytest.param(27, False, [(1, '27L', 1.03117, 3, 'Yp', 1.03117, 10000.0)], id='named_full_exit_cancelled'),
    pytest.param(54, False, [(1, '26S', 1.0298, 4, 'Yp', 1.02887, -10000.0)], id='later_exit_issued_a_bar_after'),
    pytest.param(30, True, [(0, '2S', 1.0297, 3, 'Yp', 1.02908, -10000.0)], id='quantity_cancelled_on_close'),
    pytest.param(3, True, [(0, '3L', 1.03153, 3, 'Yp', 1.03172, 10000.0)], id='full_exit_cancelled_on_close'),
    pytest.param(27, True, [(0, '27L', 1.03116, 3, 'Yp', 1.03117, 10000.0)], id='named_full_exit_cancelled_on_close'),
    pytest.param(54, True, [(0, '26S', 1.02979, 4, 'Yp', 1.02887, -10000.0)],
                 id='later_exit_issued_a_bar_after_on_close'),
])
def __test_cancelled_exit_hands_its_quantity_on__(runner, csv_reader, cycle, on_close, expected):
    """Cancelling an exit gives its quantity to the later exit, which then closes everything."""
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(68, False, [(1, '12L', 1.04093, 7, 'end', 1.04113, 10000.0)], id='from_4000_to_nothing_stated'),
    pytest.param(68, True, [(0, '12L', 1.04094, 6, 'end', 1.04114, 10000.0)],
                 id='from_4000_to_nothing_stated_on_close'),
])
def __test_exit_without_levels_and_quantity_takes_everything__(runner, csv_reader, cycle, on_close, expected):
    """An exit issued again with neither level nor quantity takes the entry and closes nothing.

    Y held 6000 at a level the price reaches. It does not fill once X is issued again without levels.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(97, False, [(1, '13S', 1.04249, 3, 'cl', 1.04237, -3000.0),
                             (1, '13S', 1.04249, 3, 'Yp', 1.04211, -3000.0),
                             (1, '13S', 1.04249, 7, 'end', 1.04143, -4000.0)], id='later_exit_keeps_a_part'),
    pytest.param(182, False, [(1, '14L', 1.04718, 3, 'cl', 1.04639, 3000.0),
                              (1, '14L', 1.04718, 5, 'Yp', 1.04689, 5000.0),
                              (1, '14L', 1.04718, 7, 'end', 1.04619, 2000.0)],
                 id='first_exit_shrinks_after_the_close'),
    pytest.param(97, True, [(0, '13S', 1.04248, 2, 'cl', 1.04236, -3000.0),
                            (0, '13S', 1.04248, 3, 'Yp', 1.04211, -3000.0),
                            (0, '13S', 1.04248, 6, 'end', 1.04144, -4000.0)], id='later_exit_keeps_a_part_on_close'),
    pytest.param(182, True, [(0, '14L', 1.04719, 2, 'cl', 1.04638, 3000.0),
                             (0, '14L', 1.04719, 5, 'Yp', 1.04689, 5000.0),
                             (0, '14L', 1.04719, 6, 'end', 1.0462, 2000.0)],
                 id='first_exit_shrinks_after_the_close_on_close'),
])
def __test_partial_close_comes_off_the_later_exit__(runner, csv_reader, cycle, on_close, expected):
    """A partial close comes off the later exit, and the first one keeps its quantity.

    After 3000 of the entry are closed X still holds its 4000 and Y closes the other 3000. When X is
    issued again with 2000 after such a close, Y closes 5000 of the 7000 left.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(18, False, [(1, '18L', 1.03659, 2, 'Yp', 1.0372, 6000.0),
                             (1, '18L', 1.03659, 4, 'Xp', 1.03666, 4000.0)], id='unnamed_quantity_then_named_rest'),
    pytest.param(19, False, [(1, '19L', 1.03431, 4, 'Xp', 1.03407, 4000.0),
                             (1, '19L', 1.03431, 4, 'Yp', 1.03434, 6000.0)], id='named_quantity_then_unnamed_rest'),
    pytest.param(18, True, [(0, '18L', 1.03661, 2, 'Yp', 1.0372, 6000.0),
                            (0, '18L', 1.03661, 3, 'Xp', 1.03667, 4000.0)],
                 id='unnamed_quantity_then_named_rest_on_close'),
    pytest.param(19, True, [(0, '19L', 1.03432, 3, 'Xp', 1.03412, 4000.0),
                            (0, '19L', 1.03432, 4, 'Yp', 1.03434, 6000.0)],
                 id='named_quantity_then_unnamed_rest_on_close'),
])
def __test_named_and_unnamed_exits_share_by_turn__(runner, csv_reader, cycle, on_close, expected):
    """On an open entry a named and an unnamed exit share it in the order they were issued.

    X comes first with 4000 and Y gets the other 6000, whichever of the two states ``from_entry``. X is
    then issued again at a level the price has reached and closes its 4000.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected


@pytest.mark.parametrize('cycle, on_close, expected', [
    pytest.param(22, False, [(2, '22L', 1.02824, 2, 'Ys', 1.02824, 3000.0),
                             (2, '22L', 1.02824, 2, 'Xs', 1.02824, 3000.0),
                             (2, '22L', 1.02824, 2, 'Zp', 1.02824, 4000.0)], id='market_entry_later_exit_nearer'),
    pytest.param(23, False, [(2, '23L', 1.03083, 2, 'Xs', 1.03083, 3000.0),
                             (2, '23L', 1.03083, 2, 'Ys', 1.03083, 3000.0),
                             (2, '23L', 1.03083, 2, 'Zp', 1.03083, 4000.0)], id='stop_entry_first_exit_nearer'),
    pytest.param(23, True, [(2, '23L', 1.03083, 2, 'Xs', 1.03083, 3000.0),
                            (2, '23L', 1.03083, 2, 'Ys', 1.03083, 3000.0),
                            (2, '23L', 1.03083, 2, 'Zp', 1.03083, 4000.0)],
                 id='stop_entry_first_exit_nearer_on_close'),
    pytest.param(22, True, [(1, '22L', 1.02826, 1, 'Ys', 1.02826, 3000.0),
                            (1, '22L', 1.02826, 1, 'Xs', 1.02826, 3000.0),
                            (1, '22L', 1.02826, 1, 'Zp', 1.02826, 4000.0)],
                 id='market_entry_later_exit_nearer_on_close'),
])
def __test_stops_fill_before_limits_nearest_first__(runner, csv_reader, cycle, on_close, expected):
    """When an entry fills beyond several exits their stops fill first, the nearest one leading.

    X has a stop and a limit, Y a stop and Z a limit. Both stops fill before the limit of Z although that
    one is the nearest level of all.
    """
    assert __test_helper_run(runner, csv_reader, cycle, on_close) == expected

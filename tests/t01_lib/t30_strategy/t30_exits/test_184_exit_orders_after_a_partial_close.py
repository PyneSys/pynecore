"""
@pyne

A partial close takes the exit orders off the entry it did not reach until something puts them back

Two entries of 6000 and 4000 share the id "S", and one exit covers both. ``strategy.close("S",
qty=2000)`` then closes a part of the first entry. From that fill on the exit has no order on the
second entry: where its level is reached it closes the rest of the first entry only. The order
comes back when the script calls an exit for the entry again or cancels one, when a fill takes a
part of the second entry too, and when the exit's trailing stop starts to follow the price or moves.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-30): every expected trade is a row of the
strategy tester's list for these bars.
"""
import pytest

from pynecore.lib import bar_index, close, input, na, script, strategy, string
from pynecore.types import Persistent


@script.strategy(
    "Exit Orders After A Partial Close",
    overlay=True,
    initial_capital=1000000,
    pyramiding=5,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    margin_long=100,
    margin_short=100,
)
def main(variant=input.int(0, "Variant"), side=input.int(1, "Side")):
    entry_side = strategy.long if side > 0 else strategy.short
    other_side = strategy.short if side > 0 else strategy.long
    # A limit the price does not reach, and a trail activation level it has long passed
    limit_never = close + side * 0.02
    trail_passed = close - side * 0.02
    level: Persistent[float] = na(float)
    tag = string.tostring(variant) + ('L' if side > 0 else 'S')

    def exit_any(exit_id: str, limit: float, stop: float):
        return strategy.exit(exit_id, limit=limit, stop=stop, comment_profit=exit_id + 'p',
                             comment_loss=exit_id + 's', comment_trailing=exit_id + 't')

    def exit_from(exit_id: str, from_entry: str, limit: float, stop: float, qty: float = na):
        return strategy.exit(exit_id, from_entry, qty=qty, limit=limit, stop=stop, comment_profit=exit_id + 'p',
                             comment_loss=exit_id + 's', comment_trailing=exit_id + 't')

    def exit_trail(exit_id: str, from_entry: str, trail_price: float, trail_offset: float):
        return strategy.exit(exit_id, from_entry, trail_price=trail_price, trail_offset=trail_offset,
                             comment_profit=exit_id + 'p', comment_loss=exit_id + 's',
                             comment_trailing=exit_id + 't')

    if bar_index == 0:
        strategy.entry('S', entry_side, 6000, comment=tag)
    if bar_index == 1:
        strategy.entry('T' if variant == 15 else 'S', entry_side, 4000, comment=tag + 'b')
    if bar_index == 2:
        level = close + side * 0.0003
        if variant <= 3 or (5 <= variant <= 9) or variant == 16:
            exit_from('A', 'S', level, na)
        if variant == 4:
            exit_from('B', 'S', limit_never, na, qty=1000)
            exit_from('A', 'S', level, na)
        if variant == 10:
            exit_trail('A', 'S', level, 10)
        if variant == 11 or variant == 12 or variant == 13:
            exit_trail('A', 'S', trail_passed, 20)
        if variant == 13:
            exit_from('B', 'S', limit_never, na)
        if variant == 14 or variant == 15:
            exit_any('X', level, na)
        if variant == 17:
            level = close - side * 0.0003
            exit_from('A', 'S', na, level)
    if bar_index == 3:
        if variant == 5:
            strategy.order('R', other_side, 2000, comment='red')
        elif variant == 6:
            strategy.close('S', qty=2000, comment='cl')
            exit_from('A', 'S', level, na)
        elif variant == 7:
            exit_from('A', 'S', level, na)
            strategy.close('S', qty=2000, comment='cl')
        elif variant == 16:
            strategy.close('S', qty=7000, comment='cl')
        else:
            strategy.close('S', qty=2000, comment='cl')
    if bar_index == 4:
        if variant == 1:
            exit_from('A', 'S', level, na)
        if variant == 2:
            exit_from('B', 'S', limit_never, na)
        if variant == 3:
            exit_any('X', limit_never, na)
        if variant == 4:
            strategy.cancel('B')
        if variant == 8:
            strategy.close('S', qty=5000, comment='c2')
        if variant == 9:
            strategy.order('R', other_side, 5000, comment='red')
        if variant == 12:
            exit_from('B', 'S', limit_never, na)
        if variant == 13:
            strategy.cancel('B')
    if bar_index == 8:
        strategy.cancel_all()
        strategy.close_all(comment='end')
    if bar_index == 9:
        strategy.cancel_all()


def __test_helper_run(runner, csv_reader, cycle):
    """Closed trades of one measured cycle; its number gives the variant and the side."""
    from ._measured_cycles import cycle_trades

    return cycle_trades(runner, csv_reader, 'test_184_exit_orders_after_a_partial_close.csv', cycle,
                        variant=cycle % 18, side=1 if cycle // 18 % 2 == 0 else -1)


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(0, [(1, '0L', 1.03535, 4, 'cl', 1.03508, 2000.0),
                     (1, '0L', 1.03535, 5, 'Ap', 1.03543, 4000.0),
                     (2, '0Lb', 1.03535, 9, 'end', 1.0363, 4000.0)],
                 id='limit_exit_long'),
    pytest.param(90, [(1, '0S', 1.04269, 4, 'cl', 1.04279, -2000.0),
                      (1, '0S', 1.04269, 5, 'Ap', 1.04242, -4000.0),
                      (2, '0Sb', 1.04259, 9, 'end', 1.0433, -4000.0)],
                 id='limit_exit_short'),
    pytest.param(197, [(1, '17L', 1.03987, 4, 'cl', 1.04022, 2000.0),
                       (1, '17L', 1.03987, 5, 'As', 1.03964, 4000.0),
                       (2, '17Lb', 1.03937, 9, 'end', 1.0388, 4000.0)],
                 id='stop_exit_long'),
    pytest.param(71, [(1, '17S', 1.0413, 4, 'cl', 1.04158, -2000.0),
                      (1, '17S', 1.0413, 4, 'As', 1.04221, -4000.0),
                      (2, '17Sb', 1.04168, 9, 'end', 1.04106, -4000.0)],
                 id='stop_exit_short'),
    pytest.param(1382, [(1, '14L', 1.18766, 4, 'cl', 1.18697, 2000.0),
                        (1, '14L', 1.18766, 5, 'Xp', 1.18735, 4000.0),
                        (2, '14Lb', 1.18705, 9, 'end', 1.1876, 4000.0)],
                 id='exit_without_from_entry_long'),
    pytest.param(176, [(1, '14S', 1.04769, 4, 'cl', 1.0454, -2000.0),
                       (1, '14S', 1.04769, 4, 'Xp', 1.04514, -4000.0),
                       (2, '14Sb', 1.04814, 9, 'end', 1.04569, -4000.0)],
                 id='exit_without_from_entry_short'),
    pytest.param(7, [(1, '7L', 1.02962, 4, 'cl', 1.02811, 2000.0),
                     (1, '7L', 1.02962, 4, 'Ap', 1.02866, 4000.0),
                     (2, '7Lb', 1.02901, 9, 'end', 1.02939, 4000.0)],
                 id='exit_called_before_the_close_in_the_same_run_long'),
    pytest.param(25, [(1, '7S', 1.03181, 4, 'cl', 1.03088, -2000.0),
                      (1, '7S', 1.03181, 5, 'Ap', 1.03064, -4000.0),
                      (2, '7Sb', 1.03107, 9, 'end', 1.03033, -4000.0)],
                 id='exit_called_before_the_close_in_the_same_run_short'),
])
def __test_exit_has_no_order_on_the_second_entry__(runner, csv_reader, cycle, expected):
    """After the partial close the exit closes the rest of the first entry and nothing of the second.

    The exit's level is reached after the close filled. The 4000 left of the first entry are closed by
    it, the 4000 of the second entry stay open until the script closes everything. It is the same for a
    limit and a stop, for an exit without ``from_entry``, and for an exit called in the same run as the
    close but before it.
    """
    assert __test_helper_run(runner, csv_reader, cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(556, [(1, '16L', 1.15689, 4, 'cl', 1.15775, 6000.0),
                       (2, '16Lb', 1.15749, 4, 'cl', 1.15775, 1000.0),
                       (2, '16Lb', 1.15749, 6, 'Ap', 1.15808, 3000.0)],
                 id='close_reaching_both_entries_long'),
    pytest.param(790, [(1, '16S', 1.16444, 4, 'cl', 1.16707, -6000.0),
                       (2, '16Sb', 1.16418, 4, 'cl', 1.16707, -1000.0),
                       (2, '16Sb', 1.16418, 6, 'Ap', 1.16493, -3000.0)],
                 id='close_reaching_both_entries_short'),
    pytest.param(15, [(1, '15L', 1.03797, 4, 'cl', 1.03822, 2000.0),
                      (1, '15L', 1.03797, 5, 'Xp', 1.03871, 4000.0),
                      (2, '15Lb', 1.03809, 5, 'Xp', 1.03871, 4000.0)],
                 id='second_entry_under_another_id_long'),
    pytest.param(33, [(1, '15S', 1.02403, 4, 'cl', 1.02445, -2000.0),
                      (1, '15S', 1.02403, 6, 'Xp', 1.02373, -4000.0),
                      (2, '15Sb', 1.02452, 6, 'Xp', 1.02373, -4000.0)],
                 id='second_entry_under_another_id_short'),
    pytest.param(41, [(1, '5L', 1.02589, 4, 'red', 1.02477, 2000.0),
                      (1, '5L', 1.02589, 5, 'Ap', 1.02557, 4000.0),
                      (2, '5Lb', 1.02537, 5, 'Ap', 1.02557, 4000.0)],
                 id='order_of_the_other_side_long'),
    pytest.param(23, [(1, '5S', 1.03029, 4, 'red', 1.03125, -2000.0),
                      (1, '5S', 1.03029, 5, 'Ap', 1.03089, -4000.0),
                      (2, '5Sb', 1.03052, 5, 'Ap', 1.03089, -4000.0)],
                 id='order_of_the_other_side_short'),
])
def __test_exit_keeps_its_orders_elsewhere__(runner, csv_reader, cycle, expected):
    """The exit keeps its order on an entry the close reached, on another id, and after an order.

    A close of 7000 takes all of the first entry and 1000 of the second: the exit closes the other 3000.
    An entry under the id "T" keeps the order of an exit without ``from_entry`` through a close of "S".
    A ``strategy.order`` of the other side that takes 2000 off the first entry leaves the exit on both.
    """
    assert __test_helper_run(runner, csv_reader, cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(1045, [(1, '1L', 1.15097, 4, 'cl', 1.15307, 2000.0),
                        (1, '1L', 1.15097, 4, 'Ap', 1.15312, 4000.0),
                        (2, '1Lb', 1.15249, 5, 'Ap', 1.15362, 4000.0)],
                 id='same_exit_a_bar_later_long'),
    pytest.param(163, [(1, '1S', 1.04459, 4, 'cl', 1.04506, -2000.0),
                       (1, '1S', 1.04459, 6, 'Ap', 1.04439, -4000.0),
                       (2, '1Sb', 1.04456, 6, 'Ap', 1.04439, -4000.0)],
                 id='same_exit_a_bar_later_short'),
    pytest.param(326, [(1, '2L', 1.09338, 4, 'cl', 1.09012, 2000.0),
                       (1, '2L', 1.09338, 5, 'Ap', 1.09112, 4000.0),
                       (2, '2Lb', 1.0916, 5, 'Ap', 1.09112, 4000.0)],
                 id='another_exit_naming_the_entry_long'),
    pytest.param(236, [(1, '2S', 1.09112, 4, 'cl', 1.09035, -2000.0),
                       (1, '2S', 1.09112, 4, 'Ap', 1.0903, -4000.0),
                       (2, '2Sb', 1.09062, 5, 'Ap', 1.08995, -4000.0)],
                 id='another_exit_naming_the_entry_short'),
    pytest.param(39, [(1, '3L', 1.02452, 4, 'cl', 1.02443, 2000.0),
                      (1, '3L', 1.02452, 4, 'Ap', 1.02471, 4000.0),
                      (2, '3Lb', 1.02489, 5, 'Ap', 1.0252, 4000.0)],
                 id='exit_without_from_entry_long'),
    pytest.param(417, [(1, '3S', 1.13049, 4, 'cl', 1.13042, -2000.0),
                       (1, '3S', 1.13049, 4, 'Ap', 1.1299, -4000.0),
                       (2, '3Sb', 1.12995, 5, 'Ap', 1.12984, -4000.0)],
                 id='exit_without_from_entry_short'),
    pytest.param(6, [(1, '6L', 1.02688, 4, 'cl', 1.02717, 2000.0),
                     (1, '6L', 1.02688, 4, 'Ap', 1.02745, 4000.0),
                     (2, '6Lb', 1.02696, 4, 'Ap', 1.02745, 4000.0)],
                 id='same_exit_right_after_the_close_long'),
    pytest.param(24, [(1, '6S', 1.03178, 4, 'cl', 1.03131, -2000.0),
                      (1, '6S', 1.03178, 4, 'Ap', 1.03121, -4000.0),
                      (2, '6Sb', 1.03173, 4, 'Ap', 1.03121, -4000.0)],
                 id='same_exit_right_after_the_close_short'),
])
def __test_next_exit_call_puts_the_orders_back__(runner, csv_reader, cycle, expected):
    """An exit call for the entry after the close puts the exit's order back on the second entry.

    The call may repeat the exit unchanged, be another exit naming the entry, or one without
    ``from_entry``; the other exits have limits the price never reaches, so it is the first exit that
    closes the second entry. Called a bar after the close, the order is back from the next bar on. The
    same exit called right after the close in the same run never loses it: both parts close together.
    """
    assert __test_helper_run(runner, csv_reader, cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(292, [(1, '4L', 1.0798, 4, 'cl', 1.07908, 2000.0),
                       (1, '4L', 1.0798, 5, 'Ap', 1.07989, 4000.0),
                       (2, '4Lb', 1.07894, 5, 'Ap', 1.07989, 4000.0)],
                 id='exit_not_filled_before_the_cancel_long'),
    pytest.param(22, [(1, '4S', 1.02887, 4, 'cl', 1.03032, -2000.0),
                      (1, '4S', 1.02887, 5, 'Ap', 1.02903, -4000.0),
                      (2, '4Sb', 1.02824, 5, 'Ap', 1.02903, -4000.0)],
                 id='exit_not_filled_before_the_cancel_short'),
    pytest.param(4, [(1, '4L', 1.02624, 4, 'cl', 1.0251, 2000.0),
                     (1, '4L', 1.02624, 4, 'Ap', 1.02599, 3000.0),
                     (1, '4L', 1.02624, 5, 'Ap', 1.02619, 1000.0),
                     (2, '4Lb', 1.02563, 5, 'Ap', 1.02619, 3000.0),
                     (2, '4Lb', 1.02563, 9, 'end', 1.0265, 1000.0)],
                 id='exit_partly_filled_before_the_cancel_long'),
    pytest.param(202, [(1, '4S', 1.0416, 4, 'cl', 1.04195, -2000.0),
                       (1, '4S', 1.0416, 4, 'Ap', 1.04165, -3000.0),
                       (1, '4S', 1.0416, 5, 'Ap', 1.04163, -1000.0),
                       (2, '4Sb', 1.04093, 5, 'Ap', 1.04163, -3000.0),
                       (2, '4Sb', 1.04093, 9, 'end', 1.04197, -1000.0)],
                 id='exit_partly_filled_before_the_cancel_short'),
])
def __test_cancelling_an_exit_puts_the_orders_back__(runner, csv_reader, cycle, expected):
    """Cancelling another exit of the entry puts the exit's order back on the second entry.

    The exit B holds 1000 of each entry at a limit the price never reaches, A the rest. Where A's limit
    is first reached after the cancel of B, A closes all that is open, 4000 of each entry. Where A had
    closed its 3000 of the first entry before the cancel, it then closes the 1000 that B held there and
    3000 of the second entry, and 1000 of the second entry stay open to the end.
    """
    assert __test_helper_run(runner, csv_reader, cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(44, [(1, '8L', 1.03002, 4, 'cl', 1.03015, 2000.0),
                      (1, '8L', 1.03002, 5, 'c2', 1.02996, 4000.0),
                      (2, '8Lb', 1.0297, 5, 'c2', 1.02996, 1000.0),
                      (2, '8Lb', 1.0297, 6, 'Ap', 1.03031, 3000.0)],
                 id='second_close_long'),
    pytest.param(134, [(1, '8S', 1.0305, 4, 'cl', 1.03066, -2000.0),
                       (1, '8S', 1.0305, 5, 'c2', 1.03049, -4000.0),
                       (2, '8Sb', 1.03064, 5, 'c2', 1.03049, -1000.0),
                       (2, '8Sb', 1.03064, 5, 'Ap', 1.03025, -3000.0)],
                 id='second_close_short'),
    pytest.param(369, [(1, '9L', 1.13928, 4, 'cl', 1.13934, 2000.0),
                       (1, '9L', 1.13928, 5, 'red', 1.13919, 4000.0),
                       (2, '9Lb', 1.13938, 5, 'red', 1.13919, 1000.0),
                       (2, '9Lb', 1.13938, 6, 'Ap', 1.13967, 3000.0)],
                 id='order_of_the_other_side_long'),
    pytest.param(711, [(1, '9S', 1.15895, 4, 'cl', 1.15908, -2000.0),
                       (1, '9S', 1.15895, 5, 'red', 1.15979, -4000.0),
                       (2, '9Sb', 1.15849, 5, 'red', 1.15979, -1000.0),
                       (2, '9Sb', 1.15849, 7, 'Ap', 1.1588, -3000.0)],
                 id='order_of_the_other_side_short'),
])
def __test_fill_on_the_second_entry_puts_the_orders_back__(runner, csv_reader, cycle, expected):
    """A fill that takes a part of the second entry puts the exit's order back on what is left of it.

    A second close of 5000, or a ``strategy.order`` of the other side for 5000, takes the 4000 left of
    the first entry and 1000 of the second. The exit then closes the other 3000 of the second entry.
    """
    assert __test_helper_run(runner, csv_reader, cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(82, [(1, '10L', 1.04739, 4, 'cl', 1.04626, 2000.0),
                      (1, '10L', 1.04739, 6, 'At', 1.04763, 4000.0),
                      (2, '10Lb', 1.04724, 6, 'At', 1.04763, 4000.0)],
                 id='trail_starts_after_the_close_long'),
    pytest.param(100, [(1, '10S', 1.04224, 4, 'cl', 1.04279, -2000.0),
                       (1, '10S', 1.04224, 5, 'At', 1.03869, -4000.0),
                       (2, '10Sb', 1.04249, 5, 'At', 1.03869, -4000.0)],
                 id='trail_starts_after_the_close_short'),
    pytest.param(227, [(1, '11L', 1.08365, 4, 'cl', 1.08349, 2000.0),
                       (1, '11L', 1.08365, 4, 'At', 1.08426, 4000.0),
                       (2, '11Lb', 1.08305, 4, 'At', 1.08426, 4000.0)],
                 id='trail_moves_after_the_close_long'),
    pytest.param(101, [(1, '11S', 1.03911, 4, 'cl', 1.03864, -2000.0),
                       (1, '11S', 1.03911, 4, 'At', 1.03869, -4000.0),
                       (2, '11Sb', 1.03965, 4, 'At', 1.03788, -4000.0)],
                 id='trail_moves_after_the_close_short'),
])
def __test_trail_that_starts_or_moves_puts_the_orders_back__(runner, csv_reader, cycle, expected):
    """A trailing exit is back on the second entry once its stop starts to follow the price or moves.

    A trail whose activation level is reached only after the close closes both entries together. One
    that was already following the price closes the first entry at the stop it had, and the second entry
    in the same bar at the stop the bar's new extreme gives.
    """
    assert __test_helper_run(runner, csv_reader, cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(1416, [(1, '12L', 1.17896, 4, 'cl', 1.1833, 2000.0),
                        (1, '12L', 1.17896, 4, 'At', 1.18324, 4000.0),
                        (2, '12Lb', 1.17924, 5, 'At', 1.18265, 4000.0)],
                 id='another_exit_called_long'),
    pytest.param(1110, [(1, '12S', 1.15397, 4, 'cl', 1.15351, -2000.0),
                        (1, '12S', 1.15397, 4, 'At', 1.15364, -4000.0),
                        (2, '12Sb', 1.15386, 5, 'At', 1.15458, -4000.0)],
                 id='another_exit_called_short'),
    pytest.param(913, [(1, '13L', 1.1747, 4, 'cl', 1.17522, 2000.0),
                       (1, '13L', 1.1747, 4, 'At', 1.17515, 4000.0),
                       (2, '13Lb', 1.17497, 5, 'At', 1.17515, 4000.0)],
                 id='another_exit_cancelled_long'),
    pytest.param(355, [(1, '13S', 1.12875, 4, 'cl', 1.12795, -2000.0),
                       (1, '13S', 1.12875, 4, 'At', 1.12805, -4000.0),
                       (2, '13Sb', 1.12804, 5, 'At', 1.12933, -4000.0)],
                 id='another_exit_cancelled_short'),
])
def __test_trail_put_back_keeps_its_stop__(runner, csv_reader, cycle, expected):
    """A trailing exit put back by an exit call or a cancel still has the stop it had reached.

    The stop does not move on the bar the close fills on, so the second entry stays open there. Another
    exit called on that bar, or the cancel of one, puts the trailing exit back: on the next bar it
    closes the second entry at the stop it had before the close, or at the open when that is beyond it.
    """
    assert __test_helper_run(runner, csv_reader, cycle) == expected

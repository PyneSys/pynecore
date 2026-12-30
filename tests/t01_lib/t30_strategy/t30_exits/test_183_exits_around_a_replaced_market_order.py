"""
@pyne

Exits share what a market order placed after them adds to the position or leaves of it

A position of one or two entries gets its exits on the third bar: one for a stated quantity plus
one for the rest, or a single one with a limit, a stop or a trail. In most scenarios the fourth bar
places an order twice under one id, the second time as a market order with a quantity of its own.
Only the second one fills, on the open of the fifth bar: it adds to the position or closes a part
of it. In the others the fourth bar places one entry or two under different ids, or a market order
that is cancelled or turned into a far limit order at once. The tests pin how the exits share what
is open after that. The script draws the calls, sizes, levels and side from a hash of the
scenario's number.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-30): every expected trade is a row of the
strategy tester's list for these bars.
"""
import pytest

from pynecore.core.pine_cast import cast_int
from pynecore.lib import bar_index, close, input, math, script, strategy


@script.strategy(
    "Exits Around A Replaced Market Order",
    overlay=True,
    initial_capital=1000000,
    pyramiding=9,
    default_qty_type=strategy.fixed,
    default_qty_value=1,
    margin_long=100,
    margin_short=100,
)
def main(scenario=input.int(0, "Scenario")):
    p = bar_index

    def h(k: int, n: int):
        x0 = (scenario * 1000003 + 7771) % 2147483647
        x1 = (x0 * (x0 % 30011 + 7) + k * 104729 + 11) % 2147483647
        x2 = (x1 * 48271 + k) % 2147483647
        x3 = (x2 * (x2 % 32749 + 3) + 7) % 2147483647
        return cast_int(x3 / 1000) % n

    side = 1 if h(1, 2) == 0 else -1
    same_side = strategy.long if side > 0 else strategy.short
    other_side = strategy.short if side > 0 else strategy.long

    def q(k: int, n: int):
        return (1 + h(k, n)) * 1000.0

    def same(i: int):
        return ('S' if i == 0 else 'T' if i == 1 else 'Zed') if side > 0 else \
            'Lo' if i == 0 else 'm' if i == 1 else 'K9'

    def opp(i: int):
        return ('Lo' if i == 0 else 'm' if i == 1 else 'K9') if side > 0 else \
            'S' if i == 0 else 'T' if i == 1 else 'Zed'

    def lv(k: int):
        return math.round((close + side * (4 + h(k, 12)) * 0.0001) / 0.0001) * 0.0001

    def sl(k: int):
        return math.round((close - side * (4 + h(k, 12)) * 0.0001) / 0.0001) * 0.0001

    e1 = q(2, 9)
    two = h(3, 2) == 0
    style = h(4, 6)
    op = h(5, 16)
    id_no = h(6, 3)
    q1 = q(7, 9)
    q2 = q(8, 9)
    if p == 0:
        strategy.entry(same(0), same_side, e1, comment='in')
    if p == 1 and two:
        strategy.entry(same(h(9, 2)), same_side, q(10, 5), comment='in2')
    if p == 2:
        if style == 0:
            strategy.exit('X', limit=lv(11), comment='X')
        if style == 1:
            strategy.exit('A', same(0), limit=lv(11), comment='A')
        if style == 2:
            strategy.exit('X', qty=q(12, 3), limit=lv(11), comment='X')
            strategy.exit('Y', limit=lv(13), comment='Y')
        if style == 3:
            strategy.exit('A', same(0), qty=q(12, 3), limit=lv(11), comment='A')
            strategy.exit('Y', limit=lv(13), comment='Y')
        if style == 4:
            strategy.exit('X', trail_price=lv(11), trail_offset=20, comment='X')
        if style == 5:
            strategy.exit('A', same(0), stop=sl(11), comment='A')
    if p == 3:
        if op < 6:
            strategy.entry(same(id_no), same_side, q1, comment='e1')
            strategy.entry(same(id_no), same_side, q2, comment='e2')
        elif op < 8:
            strategy.entry(opp(id_no), other_side, q1, comment='e1')
            strategy.entry(opp(id_no), other_side, q2, comment='e2')
        elif op < 10:
            strategy.order('R', other_side if op == 8 else same_side, q(7, 4), comment='o1')
            strategy.order('R', other_side if op == 8 else same_side, q(8, 4), comment='o2')
        elif op == 10:
            strategy.entry(same(id_no), same_side, q1, comment='e1')
            strategy.cancel(same(id_no))
        elif op == 11:
            strategy.order('R', same_side if id_no == 0 else other_side, q(7, 4), comment='o1')
            strategy.cancel('R')
        elif op == 12:
            strategy.entry(same(id_no), same_side, q1, comment='e1')
        elif op == 13:
            strategy.entry(same(1), same_side, q1, comment='e1')
            strategy.entry(same(2), same_side, q2, comment='e2')
        elif op == 14:
            strategy.entry(same(id_no), same_side, q1, limit=close - side * 0.02, comment='e1')
            strategy.entry(same(id_no), same_side, q2, comment='e2')
        else:
            strategy.entry(same(id_no), same_side, q1, comment='e1')
            strategy.entry(same(id_no), same_side, q2, limit=close - side * 0.02, comment='e2')
    if p == 6 and h(14, 2) == 0:
        strategy.exit('Z', qty=1000, limit=close + side * 0.05, comment='Z')
    if p == 8:
        strategy.cancel_all()
        strategy.close_all(comment='end')


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(405, [(1, 'in', 1.13884, 4, 'A', 1.1372, -1000.0),
                       (1, 'in', 1.13884, 4, 'A', 1.1372, -1000.0),
                       (1, 'in', 1.13884, 4, 'Y', 1.1371, -3000.0),
                       (2, 'in2', 1.13896, 4, 'Y', 1.1371, -1000.0),
                       (2, 'in2', 1.13896, 4, 'Y', 1.1371, -2000.0),
                       (4, 'e2', 1.13768, 4, 'Y', 1.1371, -1000.0),
                       (4, 'e2', 1.13768, 4, 'Y', 1.1371, -4000.0)],
                 id='short_two_ids_both_levels_on_the_fill_bar'),
    pytest.param(572, [(1, 'in', 1.1499, 7, 'Y', 1.1505, 1000.0),
                       (1, 'in', 1.1499, 7, 'Y', 1.1505, 2000.0),
                       (4, 'e2', 1.14972, 7, 'Y', 1.1505, 2000.0),
                       (4, 'e2', 1.14972, 9, 'end', 1.15035, 4000.0)],
                 id='long_only_the_rest_level_reached'),
    pytest.param(803, [(1, 'in', 1.17046, 7, 'Y', 1.1698, -8000.0),
                       (1, 'in', 1.17046, 7, 'Y', 1.1698, -1000.0),
                       (4, 'e2', 1.17007, 7, 'Y', 1.1698, -7000.0),
                       (4, 'e2', 1.17007, 9, 'end', 1.17033, -2000.0)],
                 id='short_only_the_rest_level_reached'),
    pytest.param(807, [(1, 'in', 1.16503, 5, 'Y', 1.1634, -1000.0),
                       (1, 'in', 1.16503, 5, 'Y', 1.1634, -2000.0),
                       (1, 'in', 1.16503, 5, 'Y', 1.1634, -1000.0),
                       (2, 'in2', 1.16476, 6, 'A', 1.1628, -2000.0),
                       (4, 'e2', 1.16417, 6, 'A', 1.1628, -1000.0),
                       (4, 'e2', 1.16417, 6, 'A', 1.1628, -3000.0)],
                 id='short_two_ids_rest_level_a_bar_earlier'),
    pytest.param(1008, [(1, 'in', 1.16089, 6, 'Y', 1.16, -5000.0),
                        (1, 'in', 1.16089, 6, 'Y', 1.16, -1000.0),
                        (4, 'e2', 1.16123, 6, 'Y', 1.16, -2000.0),
                        (4, 'e2', 1.16123, 6, 'A', 1.1598, -1000.0),
                        (4, 'e2', 1.16123, 6, 'A', 1.1598, -1000.0)],
                 id='short_both_levels_on_one_bar'),
    pytest.param(1310, [(1, 'in', 1.16796, 6, 'Y', 1.1679, -4000.0),
                        (1, 'in', 1.16796, 6, 'Y', 1.1679, -2000.0),
                        (2, 'in2', 1.16865, 6, 'Y', 1.1679, -1000.0),
                        (2, 'in2', 1.16865, 6, 'A', 1.1677, -1000.0),
                        (4, 'e2', 1.16841, 6, 'A', 1.1677, -1000.0),
                        (4, 'e2', 1.16841, 6, 'A', 1.1677, -2000.0),
                        (4, 'e2', 1.16841, 6, 'A', 1.1677, -2000.0)],
                 id='short_two_entries_of_one_id_both_levels_on_one_bar'),
    pytest.param(1373, [(1, 'in', 1.19059, 7, 'Y', 1.1912, 5000.0),
                        (1, 'in', 1.19059, 7, 'Y', 1.1912, 2000.0),
                        (1, 'in', 1.19059, 8, 'A', 1.1916, 1000.0),
                        (4, 'e2', 1.19016, 8, 'A', 1.1916, 2000.0),
                        (4, 'e2', 1.19016, 8, 'A', 1.1916, 3000.0)],
                 id='long_rest_level_a_bar_earlier'),
    pytest.param(1506, [(1, 'in', 1.15106, 4, 'A', 1.1538, 2000.0),
                        (1, 'in', 1.15106, 4, 'A', 1.1538, 2000.0),
                        (1, 'in', 1.15106, 4, 'Y', 1.1541, 3000.0),
                        (4, 'e2', 1.15357, 4, 'Y', 1.1541, 2000.0),
                        (4, 'e2', 1.15357, 4, 'Y', 1.1541, 6000.0)],
                 id='long_both_levels_on_the_fill_bar_market_order_twice'),
])
def __test_rest_exit_covers_what_a_quantity_exit_leaves_of_an_added_entry__(
        runner, csv_reader, cycle, expected,
):
    """The exit for the rest also closes what the quantity exit leaves of an added entry.

    The quantity exit names the first entry, the added entry has the same id, and the exit for the
    rest names none. Each exit gets a part of the added entry next to its part of the first one:
    the stated quantity for the one, the remainder for the other. The closing trades take the
    oldest entry first, so a part can be spread over several rows. The added entry replaces a limit
    order placed just before it, in the last case a market order.
    """
    from ._measured_cycles import cycle_trades

    assert cycle_trades(runner, csv_reader, 'test_183_exits_around_a_replaced_market_order.csv',
                        cycle, scenario=cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(2199, [(1, 'in', 1.11979, 3, 'Y', 1.1206, 5000.0),
                        (1, 'in', 1.11979, 4, 'Y', 1.12079, 1000.0),
                        (4, 'e2', 1.12079, 4, 'Y', 1.12079, 1000.0),
                        (4, 'e2', 1.12079, 9, 'end', 1.12032, 2000.0)],
                 id='long_added_entry_fills_beyond_the_rest_level'),
])
def __test_filled_rest_exit_covers_an_added_entry__(runner, csv_reader, cycle, expected):
    """An exit for the rest that has filled on the first entry still covers an added one.

    The exit for the rest closes 5000 of 6000 on the bar that places the new entry of 3000. The
    entry fills beyond the level of that exit, which closes the 2000 the quantity exit leaves of it
    at the same open.
    """
    from ._measured_cycles import cycle_trades

    assert cycle_trades(runner, csv_reader, 'test_183_exits_around_a_replaced_market_order.csv',
                        cycle, scenario=cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(362, [(1, 'in', 1.13593, 4, 'e2', 1.13783, -4000.0),
                       (1, 'in', 1.13593, 6, 'Y', 1.1368, -1000.0),
                       (1, 'in', 1.13593, 6, 'A', 1.1367, -3000.0)],
                 id='short_cut_by_an_entry_quantity_exit_names_it'),
    pytest.param(600, [(1, 'in', 1.16536, 4, 'o2', 1.16594, 4000.0),
                       (1, 'in', 1.16536, 4, 'Y', 1.1662, 2000.0),
                       (1, 'in', 1.16536, 4, 'X', 1.167, 2000.0)], id='long_cut_by_an_order'),
    pytest.param(628, [(1, 'in', 1.17576, 4, 'o2', 1.17485, 1000.0),
                       (1, 'in', 1.17576, 7, 'Y', 1.1757, 2000.0),
                       (1, 'in', 1.17576, 7, 'Y', 1.1757, 2000.0),
                       (2, 'in2', 1.17537, 9, 'end', 1.17515, 4000.0)],
                 id='two_long_entries_first_cut_by_an_order'),
    pytest.param(1829, [(1, 'in', 1.14265, 4, 'e2', 1.14265, 3000.0),
                        (1, 'in', 1.14265, 8, 'Y', 1.1431, 2000.0),
                        (2, 'in2', 1.14272, 8, 'Y', 1.1431, 1000.0),
                        (2, 'in2', 1.14272, 9, 'end', 1.14298, 4000.0)],
                 id='two_long_entries_first_cut_by_an_entry_to_the_quantity'),
    pytest.param(2243, [(1, 'in', 1.12253, 4, 'o2', 1.12222, -4000.0),
                        (1, 'in', 1.12253, 4, 'Y', 1.1219, -1000.0),
                        (1, 'in', 1.12253, 8, 'A', 1.1217, -1000.0)],
                 id='short_cut_by_an_order_quantity_exit_names_it'),
])
def __test_rest_exit_shrinks_with_a_partly_closed_entry__(runner, csv_reader, cycle, expected):
    """After a partial close the exit for the rest covers only what the quantity exit leaves.

    The quantity exit keeps its full quantity on the reduced entry. The opposite order closes its
    own quantity and does not reverse the position, whether it is an entry or a `strategy.order`.
    """
    from ._measured_cycles import cycle_trades

    assert cycle_trades(runner, csv_reader, 'test_183_exits_around_a_replaced_market_order.csv',
                        cycle, scenario=cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(311, [(1, 'in', 1.08536, 4, 'e2', 1.08517, 4000.0),
                       (2, 'in2', 1.08518, 4, 'e2', 1.08517, 3000.0),
                       (2, 'in2', 1.08518, 8, 'X', 1.0871, 1000.0)],
                 id='two_long_entries_second_left_below_the_quantity'),
    pytest.param(659, [(1, 'in', 1.16779, 4, 'o2', 1.16694, 1000.0),
                       (1, 'in', 1.16779, 7, 'X', 1.1687, 1000.0)],
                 id='long_left_with_the_quantity'),
    pytest.param(1739, [(1, 'in', 1.16392, 4, 'e2', 1.16392, -1000.0),
                        (1, 'in', 1.16392, 9, 'end', 1.1647, -2000.0),
                        (2, 'in2', 1.1641, 9, 'end', 1.1647, -1000.0)],
                 id='two_short_entries_first_left_with_the_quantity'),
    pytest.param(1907, [(1, 'in', 1.14389, 4, 'o2', 1.14404, -2000.0),
                        (1, 'in', 1.14389, 6, 'A', 1.1424, -1000.0)],
                 id='short_left_below_the_quantity_exit_names_it'),
    pytest.param(2131, [(1, 'in', 1.14767, 4, 'e2', 1.14719, 7000.0),
                        (1, 'in', 1.14767, 9, 'end', 1.14785, 2000.0)],
                 id='long_left_with_the_quantity_far_level_not_reached'),
])
def __test_rest_exit_has_nothing_when_the_quantity_exit_takes_all_that_is_left__(
        runner, csv_reader, cycle, expected,
):
    """An entry cut to the quantity exit's size or less leaves nothing for the exit for the rest.

    Its level is the nearer one and the price reaches it, yet what is left waits for the level of
    the quantity exit, or for the end when the price never gets there.
    """
    from ._measured_cycles import cycle_trades

    assert cycle_trades(runner, csv_reader, 'test_183_exits_around_a_replaced_market_order.csv',
                        cycle, scenario=cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(712, [(1, 'in', 1.15856, 4, 'X', 1.15337, -4000.0),
                       (2, 'in2', 1.15787, 4, 'X', 1.15337, -3000.0),
                       (4, 'e2', 1.15337, 9, 'end', 1.1582, -5000.0)],
                 id='short_two_entries_of_one_id'),
])
def __test_trailing_exit_closes_the_position_before_an_added_entry__(
        runner, csv_reader, cycle, expected,
):
    """A trailing exit that closes the position on an open leaves the entry filled there alone.

    The trail runs since the bar before and its stop is the open itself. It closes both older
    entries, and the new one of the same id stays open until the end, although the price turns
    against it by more than the trail's offset on the same bar.
    """
    from ._measured_cycles import cycle_trades

    assert cycle_trades(runner, csv_reader, 'test_183_exits_around_a_replaced_market_order.csv',
                        cycle, scenario=cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(1031, [(1, 'in', 1.16617, 4, 'X', 1.16469, -4000.0),
                        (1, 'in', 1.16617, 4, 'X', 1.16469, -1000.0),
                        (4, 'o2', 1.16449, 4, 'X', 1.16469, -4000.0)],
                 id='short_order_added_under_another_id'),
])
def __test_trailing_exit_closes_the_part_of_an_added_order_first__(
        runner, csv_reader, cycle, expected,
):
    """A trailing exit on two entries fills its part for the added order before the older part.

    Both parts fill at one price. The part of the added 4000 comes first and takes 4000 of the older
    5000, so the older entry closes in two trades.
    """
    from ._measured_cycles import cycle_trades

    assert cycle_trades(runner, csv_reader, 'test_183_exits_around_a_replaced_market_order.csv',
                        cycle, scenario=cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(932, [(1, 'in', 1.17378, 6, 'A', 1.1741, 8000.0),
                       (2, 'in2', 1.1739, 6, 'A', 1.1741, 4000.0),
                       (4, 'e1', 1.17377, 6, 'A', 1.1741, 3000.0),
                       (4, 'e1', 1.17377, 9, 'end', 1.176, 4000.0)],
                 id='long_limit_entry_added_under_the_named_id'),
    pytest.param(863, [(1, 'in', 1.17093, 6, 'A', 1.1698, 9000.0),
                       (2, 'in2', 1.17055, 6, 'A', 1.1698, 3000.0),
                       (4, 'e1', 1.17056, 9, 'end', 1.16959, 6000.0),
                       (4, 'e2', 1.17056, 9, 'end', 1.16959, 5000.0)],
                 id='long_stop_two_entries_added_under_other_ids'),
])
def __test_exit_naming_an_id_closes_what_that_id_holds__(runner, csv_reader, cycle, expected):
    """An exit that names an entry id closes exactly the quantity the entries of that id hold.

    An entry added under the named id counts, entries added under other ids do not. The closing
    trades take the oldest entry first whatever its id: in the first case the id holds 8000 and an
    added 7000, and the 4000 of another id between them is closed as a part of these 15000.
    """
    from ._measured_cycles import cycle_trades

    assert cycle_trades(runner, csv_reader, 'test_183_exits_around_a_replaced_market_order.csv',
                        cycle, scenario=cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(1753, [(1, 'in', 1.16443, 8, 'A', 1.1654, -9000.0),
                        (2, 'in2', 1.16464, 8, 'A', 1.1654, -3000.0)],
                 id='short_stop_entry_cancelled'),
    pytest.param(1341, [(1, 'in', 1.19276, 4, 'A', 1.1923, -8000.0),
                        (2, 'in2', 1.19376, 4, 'A', 1.1923, -2000.0)],
                 id='short_limit_order_cancelled'),
    pytest.param(356, [(1, 'in', 1.13223, 5, 'X', 1.1336, 5000.0),
                       (2, 'in2', 1.13236, 5, 'X', 1.1336, 3000.0)],
                 id='long_limit_entry_turned_into_a_far_limit_order'),
])
def __test_adding_order_withdrawn_on_its_bar_leaves_the_exits_alone__(
        runner, csv_reader, cycle, expected,
):
    """An adding market order withdrawn on the bar that placed it leaves the exits as they were.

    The order is on the side of the position. It is cancelled, or placed again as a limit order the
    price never reaches. The exit closes both open entries in full at its level.
    """
    from ._measured_cycles import cycle_trades

    assert cycle_trades(runner, csv_reader, 'test_183_exits_around_a_replaced_market_order.csv',
                        cycle, scenario=cycle) == expected

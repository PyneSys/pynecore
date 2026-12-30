"""
@pyne

An exit naming a pending entry is served before the exits naming none

A ``strategy.exit`` with ``from_entry`` and one without it share an entry of 10000: which of them
holds its quantity first, and in which order they fill when the price is already beyond both. Of an
entry that is already open the exit stated first gets its quantity first; of one added later it is
again the exit that names it.

MEASURED on TradingView (CAPITALCOM:EURUSD 30m, 2026-12-30): every expected trade is a row of the
strategy tester's list for these bars.
"""
import pytest

from pynecore.lib import bar_index, close, input, na, script, strategy, string


@script.strategy(
    "Exits Naming An Entry Beside Exits Naming None",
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
    # A level the price is already beyond
    reached_limit = close - side * 0.02
    # A level the bars may reach
    near_limit = close + side * 0.0004

    def exit_any(name: str, limit: float, qty: float = na):
        return strategy.exit(name, qty=qty, limit=limit, comment_profit=name + 'p',
                             comment_loss=name + 's', comment_trailing=name + 't')

    def exit_of(name: str, entry: str, limit: float, qty: float = na, qty_percent: float = na):
        return strategy.exit(name, entry, qty=qty, qty_percent=qty_percent, limit=limit,
                             comment_profit=name + 'p', comment_loss=name + 's',
                             comment_trailing=name + 't')

    def enter():
        return strategy.entry('S', direction, 10000, comment=tag)

    def add(name: str):
        return strategy.entry(name, direction, 5000, comment=tag + 'b')

    def rest_entry():
        return strategy.entry('S', direction, 10000, limit=far_entry, comment=tag)

    def rest_opposite():
        return strategy.entry('Q', opposite, 1000, limit=far_opposite)

    if bar_index == 0:
        if variant == 0:
            rest_entry()
            exit_any('X', reached_limit, qty=4000)
            exit_of('Y', 'S', reached_limit, qty=3000)
            exit_any('Z', reached_limit)
        if variant == 1:
            rest_entry()
            exit_any('X', reached_limit)
            exit_of('Y', 'S', reached_limit, qty=3000)
        if variant == 2:
            rest_opposite()
            exit_any('X', reached_limit)
        if variant == 3:
            rest_entry()
            exit_of('Y', 'S', reached_limit, qty=3000)
            exit_any('X', reached_limit)
        if variant == 4:
            rest_entry()
            exit_any('X', far_limit, qty=4000)
            exit_of('Y', 'S', far_limit)
        if variant == 5 or variant == 6:
            rest_entry()
            exit_any('X', far_limit, qty=4000)
            exit_of('Y', 'S', far_limit, qty=3000)
        if variant == 7 or variant == 8 or variant == 16 or variant == 17:
            enter()
        if variant == 9 or variant == 10 or variant == 12:
            rest_entry()
            exit_any('X', near_limit, qty=4000)
            exit_of('Y', 'S', far_limit)
        if variant == 11:
            rest_entry()
            exit_any('X', far_limit, qty=4000)
            exit_of('Y', 'S', near_limit)
        if variant == 13:
            rest_opposite()
            exit_any('X', reached_limit, qty=4000)
        if variant == 14:
            rest_entry()
            exit_of('X', 'S', reached_limit, qty=4000)
            exit_of('Y', 'S', reached_limit)
        if variant == 15:
            rest_entry()
            exit_of('X', 'S', reached_limit)
            exit_of('Y', 'S', reached_limit, qty=3000)
    if bar_index == 1:
        if variant == 15:
            strategy.cancel('X')
        if variant != 7 and variant != 8 and variant != 16 and variant != 17:
            enter()
        if variant == 2:
            exit_of('Y', 'S', reached_limit, qty=3000)
        if variant == 7:
            exit_any('X', near_limit, qty=4000)
            exit_of('Y', 'S', far_limit)
        if variant == 8 or variant == 17:
            exit_any('X', far_limit)
            exit_of('Y', 'S', near_limit, qty=3000)
        if variant == 13:
            exit_of('Y', 'S', reached_limit, qty_percent=50)
            exit_any('Z', reached_limit)
        if variant == 14:
            exit_of('Y', 'S', reached_limit)
            exit_of('X', 'S', reached_limit, qty=4000)
        if variant == 15:
            exit_of('X', 'S', reached_limit)
        if variant == 16:
            exit_any('X', near_limit)
    if bar_index == 2:
        if variant == 7 or variant == 8 or variant == 17:
            add('S')
        if variant == 9:
            strategy.order('R', opposite, 3000, comment='red')
        if variant == 10:
            exit_of('Y', 'S', far_limit)
        if variant == 11:
            exit_any('X', far_limit, qty=4000)
        if variant == 12:
            strategy.cancel('Y')
        if variant == 16:
            add('T')
            exit_of('Y', 'T', far_limit, qty=3000)
    if bar_index == 3:
        if variant == 4:
            exit_any('X', reached_limit, qty=4000)
        if variant == 5:
            exit_any('X', reached_limit, qty=8000)
        if variant == 6:
            exit_of('Y', 'S', reached_limit, qty=8000)
        if variant == 17:
            exit_any('X', far_limit)
    if bar_index == 6:
        strategy.cancel_all()
        strategy.close_all(comment='end')
    if bar_index == 8:
        strategy.cancel_all()


def __test_helper_run(runner, csv_reader, cycle: int) -> list[tuple]:
    """The closed trades of the case measured in a cycle of the data file."""
    from ._measured_cycles import cycle_trades

    return cycle_trades(runner, csv_reader, 'test_180_exits_with_and_without_from_entry.csv', cycle,
                        variant=cycle % 18, side=1 if cycle // 18 % 2 == 0 else -1)


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(0, [(2, '0L', 1.03535, 2, 'Yp', 1.03535, 3000.0),
                     (2, '0L', 1.03535, 2, 'Xp', 1.03535, 4000.0),
                     (2, '0L', 1.03535, 2, 'Zp', 1.03535, 3000.0)], id='named_part_between_two_unnamed'),
    pytest.param(1, [(2, '1L', 1.03715, 2, 'Yp', 1.03715, 3000.0),
                     (2, '1L', 1.03715, 2, 'Xp', 1.03715, 7000.0)], id='unnamed_whole_before_named_part'),
    pytest.param(3, [(2, '3L', 1.03133, 2, 'Yp', 1.03133, 3000.0),
                     (2, '3L', 1.03133, 2, 'Xp', 1.03133, 7000.0)], id='named_part_before_unnamed_whole'),
])
def __test_named_exit_fills_first_at_one_level__(runner, csv_reader, cycle, expected):
    """At one level the exit naming the entry fills before the exits naming none.

    All exits are stated with a resting entry order and share one limit, which the price is already
    beyond when the entry fills. The named exit of 3000 comes first, also where an unnamed one was
    stated before it; the unnamed exits follow in the order they were stated.
    """
    assert __test_helper_run(runner, csv_reader, cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(2, [(2, '2L', 1.03626, 2, 'Yp', 1.03626, 3000.0),
                     (2, '2L', 1.03626, 2, 'Xp', 1.03626, 7000.0)],
                 id='unnamed_whole_before_the_entry_order'),
    pytest.param(13, [(2, '13L', 1.03935, 2, 'Yp', 1.03935, 5000.0),
                      (2, '13L', 1.03935, 2, 'Zp', 1.03935, 1000.0),
                      (2, '13L', 1.03935, 2, 'Xp', 1.03935, 4000.0)],
                 id='unnamed_part_before_the_entry_order'),
    pytest.param(15, [(2, '15L', 1.03809, 2, 'Xp', 1.03809, 7000.0),
                      (2, '15L', 1.03809, 2, 'Yp', 1.03809, 3000.0)],
                 id='named_whole_cancelled_and_restated'),
    pytest.param(20, [(2, '2S', 1.03539, 2, 'Xp', 1.03539, -7000.0),
                      (2, '2S', 1.03539, 2, 'Yp', 1.03539, -3000.0)],
                 id='unnamed_whole_before_the_entry_order_close_falls'),
    pytest.param(85, [(2, '13L', 1.04988, 2, 'Xp', 1.04988, 4000.0),
                      (2, '13L', 1.04988, 2, 'Yp', 1.04988, 5000.0),
                      (2, '13L', 1.04988, 2, 'Zp', 1.04988, 1000.0)],
                 id='unnamed_part_before_the_entry_order_close_falls'),
    pytest.param(33, [(2, '15S', 1.02452, 2, 'Yp', 1.02452, -3000.0),
                      (2, '15S', 1.02452, 2, 'Xp', 1.02452, -7000.0)],
                 id='named_whole_cancelled_and_restated_close_falls'),
])
def __test_nearer_limit_fills_first__(runner, csv_reader, cycle, expected):
    """Of limits the price is already beyond, the one nearer the market fills first.

    The limits lie at the same distance from the closes of two different bars. Where the close moved
    in favour of the entry, the limit stated on the second bar is the nearer one; where it moved
    against the entry (``close_falls``, for a short entry a rise), the limit stated on the first bar.
    The order changes, the quantities do not.
    """
    assert __test_helper_run(runner, csv_reader, cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(110, [(2, '2L', 1.02952, 2, 'Yp', 1.02952, 3000.0),
                       (2, '2L', 1.02952, 2, 'Xp', 1.02952, 7000.0)],
                 id='unnamed_whole_before_the_entry_order'),
    pytest.param(481, [(2, '13L', 1.13387, 2, 'Yp', 1.13387, 5000.0),
                       (2, '13L', 1.13387, 2, 'Xp', 1.13387, 4000.0),
                       (2, '13L', 1.13387, 2, 'Zp', 1.13387, 1000.0)],
                 id='unnamed_part_before_the_entry_order'),
    pytest.param(897, [(2, '15S', 1.1748, 2, 'Yp', 1.1748, -3000.0),
                       (2, '15S', 1.1748, 2, 'Xp', 1.1748, -7000.0)],
                 id='named_whole_cancelled_and_restated'),
])
def __test_equal_limits_of_two_bars__(runner, csv_reader, cycle, expected):
    """At equal limits of two bars the exit naming the entry fills first, then the older one.

    The two bars close at the same price, so the limits are equal. ``Y``, which names the entry, fills
    before the unnamed ``X`` that was stated a bar earlier, and ``X`` before the unnamed ``Z`` stated
    after it. In the last case both name the entry, and ``X`` was cancelled and stated again: ``Y``,
    now the older of the two, fills first.
    """
    assert __test_helper_run(runner, csv_reader, cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(14, [(2, '14L', 1.03877, 2, 'Xp', 1.03877, 4000.0),
                      (2, '14L', 1.03877, 2, 'Yp', 1.03877, 6000.0)], id='both_name_the_entry'),
])
def __test_restated_exits_keep_their_order__(runner, csv_reader, cycle, expected):
    """Exits restated in the other order still fill in the order of their first calls.

    Both name the entry. ``X`` of 4000 is stated before ``Y``, which has no quantity; on the next bar,
    with the entry order replaced, ``Y`` is restated before ``X``. ``X`` still fills first and with its
    4000.
    """
    assert __test_helper_run(runner, csv_reader, cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(4, [(2, '4L', 1.02563, 7, 'end', 1.02647, 10000.0)],
                 id='unnamed_limit_moved_behind_the_market'),
    pytest.param(6, [(2, '6L', 1.02696, 4, 'Yp', 1.02717, 8000.0),
                     (2, '6L', 1.02696, 7, 'end', 1.02779, 2000.0)], id='named_part_grows'),
    pytest.param(9, [(2, '9L', 1.03009, 3, 'red', 1.03029, 3000.0),
                     (2, '9L', 1.03009, 7, 'end', 1.0305, 7000.0)], id='market_order_cuts_the_entry'),
    pytest.param(10, [(2, '10L', 1.03026, 7, 'end', 1.03154, 10000.0)], id='named_exit_restated'),
    pytest.param(11, [(2, '11L', 1.03087, 5, 'Yp', 1.03201, 10000.0)], id='unnamed_exit_restated'),
    pytest.param(12, [(2, '12L', 1.03349, 3, 'Xp', 1.04134, 4000.0),
                      (2, '12L', 1.03349, 7, 'end', 1.04355, 6000.0)], id='named_exit_cancelled'),
    pytest.param(5, [(2, '5L', 1.02676, 4, 'Xp', 1.02727, 7000.0),
                     (2, '5L', 1.02676, 7, 'end', 1.02715, 3000.0)], id='unnamed_part_grows'),
])
def __test_named_exit_holds_its_quantity_first__(runner, csv_reader, cycle, expected):
    """An exit naming the entry holds its quantity ahead of an earlier exit naming none.

    The unnamed ``X`` of 4000 is stated first and gets nothing while the named ``Y`` covers the whole
    entry: not when its limit moves behind the market, not after a market order cut the entry, not
    after either exit is restated. It gets its 4000 when ``Y`` is cancelled. A named exit of 3000
    restated with 8000 closes 8000; an unnamed one restated with 8000 closes the 7000 that a named
    exit of 3000 leaves.
    """
    assert __test_helper_run(runner, csv_reader, cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(7, [(1, '7L', 1.02962, 4, 'Xp', 1.0294, 4000.0),
                     (1, '7L', 1.02962, 7, 'end', 1.02959, 6000.0),
                     (3, '7Lb', 1.02837, 7, 'end', 1.02959, 5000.0)], id='with_an_add'),
])
def __test_unnamed_part_stated_first_on_an_open_position__(runner, csv_reader, cycle, expected):
    """On an open position an unnamed exit stated first keeps its 4000 beside a named exit.

    ``Y`` names the entry and has no quantity, but was stated after ``X``. With a resting entry order the
    same two calls leave ``X`` nothing. Of an entry added under the id ``Y`` names, ``X`` closes nothing.
    """
    assert __test_helper_run(runner, csv_reader, cycle) == expected


@pytest.mark.parametrize('cycle, expected', [
    pytest.param(8, [(1, '8L', 1.02909, 6, 'Yp', 1.03034, 3000.0),
                     (1, '8L', 1.02909, 7, 'end', 1.03021, 7000.0),
                     (3, '8Lb', 1.02751, 7, 'end', 1.03021, 5000.0)], id='add_under_the_same_id'),
    pytest.param(35, [(1, '17S', 1.02138, 3, 'Yp', 1.02153, -3000.0),
                      (1, '17S', 1.02138, 7, 'end', 1.02238, -7000.0),
                      (3, '17Sb', 1.0217, 7, 'end', 1.02238, -5000.0)], id='exit_of_everything_restated'),
    pytest.param(34, [(1, '16S', 1.02401, 5, 'Xp', 1.02382, -10000.0),
                      (3, '16Sb', 1.02447, 5, 'Xp', 1.02382, -2000.0),
                      (3, '16Sb', 1.02447, 7, 'end', 1.02278, -3000.0)], id='add_under_another_id'),
    pytest.param(26, [(1, '8S', 1.02991, 3, 'Yp', 1.03035, -3000.0),
                      (1, '8S', 1.02991, 7, 'end', 1.03002, -7000.0),
                      (3, '8Sb', 1.03133, 7, 'end', 1.03002, -5000.0)], id='add_after_the_level_was_reached'),
])
def __test_named_part_beside_an_exit_of_everything__(runner, csv_reader, cycle, expected):
    """An exit naming an added entry holds its 3000 of it before an earlier exit of everything.

    On an open entry of 10000 ``X`` is stated first, without a quantity and out of reach, and leaves
    ``Y`` nothing: where the level of ``Y`` is reached before the add, nothing fills. Of 5000 added under
    the id ``Y`` names it holds 3000, and what it closes comes off the oldest entry. When the add has
    another id, which ``Y`` names while it is out of reach, ``X`` closes the first entry and only 2000
    of the 5000.
    """
    assert __test_helper_run(runner, csv_reader, cycle) == expected

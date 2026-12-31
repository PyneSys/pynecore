"""Sorting and searching an array of objects by one of their fields (``sort_field``).

Deliberately not a ``@pyne`` module: the locally defined UDT must not be run through the
Pyne AST transform.

Measured on TradingView (BINANCE:BTCUSDT 1D) with the elements
``(v=3.0, i=30, s="c")``, ``(v=1.0, i=10, s="a")`` and ``(v=na, i=20, s="b")``:

* ``sort(a, order.ascending, sort_field="v")``  -> 10, 30, 20
* ``sort(a, order.descending, sort_field="v")`` -> 20, 30, 10

so the field decides the order while the whole element moves, and na lands where
the field's own type puts it -- last for a number, first for a string. The field
is also the third POSITIONAL parameter: ``array.sort(a, order.ascending, "v")``
compiles and sorts the same way.

The other expected values are measured on CAPITALCOM:EURUSD 1D (2026-12-31).
"""
from math import nan

import pytest

from pynecore.core.pine_udt import udt
from pynecore.errorcodes import IndexOutOfRangeError, NaObjectFieldError
from pynecore.lib import array, order
from pynecore.types.na import NA


@udt
class _Reading:
    v: float = 0.0
    i: int = 0
    s: str = ""


def __test_helper_readings() -> list[_Reading]:
    return [_Reading(3.0, 30, "c"), _Reading(1.0, 10, "a"), _Reading(nan, 20, "b")]


def __test_sort_field_orders_by_the_field_and_moves_the_element__():
    """The numeric field puts na last ascending and first descending."""
    ascending = __test_helper_readings()
    array.sort(ascending, order.ascending, sort_field="v")
    assert [element.i for element in ascending] == [10, 30, 20]

    descending = __test_helper_readings()
    array.sort(descending, order.descending, sort_field="v")
    assert [element.i for element in descending] == [20, 30, 10]

    positional = __test_helper_readings()
    array.sort(positional, order.ascending, "v")
    assert [element.i for element in positional] == [10, 30, 20]


def __test_sort_field_reads_the_na_rule_off_the_field_type__():
    """A string field sorts na to the FRONT, the opposite end from a numeric one."""
    readings = [_Reading(0.0, 30, "c"), _Reading(0.0, 20, NA(str)), _Reading(0.0, 10, "a")]
    assert array.sort_indices(readings, order.ascending, sort_field="s") == [1, 2, 0]

    array.sort(readings, order.ascending, sort_field="s")
    assert [element.i for element in readings] == [20, 10, 30]


def __test_sort_without_a_field_is_unchanged__():
    """The element itself stays the key when no field is named."""
    values = [30.0, 20.0, 10.0, nan]
    array.sort(values)
    assert values[:3] == [10.0, 20.0, 30.0]
    assert values[3] != values[3]

    assert array.sort_indices([nan, nan, 5.0, 1.0]) == [3, 2, 0, 1]


def __test_helper_ties() -> list[_Reading]:
    """Two equal numbers, two na numbers, two equal strings and one na string."""
    return [_Reading(3.0, 30, "c"), _Reading(1.0, 11, "a"), _Reading(nan, 21, "b"),
            _Reading(1.0, 10, "d"), _Reading(2.0, 20, NA(str)), _Reading(nan, 22, "a")]


@pytest.mark.parametrize("sort_field, ascending, descending", [
    pytest.param(None, [1, 3, 4, 0, 2, 5], [2, 5, 0, 4, 1, 3], id="default_is_first_field"),
    pytest.param("v", [1, 3, 4, 0, 2, 5], [2, 5, 0, 4, 1, 3], id="number_by_name"),
    pytest.param(0, [1, 3, 4, 0, 2, 5], [2, 5, 0, 4, 1, 3], id="number_by_position"),
    pytest.param(1.0, [3, 1, 4, 2, 5, 0], [0, 5, 2, 4, 1, 3], id="position_as_runtime_int"),
    pytest.param("s", [4, 1, 5, 2, 0, 3], [3, 0, 2, 1, 5, 4], id="string_by_name"),
    pytest.param(2, [4, 1, 5, 2, 0, 3], [3, 0, 2, 1, 5, 4], id="string_by_position"),
])
def __test_equal_objects_keep_their_order_both_ways__(sort_field, ascending, descending):
    """Objects equal in the field stay in their original order, descending too."""
    for direction, expected in ((order.ascending, ascending), (order.descending, descending)):
        readings = __test_helper_ties()
        assert array.sort_indices(readings, direction, sort_field) == expected
        array.sort(readings, direction, sort_field)
        assert [element.i for element in readings] \
            == [__test_helper_ties()[position].i for position in expected]


def __test_equal_numbers_swap_descending__():
    """Plain values are the ascending result reversed, unlike objects."""
    assert array.sort_indices([3.0, 1.0, nan, 1.0, 2.0, nan], order.descending) \
        == [5, 2, 0, 4, 3, 1]
    assert array.sort_indices(["c", "a", "b", "d", NA(str), "a", NA(str)], order.descending) \
        == [3, 0, 2, 5, 1, 6, 4]


def __test_helper_search(elements, val, *sort_field) -> tuple:
    return (array.binary_search(elements, val, *sort_field),
            array.binary_search_leftmost(elements, val, *sort_field),
            array.binary_search_rightmost(elements, val, *sort_field))


_SORTED = [_Reading(10.0, 5, "a"), _Reading(20.0, 6, "b"), _Reading(20.0, 7, "b"),
           _Reading(20.0, 8, "b"), _Reading(30.0, 9, "d"), _Reading(40.0, 10, "e")]
_INDICES = [(-1, 0, 0), (0, 0, 0), (-1, 0, 1), (2, 1, 3), (-1, 3, 4), (4, 4, 4), (5, 5, 5),
            (-1, 5, 6)]


def __test_binary_search_reads_the_field__():
    """The three binary searches compare the value with the named, numbered or first field."""
    for val, expected in zip([5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 45.0, nan],
                             [*_INDICES, (-1, 5, 6)], strict=True):
        assert __test_helper_search(_SORTED, val) == expected, val
        assert __test_helper_search(_SORTED, val, "v") == expected, val
    for val, expected in zip(["A", "a", "aa", "b", "c", "d", "e", "f", NA(str)],
                             [*_INDICES, (-1, 0, 0)], strict=True):
        assert __test_helper_search(_SORTED, val, "s") == expected, val
    assert __test_helper_search(_SORTED, 7, 1) == (2, 2, 2)


def __test_binary_search_orders_na_fields__():
    """An na field is the largest number and the smallest string, and it can be searched for."""
    readings = [_Reading(10.0, 5, NA(str)), _Reading(20.0, 6, NA(str)), _Reading(30.0, 7, "b"),
                _Reading(nan, 8, "c"), _Reading(nan, 9, "d")]
    for val, expected in zip([5.0, 20.0, 25.0, 30.0, 35.0, nan],
                             [(-1, 0, 0), (1, 1, 1), (-1, 1, 2), (2, 2, 2), (-1, 2, 3), (3, 3, 4)],
                             strict=True):
        assert __test_helper_search(readings, val, "v") == expected, val
    for val, expected in zip(["a", "b", "bb", "d", "e", NA(str)],
                             [(-1, 1, 2), (2, 2, 2), (-1, 2, 3), (4, 4, 4), (-1, 4, 5), (0, 0, 1)],
                             strict=True):
        assert __test_helper_search(readings, val, "s") == expected, val

    all_na = [_Reading(nan, 0, NA(str)) for _ in range(3)]
    assert __test_helper_search(all_na, nan, "v") == (1, 0, 2)
    assert __test_helper_search(all_na, NA(str), "s") == (1, 0, 2)
    assert __test_helper_search(all_na, "a", "s") == (-1, 2, 3)
    assert __test_helper_search([], 1.0, "v") == (-1, 0, 0)


@pytest.mark.parametrize("missing", [
    pytest.param(NA(_Reading), id="typed_na"),
    pytest.param(NA(None), id="typeless_na"),
    pytest.param(nan, id="untyped_literal"),
])
def __test_na_object_stops_the_script__(missing):
    """A collection holding an na object can neither be sorted nor searched."""
    readings = [_Reading(1.0, 1, "a"), missing, _Reading(3.0, 3, "c")]
    with pytest.raises(NaObjectFieldError):
        array.sort(readings, order.ascending, "v")
    with pytest.raises(NaObjectFieldError):
        array.sort_indices(readings)
    with pytest.raises(NaObjectFieldError):
        array.binary_search(readings, 3.0, "v")


def __test_field_position_outside_the_type_is_an_error__():
    """A position the type has no field at stops the script, negative ones included."""
    for position in (-1, 3):
        with pytest.raises(IndexOutOfRangeError):
            array.sort(__test_helper_readings(), order.ascending, position)

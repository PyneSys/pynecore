"""Matrix row order after ``matrix.sort``: na, equal values and object fields.

Deliberately not a ``@pyne`` module: the locally defined UDT must not be run through the
Pyne AST transform.

The expected values are measured on TradingView (CAPITALCOM:EURUSD 1D, 2026-12-31). Every
row carries its own number, so rows with equal sort values can be told apart.
"""
from math import nan

import pytest

from pynecore.core.pine_udt import udt
from pynecore.errorcodes import NaObjectFieldError
from pynecore.lib import array, matrix, order
from pynecore.types.na import NA


@udt
class _Cell:
    v: float = 0.0
    i: int = 0
    s: str = ""


_NUMBERS = [3.0, 1.0, nan, 1.0, 2.0, nan]
_STRINGS = ["c", "a", "b", "d", NA(str), "a"]
_IDS = [30, 11, 21, 10, 20, 22]


def __test_helper_matrix(rows):
    """Build a matrix from rows through the library."""
    result = matrix.new(0, 0, rows[0][0])
    for row in rows:
        matrix.add_row(result, matrix.rows(result), array.from_items(*row))
    return result


@pytest.mark.parametrize("values, ascending, descending", [
    pytest.param(_NUMBERS, [11, 10, 20, 30, 21, 22], [22, 21, 30, 20, 10, 11], id="numbers"),
    pytest.param(_STRINGS, [20, 11, 22, 21, 30, 10], [10, 30, 21, 22, 11, 20], id="strings"),
])
def __test_plain_rows_reverse_descending__(values, ascending, descending):
    """Rows of plain values sort na like arrays do, and descending is ascending reversed."""
    for direction, expected in ((order.ascending, ascending), (order.descending, descending)):
        rows = __test_helper_matrix(list(zip(values, _IDS)))
        matrix.sort(rows, 0, direction)
        assert [row[1] for row in rows] == expected


@pytest.mark.parametrize("args, expected", [
    pytest.param((), [11, 10, 20, 30, 21, 22], id="default_is_first_field"),
    pytest.param((0, order.descending), [21, 22, 30, 20, 11, 10], id="default_descending"),
    pytest.param((1, order.ascending, "v"), [30, 20, 11, 10, 21, 22], id="second_column"),
    pytest.param((1, order.descending, "v"), [21, 22, 11, 10, 20, 30],
                 id="second_column_descending"),
    pytest.param((0, order.ascending, "s"), [20, 11, 22, 21, 30, 10], id="string"),
    pytest.param((0, order.descending, "s"), [10, 30, 21, 11, 22, 20], id="string_descending"),
    pytest.param((0, order.ascending, 1), [10, 11, 20, 21, 22, 30], id="position"),
])
def __test_object_rows_sort_by_the_field__(args, expected):
    """Rows of objects sort by the field of the column's object, equal ones in their order."""
    rows = __test_helper_matrix([(_Cell(v, i, s), _Cell(-v, i, s))
                                 for v, i, s in zip(_NUMBERS, _IDS, _STRINGS)])
    matrix.sort(rows, *args)
    assert [row[0].i for row in rows] == expected


def __test_only_the_sorted_column_must_hold_objects__():
    """An na object stops the script in the sorted column and is ignored in another one."""
    rows = matrix.new(2, 2, NA(_Cell))
    matrix.set(rows, 0, 0, _Cell(2.0, 2))
    matrix.set(rows, 1, 0, _Cell(1.0, 1))
    matrix.sort(rows, 0, order.ascending, "i")
    assert [row[0].i for row in rows] == [1, 2]

    matrix.set(rows, 0, 1, _Cell(1.0, 1))
    with pytest.raises(NaObjectFieldError):
        matrix.sort(rows, 1, order.ascending, "i")

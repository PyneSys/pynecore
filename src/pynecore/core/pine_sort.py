"""
Pine's sort order, shared by the sorting and searching builtins of ``array`` and ``matrix``.

Python's own comparison cannot express it: every comparison against na is False, so a
single na element leaves its neighbours in their original order. In Pine na is the largest
number and the smallest string.

A collection of user-defined objects is ordered by one of its fields. The field is named by
``sort_field``, its name or its position in the type, and is the first one by default.
"""
from collections.abc import Sequence
from typing import Any

from ..errorcodes import IndexOutOfRangeError, NaObjectFieldError

__all__ = ['search_operands', 'sorted_positions']


def _key_field(function: str, elements: Sequence[Any], sort_field: int | str | None) -> str | None:
    """
    Name the field the elements are compared by.

    :param function: The builtin's Pine name, for the error message
    :param elements: The elements to order
    :param sort_field: The field's name or position, None for the default
    :return: The field's name, or None when the elements themselves are compared
    :raises IndexOutOfRangeError: If the type has no field at the given position
    """
    if isinstance(sort_field, str):
        return sort_field
    for element in elements:
        if not (element == element):  # every comparison with an `NA` is False
            continue
        if sort_field is None:
            if not getattr(type(element), '__pyne_object__', False):
                return None
            sort_field = 0
        names = type(element).__match_args__
        index = int(sort_field)
        if not 0 <= index < len(names):
            raise IndexOutOfRangeError(function=function, index=index, size=len(names))
        return names[index]
    return None


def _field_value(element: Any, field: str) -> Any:
    """
    Read the compared field of an object.

    :param element: The object; an na one may be of any type, a float nan included
    :param field: The field's name
    :return: The field's value
    :raises NaObjectFieldError: If the object is na
    """
    if not (element == element):  # every comparison with an `NA` is False
        raise NaObjectFieldError(name=field)
    return getattr(element, field)


def sorted_positions(function: str, elements: Sequence[Any], descending: bool,
                     sort_field: int | str | None = None) -> list[int]:
    """
    Order the positions of the elements the way Pine sorts them.

    :param function: The builtin's Pine name, for the error message
    :param elements: The elements to order
    :param descending: True for descending order
    :param sort_field: Name or position of the object field to sort by
    :return: The positions of the elements in their sorted order
    :raises NaObjectFieldError: If a collection of objects holds an na object
    """
    # Measured on TradingView:
    #   sort([30, 20, 10, na])             -> 10, 20, 30, na
    #   sort([30, 20, 10, na], descending) -> na, 30, 20, 10
    #   sort(["b", "a", na])               -> na, "a", "b"
    field = _key_field(function, elements, sort_field)
    keys = elements if field is None else [_field_value(element, field) for element in elements]
    non_na: list[int] = []
    nas: list[int] = []
    for position, key in enumerate(keys):
        (non_na if key == key else nas).append(position)
    na_first = bool(non_na) and isinstance(keys[non_na[0]], str)

    if field is None:
        # Equal numbers and strings keep their order ascending and swap it descending:
        # sort_indices([3, 1, na, 1, 2, na]) is 1, 3, 4, 0, 2, 5 and 5, 2, 0, 4, 3, 1
        non_na.sort(key=keys.__getitem__)
        positions = nas + non_na if na_first else non_na + nas
        if descending:
            positions.reverse()
        return positions

    # Equal objects keep their order in both directions: the same values as a field
    # give 1, 3, 4, 0, 2, 5 and 2, 5, 0, 4, 1, 3
    non_na.sort(key=keys.__getitem__, reverse=descending)
    return nas + non_na if na_first is not descending else non_na + nas


class _SearchKeys:
    """
    The elements of a sorted collection as keys that also order na.

    A key is computed when the search reads it, so a search stays logarithmic.
    """
    __slots__ = ('elements', 'field', 'na_key')

    def __init__(self, elements: Sequence[Any], field: str | None):
        self.elements = elements
        self.field = field
        self.na_key: tuple[int, int] = (1, 0)

    def __len__(self) -> int:
        return len(self.elements)

    def value(self, index: int) -> Any:
        """
        Read the compared value of an element.

        :param index: The element's position
        :return: The element, or its key field
        :raises NaObjectFieldError: If the element is an na object
        """
        element = self.elements[index]
        return element if self.field is None else _field_value(element, self.field)

    def key(self, value: Any) -> tuple[int, Any]:
        """
        Turn a value into its sort key.

        :param value: The value, possibly na
        :return: A key that compares the way Pine orders the values
        """
        return (0, value) if value == value else self.na_key

    def __getitem__(self, index: int) -> tuple[int, Any]:
        return self.key(self.value(index))


def search_operands(function: str, elements: Sequence[Any], val: Any,
                    sort_field: int | str | None = None) -> tuple[Any, Any]:
    """
    Prepare a binary search: what to search in, and what to search for.

    :param function: The builtin's Pine name, for the error message
    :param elements: The elements, sorted in ascending order
    :param val: The value to search for
    :param sort_field: Name or position of the object field the elements are sorted by
    :return: The sequence and the value, comparable with each other
    """
    size = len(elements)
    if not size:
        return elements, val
    field = _key_field(function, elements, sort_field)
    if (field is None and val == val and elements[0] == elements[0]
            and elements[size - 1] == elements[size - 1]):
        return elements, val
    keys = _SearchKeys(elements, field)
    # na strings are at the front, so the last element tells the type unless all are na
    if isinstance(val, str) or isinstance(keys.value(size - 1), str):
        keys.na_key = (-1, 0)
    return keys, keys.key(val)

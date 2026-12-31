<!--
---
weight: 425
title: "array"
description: "Create and manipulate typed arrays in PyneCore with the array namespace. Find functions for updating elements, searching collections and calculating statistics."
icon: "view_list"
date: "2026-03-28"
lastmod: "2026-12-31"
draft: false
toc: true
categories: ["Reference"]
tags: ["array"]
---
-->

# array

The `array` namespace provides dynamic array manipulation and statistical operations. Arrays are Python lists that can store values of a specific type. Use array functions to create, modify, search, and analyze collections of data.

## Quick Example

```python
from pynecore.lib import (
    close, array, script
)

@script.indicator(title="Array Statistics", overlay=False)
def main():
    # Create and populate an array of closes
    closes: list[float] = array.new_float()
    array.push(closes, close)
    
    if array.size(closes) > 20:
        avg: float = array.avg(closes)
        max_val: float = array.max(closes)
        min_val: float = array.min(closes)
```

## Functions

### Creation

#### `new_bool(size, initial_value)`
Creates a new boolean array.

| Parameter | Type | Description |
|-----------|------|-------------|
| size | int | Initial size, default 0 |
| initial_value | bool | Initial value for all elements, default na |
| **Returns** | list[bool] | New boolean array |

#### `new_int(size, initial_value)`
Creates a new integer array.

| Parameter | Type | Description |
|-----------|------|-------------|
| size | int | Initial size, default 0 |
| initial_value | int | Initial value for all elements, default na |
| **Returns** | list[int] | New integer array |

#### `new_float(size, initial_value)`
Creates a new float array.

| Parameter | Type | Description |
|-----------|------|-------------|
| size | int | Initial size, default 0 |
| initial_value | float | Initial value for all elements, default na |
| **Returns** | list[float] | New float array |

#### `new_string(size, initial_value)`
Creates a new string array.

| Parameter | Type | Description |
|-----------|------|-------------|
| size | int | Initial size, default 0 |
| initial_value | str | Initial value for all elements, default na |
| **Returns** | list[str] | New string array |

#### `new_color(size, initial_value)`
Creates a new color array.

| Parameter | Type | Description |
|-----------|------|-------------|
| size | int | Initial size, default 0 |
| initial_value | color | Initial value for all elements, default na |
| **Returns** | list[color] | New color array |

#### `new_label(size, initial_value)`
Creates a new label array.

| Parameter | Type | Description |
|-----------|------|-------------|
| size | int | Initial size, default 0 |
| initial_value | label | Initial value for all elements, default na |
| **Returns** | list[label] | New label array |

#### `new_line(size, initial_value)`
Creates a new line array.

| Parameter | Type | Description |
|-----------|------|-------------|
| size | int | Initial size, default 0 |
| initial_value | line | Initial value for all elements, default na |
| **Returns** | list[line] | New line array |

#### `new_box(size, initial_value)`
Creates a new box array.

| Parameter | Type | Description |
|-----------|------|-------------|
| size | int | Initial size, default 0 |
| initial_value | box | Initial value for all elements, default na |
| **Returns** | list[box] | New box array |

#### `new_linefill(size, initial_value)`
Creates a new linefill array.

| Parameter | Type | Description |
|-----------|------|-------------|
| size | int | Initial size, default 0 |
| initial_value | linefill | Initial value for all elements, default na |
| **Returns** | list[linefill] | New linefill array |

#### `new_table(size, initial_value)`
Creates a new table array.

| Parameter | Type | Description |
|-----------|------|-------------|
| size | int | Initial size, default 0 |
| initial_value | table | Initial value for all elements, default na |
| **Returns** | list[table] | New table array |

#### `from_items(*items)`
Creates an array from the specified elements. (In Pine Script this is `array.from()`, but `from` is a reserved keyword in Python.)

| Parameter | Type | Description |
|-----------|------|-------------|
| *items | any | Elements to include |
| **Returns** | list | Array containing the elements |

Example: `arr: list[int] = array.from_items(1, 2, 3)  # [1, 2, 3]`

### Access

#### `get(id, index)`
Returns the element at the specified index.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| index | int | Index of element; a float is truncated to an integer |
| **Returns** | any | Element at the index, or `na` when `index` is `na` |

Example: `val: float = array.get(my_array, 0)  # first element`

#### `first(id)`
Returns the first element. Throws an error if the array is empty.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| **Returns** | any | First element |

#### `last(id)`
Returns the last element. Throws an error if the array is empty.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| **Returns** | any | Last element |

#### `size(id)`
Returns the number of elements in the array.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| **Returns** | int | Array size |

Example: `len: int = array.size(my_array)  # 10`

### Modification

#### `set(id, index, value)`
Sets the element at the specified index.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| index | int | Index to set; a float is truncated to an integer |
| value | any | New value |

An `na` index is a no-op. A non-`na` index outside the array still raises an error.

#### `push(id, value)`
Appends an element to the end of the array.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| value | any | Element to append |

#### `pop(id)`
Removes and returns the last element.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| **Returns** | any | Removed element |

Example: `last: float = array.pop(my_array)  # removed from array`

#### `shift(id)`
Removes and returns the first element.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| **Returns** | any | Removed element |

Example: `first: float = array.shift(my_array)  # removed from array`

#### `unshift(id, value)`
Inserts an element at the beginning of the array.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| value | any | Element to insert |

#### `insert(id, index, value)`
Inserts an element at the specified index.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| index | int | Index to insert at; a float is truncated to an integer |
| value | any | Element to insert |

An `na` index appends the value to the end of the array.

#### `remove(id, index)`
Removes and returns the element at the specified index.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| index | int | Index to remove; a float is truncated to an integer |
| **Returns** | any | Removed element, or `na` when `index` is `na` |

An `na` index leaves the array unchanged.

Example: `removed: float = array.remove(my_array, 2)  # element at index 2`

#### `clear(id)`
Removes all elements from the array.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |

#### `fill(id, value, index_from, index_to)`
Fills a range of elements with a specified value.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array or slice view |
| value | any | Value to fill with |
| index_from | int | Start index, inclusive (default 0); `na` means 0 |
| index_to | int | End index, exclusive (optional); `na` means the array size |

Bounds are clamped to the existing array, so filling never changes its size.

Example: `array.fill(my_array, 0.0, 5, 10)  # fill indices 5-9 with 0.0`

### Search

#### `includes(id, value)`
Returns true if the value exists in the array.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| value | any | Value to search for |
| **Returns** | bool | True if found, false otherwise |

Example: `found: bool = array.includes(my_array, 42)  # True or False`

#### `indexof(id, value)`
Returns the index of the first occurrence, or -1 if not found.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| value | any | Value to search for |
| **Returns** | int | Index or -1 |

#### `lastindexof(id, value)`
Returns the index of the last occurrence, or -1 if not found.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| value | any | Value to search for |
| **Returns** | int | Index or -1 |

#### `binary_search(id, val, sort_field)`
Binary search in a sorted array. Returns the index or -1 if not found.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Sorted array (ascending) |
| val | any | Value to search for |
| sort_field | int \| str | Field an array of objects is sorted by, see [Arrays of objects](#arrays-of-objects) (optional) |
| **Returns** | int | Index or -1 |

#### `binary_search_leftmost(id, val, sort_field)`
Binary search in a sorted array. Returns the index of the first occurrence of the value. If it is not
found, returns the index of the last element smaller than it, or 0 when every element is greater.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Sorted array (ascending) |
| val | any | Value to search for |
| sort_field | int \| str | Field an array of objects is sorted by, see [Arrays of objects](#arrays-of-objects) (optional) |
| **Returns** | int | Index |

#### `binary_search_rightmost(id, val, sort_field)`
Binary search in a sorted array. Returns the index of the last occurrence of the value. If it is not
found, returns the index of the first element greater than it, which is the array size when every
element is smaller.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Sorted array (ascending) |
| val | any | Value to search for |
| sort_field | int \| str | Field an array of objects is sorted by, see [Arrays of objects](#arrays-of-objects) (optional) |
| **Returns** | int | Index |

### Transformation

#### `copy(id)`
Creates a shallow copy of the array.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| **Returns** | array | Copy of the array |

The array storage is independent, but reference-type elements such as drawings and user-defined
objects remain shared with the original array.

Example: `arr_copy: list[float] = array.copy(my_array)  # independent array storage`

#### `concat(id1, id2)`
Merges the second array into the first and returns the first.

| Parameter | Type | Description |
|-----------|------|-------------|
| id1 | array | First array (modified) |
| id2 | array | Second array |
| **Returns** | array | First array with merged elements |

#### `slice(id, index_from, index_to)`
Creates a view of a slice of the array. Changes made through the view are visible in the original
array and vice versa.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| index_from | int | Start index, inclusive; `na` means 0 |
| index_to | int | End index, exclusive; `na` means the array size |
| **Returns** | array view | View of the selected elements |

The view is writable: `push()`, `insert()`, `unshift()`, `remove()`, `pop()`, `shift()`,
`clear()` and `concat()` on a slice change the original array as well, inside the slice's own
bounds. Pushing to a slice therefore inserts at the slice end, not at the end of the original
array, and `pop()` returns the slice's last element rather than the array's.

A slice is a plain index range over the original array, not a reference to the elements it
held when it was created. Mutating the original array shifts what the view shows instead of
moving the view, and a view whose range reaches past a shrunken array reports only the
elements that still exist — without raising, and without losing its range when the array
grows back.

`index_from` must address an existing element and `index_to` may reach one position past the
last one, so `index_from == index_to` is a legal empty slice but a negative index, an index
past the size, a reversed pair, or any slice of an empty array is an error.

#### `reverse(id)`
Reverses the order of elements in the array.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |

#### `sort(id, order, sort_field)`
Sorts the array in ascending or descending order.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| order | order | Ascending or descending |
| sort_field | int \| str | Field to sort an array of objects by, see [Arrays of objects](#arrays-of-objects) (optional) |

In ascending order, `na` values sort after numeric values and before string values. Descending
order reverses that result. `sort_indices()` follows the same ordering without changing the array.

#### `sort_indices(id, order, sort_field)`
Returns indices that would sort the array without modifying the original.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| order | order | Ascending or descending |
| sort_field | int \| str | Field to sort an array of objects by, see [Arrays of objects](#arrays-of-objects) (optional) |
| **Returns** | list[int] | Indices in sorted order |

#### Arrays of objects
`sort()`, `sort_indices()` and the three `binary_search` functions also work on arrays of
user-defined objects. They compare one field of the objects, which must be an `int`, `float` or
`str`:

- `sort_field` is the name of the field or its position in the type, counted from 0. Without it the
  first field is used.
- For a search, `val` is the value of that field, and the array must already be sorted by it.
- Objects with equal field values keep their original order, in descending order too.
- An array that holds an `na` object stops the script with an error. An `na` field value is fine:
  it sorts like an `na` element.

```python
@udt
class Level:
    price: float = na_float
    touches: int = 0

levels: list[Level] = array.from_items(Level(101.5, 3), Level(99.0, 7), Level(100.2, 1))
array.sort(levels, order.descending, "touches")  # 99.0, 101.5, 100.2
array.sort(levels)                               # by price: 99.0, 100.2, 101.5
index: int = array.binary_search(levels, 100.2)  # 1
```

#### `join(id, separator)`
Concatenates all elements into a single string with separator.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array |
| separator | str | Separator string |
| **Returns** | str | Joined string |

Example: `result: str = array.join(my_array, ",")  # "1,2,3"`

### Statistics

#### `sum(id)`
Returns the sum of all elements.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array of numbers |
| **Returns** | float | Sum |

Example: `total: float = array.sum(my_array)  # 15.0`

#### `avg(id)`
Returns the average (mean) of all elements.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array of numbers |
| **Returns** | float | Average |

Example: `average: float = array.avg(my_array)  # 5.0`

#### `min(id, nth)`
Returns the smallest element or the element at the specified zero-based rank.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array of numbers |
| nth | int | Rank to return (default 0); `na` means 0 and a float is truncated |
| **Returns** | number | Nth-smallest non-`na` value, or `na` when unavailable |

Example: `smallest: float = array.min(my_array)  # 1.0`

#### `max(id, nth)`
Returns the largest element or the element at the specified zero-based rank.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array of numbers |
| nth | int | Rank to return (default 0); `na` means 0 and a float is truncated |
| **Returns** | number | Nth-largest non-`na` value, or `na` when unavailable |

Example: `largest: float = array.max(my_array)  # 10.0`

#### `median(id)`
Returns the median of all elements.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array of numbers |
| **Returns** | float | Median value |

#### `mode(id)`
Returns the most frequently occurring value (or smallest if tied).

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array of numbers |
| **Returns** | number | Most frequent value |

#### `stdev(id)`
Returns the standard deviation of all elements.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array of numbers |
| **Returns** | float | Standard deviation |

#### `variance(id)`
Returns the variance of all elements.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array of numbers |
| **Returns** | float | Variance |

#### `covariance(id1, id2, biased)`
Returns the covariance between two arrays.

| Parameter | Type | Description |
|-----------|------|-------------|
| id1 | array | First array of numbers |
| id2 | array | Second array of numbers |
| biased | bool | If true, use biased covariance (default) |
| **Returns** | float | Covariance |

#### `range(id)`
Returns the difference between the maximum and minimum values.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array of numbers |
| **Returns** | number | Range |

Example: `r: float = array.range(my_array)  # max - min`

#### `abs(id)`
Returns an array of absolute values of each element.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array of numbers |
| **Returns** | array | Array of absolute values |

Example: `positives: list[float] = array.abs(my_array)  # all positive`

#### `standardize(id)`
Returns an array of standardized (z-score) values. `na` elements are excluded from the mean and
population standard deviation and remain `na` in the result. Integer and float arrays use the same
calculation. When all numeric elements are equal, each numeric result is `1.0`.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array of numbers |
| **Returns** | list[float] | Standardized array |

#### `percentile_linear_interpolation(id, percentage)`
Returns the value at the specified percentile using linear interpolation.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array of numbers |
| percentage | float | Percentage (0-100); `na` produces `na` |
| **Returns** | float | Value at the percentile, or `na` for an empty array |

#### `percentile_nearest_rank(id, percentage)`
Returns the value at the specified percentile using the nearest-rank method.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array of numbers |
| percentage | float | Percentage (0-100); `na` is treated as 0 |
| **Returns** | float | Value at the percentile, or `na` for an empty array |

#### `percentrank(id, index)`
Returns the percentile rank of the element at the specified index.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array of numbers |
| index | int | Element index; `na` is treated as 0 and a float is truncated |
| **Returns** | float | Percentile rank, or `na` for arrays shorter than two elements |

### Logic

#### `every(id)`
Returns true if all elements are truthy, false otherwise.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array of booleans |
| **Returns** | bool | True if all elements are true |

#### `some(id)`
Returns true if at least one element is truthy, false otherwise.

| Parameter | Type | Description |
|-----------|------|-------------|
| id | array | Input array of booleans |
| **Returns** | bool | True if any element is true |

## Compatibility Notes

The following Pine Script array functions are not available in PyneCore:

- `array.from` — Use `array.from_items()` instead (in PyneCore, `from` is a reserved keyword)
- `array.new<type>` — Use specific type constructors like `array.new_float()`

All other array functions are fully implemented.

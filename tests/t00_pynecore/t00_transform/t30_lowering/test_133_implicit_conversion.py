"""
Implicit conversions: ints into float containers, numbers into bools, typeless na

The type pass marks every int that goes into a float-element container, every number that
goes into a lib bool parameter and every typeless na that goes where a string goes, and
ImplicitConversion converts them there; a container argument of an overload group pins its
element type.
"""
import ast
import sys
import types
from typing import cast

import pytest

from pynecore.transformers.implicit_conversion import ImplicitConversionTransformer
from pynecore.transformers.pine_type_infer import infer_module
from pynecore.transformers.pine_type_rules import (
    get_pin, get_ty, get_varying, get_vector, get_widen, get_widen_site, get_widens,
)

__test_helper_PRELUDE = '''from pynecore import lib
from pynecore.types import Matrix
'''

#: The prelude with a user type and a lib class in scope, the way a compiled
#: script binds them: a ``@udt`` at module level, ``Line`` imported from the types
__test_helper_UDT_PRELUDE = __test_helper_PRELUDE + '''from pynecore.core.pine_udt import udt
from pynecore.types import Line


@udt
class Pivot:
    price: float = 0.0
    idx: int = 0
    tag: str = ""


@udt
class Holder:
    top: Pivot = lib.na(Pivot)
'''


def __test_helper_widen(body: str, prelude: str = __test_helper_PRELUDE
                        ) -> tuple[str, list[tuple[str, tuple[str, ...]]]]:
    """Infer and widen ``main``'s body; return the emitted body and the diagnostics' codes."""
    source = prelude + 'def main():\n' + ''.join(
        f'    {line}\n' for line in body.strip().splitlines())
    tree = ast.parse(source)
    table = infer_module(tree, 'test')
    tree = cast(ast.Module, ImplicitConversionTransformer().visit(tree))
    emitted: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == 'main':
            emitted = [ast.unparse(stmt) for stmt in node.body]
    return '\n'.join(emitted), [(d.code, d.args) for d in table.diags]


@pytest.mark.parametrize("body,expected", [
    # array.from: an int next to a float goes in as a float; an all-int array stays int
    pytest.param('a = lib.array.from_items(1, 2.0)', 'a = lib.array.from_items(1.0, 2.0)',
                 id='mixed_from_items'),
    pytest.param('a = lib.array.from_items(1, 2)', 'a = lib.array.from_items(1, 2)',
                 id='all_int_from_items'),
    # one element put into a float container: a literal becomes a float literal, any
    # other int value is cast
    pytest.param(
        'a: list[float] = lib.array.new_float(0)\nlib.array.push(a, 2)', 'lib.array.push(a, 2.0)',
        id='array_push_literal'),
    pytest.param(
        'a: list[float] = lib.array.new_float(0)\nn = lib.bar_index\nlib.array.set(a, 0, n)',
        'lib.array.set(a, 0, float(n))', id='array_set_int_variable'),
    pytest.param(
        'm: dict[str, float] = lib.map.new()\nlib.map.put(m, "k", 1)', "lib.map.put(m, 'k', 1.0)",
        id='map_put_literal'),
    pytest.param('m: Matrix[float] = lib.matrix.new(1, 1, 0.0)\nlib.matrix.set(m, 0, 0, 5)',
                 'lib.matrix.set(m, 0, 0, 5.0)', id='matrix_set_literal'),
    # the same puts into an int container convert nothing
    pytest.param(
        'a: list[int] = lib.array.new_int(0)\nlib.array.push(a, 2)', 'lib.array.push(a, 2)',
        id='int_array_push'),
    # elements copied in from an int container are converted as a copy
    pytest.param('a: list[float] = lib.array.new_float(0)\nb = lib.array.from_items(5, 6)\n'
                 'lib.array.concat(a, b)', 'lib.array.concat(a, safe_convert.safe_float_items(b))',
                 id='array_concat_int_array'),
    pytest.param(
        'm: Matrix[float] = lib.matrix.new(1, 1, 0.0)\nlib.matrix.add_row(m, 1, '
        'lib.array.from_items(8))', 'lib.matrix.add_row(m, 1, safe_convert.safe_float_items('
                                    'lib.array.from_items(8)))', id='matrix_add_row_int_array'),
    pytest.param(
        'm: Matrix[float] = lib.matrix.new(1, 1, 0.0)\nk = lib.matrix.new(1, 1, 3)\n'
        'lib.matrix.concat(m, k)', 'lib.matrix.concat(m, safe_convert.safe_float_matrix(k))',
        id='matrix_concat_int_matrix'),
])
def __test_ints_into_float_containers_are_converted__(body, expected):
    """An int put into a float container goes in as a float; an int container keeps ints."""
    emitted, diags = __test_helper_widen(body)
    assert expected in emitted.splitlines()
    assert not diags


@pytest.mark.parametrize("body,expected", [
    # a typeless na where a string goes is the string na, the empty string
    pytest.param('s: str = lib._na_none', "s: str = ''", id='declared_variable'),
    pytest.param('s: str = "q"\ns = lib._na_none', "s = ''", id='later_store'),
    pytest.param(
        'w = "up" if lib.bar_index < 0 else lib._na_none', "w = 'up' if lib.bar_index < 0 else ''",
        id='ternary_arm'),
    pytest.param('a: list[str] = lib.array.new_string()\nlib.array.push(a, lib._na_none)',
                 "lib.array.push(a, '')", id='array_push'),
    pytest.param('m: dict[str, str] = lib.map.new()\nlib.map.put(m, "k", lib._na_none)',
                 "lib.map.put(m, 'k', '')", id='map_put'),
    pytest.param('a = lib.array.from_items("a", lib._na_none)', "a = lib.array.from_items('a', '')",
                 id='from_items_element'),
    pytest.param('def tail(p: str) -> str:\n    return p\nx = tail(lib._na_none)', "x = tail('')",
                 id='parameter'),
    pytest.param('def label() -> str:\n    return lib._na_none', "    return ''",
                 id='declared_return'),
    # one the function holds rather than spells is converted where it is the na
    pytest.param('def label(value=lib._na_none) -> str:\n    return value\nx = label()',
                 "    return safe_convert.implicit_convert(value, 's')",
                 id='held_default_parameter'),
])
def __test_typeless_na_where_a_string_goes_is_empty__(body, expected):
    """A typeless na where a string goes becomes the empty string, the string na."""
    emitted, diags = __test_helper_widen(body)
    assert expected in emitted.splitlines()
    assert not diags


@pytest.mark.parametrize("body,expected", [
    # a typeless na where a float or an int goes is the numeric na
    pytest.param('x: float = lib._na_none', 'x: float = lib._na_float', id='declared_float'),
    pytest.param('x: float = 1.0\nx = lib._na_none', 'x = lib._na_float', id='later_store'),
    pytest.param('i: int = lib._na_none', 'i: int = lib._na_float', id='declared_int'),
    pytest.param('w = 1.5 if lib.bar_index < 0 else lib._na_none',
                 'w = 1.5 if lib.bar_index < 0 else lib._na_float', id='ternary_arm'),
    pytest.param('w = lib.close * 2.0 if lib.bar_index < 0 else lib._na_none * lib.close',
                 'w = lib.close * 2.0 if lib.bar_index < 0 else lib._na_float * lib.close',
                 id='ternary_arm_in_arithmetic'),
    pytest.param('a: list[float] = lib.array.new_float(0)\nlib.array.push(a, lib._na_none)',
                 'lib.array.push(a, lib._na_float)', id='float_array_push'),
    pytest.param('a: list[int] = lib.array.new_int(0)\nlib.array.set(a, 0, lib._na_none)',
                 'lib.array.set(a, 0, lib._na_float)', id='int_array_set'),
    pytest.param('m: dict[str, float] = lib.map.new()\nlib.map.put(m, "k", lib._na_none)',
                 "lib.map.put(m, 'k', lib._na_float)", id='map_put'),
    pytest.param('m: dict[str, float] = lib.map.new()\n'
                 'lib.map.put(m, "k", lib.close if lib.bar_index > 1 else lib._na_none)',
                 "lib.map.put(m, 'k', lib.close if lib.bar_index > 1 else lib._na_float)",
                 id='map_put_ternary_arm'),
    pytest.param(
        'def tail(p: float) -> float:\n    return p\nx = tail(lib._na_none)',
        'x = tail(lib._na_float)',
        id='parameter'),
    pytest.param('def missing() -> float:\n    return lib._na_none', '    return lib._na_float',
                 id='declared_return'),
    pytest.param(
        'def missing(p: int) -> int:\n    if p > 0:\n        return p\n    return lib._na_none',
        '    return lib._na_float', id='int_return_after_branch'),
    # a signed na is spelled too: the na object's sign hands the na itself back
    pytest.param('e: int = -lib._na_none', 'e: int = lib._na_float', id='signed_declared_int'),
    pytest.param(
        'def missing() -> float:\n    return -lib._na_none\nx = missing()',
        '    return lib._na_float',
        id='signed_return'),
    # a typeless na held rather than spelled -- a defaulted parameter, a variable -- is
    # converted where it is the na, and any other value goes through unchanged
    pytest.param('def missing(value=lib._na_none) -> float:\n    return value\nx = missing()',
                 "    return safe_convert.implicit_convert(value, 'n')",
                 id='held_default_parameter'),
    pytest.param('def missing(value=lib._na_none) -> float:\n    return -value\nx = missing()',
                 "    return safe_convert.implicit_convert(-value, 'n')",
                 id='held_negated_default_parameter'),
    pytest.param(
        'def tail(p: float) -> float:\n    return p\ndef pass_on(v=lib._na_none):\n'
        '    return tail(v)\nx = pass_on()',
        "    return tail(safe_convert.implicit_convert(v, 'n'))",
        id='held_default_passed_on'),
    pytest.param(
        'def pick(v=lib._na_none):\n    return 1.5 if lib.bar_index < 0 else v\nx = pick()',
        "    return 1.5 if lib.bar_index < 0 else safe_convert.implicit_convert(v, 'n')",
        id='held_default_in_ternary_arm'),
    pytest.param(
        'v = -lib._na_none\nx: float = v', "x: float = safe_convert.implicit_convert(v, 'n')",
        id='held_signed_variable'),
    pytest.param('a: list[float] = lib.array.new_float(0)\nv = -lib._na_none\nlib.array.push(a, v)',
                 "lib.array.push(a, safe_convert.implicit_convert(v, 'n'))",
                 id='held_signed_variable_pushed'),
    # the dynamic-default marker is no na: the prologue gives the parameter its default
    pytest.param(
        'def f(p: float = __dyn_default__) -> float:\n    if p is __dyn_default__:\n'
        '        p = lib.close\n    return p\nx = f()', 'def f(p: float=__dyn_default__) -> float:',
        id='dynamic_default_marker'),
    # the value a numeric container is built from or filled with
    pytest.param(
        'a = lib.array.from_items(1.5, lib._na_none)',
        'a = lib.array.from_items(1.5, lib._na_float)',
        id='from_items_element'),
    pytest.param(
        'a = lib.array.new_float(3, lib._na_none)', 'a = lib.array.new_float(3, lib._na_float)',
        id='new_float_initial_value'),
    pytest.param('a = lib.array.new_int(3, initial_value=lib._na_none)',
                 'a = lib.array.new_int(3, initial_value=lib._na_float)',
                 id='new_int_keyword_initial_value'),
    pytest.param('m: Matrix[float] = lib.matrix.new(2, 2, lib._na_none)',
                 'm: Matrix[float] = lib.matrix.new(2, 2, lib._na_float)',
                 id='matrix_initial_value'),
    # a bool takes the bool na, the one of the mode in effect where it is built
    pytest.param(
        'a = lib.array.new_bool(3, lib._na_none)', 'a = lib.array.new_bool(3, lib.na(bool))',
        id='new_bool_initial_value'),
    pytest.param('b: bool = lib._na_none', 'b: bool = lib.na(bool)', id='declared_bool'),
    pytest.param('def flag() -> bool:\n    return lib._na_none', '    return lib.na(bool)',
                 id='bool_return'),
    # a NaN map key would never find itself again
    pytest.param('m: dict[float, str] = lib.map.new()\nlib.map.put(m, lib._na_none, "v")',
                 "lib.map.put(m, lib._na_none, 'v')", id='map_key_keeps_na'),
    # a lib parameter keeps its na: there it is the absent value the lib tests for
    pytest.param('x = lib.nz(lib._na_none)', 'x = lib.nz(lib._na_none)',
                 id='lib_parameter_keeps_na'),
])
def __test_typeless_na_where_a_number_goes_is_the_numeric_na__(body, expected):
    """A typeless na where a number goes becomes the numeric na; a bool takes the bool na.

    A NaN map key and a lib parameter keep the typeless na, and a held na is converted at
    run time.
    """
    emitted, diags = __test_helper_widen(body)
    assert expected in emitted.splitlines()
    assert not diags


@pytest.mark.parametrize("helper,first", [
    pytest.param('def missing() -> float:\n    return lib._na_none', 'lib._na_none',
                 id='literal_na_first'),
    pytest.param('def missing() -> float:\n    return lib._na_none', 'missing()', id='returned_na'),
    pytest.param('def missing(value=lib._na_none) -> float:\n    return value', 'missing()',
                 id='returned_held_default'),
    pytest.param('def missing() -> float:\n    return -lib._na_none', 'missing()',
                 id='returned_signed_na'),
])
def __test_a_numeric_na_map_dispatches_to_the_float_overload__(helper, first):
    """
    A float map whose first value is a typeless na reaches the float overload.

    A float map whose first value is a typeless na reaches the float overload, whether
    the na is put in as the literal or returned by a function declared to return a float,
    spelled there (signed or not) or held.
    """
    source = __test_helper_PRELUDE + '''from pynecore.core.overload import overload
import pynecore.lib.map

@overload
def f(m: dict[str, str]) -> str:
    return 'STR'

@overload
def f(m: dict[str, float]) -> str:
    return 'FLOAT'

''' + helper + '''

def main():
    m: dict[str, float] = lib.map.new()
    lib.map.put(m, "a", ''' + first + ''')
    lib.map.put(m, "b", 1.5)
    return f(m)
'''
    tree = ast.parse(source)
    infer_module(tree, 'test')
    tree = ast.fix_missing_locations(cast(ast.Module, ImplicitConversionTransformer().visit(tree)))
    namespace: dict = {'__name__': 'numeric_na_map'}
    exec(compile(tree, 'test', 'exec'), namespace)
    assert namespace['main']() == 'FLOAT'


def __test_a_held_typeless_na_is_converted_and_any_other_value_kept__():
    """
    A held typeless na is converted at run time, and any other value passes unchanged.

    A defaulted parameter returned as a float goes out as the numeric na where it holds
    the typeless na, and as itself where a call site the analysis never saw passes a value.
    """
    source = __test_helper_PRELUDE + '''
def missing(value=lib._na_none) -> float:
    return value

def label(value=lib._na_none) -> str:
    return value

def main():
    return missing(), label()
'''
    tree = ast.parse(source)
    infer_module(tree, 'test')
    tree = ast.fix_missing_locations(cast(ast.Module, ImplicitConversionTransformer().visit(tree)))
    namespace: dict = {'__name__': 'held_typeless_na'}
    exec(compile(tree, 'test', 'exec'), namespace)
    number, text = namespace['main']()
    assert type(number) is float and number != number
    assert text == ''
    assert namespace['missing'](2) == 2 and type(namespace['missing'](2)) is int
    assert namespace['label']('x') == 'x'


@pytest.mark.parametrize("body,expected", [
    # a run-time string parameter of a lib function takes the string na
    pytest.param('l = lib.label.new(lib.bar_index, lib.close, lib._na_none, tooltip=lib._na_none)',
                 "l = lib.label.new(lib.bar_index, lib.close, '', tooltip='')",
                 id='label_text_and_tooltip'),
    pytest.param('s = lib.array.join(lib.array.from_items("a"), lib._na_none)',
                 "s = lib.array.join(lib.array.from_items('a'), '')", id='array_join_separator'),
    pytest.param('t = lib.ticker.new(lib._na_none, lib._na_none)', "t = lib.ticker.new('', '')",
                 id='ticker_new'),
    pytest.param('lib.log.info(lib._na_none)', "lib.log.info('')", id='log_info'),
    # compile-time text of the study takes the text na
    pytest.param('lib.plot(lib.close, title=lib._na_none)', "lib.plot(lib.close, title='na')",
                 id='plot_title'),
    pytest.param(
        'lib.plotchar(lib.close > lib.open, lib._na_none, lib._na_none, text=lib._na_none)',
        "lib.plotchar(lib.close > lib.open, 'na', 'na', text='na')",
        id='plotchar_title_char_and_text'),
    pytest.param('lib.hline(1.1, lib._na_none)', "lib.hline(1.1, 'na')", id='hline_title'),
    pytest.param('lib.alertcondition(lib.close > 1, lib._na_none, message=lib._na_none)',
                 "lib.alertcondition(lib.close > 1, 'na', message='na')",
                 id='alertcondition_title_and_message'),
    pytest.param(
        'p = lib.plot(lib.close)\nq = lib.plot(lib.open)\n'
        'lib.fill(p, q, lib.color.red, lib._na_none)', "lib.fill(p, q, lib.color.red, 'na')",
        id='fill_title'),
    pytest.param('p = lib.plot(lib.close)\nq = lib.plot(lib.open)\n'
                 'lib.fill(p, q, 1.0, 2.0, lib.color.red, lib.color.blue, lib._na_none)',
                 "lib.fill(p, q, 1.0, 2.0, lib.color.red, lib.color.blue, 'na')",
                 id='gradient_fill_title'),
    # an na top_value followed by a color is the gradient form: its bounds stay na
    pytest.param(
        'p = lib.plot(lib.close)\nq = lib.plot(lib.open)\n'
        'lib.fill(p, q, lib._na_none, lib._na_none, lib.color.red, lib.color.blue, lib._na_none)',
        "lib.fill(p, q, lib._na_none, lib._na_none, lib.color.red, lib.color.blue, 'na')",
        id='gradient_fill_na_bounds'),
    # an na top_color is no bool editable either: still the gradient form
    pytest.param('p = lib.plot(lib.close)\nq = lib.plot(lib.open)\n'
                 'lib.fill(p, q, lib._na_none, 1.0, lib._na_none, lib.color.blue, lib._na_none)',
                 "lib.fill(p, q, lib._na_none, 1.0, lib._na_none, lib.color.blue, 'na')",
                 id='gradient_fill_na_top_color'),
    # the hline form keeps its title third whatever follows
    pytest.param('h = lib.hline(1.0)\ng = lib.hline(2.0)\n'
                 'lib.fill(h, g, lib._na_none, lib._na_none, lib._na_none)',
                 "lib.fill(h, g, lib._na_none, 'na', lib._na_none)", id='hline_fill_title'),
    # an na color followed by a bool editable is the solid form
    pytest.param('p = lib.plot(lib.close)\nq = lib.plot(lib.open)\n'
                 'lib.fill(p, q, lib._na_none, lib._na_none, True)',
                 "lib.fill(p, q, lib._na_none, 'na', True)",
                 id='solid_fill_na_color_with_editable'),
    # a parameter that is no Pine string keeps its na
    pytest.param('m = lib.matrix.new(1, 1, 0.0)\nlib.matrix.sort(m, 0, lib._na_none)',
                 'lib.matrix.sort(m, 0, lib._na_none)', id='matrix_sort_order_keeps_na'),
    pytest.param('x = lib.nz(lib._na_none)', 'x = lib.nz(lib._na_none)', id='nz_keeps_na'),
])
def __test_typeless_na_lib_string_argument__(body, expected):
    """A typeless na for a lib string parameter becomes ``''``, or ``'na'`` for study text.

    A run-time string parameter takes the empty string, the compile-time text of the study
    (plot titles, ``fill`` titles) takes ``'na'``, and a parameter that is no Pine string
    keeps its na.
    """
    emitted, diags = __test_helper_widen(body)
    assert expected in emitted.splitlines()
    assert not diags


@pytest.mark.parametrize("body,expected", [
    # a float that goes into a lib bool parameter is converted: inside the lib its na
    # would be a nan, which Python's truthiness takes for true
    pytest.param('z: float = lib.high if lib.bar_index % 2 == 0 else lib._na_none\n'
                 'v = lib.ta.valuewhen(z, z, 0)',
                 'v = lib.ta.valuewhen(safe_convert.safe_bool(z), z, 0)', id='float_condition'),
    pytest.param(
        'z: float = lib.high\nv = lib.ta.valuewhen(condition=z, source=z, occurrence=1)',
        'v = lib.ta.valuewhen(condition=safe_convert.safe_bool(z), source=z, occurrence=1)',
        id='float_condition_keyword'),
    # an int goes in the same way
    pytest.param('n = lib.ta.barssince(lib.bar_index)',
                 'n = lib.ta.barssince(safe_convert.safe_bool(lib.bar_index))', id='int_condition'),
    # a bool goes in as it is
    pytest.param('v = lib.ta.valuewhen(lib.close > lib.open, lib.close, 0)',
                 'v = lib.ta.valuewhen(lib.close > lib.open, lib.close, 0)', id='bool_condition'),
])
def __test_number_into_lib_bool_parameter_is_converted__(body, expected):
    """A float or int passed to a lib bool parameter is converted with ``safe_bool``.

    Inside the lib a float na would be a nan, which Python's truthiness takes for true. A
    bool goes in as it is.
    """
    emitted, diags = __test_helper_widen(body)
    assert expected in emitted.splitlines()
    assert not diags


def __test_a_generic_body_converts_the_number_it_is_reached_with__():
    """A helper's parameter typed by its call converts where it goes into the lib"""
    source = __test_helper_PRELUDE + '''
def last(c, s):
    return lib.ta.valuewhen(c, s, 0)

def main():
    a = last(lib.high - lib.low, lib.close)
'''
    tree = ast.parse(source)
    table = infer_module(tree, 'test')
    tree = cast(ast.Module, ImplicitConversionTransformer().visit(tree))
    last = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == 'last')
    assert ast.unparse(last.body[0]) == 'return lib.ta.valuewhen(safe_convert.safe_bool(c), s, 0)'
    assert not table.diags


def __test_typeless_na_builtin_method_string_argument__():
    """The method spelling of a builtin binds its arguments the way the direct one does"""
    source = __test_helper_PRELUDE + '''from pynecore.core.pine_method import method_call

def main():
    l = lib.label.new(lib.bar_index, lib.close, "x")
    method_call('set_text', l, lib._na_none)
    a = lib.array.from_items("a", "b")
    s = method_call('join', a, lib._na_none)
'''
    tree = ast.parse(source)
    table = infer_module(tree, 'test')
    tree = cast(ast.Module, ImplicitConversionTransformer().visit(tree))
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == 'main')
    emitted = [ast.unparse(stmt) for stmt in main.body]
    assert "method_call('set_text', l, '')" in emitted
    assert "s = method_call('join', a, '')" in emitted
    assert not table.diags


def __test_a_declared_container_is_the_constructors_template__():
    """``Matrix[float]`` built from an int initial value builds floats, with no mismatch"""
    emitted, diags = __test_helper_widen('''
m: Matrix[float] = lib.matrix.new(1, 1, -3)
a: list[float] = lib.array.new(2, 1)
m = lib.matrix.new(2, 2, 7)
''')
    assert emitted.splitlines() == [
        'm: Matrix[float] = lib.matrix.new(1, 1, -3.0)',
        'a: list[float] = lib.array.new(2, 1.0)',
        'm = lib.matrix.new(2, 2, 7.0)',
    ]
    assert not diags


def __test_a_conversion_that_differs_per_context_is_per_instance__():
    """
    A conversion that differs per call context is applied per instance, without a report.

    A body putting into a float array in one context and an int array in another
    converts per instance: the value becomes an instance-varying site whose vector
    entry is the conversion, each call site hands its instance its own, and nothing is
    reported. A context putting a float in has no say.
    """
    source = __test_helper_PRELUDE + '''
def put(a, v):
    lib.array.push(a, v)

def put_float(a, v):
    lib.array.push(a, v)

def make(v):
    a: list[float] = lib.array.from_items(v)
    return a

def main():
    put(lib.array.new_float(0), 1)
    put(lib.array.new_int(0), 1)
    put_float(lib.array.new_float(0), 1)
    put_float(lib.array.new_float(0), 2.0)
    make(1)
    make(2.0)
'''
    tree = ast.parse(source)
    table = infer_module(tree, 'test')
    defs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    calls = {name: next(call for call in ast.walk(node) if isinstance(call, ast.Call))
             for name, node in defs.items() if name != 'main'}
    value = calls['put'].args[1]
    assert get_widen(value) is None
    site = get_widen_site(value)
    assert site is not None
    assert sorted(set((get_widens(site) or {}).values()), key=str) == [None, 'f']
    assert get_varying(defs['put']) == [site]
    assert get_widen(calls['put_float'].args[1]) == 'f'
    assert get_widen_site(calls['put_float'].args[1]) is None
    assert get_widen(calls['make'].args[0]) == 'f'
    assert sorted((get_vector(stmt.value) for stmt in defs['main'].body[:2]
                   if isinstance(stmt, ast.Expr)), key=str) == [('f',), None]
    reasons = [d.origin.reason for d in table.diags if d.origin is not None]
    assert 'context-dependent-widen' not in reasons

    tree = cast(ast.Module, ImplicitConversionTransformer().visit(tree))
    assert ast.unparse(defs['put'].body[0]) == \
        'lib.array.push(a, safe_convert.implicit_convert(v, None))'
    assert any(isinstance(stmt, ast.ImportFrom) and stmt.module == 'pynecore.core'
               for stmt in tree.body)


def __test_a_method_call_hands_its_instance_the_conversion__():
    """
    A ``method_call`` site hands its instance the conversion vector, like a direct call.

    A method passed to ``method_call`` as a function is bound by the call site's dispatch
    entry, so its call site carries the vector of the instance it creates, like a direct
    call.
    """
    source = __test_helper_PRELUDE + '''from pynecore.core.pine_method import method_call

def put(a, v):
    lib.array.push(a, v)

def main():
    method_call(put, lib.array.new_float(0), 1)
    put(lib.array.new_int(0), 1)
'''
    tree = ast.parse(source)
    table = infer_module(tree, 'test')
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == 'main')
    assert [get_vector(cast(ast.Expr, stmt).value) for stmt in main.body] == [('f',), None]
    reasons = [d.origin.reason for d in table.diags if d.origin is not None]
    assert 'context-dependent-widen' not in reasons


def __test_a_conversion_no_instance_can_be_told_is_reported__():
    """
    A per-context conversion is dropped and reported when the module has no instance vectors.

    A module whose pins are taken away (a failed container merge) has no instance
    vectors, so a conversion that differs per context is dropped and reported.
    """
    source = __test_helper_PRELUDE + '''
def put(a, v):
    lib.array.push(a, v)

def main():
    i: list[int] = lib.array.new_int(0)
    s: list[str] = lib.array.new_string(0)
    lib.array.concat(i, s)
    put(lib.array.new_float(0), 1)
    put(lib.array.new_int(0), 1)
'''
    tree = ast.parse(source)
    table = infer_module(tree, 'test')
    put = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name == 'put')
    value = cast(ast.Call, cast(ast.Expr, put.body[0]).value).args[1]
    assert get_widen_site(value) is None
    reasons = [d.origin.reason for d in table.diags if d.origin is not None]
    assert reasons.count('context-dependent-widen') == 1


def __test_a_class_na_that_differs_per_context_is_reported__():
    """
    A typeless na going out as a different class per context is kept and reported.

    A generic body whose typeless na goes out as a different class in each context
    has no vector entry for the na of a class, so the instances keep the typeless na
    and the drop is reported rather than silently reaching the wrong overload.
    """
    source = __test_helper_UDT_PRELUDE + '''from pynecore.core.overload import overload


@udt
class Other:
    x: float = 0.0


@overload
def describe(o: Other) -> str:
    return 'OTHER'


@overload
def describe(p: Pivot) -> str:
    return 'PIVOT'


def pick(value, flag: bool):
    return value if flag else lib._na_none


def main(flag: bool):
    return describe(pick(Pivot(1.0), flag)), describe(pick(Other(1.0), flag))
'''
    tree = ast.parse(source)
    table = infer_module(tree, 'test')
    pick = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == 'pick')
    returned = cast(ast.IfExp, cast(ast.Return, pick.body[0]).value)
    assert get_widen_site(returned.orelse) is not None
    reasons = [d.origin.reason for d in table.diags if d.origin is not None]
    assert reasons.count('context-dependent-widen') == 1


def __test_a_container_argument_pins_its_element_type__():
    """The pin of an overload site carries the element type of a scalar array or matrix"""
    source = __test_helper_PRELUDE + '''from pynecore.core.overload import overload

@overload
def f(a: list[int]) -> str:
    return 'INT'

@overload
def f(a: list[float]) -> str:
    return 'FLOAT'

@overload
def g(m: Matrix[int]) -> str:
    return 'INT'

@overload
def g(m: Matrix[float]) -> str:
    return 'FLOAT'

def main():
    i = f(lib.array.from_items(1, 2))
    x = f(lib.array.from_items(1, 2.0))
    e = f(lib.array.new_float(0))
    m = g(lib.matrix.new(1, 1, 0.5))
    k = g(lib.matrix.new(0, 0, lib.na(int)))
'''
    tree = ast.parse(source)
    infer_module(tree, 'test')
    pins: dict[str, str | None] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == 'main':
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    target = stmt.targets[0]
                    if isinstance(target, ast.Name):
                        pins[target.id] = get_pin(stmt.value)
    assert pins == {'i': 'I=0', 'x': 'F=1', 'e': 'F=1', 'm': '2=1', 'k': '1=0'}


def __test_a_container_pin_settles_the_overload_return_type__():
    """The implementation a container pin selects gives the call its return type"""
    source = __test_helper_PRELUDE + '''from pynecore.core.overload import overload

@overload
def f(a: list[int]) -> int:
    return 7 / 4

@overload
def f(a: list[float]) -> float:
    return 0.5

@overload
def g(x: int) -> str:
    return 'INT'

@overload
def g(x: float) -> str:
    return 'FLOAT'

def main():
    r = g(f(lib.array.new_int(0)))
'''
    tree = ast.parse(source)
    infer_module(tree, 'test')
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    outer = cast(ast.Call, cast(ast.Assign, main.body[0]).value)
    assert get_pin(outer.args[0]) == 'I=0'
    assert get_pin(outer) == 'i=0'


@pytest.mark.parametrize("body,expected", [
    # a ternary arm next to an object of a class is the na of that class
    pytest.param('w = Pivot(1.0) if lib.bar_index < 0 else lib._na_none',
                 'w = Pivot(1.0) if lib.bar_index < 0 else lib.na(Pivot)', id='ternary_arm'),
    # a declared variable, and a later store into a variable holding an object
    pytest.param('p: Pivot = lib._na_none', 'p: Pivot = lib.na(Pivot)', id='declared_variable'),
    pytest.param('p: Pivot = Pivot(1.0)\np = lib._na_none', 'p = lib.na(Pivot)', id='later_store'),
    # a field holding an object
    pytest.param('h = Holder(Pivot(1.0))\nh.top = lib._na_none', 'h.top = lib.na(Pivot)',
                 id='field_store'),
    # an element of a container of objects: built with, pushed, declared
    pytest.param('a = lib.array.from_items(Pivot(1.0), lib._na_none)',
                 'a = lib.array.from_items(Pivot(1.0), lib.na(Pivot))', id='from_items_element'),
    pytest.param('a: list[Pivot] = lib.array.new(0)\nlib.array.push(a, lib._na_none)',
                 'lib.array.push(a, lib.na(Pivot))', id='array_push'),
    pytest.param('a: list[Pivot] = lib.array.from_items(lib._na_none)',
                 'a: list[Pivot] = lib.array.from_items(lib.na(Pivot))',
                 id='declared_array_from_items'),
    # a parameter and a declared return
    pytest.param(
        'def tail(p: Pivot) -> Pivot:\n    return p\nx = tail(lib._na_none)',
        'x = tail(lib.na(Pivot))',
        id='parameter'),
    pytest.param('def missing() -> Pivot:\n    return lib._na_none', '    return lib.na(Pivot)',
                 id='declared_return'),
    # a constructor argument is the na of what the field holds: an object, a
    # number, a string
    pytest.param('h = Holder(lib._na_none)', 'h = Holder(lib.na(Pivot))',
                 id='object_field_constructor_argument'),
    pytest.param('p = Pivot(1.0, lib._na_none, lib._na_none)', "p = Pivot(1.0, lib._na_float, '')",
                 id='number_and_string_constructor_arguments'),
    pytest.param('p = Pivot(lib._na_none)', 'p = Pivot(lib._na_float)',
                 id='number_constructor_argument'),
    pytest.param('p = Pivot(tag=lib._na_none)', "p = Pivot(tag='')",
                 id='string_keyword_constructor_argument'),
    # a lib class is spelled the way the module imports it
    pytest.param('x: Line = lib._na_none', 'x: Line = lib.na(Line)', id='lib_class'),
    # a held typeless na is converted at run time, with the class
    pytest.param(
        'def pick(v=lib._na_none):\n    return Pivot(1.0) if lib.bar_index < 0 else v\nx = pick()',
        '    return Pivot(1.0) if lib.bar_index < 0 else safe_convert.implicit_convert(v, Pivot)',
        id='held_default_in_ternary_arm'),
    # a bool takes the bool na
    pytest.param('b: bool = lib._na_none', 'b: bool = lib.na(bool)', id='declared_bool'),
])
def __test_typeless_na_where_an_object_goes_is_the_na_of_its_class__(body, expected):
    """A typeless na where an object goes becomes the na of the object's class.

    A constructor argument takes the na of what the field holds, a lib class is spelled the
    way the module imports it, and a held na is converted at run time with the class.
    """
    emitted, diags = __test_helper_widen(body, __test_helper_UDT_PRELUDE)
    assert expected in emitted.splitlines()
    assert not diags


def __test_the_na_of_a_class_reaches_the_overload_of_that_class__():
    """
    A typeless na element next to an object reaches the overload of the object's class.

    An element put in as a typeless na next to an object reaches the implementation
    declaring the object's class, not the first one a typeless na would answer: the
    shape a library's ``to_string(timezone: Timezone)`` / ``to_string(range: Range)``
    group has, where the value dispatch took the enum overload for a typeless na.
    """
    source = __test_helper_UDT_PRELUDE + '''from enum import StrEnum
from pynecore.core.overload import overload


class Zone(StrEnum):
    exchange = 'Exchange'


@overload
def describe(zone: Zone) -> str:
    return 'ZONE'


@overload
def describe(p: Pivot) -> str:
    return 'PIVOT'


def pick(flag: bool) -> Pivot:
    return Pivot(1.0) if flag else lib._na_none


def main(flag: bool):
    xs = lib.array.from_items(pick(flag))
    ys: list[Pivot] = lib.array.new(0)
    lib.array.push(ys, lib._na_none)
    return describe(lib.array.get(xs, 0)), describe(lib.array.get(ys, 0))
'''
    tree = ast.parse(source)
    table = infer_module(tree, 'test')
    assert not table.diags, [d.message for d in table.diags]
    tree = ast.fix_missing_locations(cast(ast.Module, ImplicitConversionTransformer().visit(tree)))
    namespace: dict = {'__name__': 'object_na_dispatch'}
    exec(compile(tree, 'test', 'exec'), namespace)
    assert namespace['main'](False) == ('PIVOT', 'PIVOT')
    assert namespace['main'](True) == ('PIVOT', 'PIVOT')
    assert namespace['pick'](False).type is namespace['Pivot']


def __test_a_held_typeless_na_becomes_the_na_of_the_class_it_goes_as__():
    """A defaulted parameter returned as an object goes out as the na of the class"""
    source = __test_helper_UDT_PRELUDE + '''
def missing(value=lib._na_none) -> Pivot:
    return value


def main():
    return missing()
'''
    tree = ast.parse(source)
    infer_module(tree, 'test')
    tree = ast.fix_missing_locations(cast(ast.Module, ImplicitConversionTransformer().visit(tree)))
    namespace: dict = {'__name__': 'held_object_na'}
    exec(compile(tree, 'test', 'exec'), namespace)
    assert namespace['main']().type is namespace['Pivot']
    made = namespace['Pivot'](2.0)
    assert namespace['missing'](made) is made


def __test_a_field_default_naming_an_unbound_class_is_deferred__():
    """
    A field default naming its own or a later class builds that na once the class is bound.

    A field default runs while its class body does: the na of the class itself or of
    a class defined later is built for each object, once the class is bound.
    """
    source = __test_helper_UDT_PRELUDE + '''

@udt
class Node:
    value: float = 0.0
    next: 'Node' = lib._na_none
    later: 'Later' = lib._na_none
    top: Pivot = lib._na_none


@udt
class Later:
    x: float = 0.0
'''
    tree = ast.parse(source)
    table = infer_module(tree, 'test')
    assert not table.diags, [d.message for d in table.diags]
    tree = ast.fix_missing_locations(cast(ast.Module, ImplicitConversionTransformer().visit(tree)))
    emitted = ast.unparse(tree).splitlines()
    assert 'from dataclasses import field as _dataclass_field' in emitted
    assert "    next: 'Node' = _dataclass_field(default_factory=lambda: lib.na(Node))" in emitted
    assert "    later: 'Later' = _dataclass_field(default_factory=lambda: lib.na(Later))" in emitted
    assert '    top: Pivot = lib.na(Pivot)' in emitted
    # The dataclass reads a string annotation's module, so the module is registered
    module = types.ModuleType('deferred_field_default')
    sys.modules[module.__name__] = module
    try:
        exec(compile(tree, 'test', 'exec'), module.__dict__)
        node = module.Node(1.0)
        assert node.next.type is module.Node
        assert node.later.type is module.Later
        assert node.top.type is module.Pivot
    finally:
        del sys.modules[module.__name__]


@pytest.mark.parametrize("definition", [
    # a parameter, a local bound after the na and a class-body field hide the class
    pytest.param('def f(Pivot: int) -> Pivot:\n    return lib._na_none',
                 id='parameter_named_like_class'),
    pytest.param('def f() -> Pivot:\n    p: Pivot = lib._na_none\n    Pivot = 3\n    return p',
                 id='local_bound_after_na'),
    pytest.param('@udt\nclass Shadow:\n    Pivot: int = 0\n    top: Pivot = lib._na_none',
                 id='class_body_field'),
])
def __test_a_class_whose_name_a_scope_binds_keeps_the_typeless_na__(definition):
    """The class's spelling would read the scope's own value, so nothing is converted"""
    tree = ast.parse(__test_helper_UDT_PRELUDE + definition + '\n')
    infer_module(tree, 'test')
    tree = cast(ast.Module, ImplicitConversionTransformer().visit(tree))
    emitted = ast.unparse(tree.body[-1])
    assert 'lib._na_none' in emitted
    assert 'lib.na(' not in emitted


#: The user-type prelude with a class holding a container of objects
__test_helper_BAG_PRELUDE = __test_helper_UDT_PRELUDE + '''

@udt
class Bag:
    items: list[Pivot] = lib.na(list)
'''


@pytest.mark.parametrize("body,expected", [
    # a declared variable, and a later store into a variable holding a container
    pytest.param('a: list[float] = lib._na_none', 'a: list[float] = lib.na(list)',
                 id='declared_array'),
    pytest.param('m: dict[str, float] = lib._na_none', 'm: dict[str, float] = lib.na(dict)',
                 id='declared_map'),
    pytest.param('x: Matrix[float] = lib._na_none', 'x: Matrix[float] = lib.na(Matrix)',
                 id='declared_matrix'),
    pytest.param('a: list[float] = lib.array.new_float(0)\na = lib._na_none', 'a = lib.na(list)',
                 id='later_store'),
    # a ternary arm next to a container
    pytest.param('a = lib.array.new_float(0)\nb = a if lib.bar_index < 0 else lib._na_none',
                 'b = a if lib.bar_index < 0 else lib.na(list)', id='ternary_arm'),
    # a field holding a container: stored, and passed to the constructor
    pytest.param('b = Bag()\nb.items = lib._na_none', 'b.items = lib.na(list)', id='field_store'),
    pytest.param('b = Bag(lib._na_none)', 'b = Bag(lib.na(list))', id='constructor_argument'),
    # a parameter and a declared return
    pytest.param(
        'def size(a: list[float]) -> int:\n    return lib.array.size(a)\nn = size(lib._na_none)',
        'n = size(lib.na(list))', id='parameter'),
    pytest.param(
        'def missing() -> dict[str, float]:\n    return lib._na_none', '    return lib.na(dict)',
        id='declared_return'),
    # a held typeless na is converted at run time
    pytest.param('def pick(v=lib._na_none) -> list[float]:\n    return v\nx = pick()',
                 "    return safe_convert.implicit_convert(v, 'A')", id='held_default_parameter'),
])
def __test_typeless_na_where_a_container_goes_is_the_na_of_that_container__(body, expected):
    """A typeless na where a container goes becomes the na of that container kind."""
    emitted, diags = __test_helper_widen(body, __test_helper_BAG_PRELUDE)
    assert expected in emitted.splitlines()
    assert not diags


def __test_a_matrix_the_module_spells_nowhere_keeps_the_typeless_na__():
    """A matrix na is ``lib.na(<Matrix>)``, which needs the class the module imports"""
    emitted, diags = __test_helper_widen(
        'm = lib.matrix.new(1, 1, 0.0) if lib.bar_index < 0 else lib._na_none',
        'from pynecore import lib\n')
    assert emitted == 'm = lib.matrix.new(1, 1, 0.0) if lib.bar_index < 0 else lib._na_none'
    assert not diags


def __test_a_held_typeless_na_becomes_the_na_of_the_container_it_goes_as__():
    """A defaulted parameter returned as a container goes out as the na of the container"""
    source = __test_helper_PRELUDE + '''
def items(value=lib._na_none) -> list[float]:
    return value


def cells(value=lib._na_none) -> Matrix[float]:
    return value


def main():
    return items(), cells()
'''
    tree = ast.parse(source)
    infer_module(tree, 'test')
    tree = ast.fix_missing_locations(cast(ast.Module, ImplicitConversionTransformer().visit(tree)))
    namespace: dict = {'__name__': 'held_container_na'}
    exec(compile(tree, 'test', 'exec'), namespace)
    array, matrix = namespace['main']()
    assert array.type is list
    assert matrix.type is namespace['Matrix']
    made = [1.0]
    assert namespace['items'](made) is made


def __test_a_typeless_na_handed_to_an_overload_group_is_the_na_its_choice_declares__():
    """
    A typeless na passed to an overload group becomes the na its selected choice declares.

    A typeless na passed to a group is taken by the first implementation the other
    arguments let through, as at run time, and goes in as the na of what that
    implementation declares there -- an object, a container -- so the dispatch on
    the value selects the same one. A numeric position keeps the typeless na: the
    numeric na is a float the selector's exact pass would not take for an int.
    """
    source = __test_helper_UDT_PRELUDE + '''from pynecore.core.overload import overload


@overload
def describe(p: Pivot, other: Pivot) -> str:
    return 'PIVOT'


@overload
def describe(h: Holder, items: list[Pivot]) -> str:
    return 'ITEMS'


@overload
def describe(h: Holder, name: str) -> str:
    return 'NAME'


@overload
def count(p: Pivot, n: int) -> str:
    return 'INT'


@overload
def count(p: Pivot, n: float) -> str:
    return 'FLOAT'


def main():
    h = Holder(Pivot(1.0))
    return describe(Pivot(1.0), lib._na_none), describe(h, lib._na_none), \\
        describe(h, name=lib._na_none), count(Pivot(1.0), lib._na_none)
'''
    tree = ast.parse(source)
    table = infer_module(tree, 'test')
    assert not table.diags, [d.message for d in table.diags]
    tree = ast.fix_missing_locations(cast(ast.Module, ImplicitConversionTransformer().visit(tree)))
    emitted = ast.unparse(tree.body[-1])
    assert 'describe(Pivot(1.0), lib.na(Pivot))' in emitted
    assert 'describe(h, lib.na(list))' in emitted
    assert "describe(h, name='')" in emitted
    assert 'count(Pivot(1.0), lib._na_none)' in emitted
    namespace: dict = {'__name__': 'group_na'}
    exec(compile(tree, 'test', 'exec'), namespace)
    assert namespace['main']() == ('PIVOT', 'ITEMS', 'NAME', 'INT')


def __test_a_defaulted_implementation_the_walk_has_not_reached_is_selected__():
    """
    A call can select a later overload implementation through its defaulted parameters.

    A body calls the group with fewer arguments than a LATER implementation
    declares: the call gets ahead of that definition, and the selection checks
    its defaults against the parameters the call omits, so they are typed before
    the body is read -- the shape of a library whose ``init`` implementations
    call each other.
    """
    source = __test_helper_UDT_PRELUDE + '''from pynecore.core.overload import overload


@overload
def wrap(p: Pivot) -> Pivot:
    return wrap(Holder(p)).top


@overload
def wrap(box: Holder, flag: bool = True) -> Holder:
    return box


def main():
    return wrap(Pivot(1.0))
'''
    tree = ast.parse(source)
    table = infer_module(tree, 'test')
    assert not table.diags, [d.message for d in table.diags]
    inner = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and ast.unparse(node) == 'wrap(Holder(p))')
    assert get_ty(inner).endswith('#Holder')


@pytest.mark.parametrize("body,expected", [
    # the hand-written shape: a variable starts as a typeless na and a branch gives
    # it a value -- the na is the na of the type the assignments join to
    pytest.param('result = lib._na_none\nif lib.bar_index > 0:\n    result = lib.close\nx = result',
                 'result = lib._na_float', id='float_branch'),
    pytest.param(
        'result = lib._na_none\nif lib.bar_index > 0:\n    result = 1\nelse:\n    result = 2.5',
        'result = lib._na_float', id='int_and_float_branches'),
    pytest.param('label = lib._na_none\nif lib.bar_index > 0:\n    label = "up"', "label = ''",
                 id='string_branch'),
    pytest.param(
        'top = lib._na_none\nif lib.bar_index > 0:\n    top = Pivot(1.0)', 'top = lib.na(Pivot)',
        id='object_branch'),
    pytest.param('xs = lib._na_none\nif lib.bar_index > 0:\n    xs = lib.array.new_float(0)',
                 'xs = lib.na(list)', id='array_branch'),
    # a value the function computes decides it too
    pytest.param('def half(v):\n    return v / 2\nresult = lib._na_none\nif lib.bar_index > 0:\n'
                 '    result = half(lib.close)', 'result = lib._na_float',
                 id='computed_value_branch'),
    # a bool takes the bool na, a name nothing else assigns keeps the typeless na
    pytest.param(
        'flag = lib._na_none\nif lib.bar_index > 0:\n    flag = True', 'flag = lib.na(bool)',
        id='bool_branch'),
    pytest.param('nothing = lib._na_none\nx = nothing', 'nothing = lib._na_none',
                 id='never_assigned_again'),
])
def __test_a_typeless_na_a_name_starts_as_is_the_na_of_what_it_is_assigned_later__(body,
                                                                                      expected):
    """A name starting as a typeless na takes the na of the type its later assignments join to.

    A bool takes the bool na, and a name nothing else assigns keeps the typeless na.
    """
    emitted, diags = __test_helper_widen(body, __test_helper_UDT_PRELUDE)
    assert expected in emitted.splitlines()
    assert not diags


def __test_a_typeless_na_a_name_starts_as_follows_the_context_it_is_assigned_in__():
    """
    A name's starting typeless na is converted per instance when contexts disagree on type.

    The same body gives the name a float in one context and a string in another:
    the na it starts as is converted per instance, the way any other value is (the
    parameter's stamp, the join over both contexts, is what the report calls unknown).
    """
    body = ('def pick(v):\n    out = lib._na_none\n    if lib.bar_index > 0:\n        out = v\n'
            '    return out\na = pick(lib.close)\nb = pick("s")')
    emitted, _ = __test_helper_widen(body)
    assert '    out = safe_convert.implicit_convert(lib._na_none, None)' in emitted.splitlines()


@pytest.mark.parametrize("body,args", [
    pytest.param('x = 1.0\nif lib.bar_index > 0:\n    x = "s"', ('`x`', 'float', 'string'),
                 id='float_then_string'),
    pytest.param(
        'result = lib._na_none\nif lib.bar_index > 0:\n    result = "s"\nelse:\n    result = 2',
        ('`result`', 'string', 'int'), id='string_then_int'),
    pytest.param('x = True\nif lib.bar_index > 0:\n    x = Pivot(1.0)', ('`x`', 'bool', 'Pivot'),
                 id='bool_then_object'),
])
def __test_branches_assigning_different_types_are_reported__(body, args):
    """Pine rejects a variable whose assignments disagree; the walk names the pair"""
    emitted, diags = __test_helper_widen(body, __test_helper_UDT_PRELUDE)
    assert ('E0023', args) in diags


@pytest.mark.parametrize("body,expected", [
    # a tuple's start: each position is the na of the type its assignments join to
    pytest.param('pair = (lib._na_none, lib._na_none)\nif lib.bar_index > 0:\n    pair = (1, "a")\n'
                 'else:\n    pair = (2.5, "b")\nn, s = pair', "pair = (lib._na_float, '')",
                 id='number_and_string_positions'),
    pytest.param('box = (lib._na_none, lib._na_none)\nif lib.bar_index > 0:\n'
                 '    box = (Pivot(1.0), lib.array.new_float(0))\nx = box',
                 'box = (lib.na(Pivot), lib.na(list))', id='object_and_array_positions'),
    # a position a bool is assigned to takes the bool na
    pytest.param(
        'mixed = (lib._na_none, lib._na_none)\nif lib.bar_index > 0:\n'
        '    mixed = (True, lib.close)\nx = mixed', 'mixed = (lib.na(bool), lib._na_float)',
        id='bool_and_float_positions'),
])
def __test_a_tuple_a_name_starts_as_is_the_na_of_each_position_assigned_later__(body,
                                                                                 expected):
    """A tuple of typeless nas takes, per position, the na of the type assigned there later."""
    emitted, diags = __test_helper_widen(body, __test_helper_UDT_PRELUDE)
    assert expected in emitted.splitlines()
    assert not diags


def __test_tuple_positions_assigned_different_types_are_reported_one_by_one__():
    """A conflict sits at a position, and every position that disagrees is named"""
    body = ('bad = (lib._na_none, lib._na_none)\nif lib.bar_index > 0:\n    bad = (1, "a")\n'
            'else:\n    bad = ("x", 2)')
    _, diags = __test_helper_widen(body)
    assert ('E0023', ('element 1 of `bad`', 'int', 'string')) in diags
    assert ('E0023', ('element 2 of `bad`', 'string', 'int')) in diags


@pytest.mark.parametrize("body,expected", [
    pytest.param("__sec_write__('sec-1', lib.close)\nvalue = __sec_read__('sec-1', lib._na_none)",
                 "value = __sec_read__('sec-1', lib._na_float)", id='single_value'),
    pytest.param("__sec_write__('sec-2', (lib.high, 'tag', Pivot(1.0)))\n"
                 "hi, tag, top = __sec_read__('sec-2', (lib._na_none, lib._na_none, lib._na_none))",
                 "hi, tag, top = __sec_read__('sec-2', (lib._na_float, '', lib.na(Pivot)))",
                 id='tuple_value'),
    # a bool position takes the bool na, an id nothing writes keeps the typeless na
    pytest.param("__sec_write__('sec-3', (lib.close > lib.open, lib.close))\n"
                 "up, c = __sec_read__('sec-3', (lib._na_none, lib._na_none))",
                 "up, c = __sec_read__('sec-3', (lib.na(bool), lib._na_float))",
                 id='bool_position_in_tuple'),
    pytest.param("value = __sec_read__('sec-4', lib._na_none)",
                 "value = __sec_read__('sec-4', lib._na_none)", id='id_never_written'),
])
def __test_a_security_read_falls_back_to_the_na_of_what_its_write_publishes__(body,
                                                                               expected):
    """The default of the read the security transform emits is the write's na, per position"""
    emitted, _ = __test_helper_widen(body, __test_helper_UDT_PRELUDE)
    assert expected in emitted.splitlines()

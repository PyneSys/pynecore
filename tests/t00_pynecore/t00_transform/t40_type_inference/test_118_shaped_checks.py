"""
Shaped type checks: history reads, indexing, signatures and puts.

The diagnostics shaped types make possible: a history read needs a series, a
container is not indexed, a scalar is not iterable, user, lib and constructor
calls are held to their signatures, an element put has to fit, and the compiled
loop forms are typed.
"""
import ast
import sys
from pathlib import Path

import pytest

from ...pine_analysis import analyse_module
from pynecore.transformers import module_interface
from pynecore.transformers.import_normalizer import ImportNormalizerTransformer
from pynecore.transformers.pine_type_infer import infer_module
from pynecore.transformers.pine_type_rules import (
    BOOL, FLOAT, INT, PINE_LOOP, STR, UNKNOWN, array_of, class_id, get_pin, get_ty, map_of,
    matrix_of, object_ty,
)
from pynecore.transformers.pine_type_table import PineTypeTable


@pytest.fixture(autouse=True)
def _clean_registry():
    """Keep the process-wide interface registry from leaking between tests."""
    module_interface._registry.clear()
    module_interface._analysing.clear()
    yield
    module_interface._registry.clear()
    module_interface._analysing.clear()


@pytest.fixture(autouse=True)
def _clean_modules():
    """Drop the modules a test imported, so a later one starts from the source."""
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith('shp_'):
            del sys.modules[name]


def _infer(source: str) -> tuple[ast.Module, PineTypeTable]:
    """Infer a snippet the way the pipeline does, import normalization first.

    The normalizer is what turns ``array.get`` into the ``lib.array.get``
    spelling the registry is keyed by, so without it nothing here is typed at
    all.

    :param source: Module source
    :return: (the normalized tree, its table)
    """
    tree = ImportNormalizerTransformer().visit(ast.parse(source))
    return tree, infer_module(tree, 'test')


def _types(source: str, scope: str = '') -> dict[str, str]:
    """The bindings of one scope, as name -> type."""
    _, table = _infer(source)
    return {name: binding.ty for name, binding in table.bindings.get(scope, {}).items()}


def _write(tmp_path: Path, name: str, source: str) -> Path:
    """Write a module under ``tmp_path`` and hand back its path."""
    path = tmp_path / f'{name}.py'
    path.write_text(source, encoding='utf-8')
    return path


def _analysed(path: Path) -> tuple[ast.Module, PineTypeTable]:
    """Run the analysing half of the pipeline, cross-module resolution included."""
    analysed = analyse_module(str(path))
    assert analysed is not None, 'the module was not recognized as Pyne code'
    return analysed[0], analysed[1]


#: What the shaped tests declare, in the shape a COMPILED script has: a
#: ``@udt`` class at module level and its methods as decorated free functions.
UDT_SETUP = '''
from pynecore.core.pine_method import method, method_call
from pynecore.core.pine_udt import udt
from pynecore import lib
from pynecore.lib import array, box, map, matrix, na
from pynecore.types import NA


@udt
class Pivot:
    price: float = 0.0
    idx: int = 0
    tag: str = ""


@udt
class Holder:
    top: Pivot = NA(Pivot)
    points: list[float] = []
'''


def _reasons(table: PineTypeTable) -> list[str]:
    return [diag.origin.reason for diag in table.diags if diag.origin is not None]


def _lines(table: PineTypeTable) -> list[int]:
    """Diagnostic lines counted from the end of ``UDT_SETUP``."""
    base = UDT_SETUP.count('\n')
    return [diag.line - base for diag in table.diags]


def __test_a_history_read_needs_a_series__():
    """``x[1]`` reads a series' history: a plain scalar name has no bars behind it"""
    source = '''
from pynecore import lib
from pynecore.types import Series


def main(p: Series[float], q: float):
    x = 5
    s: Series[int] = 5
    d: Series
    d = q * 2
    a = x[1]
    b = s[1]
    c = lib.close[1]
    e = p[1]
    g = d[1]
    h = q[1]
    i = lib.ta.sma(lib.close, 3)[1]
    return a + b + c + e + g + h + i
'''
    tree = ImportNormalizerTransformer().visit(ast.parse(source))
    table = infer_module(tree, 'probe.py')
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['a'] == UNKNOWN and types['h'] == UNKNOWN and types['i'] == UNKNOWN
    assert types['b'] == INT and types['c'] == FLOAT and types['e'] == FLOAT
    assert types['g'] == FLOAT
    assert _reasons(table) == ['not-series', 'not-series', 'not-series']
    assert [diag.line for diag in table.diags] == [11, 16, 17]
    assert 'declare it Series[int]' in table.diags[0].fix


def __test_a_container_is_not_indexed__():
    """An element read is ``array.get``; a Python index on the container is not Pine"""
    _, table = _infer(UDT_SETUP + '''
def main():
    a = array.new_float(0)
    b = array.new_int(0)
    return a[0] + b[0]
''')
    assert _reasons(table) == ['not-pine', 'not-pine']
    assert 'array.get' in table.diags[0].fix


def __test_a_series_of_containers_has_a_history__():
    """``prices[1]`` on a series of arrays reads the bar before's array, not an element"""
    types = _types(UDT_SETUP + '''
from pynecore.types import PersistentSeries, Series


def main():
    prices: PersistentSeries[list[float]] = array.new_float(3, na)
    sizes: Series[dict[str, int]] = map.new()
    before = prices[1]
    first = array.get(prices[1], 0)
    older = sizes[2]
    return before, first, older
''', scope='main')
    assert types['before'] == array_of(FLOAT)
    assert types['first'] == FLOAT
    assert types['older'] == map_of(STR, INT)


def __test_a_scalar_is_not_iterable__():
    """A for loop walks a range or an array, never a number"""
    _, table = _infer(UDT_SETUP + '''
def main(n: int):
    total = 0
    for i in lib.close:
        total += 1
    for j in range(n):
        total += j
    for k in array.new_int(0):
        total += k
    return total
''')
    assert _reasons(table) == ['not-iterable']
    assert _lines(table) == [4]


def __test_a_user_call_is_held_to_its_signature__():
    """Too many, too few, unknown or repeated arguments are the call's error"""
    _, table = _infer(UDT_SETUP + '''
def f(a, b):
    return a + b


def g(a: int):
    return a


def main():
    r1 = f(1)
    r2 = f(1, 2, 3)
    r3 = f(1, nosuch=2)
    r4 = f(1, a=2)
    r5 = g("s")
    r6 = g(1.5)
    r7 = g(1)
    r8 = f(1, 2)
    return r1
''')
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['r7'] == INT and types['r8'] == INT
    assert all(types[name] == UNKNOWN for name in ('r1', 'r2', 'r3', 'r4', 'r5', 'r6'))
    assert _reasons(table) == ['bad-call'] * 6
    assert [(diag.code, diag.args) for diag in table.diags] == [
        ('E0067', ('f', 'b')),
        ('E0062', ('f', '2', '3')),
        ('E0063', ('f', 'nosuch')),
        ('E0066', ('a', 'f')),
        ('E0064', ('g', 'int', 'a', 'string')),
        ('E0064', ('g', 'int', 'a', 'float')),
    ]


#: Containers of ints passed and assigned where floats are declared, and the reverse
INT_CONTAINERS = '''
def total(a: list[float]):
    return array.sum(a)


def cell(m: Matrix[float]):
    return matrix.get(m, 0, 0)


def held(m: dict[str, float]):
    return map.size(m)


def count(a: list[int]):
    return array.size(a)


def main():
    ints = array.new_int(3, 1)
    grid: Matrix[int] = matrix.new(1, 1, 1)
    table: dict[str, int] = map.new()
    r1 = total(ints)
    r2 = cell(grid)
    r3 = held(table)
    kept: list[float] = array.new_int(3, 1)
    r4 = count(array.new_float(1, 1.5))
    r5 = total(array.new_string(1, "a"))
    other: dict[int, int] = map.new()
    r6 = held(other)
    back: list[int] = array.new_float(1, 1.5)
    return r1
'''


def __test_a_container_of_ints_fits_a_container_of_floats__():
    """An int array, matrix or map value stands where a float one is declared, never the reverse"""
    _, table = _infer(UDT_SETUP + 'from pynecore.types import Matrix\n' + INT_CONTAINERS)
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['r1'] == FLOAT and types['r2'] == FLOAT and types['r3'] == INT
    assert types['kept'] == array_of(FLOAT)
    assert [(diag.code, diag.args) for diag in table.diags] == [
        ('E0064', ('count', 'array<int>', 'a', 'array<float>')),
        ('E0064', ('total', 'array<float>', 'a', 'array<string>')),
        ('E0064', ('held', 'map<string, float>', 'm', 'map<int, int>')),
        ('E0041', ('back', 'array<int>', 'array<float>')),
    ]


def __test_a_lib_call_is_held_to_its_signature__():
    """The registry says what each lib function takes; the call has to meet it"""
    _, table = _infer(UDT_SETUP + '''
def main():
    a = lib.ta.sma(lib.close)
    b = lib.ta.sma("s", 5)
    c = lib.ta.sma(lib.close, 5.0)
    d = lib.ta.sma(lib.close, length=5)
    e = lib.ta.sma(lib.close, nosuch=5)
    f = lib.math.max(1, 2, 3)
    g = lib.plot(lib.close, title="x", color=lib.color.red)
    lib.fill(g, g, color=lib.color.red, title="band")
    return a
''')
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['d'] == FLOAT and types['f'] == INT
    assert all(types[name] == UNKNOWN for name in ('a', 'b', 'c', 'e'))
    assert _reasons(table) == ['bad-call'] * 4
    assert [(diag.code, diag.args) for diag in table.diags] == [
        ('E0061', ('ta.sma', '1', '2')),
        ('E0064', ('ta.sma', 'float', 'source', 'string')),
        ('E0064', ('ta.sma', 'int', 'length', 'float')),
        ('E0063', ('ta.sma', 'nosuch')),
    ]


def __test_an_element_put_has_to_fit_the_array__():
    """``array.push(a, v)`` puts v in: it has to be what the array holds"""
    _, table = _infer(UDT_SETUP + '''
def main():
    a = array.new_float(0)
    array.push(a, 1)
    array.set(a, 0, 2.5)
    array.push(a, na)
    array.push(a, "s")
    return array.get(a, 0)
''')
    assert _reasons(table) == ['shape-mismatch']
    assert _lines(table) == [7]
    assert table.pins_suppressed is not None
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['a'] == UNKNOWN


def __test_an_element_put_of_the_wrong_kind_is_the_only_finding__():
    """``array.insert`` and ``array.unshift`` are puts too; a fitting one is silent"""
    _, table = _infer(UDT_SETUP + '''
def main():
    a = array.new_int(0)
    array.unshift(a, 1)
    array.insert(a, 0, 2)
    array.fill(a, 3)
    return array.get(a, 0)
''')
    assert not table.diags
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['a'] == array_of(INT)


def __test_the_profile_builtins_have_types__():
    """``max``/``min`` are math's, ``print`` is a statement, ``enumerate`` an iterable"""
    _, table = _infer(UDT_SETUP + '''
def main():
    a = max(1, 2)
    b = min(1, 2.0)
    print("hi")
    for i, x in enumerate(array.new_int(0)):
        a += i
    return a + b
''')
    assert not table.diags
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['a'] == INT and types['b'] == FLOAT


def __test_a_bare_wrapper_declaration_of_an_unknown_is_one_finding__():
    """``x: Series = nosuch`` is the value's problem, reported once"""
    _, table = _infer('''
from pynecore.types import Series


def main():
    x: Series = nosuch
    return x
''')
    assert _reasons(table) == ['unknown-name']
    binding = table.binding('main', 'x')
    assert binding is not None and binding.unknown is not None
    assert (binding.unknown.line, binding.unknown.col) == (6, 16)


def __test_every_series_head_gives_a_history__():
    """``PersistentSeries`` and ``IBPersistentSeries`` are series slots too"""
    source = '''
from pynecore import lib
from pynecore.types import PersistentSeries, IBPersistentSeries, Persistent


def main():
    s: PersistentSeries[float] = lib.na(float)
    u: IBPersistentSeries[int] = 0
    p: Persistent[float] = 0.0
    a = s[1]
    b = u[1]
    c = p[1]
    return a + b + c
'''
    tree = ImportNormalizerTransformer().visit(ast.parse(source))
    table = infer_module(tree, 'probe.py')
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['a'] == FLOAT and types['b'] == INT and types['c'] == UNKNOWN
    assert _reasons(table) == ['not-series']


def __test_a_lib_constant_that_is_a_string_fits_a_string_parameter__():
    """``format.percent`` is a Format, and a Format is what Pine calls a const string"""
    _, table = _infer(UDT_SETUP + '''
def main():
    p = lib.plot(lib.close, format=lib.format.percent, precision=2)
    m = matrix.new(2, 2, 0.0)
    matrix.sort(m, 0, lib.order.descending)
    t = lib.ticker.new(lib.syminfo.prefix, lib.syminfo.ticker, lib.session.regular)
    return p
''')
    assert not table.diags
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['t'] == STR


def __test_a_bar_offset_is_an_int__():
    """``ta.highestbars`` counts bars, so ``bar_index + ta.highestbars(...)`` stays int"""
    _, table = _infer(UDT_SETUP + '''
def use(idx: int):
    return idx


def main():
    hb = lib.bar_index + lib.ta.highestbars(lib.high, 20)
    lb = lib.ta.lowestbars(20)
    a = array.new_float(0)
    v = array.get(a, lib.ta.highestbars(lib.high, 20))
    return use(hb) + use(lb) + v
''')
    assert not table.diags
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['hb'] == INT and types['lb'] == INT and types['v'] == FLOAT


def __test_a_user_overload_group_is_held_to_its_implementations__():
    """A call no implementation takes is an error before any pin"""
    _, table = _infer(UDT_SETUP + '''
@overload
def f(a: int) -> int:
    return a


@overload
def f(a: int, b: int) -> int:
    return a + b


def main():
    r1 = f()
    r2 = f(1, 2, 3, 4)
    r3 = f(1, nosuch=2)
    r4 = f("s")
    r5 = f(1, 2)
    r6 = f(1)
    return r1
''')
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['r5'] == INT and types['r6'] == INT
    assert all(types[name] == UNKNOWN for name in ('r1', 'r2', 'r3', 'r4'))
    assert _reasons(table) == ['bad-call'] * 4
    assert all((diag.code, diag.args) == ('E0065', ('f',)) for diag in table.diags)


def __test_a_constructor_is_held_to_its_fields__():
    """A UDT's fields are its constructor's parameters, defaults included"""
    _, table = _infer(UDT_SETUP + '''
@udt
class Pair:
    price: float
    count: int = 0


def main():
    a = Pair(1.0, 2, 3)
    b = Pair.new(nosuch=1)
    c = Pair(price="s")
    d = Pair()
    e = Pair(1.0, price=2.0)
    f = Pair(1.0)
    g = Pair.new(1, count=2)
    h = Pair(na, 3)
    return a
''')
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert all(types[name] == UNKNOWN for name in ('a', 'b', 'c', 'd', 'e'))
    assert all(types[name] == object_ty(class_id('test', 'Pair')) for name in ('f', 'g', 'h'))
    assert _reasons(table) == ['bad-call'] * 5
    assert [(diag.code, diag.args) for diag in table.diags] == [
        ('E0068', ('Pair', '2', '3')),
        ('E0048', ('Pair', 'nosuch')),
        ('E0070', ('Pair.price', 'float', 'string')),
        ('E0069', ('Pair', 'price')),
        ('E0066', ('price', 'Pair')),
    ]


def __test_a_map_and_a_matrix_put_are_checked_like_an_array_put__():
    """What goes into a container has to be what the container holds"""
    _, table = _infer(UDT_SETUP + '''
def main():
    mp: dict[str, float] = map.new()
    map.put(mp, "a", 1)
    prev = map.put(mp, "b", 2.5)
    m = matrix.new(2, 2, 0.0)
    matrix.set(m, 0, 0, 1)
    matrix.fill(m, 2)
    matrix.add_row(m, 0, array.new_int(2, 0))
    return prev
''')
    assert not table.diags
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['prev'] == FLOAT and types['m'] == matrix_of(FLOAT)
    assert types['mp'] == map_of(STR, FLOAT)
    for put in ('map.put(mp, "a", "x")', 'map.put(mp, 1, 1.0)', 'matrix.set(m, 0, 0, "x")',
                'matrix.fill(m, "x")', 'matrix.add_row(m, 0, array.new_string(0))'):
        _, table = _infer(UDT_SETUP + f'''
def main():
    mp: dict[str, float] = map.new()
    m = matrix.new(2, 2, 0.0)
    {put}
    return map.get(mp, "a") + matrix.get(m, 0, 0)
''')
        assert _reasons(table) == ['shape-mismatch'], put
        assert table.pins_suppressed is not None, put


def __test_a_lib_value_is_not_called__():
    """``close(1)`` reaches nothing; a module property may be called and reads the same"""
    _, table = _infer(UDT_SETUP + '''
def main():
    a = lib.close(1)
    b = lib.timeframe.period()
    c = lib.time()
    return b
''')
    assert _reasons(table) == ['unknown-lib']
    assert (table.diags[0].code, table.diags[0].args) == ('E0052', ('close',))
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['a'] == UNKNOWN and types['b'] == STR and types['c'] == INT


def __test_a_put_without_an_operand_puts_nothing__():
    """``matrix.add_row(m)`` appends an empty row; the array operand is optional"""
    _, table = _infer(UDT_SETUP + '''
def main():
    m = matrix.new(0, 3, 0.0)
    matrix.add_row(m)
    matrix.add_row(m, 0)
    matrix.add_col(m)
    return matrix.get(m, 0, 0)
''')
    assert not table.diags and table.pins_suppressed is None
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['m'] == matrix_of(FLOAT)


def __test_a_builtin_reached_by_the_method_spelling_is_held_to_its_shape__():
    """``method_call('get', a, 0)`` IS ``array.get(a, 0)``, shape included"""
    _, table = _infer(UDT_SETUP + '''
def main():
    a = array.new_float(0)
    x = method_call('get', a)
    y = method_call('get', a, 0, 1, 2)
    z = method_call('get', a, 0)
    method_call('push', a, "s")
    return z
''')
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['x'] == UNKNOWN and types['y'] == UNKNOWN and types['z'] == FLOAT
    assert _reasons(table) == ['bad-call', 'bad-call', 'shape-mismatch']


def __test_a_rewritten_lib_name_keeps_its_position__():
    """A diagnostic about ``close`` points at where ``close`` was written"""
    _, table = _infer(UDT_SETUP + '''
from pynecore.lib import close


def main():
    a = array.new_int(0)
    array.concat(a, close)
    return a
''')
    assert _reasons(table) == ['shape-mismatch']
    base = UDT_SETUP.count('\n')
    assert (table.diags[0].line - base, table.diags[0].col) == (7, 20)


def __test_the_compiled_loop_and_history_forms_are_typed__():
    """The compiled ``inline_series`` and ``pine_loop`` forms are typed like their Pine source.

    ``inline_series(expr, n)`` is ``expr[n]``; ``pine_loop`` is the counter object,
    whose ``value`` has the type of ``from`` like a ``for`` variable and whose
    ``step`` is the loop test. MEASURED on TradingView (v6): over a float ``to`` the
    counter of an int ``from`` indexes an array, and that of a float ``from`` is
    no int
    """
    tree, table = _infer(UDT_SETUP + '''
from pynecore.core.series import inline_series
from pynecore import pine_loop
from pynecore.lib import array, close


def main(length: int):
    values = array.new_float(3)
    h = inline_series(close, 1)
    k = inline_series(length, 2)
    __loop_1__ = pine_loop(1, 2)
    while __loop_1__.step(length):
        i = __loop_1__.value
    __loop_2__ = pine_loop(0, 1)
    while __loop_2__.step(2.5):
        j = __loop_2__.value
        read = array.get(values, j)
    __loop_3__ = pine_loop(0.5, 1)
    while __loop_3__.step(length):
        m = __loop_3__.value
    return h + k + i + j + m
''')
    assert not table.diags
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['h'] == FLOAT and types['k'] == INT
    assert types['__loop_1__'] == PINE_LOOP and types['__loop_2__'] == PINE_LOOP
    assert types['i'] == INT and types['j'] == INT and types['m'] == FLOAT
    steps = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == 'step']
    assert len(steps) == 3 and all(get_ty(step) == BOOL for step in steps)


def __test_a_loop_bound_that_is_not_a_number_is_reported__():
    """A string bound is a bad call, at the call; the counter it leaves untyped says so"""
    _, table = _infer('''
from pynecore import pine_loop


def main():
    __loop_1__ = pine_loop("a", 1)
    while __loop_1__.step(3):
        i = __loop_1__.value
    return i
''')
    assert _reasons(table) == ['bad-call', 'unknown-value']
    assert (table.diags[0].code, table.diags[0].args) == ('E0056', ('pine_loop', 'string'))
    assert [diag.line for diag in table.diags] == [6, 8]


def __test_the_entry_form_of_the_compiled_loop_is_typed__():
    """The entry form of ``pine_loop`` types its counter, entry test and ``enter`` call.

    ``pine_loop(from, entry=True)`` takes ``by`` through ``enter``: the counter
    has the type of the ``from`` it was built with, ``entering`` is the entry test
    and ``enter`` returns nothing
    """
    tree, table = _infer('''
from pynecore import pine_loop


def main(length: int):
    __loop_1__ = pine_loop(1, entry=True)
    while __loop_1__.step(length):
        if __loop_1__.entering:
            __loop_1__.enter(2)
            continue
        i = __loop_1__.value
    __loop_2__ = pine_loop(0.5, entry=True)
    while __loop_2__.step(3):
        if __loop_2__.entering:
            __loop_2__.enter(1)
            continue
        j = __loop_2__.value
    __loop_3__ = pine_loop(0, entry=True)
    while __loop_3__.step(2.5):
        if __loop_3__.entering:
            __loop_3__.enter()
            continue
        k = __loop_3__.value
    return i + j + k
''')
    assert not table.diags
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['i'] == INT and types['j'] == FLOAT and types['k'] == INT
    entering = [node for node in ast.walk(tree) if isinstance(node, ast.Attribute)
                and node.attr == 'entering']
    assert len(entering) == 3 and all(get_ty(node) == BOOL for node in entering)


def __test_a_loop_enter_with_too_many_arguments_is_reported__():
    """``enter`` takes at most the one ``by`` value"""
    _, table = _infer('''
from pynecore import pine_loop


def main():
    __loop_1__ = pine_loop(0, entry=True)
    while __loop_1__.step(3):
        if __loop_1__.entering:
            __loop_1__.enter(1, 2)
            continue
        i = __loop_1__.value
    return i
''')
    assert 'bad-call' in _reasons(table)
    assert any((diag.code, diag.args) == ('E0058', ('2',)) for diag in table.diags)


def __test_a_put_takes_an_unchecked_operand__():
    """``None``, a bare object or a typeless na goes into a container unchecked.

    ``None``, a bare object and a typeless na go into a container unchecked, the way a
    declaration takes them; an UNKNOWN operand stays a report
    """
    _, table = _infer(UDT_SETUP + '''
from pynecore.types import Map


def main():
    a = array.new_int(0)
    array.push(a, None)
    array.push(a, lib.math.floor)
    m: Map[int, int] = map.new()
    map.put(m, None, 1)
    x = matrix.new(1, 1, 0)
    matrix.add_row(x, None)
    return a
''')
    assert not table.diags
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['a'] == array_of(INT)
    _, table = _infer(UDT_SETUP + '''
def main(n):
    a = array.new_int(0)
    array.push(a, n)
    return a
''')
    assert 'unknown-value' in _reasons(table)
    assert table.bindings['main']['a'].ty == UNKNOWN


def __test_a_failing_put_in_value_position_is_reported_once__():
    """A put whose operand does not fit is reported once, however it is spelled or used.

    The operand that does not fit is the one cause, whether the put's result is used
    and however the put is spelled
    """
    _, table = _infer(UDT_SETUP + '''
def main():
    a = array.new_int(0)
    x = array.push(a, "s")
    b = array.new_int(0)
    y = method_call('push', b, "s")
    return x, y
''')
    assert _reasons(table) == ['shape-mismatch', 'shape-mismatch']
    assert _lines(table) == [4, 6]


def __test_a_function_selector_naming_a_group_is_typed_like_the_direct_call__():
    """A ``method_call`` naming a function group is typed and pinned like the direct call.

    ``method_call(scale, 2, 3)`` selects the implementation the receiver and the
    arguments pin, and stamps that pin on the plumbing for its anchor to bind the group
    with, exactly where the direct spelling would carry one; a call no implementation
    takes is a bad call of the METHOD, and one the group cannot settle statically reads
    as the direct spelling does, named after the method
    """
    tree, table = _infer(UDT_SETUP + '''
from pynecore.core.overload import overload


@overload
def getType(this: int) -> str:
    return "int"


@overload
def getType(this: float) -> str:
    return "float"


@overload
def scale(this: int, by: int) -> int:
    return this * by


@overload
def scale(this: float, by: float) -> float:
    return this * by


def main():
    d = 1.0
    x = method_call(getType, d)
    y = method_call(scale, 2, 3)
    z = method_call(scale, 2.0, 3.0)
    w = method_call(scale, "s", 3)
''')
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['x'] == STR and types['y'] == INT
    assert types['z'] == FLOAT and types['w'] == UNKNOWN
    assert sorted(_reasons(table)) == ['bad-call']
    found = sorted((diag.code, diag.args) for diag in table.diags)
    assert found == [('E0065', ('scale',))]
    pins = {node.targets[0].id: get_pin(node.value) for node in ast.walk(tree)
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name) and node.value.func.id == 'method_call'}
    assert pins == {'x': 'f=1', 'y': 'ii=0', 'z': 'ff=1', 'w': None}


def __test_a_builtin_winning_a_closure_method_call_takes_no_captures__(tmp_path):
    """A builtin winning a closure's ``method_call`` takes none of the closure's captures.

    A nested method named like the builtin its receiver reaches runs the BUILTIN,
    which takes none of the captures the closure pass threads after the receiver:
    ``method_call(get, values, offset, 0)`` is ``array.get(values, 0)``, a float and
    no bad call
    """
    path = _write(tmp_path, 'shp_closure_builtin', '''"""
@pyne
"""
from pynecore.core.pine_method import method, method_call
from pynecore.lib import array, script


@script.indicator("t")
def main():
    offset: int = 1
    values = array.new_float()

    @method
    def get(this: list[float], i: int) -> float:
        return array.get(this, i + offset)

    x = method_call(get, values, 0)
''')
    tree, table = _analysed(path)
    call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name) and node.func.id == 'method_call')
    assert ast.unparse(call) == 'method_call(get, values, offset, 0)'
    assert getattr(call, 'pyne_closure_args') == ('offset',)
    assert get_ty(call) == FLOAT
    assert [diag.message for diag in table.diags] == []


def __test_an_unpacked_receiver_hands_the_captures_over_by_name__(tmp_path):
    """With an unpacked receiver, a method's captures go in the ``__pyne_captures__`` keyword.

    An unpacked receiver leaves no position after it, so the closure pass hands a
    method's captures over in the ``__pyne_captures__`` keyword the dispatcher keeps
    for the method alone: a visible keyword named like a capture is never taken for
    one, and the call carries no positional capture names for the type pass
    """
    path = _write(tmp_path, 'shp_closure_unpacked', '''"""
@pyne
"""
from pynecore.core.pine_method import method, method_call
from pynecore.lib import array, script


@script.indicator("t")
def main():
    index: int = 1
    values = array.new_float()
    pair = [values]

    @method
    def get(this: list[float], i: int) -> float:
        return array.get(this, i + index)

    x = method_call(get, *pair, index=0)
''')
    tree, _ = _analysed(path)
    call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name) and node.func.id == 'method_call')
    assert ast.unparse(call) == 'method_call(get, *pair, index=0, __pyne_captures__=(index,))'
    assert not hasattr(call, 'pyne_closure_args')

def __test_a_method_call_that_reaches_no_method_names_the_method__():
    """The plumbing is always there: what is missing is a method of the receiver"""
    _, table = _infer(UDT_SETUP + '''
def bump(this: int) -> int:
    return this + 1


bump = 3


def main(n):
    p = Pivot(1.0, 2)
    a = method_call('copy', p)
    b = method_call(bump, 1)
    c = method_call('copy', n)
    return a, b, c
''')
    # ``n`` is reported as an unannotated parameter; the method call on it says
    # nothing new, its receiver's UNKNOWN carries the provenance
    assert _reasons(table) == ['unknown-method', 'rebound-name', 'unannotated-param']
    assert (table.diags[0].code, table.diags[0].args) == ('E0053', ('copy', 'Pivot'))
    assert (table.diags[1].code, table.diags[1].args) == ('E0030', ('bump',))
    assert _lines(table)[:2] == [11, 12]
    assert not any('method_call' in diag.message for diag in table.diags)


def __test_a_split_persistent_series_declaration_keeps_its_position__(tmp_path):
    """Both halves of a split ``PersistentSeries`` declaration keep the written line.

    ``a: PersistentSeries[T] = v`` is split into a Persistent and a Series half; a
    diagnostic on either half points at the line the user wrote, never at 0
    """
    path = _write(tmp_path, 'shp_r6_pseries', '''
"""
@pyne
"""
from pynecore.lib import na, plot
from pynecore.types import Label, Line, PersistentSeries, Series


def main():
    a: PersistentSeries[Label] = na(Line)
    b: Series[Label] = na(Line)
    plot(1)
''')
    _, table = _analysed(path)
    mismatches = [diag for diag in table.diags
                  if diag.origin is not None and diag.origin.reason == 'type-mismatch']
    assert [(diag.line, diag.col) for diag in mismatches] == [(10, 4), (11, 4)]
    assert all(diag.line for diag in table.diags)

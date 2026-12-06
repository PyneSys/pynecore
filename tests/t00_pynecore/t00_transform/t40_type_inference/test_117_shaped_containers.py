"""
Shaped types of containers: element-typed reads, loops and the shaped pin.

Every container form is typed by its element, a for loop takes the element type,
and an element read pins the call it feeds, end to end.
"""
import ast
import sys
from pathlib import Path

import pytest

from ...pine_analysis import analyse_module
from pynecore.core.instance_state import _make_state
from pynecore.transformers import module_interface
from pynecore.transformers.function_isolation import FunctionIsolationTransformer
from pynecore.transformers.import_normalizer import ImportNormalizerTransformer
from pynecore.transformers.layout_emit import apply_layout
from pynecore.transformers.persistent import PersistentTransformer
from pynecore.transformers.pine_type_infer import infer_module
from pynecore.transformers.pine_type_rules import (
    FLOAT, INT, OBJECT, STR, UNKNOWN, array_of, class_id, get_pin, get_ty, map_of, matrix_of,
    object_ty, ternary_takes_first,
)
from pynecore.transformers.pine_type_table import PineTypeTable
from pynecore.transformers.pine_type_transformer import PineTypeTransformer
from pynecore.transformers.series import SeriesTransformer
from pynecore.transformers.slot_layout import ModuleLayout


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

#: The class ids the setup declares, for a module analysed under ``'test'``.
PIVOT = object_ty(class_id('test', 'Pivot'))


# --- 5. containers ---------------------------------------------------------

# Every override form the container families are typed by, at least once each.
# The element-typed reads are MEASURED on TradingView (``shape_probe1``,
# ``shape_probe3``-``shape_probe5``, FX:EURUSD@60): an ``array<int>`` answers
# int for every reduction the probes reached -- ``avg``, ``sum``, ``median``,
# ``percentile_linear_interpolation`` included -- with ``array.covariance``
# the single float exception, which is why it carries no override.
@pytest.mark.parametrize("expression,expected", [
    # 'elem0': the element of the first argument
    ('array.get(ai, 0)', INT),
    ('array.first(af)', FLOAT),
    ('array.pop(ai)', INT),
    ('array.max(ai)', INT),
    ('array.avg(ai)', INT),
    ('array.median(af)', FLOAT),
    ('array.percentile_linear_interpolation(ai, 50)', INT),
    ('matrix.get(mi, 0, 0)', INT),
    ('matrix.avg(mf)', FLOAT),
    # The one measured exception, which keeps the registry's own answer
    ('array.covariance(ai, ai)', FLOAT),
    # 'same_array0' / 'same_matrix0': the argument's whole shape comes back
    ('array.slice(ai, 0, 2)', array_of(INT)),
    ('array.copy(af)', array_of(FLOAT)),
    ('array.abs(af)', array_of(FLOAT)),
    ('matrix.transpose(mi)', matrix_of(INT)),
    ('matrix.submatrix(mf, 0, 1, 0, 1)', matrix_of(FLOAT)),
    ('map.copy(mp)', map_of(STR, FLOAT)),
    # 'array_of_arg1' / 'matrix_of_arg2': the INITIAL value types the container
    ('array.new(3, 0)', array_of(INT)),
    ('array.new(3, 0.0)', array_of(FLOAT)),
    ('array.new(3, Pivot(1.0, 2, "x"))', array_of(PIVOT)),
    ('matrix.new(2, 2, 0.0)', matrix_of(FLOAT)),
    # 'array_of_join_args': the items do, joined the way a variable would be
    ('array.from_items(1, 2, 3)', array_of(INT)),
    ('array.from_items(1, 2.0)', array_of(FLOAT)),
    # 'array_of_elem0': a row of a matrix is an array of its elements
    ('matrix.row(mi, 0)', array_of(INT)),
    ('matrix.eigenvalues(mf)', array_of(FLOAT)),
    # The eigen results of an int matrix stay int-typed, whatever values they hold
    ('matrix.eigenvalues(mi)', array_of(INT)),
    ('matrix.eigenvectors(mi)', matrix_of(INT)),
    # 'matrix_mult': matrix x matrix is a matrix, matrix x array is an array,
    # matrix x scalar is a matrix
    ('matrix.mult(mi, mi)', matrix_of(INT)),
    ('matrix.mult(mi, ai)', array_of(INT)),
    ('matrix.mult(mi, 2)', matrix_of(INT)),
    # 'map_value0' / 'array_of_map_keys0' / 'array_of_map_values0'
    ('map.get(mp, "a")', FLOAT),
    ('map.put(mp, "a", 1.0)', FLOAT),
    ('map.keys(mp)', array_of(STR)),
    ('map.values(mp)', array_of(FLOAT)),
])
def __test_every_container_form_is_element_typed__(expression: str, expected: str):
    """A container read answers the element type, which is what Pine says it is"""
    source = UDT_SETUP + f'''
ai = array.new_int(3, 0)
af = array.new_float(3, 0.0)
mi = matrix.new(2, 2, 0)
mf: Matrix[float] = matrix.new(2, 2, 0.0)
mp: dict[str, float] = map.new()
value = {expression}
'''
    assert _types('from pynecore.types import Matrix\n' + source)['value'] == expected


def __test_a_matrix_product_needs_to_know_what_it_multiplies__():
    """
    Which container comes out of ``matrix.mult`` is the SECOND operand's answer.

    A matrix by a matrix or a scalar is a matrix, a matrix by an array is an
    array -- so an operand that could be either at run time settles nothing,
    and the shape declines rather than claim the matrix one. The registry's
    own return still answers the call.
    """
    types = _types('''
from pynecore.lib import matrix

mi = matrix.new(2, 2, 0)


def main(opaque, empty: dict):
    unknown_operand = matrix.mult(mi, opaque)
    classless_operand = matrix.mult(mi, empty)
    return unknown_operand, classless_operand
''', 'main')
    assert types['unknown_operand'] == OBJECT
    assert types['classless_operand'] == OBJECT


def __test_a_container_of_unknown_element_still_answers_what_it_can__():
    """
    The shape DECLINES rather than overrides where it knows nothing.

    An override that answered from an unshaped container would replace the
    registry's own return with UNKNOWN -- so where there is no shape to read,
    the call falls through to the lib annotation exactly as before.
    """
    types = _types('''
from pynecore.lib import array


def opaque(xs):
    return array.avg(xs), array.get(xs, 0)


mean = array.avg(opaque)
''')
    # ``array.avg``'s own annotation is float; only a SHAPED argument moves it
    assert types['mean'] == FLOAT


def __test_a_nested_shape_is_read_one_layer_at_a_time__():
    """``map<string, array<float>>`` holds float arrays, and they hold floats"""
    types = _types('''
from pynecore.lib import array, map

nested: dict[str, list[float]] = {}
values = map.get(nested, "a")
first = array.get(values, 0)
keys = map.keys(nested)
one_key = array.get(keys, 0)
''')
    assert types['nested'] == map_of(STR, array_of(FLOAT))
    assert types['values'] == array_of(FLOAT)
    assert types['first'] == FLOAT
    assert types['keys'] == array_of(STR)
    assert types['one_key'] == STR


def __test_a_for_loop_takes_the_element_type__():
    """``for v in arr`` binds one element, whatever the container holds"""
    types = _types(UDT_SETUP + '''
def main():
    ai = array.new_int(3, 0)
    ps = array.new(2, Pivot(1.0, 2, "x"))
    seen = 0
    for v in ai:
        seen = v
    for p in ps:
        price = p.price
    for i, w in enumerate(ai):
        pair = i + w
    return seen
''', 'main')
    assert types['v'] == INT
    assert types['p'] == PIVOT
    assert types['price'] == FLOAT
    assert (types['i'], types['w']) == (INT, INT)


def __test_a_for_loop_over_a_matrix_takes_the_row_type__():
    """``for row in m`` binds one ROW of the matrix, an array of its element type"""
    types = _types(UDT_SETUP + '''
def main():
    m = matrix.new(2, 3, 0.0)
    total = 0.0
    for row in m:
        cell = array.get(row, 0)
        total = cell
    for i, r in enumerate(m):
        width = array.size(r)
    return total
''', 'main')
    assert types['m'] == matrix_of(FLOAT)
    assert types['row'] == array_of(FLOAT)
    assert types['cell'] == FLOAT
    assert (types['i'], types['r']) == (INT, array_of(FLOAT))


# --- 6. end to end ---------------------------------------------------------

def __test_an_element_read_pins_the_call_it_feeds__(tmp_path, monkeypatch):
    """
    The pipeline's own answer: ``array.get`` on an ``array<int>`` is int.

    ``ta.highest(close, array.get(a, 0))`` is a float and an int-typed
    argument, so the site pins ``'fi'`` -- which it could not do while the
    element type was lost at the ``get``.
    """
    monkeypatch.syspath_prepend(tmp_path)
    path = _write(tmp_path, 'shp_pin_mod', '''"""
@pyne
"""
from pynecore.lib import array, close, ta


def main(n: int):
    a = array.new_int(1, n)
    return ta.highest(close, array.get(a, 0))
''')
    tree, _ = _analysed(path)
    call = [node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == 'lib.ta.highest'][-1]

    assert [get_ty(arg) for arg in call.args] == [FLOAT, INT]
    assert get_pin(call) == 'fi=0'


#: An int-TYPED element with a fractional VALUE: the one case where the static
#: answer and the runtime's value-driven one differ, so it is what proves the
#: element type reached the dispatcher.
PIN_SRC = '''
from pynecore.core.overload import overload
from pynecore.lib import array


@overload
def f(x: int) -> float:
    return 1.0


@overload
def f(x: float) -> float:
    return 2.0


def main(n: int):
    a = array.new_int(1, n)
    return f(array.get(a, 0) / 8)
'''


def _run(source: str, mod_name: str) -> dict:
    """Run the slot mini pipeline WITH the type pass and exec the result.

    :param source: Pyne-style module source
    :param mod_name: Unique module name (isolates the overload registry)
    :return: The exec'd module namespace
    """
    tree = ImportNormalizerTransformer().visit(ast.parse(source))
    layout = ModuleLayout()
    tree = PineTypeTransformer(None).visit(tree)
    tree = SeriesTransformer(layout).visit(tree)
    tree = PersistentTransformer(layout).visit(tree)
    tree = FunctionIsolationTransformer(layout).visit(tree)
    tree = apply_layout(tree, layout)
    ast.fix_missing_locations(tree)
    ns: dict = {'__name__': mod_name}
    exec(compile(tree, '<shaped-type-test>', 'exec'), ns)  # noqa: S102
    return ns


def __test_the_element_type_reaches_the_dispatcher__():
    """``array.get(a, 0) / 8`` is int-typed and 1.75-valued: the int one wins"""
    ns = _run(PIN_SRC, 'shp_e2e_a')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == 1.0


def __test_the_shaped_pin_can_be_switched_off__(monkeypatch):
    """``PYNE_NO_TYPE_PIN=1`` runs the same script on value dispatch"""
    monkeypatch.setenv('PYNE_NO_TYPE_PIN', '1')
    ns = _run(PIN_SRC, 'shp_e2e_b')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == 2.0


def __test_two_shapes_meeting_is_reported_in_pine_spelling__():
    """A variable Pine would reject is UNKNOWN, and the message names both types"""
    _, table = _infer('''
from pynecore.lib import array


def main(flag: bool):
    a = array.new_int(1, 0)
    if flag:
        a = array.new_float(1, 0.0)
    t = array.new_int(1, 0) if flag else array.new_float(1, 0.0)
    return a, t
''')
    assert [(diag.code, diag.args, diag.fix) for diag in table.diags] == [
        ('E0023', ('`a`', 'array<int>', 'array<float>'), 'make both branches the same type'),
        ('E0023', ('the ternary', 'array<int>', 'array<float>'), 'make both branches the same type'),
    ]
    assert {diag.origin.reason for diag in table.diags if diag.origin is not None} \
        == {'shape-mismatch'}
    types = _types('''
from pynecore.lib import array


def main(flag: bool):
    a = array.new_int(1, 0)
    if flag:
        a = array.new_float(1, 0.0)
    return a
''', 'main')
    assert types['a'] == UNKNOWN


TERNARY_SRC = '''
from pynecore.lib import array, map, matrix


def main(flag: bool):
    floats = array.new_float(1, 0.0)
    ints = array.new_int(1, 0)
    first = floats if flag else ints
    second = ints if flag else floats
    grid = matrix.new(1, 1, 0.0) if flag else matrix.new(1, 1, 0)
    texts = array.new_string(1, '') if flag else ints
    bools = floats if flag else array.new_bool(1, False)
    return first, second, grid, texts, bools
'''


def __test_a_float_container_before_an_int_one_is_the_ternarys_type__():
    """A ternary of a float container then an int container is the float container.

    MEASURED on TradingView: ``cond ? floats : ints`` is the float container;
    the other order and every other element pair are still a conflict
    """
    types = _types(TERNARY_SRC, 'main')
    assert types['first'] == array_of(FLOAT)
    assert types['grid'] == matrix_of(FLOAT)
    assert types['second'] == types['texts'] == types['bools'] == UNKNOWN
    _, table = _infer(TERNARY_SRC)
    assert [(diag.code, diag.args[1:]) for diag in table.diags] == [
        ('E0023', ('array<int>', 'array<float>')),
        ('E0023', ('array<string>', 'array<int>')),
        ('E0023', ('array<float>', 'array<bool>')),
    ]


@pytest.mark.parametrize("body,orelse,expected", [
    ('a:f', 'a:i', True), ('m:f', 'm:i', True), ('M:s:f', 'M:s:i', True),
    # The other order, another element pair, another key, two different containers
    ('a:i', 'a:f', False), ('a:f', 'a:b', False), ('a:s', 'a:i', False),
    ('M:s:f', 'M:i:i', False), ('a:f', 'm:i', False), ('a:f', 'a:f', False),
    # Scalars join by the ordinary rule
    ('f', 'i', False),
])
def __test_which_ternary_takes_its_first_branch__(body: str, orelse: str, expected: bool):
    """ ``ternary_takes_first``: a float array, matrix or map value before the int one """
    assert ternary_takes_first(body, orelse) is expected

"""
The static overload pin: TradingView resolves an overload from the TYPE.

Pine's ``int`` is a static type only, so ``14 / 8`` is int-TYPED while its
value is 1.75. A dispatcher that looks at values therefore widens such an
argument to the float implementation, while TradingView picks the int one --
the single divergence the measured 16-case table in
``work/tv-int-tipus-reverse-engineering.md`` records (it stood at 14/16).

The pin closes it without duplicating the selector: the type pass writes one
type character per positional argument onto the call site, the binder turns
those characters back into witness values, and the ORDINARY ``_select`` runs
on them once per anchor. Static and dynamic dispatch are the same code, so
they cannot drift apart.
"""
import ast

import pytest

from pynecore.core.instance_state import _make_state
from pynecore.core.overload import Implementation, _anchored  # noqa: internal API
from pynecore.errorcodes import WrongOperandTypeError
from pynecore.transformers.function_isolation import FunctionIsolationTransformer
from pynecore.transformers.import_normalizer import ImportNormalizerTransformer
from pynecore.transformers.layout_emit import apply_layout
from pynecore.transformers.persistent import PersistentTransformer
from pynecore.transformers.pine_type_infer import infer_module
from pynecore.transformers.pine_type_rules import get_pin, get_ty
from pynecore.transformers.pine_type_transformer import PineTypeTransformer
from pynecore.transformers.series import SeriesTransformer
from pynecore.transformers.slot_layout import ModuleLayout


# The reverse-engineering probe (``ovl2.pine``, FX:EURUSD@60) AS COMPILED: this
# is PyneComp's output verbatim, with only the measured argument substituted.
# The compiled shape is what has to be typed, and it differs from hand-written
# Pyne in ways that decide the answer -- the inputs arrive as unannotated
# parameter DEFAULTS, and a Pine cast arrives as ``cast_int``. ``z`` is 0 on
# every bar but not statically so, which is what stops the folder.
MEASURED_SETUP = '''
from pynecore.core.overload import overload
from pynecore.core.pine_cast import cast_int
from pynecore.lib import bar_index, close, input, math, na, script, time


@script.indicator("ovl2")
def main(
    R=input.int(14)
):
    @overload
    def f(x: int):
        return 1.0

    @overload
    def f(x: float):
        return 2.0

    z = 0 if bar_index >= 0 else 1
    na_i: int = na(int)
    na_f: float = na(float)
    result = f({expression})
'''


def _call_site(source: str, callee: str = 'f') -> tuple[ast.Call, list]:
    """Infer a snippet and return one call's node and the table's call sites.

    Import normalization runs first, as it does in the pipeline: it is what
    turns ``bar_index`` and ``math.round`` into the ``lib.*`` spellings the
    registry is keyed by.

    :param source: Module source to infer.
    :param callee: Name of the call to return the node of (last occurrence).
    :return: (the call node, every recorded call site)
    """
    tree = ImportNormalizerTransformer().visit(ast.parse(source))
    table = infer_module(tree, 'test')
    found = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and ast.unparse(node.func) == callee]
    return found[-1], table.calls


# Every row is MEASURED on TradingView; the type is what the chart reported for
# the argument, and the implementation follows from it.
@pytest.mark.parametrize("expression,expected", [
    ('R + z', 'i'),
    # The two rows that used to fail: int / int keeps the int TYPE while the
    # value goes fractional (1.75) or stays exact (2.0) -- neither is a float
    ('(R + z) / 8', 'i'),
    ('(R + z) / 7', 'i'),
    ('na_i', 'i'),
    ('na_f', 'f'),
    ('bar_index', 'i'),
    ('math.round(close)', 'i'),
    ('math.round(close, 2)', 'f'),
    ('math.floor(close)', 'i'),
    ('time', 'i'),
    ('(R + z) * 1.0', 'f'),
    ('cast_int(close)', 'i'),
    ('(R + z) % 4', 'i'),
    ('-(R + z)', 'i'),
    ('math.max(R + z, 2)', 'i'),
    ('math.abs(R + z)', 'i'),
])
def __test_the_measured_overload_table__(expression: str, expected: str):
    """ The argument carries TradingView's type, and the pin names its implementation """
    node, calls = _call_site(MEASURED_SETUP.format(expression=expression))
    assert get_ty(node.args[0]) == expected, expression
    pin = [call.pin for call in calls if call.callee == 'f'][-1]
    # The pin names the implementation of that type by its registration index
    assert pin == ('i=0' if expected == 'i' else 'f=1'), expression
    assert get_pin(node) == pin


def __test_only_an_overload_group_is_pinned__():
    """ A single implementation has nothing to choose between """
    node, calls = _call_site('''
from pynecore import lib

def g(x: int) -> float:
    return 1.0

R = lib.input.int(14)
result = g(R / 8)
''', 'g')
    assert get_pin(node) is None
    assert [call.pin for call in calls if call.callee == 'g'] == [None]


def __test_a_lib_overload_group_is_pinned__():
    """ The registry's overload groups are pinnable the same way """
    node, _ = _call_site('''
from pynecore import lib
R = lib.input.int(14)
result = lib.ta.highest(R / 8)
''', 'lib.ta.highest')
    # ... and name the implementation they resolve to: the length-only one
    assert get_pin(node) == 'i=1'


@pytest.mark.parametrize("call,pin", [
    ('f(x=R / 8)', '=0'),       # a keyword is decided by its type too
    ('f(*args)', None),         # an unpacking hides which position is which
    ('f(array.new_float(1))', None),  # no implementation takes an array
    ('f(first)', 'f=1'),        # the first element of a float array is a float
])
def __test_the_unpinnable_shapes__(call: str, pin: str | None):
    """ A shape the static types do not decide is declined, never guessed """
    node, _ = _call_site(MEASURED_SETUP.replace(
        'import bar_index', 'import array, bar_index').format(expression='R').replace(
        'result = f(R)',
        'args = [1]\n'
        '    first = array.first(array.new_float(1))\n'
        f'    result = {call}'))
    assert get_pin(node) == pin


# --- emission ------------------------------------------------------------


def _transform(source: str, mod_name: str) -> tuple[dict, str]:
    """Run the slot mini pipeline WITH the type pass and exec the result.

    The type pass sits exactly where the real pipeline puts it: after the
    closure arguments, before the series and isolation passes.

    :param source: Pyne-style module source.
    :param mod_name: Unique module name (isolates the overload registry).
    :return: (exec'd module namespace, unparsed transformed source)
    """
    tree = ast.parse(source)
    layout = ModuleLayout()
    tree = PineTypeTransformer(None).visit(tree)
    tree = SeriesTransformer(layout).visit(tree)
    tree = PersistentTransformer(layout).visit(tree)
    tree = FunctionIsolationTransformer(layout).visit(tree)
    tree = apply_layout(tree, layout)
    ast.fix_missing_locations(tree)
    ns: dict = {'__name__': mod_name}
    exec(compile(tree, '<overload-pin-test>', 'exec'), ns)  # noqa: S102
    return ns, ast.unparse(tree)


PIN_SRC = '''
from pynecore.core.overload import overload

@overload
def f(x: int) -> float:
    return 1.0

@overload
def f(x: float) -> float:
    return 2.0
'''


def __test_the_pin_reaches_the_binder__():
    """ Each site carries the type characters and the index of its implementation """
    _, dump = _transform(PIN_SRC + '''
def main(r: int):
    return f(r / 8), f(r * 1.0)
''', 'pin_mod_a')
    assert "__bind_any·__(__state__, 0, f, 'i=0')" in dump
    assert "__bind_any·__(__state__, 1, f, 'f=1')" in dump


def __test_the_loop_and_comprehension_forms_carry_it_too__():
    """ The helper-only shapes take the pin in the same trailing position """
    _, dump = _transform(PIN_SRC + '''
def main(r: int):
    for _ in range(2):
        f(r / 8)
    return [f(r / 8) for _ in [0]]
''', 'pin_mod_b')
    assert "__bind_loop·__(__state__, 0, f, 'i=0')" in dump
    assert "__bind_loop·__(__state__, 1, f, 'i=0')" in dump

    # A comprehension ITERABLE forbids the walrus guard, so the whole site
    # folds into the slot helper -- which takes the pin in that position too
    _, dump = _transform(PIN_SRC.replace('-> float', '-> list')
                         .replace('return 1.0', 'return [1.0]')
                         .replace('return 2.0', 'return [2.0]') + '''
def main(r: int):
    return [v for v in f(r / 8)]
''', 'pin_mod_b2')
    assert "__bind_slot·__(__state__, 0, f, 'i=0')" in dump


# --- runtime -------------------------------------------------------------


def __test_the_pin_dispatches_on_the_type_not_the_value__():
    """ ``r / 8`` is int-typed with a fractional value: the int one wins """
    ns, _ = _transform(PIN_SRC + '''
def main(r: int):
    return f(r / 8), f(r * 1.0), f(r + 1)
''', 'pin_mod_c')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == (1.0, 2.0, 1.0)


def __test_the_pin_can_be_switched_off__(monkeypatch):
    """ ``PYNE_NO_TYPE_PIN=1`` dispatches from the values alone again """
    monkeypatch.setenv('PYNE_NO_TYPE_PIN', '1')
    ns, _ = _transform(PIN_SRC + '''
def main(r: int):
    return f(r / 8), f(r * 1.0), f(r + 1)
''', 'pin_mod_d')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == (2.0, 2.0, 1.0)


def __test_the_pinned_anchor_keeps_its_instance_state__():
    """ A pinned anchor binds the implementation's state vector like any other """
    ns, _ = _transform('''
from pynecore import Persistent
from pynecore.core.overload import overload

@overload
def acc(x: int) -> int:
    total: Persistent[int] = 0
    total += 1
    return total

@overload
def acc(x: str) -> int:
    return -1

def main(r: int):
    return acc(r / 8)
''', 'pin_mod_e')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == 1
    assert ns['main'](state, 14) == 2
    assert ns['main'](state, 14) == 3


DISAGREEING_GROUP = '''
from pynecore.core.overload import overload

@overload
def h(x: int) -> int:
    return 1

@overload
def h(x: float) -> float:
    return 1.0
'''


def __test_a_group_types_a_call_only_where_it_agrees__():
    """
    A group whose implementations return different types is UNKNOWN.

    Pine resolves the overload statically, so exactly one return IS the call's
    type -- but this pass does not run the selector, so it cannot say which.
    Joining them instead would produce a float where TradingView has an int,
    and that guess would then decide things (see the test below).
    """
    agreeing = infer_module(ast.parse(DISAGREEING_GROUP.replace('-> int', '-> float')
                                      .replace('return 1\n', 'return 1.0\n')), 'test')
    assert agreeing.funcs['h'].ret == 'f'
    assert infer_module(ast.parse(DISAGREEING_GROUP), 'test').funcs['h'].ret == '?'


def __test_a_pinned_group_feeds_the_outer_pin_with_the_selected_return__():
    """
    A SELECTED return may reach an outer pin; a guessed one may not.

    ``g(h(r), r)``: TradingView resolves ``h`` to its int implementation, so
    the first argument of ``g`` is an int and ``g`` resolves to ``(int, int)``.
    The inner site is pinned ``'i'``, which is the selector's exact pass having
    already named that implementation -- so its int return is the call's type,
    and the outer pin follows from a decision, not from a join. A JOINED ``h``
    would make the argument a float, pin ``g`` as ``'fi'`` and select the
    implementation NEITHER TradingView nor the value-driven dispatch picks.
    """
    source = DISAGREEING_GROUP + '''
@overload
def g(a: int, b: int) -> str:
    return 'A'

@overload
def g(a: float, b: int) -> str:
    return 'B'

def main(r: int):
    return g(h(r), r)
'''
    table = infer_module(ast.parse(source), 'test')
    assert [call.pin for call in table.calls if call.callee == 'h'] == ['i=0']
    assert [call.ty for call in table.calls if call.callee == 'h'] == ['i']
    assert [call.pin for call in table.calls if call.callee == 'g'] == ['ii=0']

    ns, _ = _transform(source, 'pin_mod_join')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == 'A'


def __test_a_later_pass_erases_the_pin_it_no_longer_stands_behind__():
    """
    The loop fixpoint walks a body twice; the second walk decides.

    ``total`` starts int and widens to float over the loop, so the first walk
    pins the int implementation and the second the float one: a stamp left
    over from the first would emit a pin the inference itself rejected, and the
    site would keep calling the int implementation for the rest of the run.
    """
    source = '''
from pynecore.core.overload import overload

@overload
def g(x: int) -> str:
    return 'int-impl'

@overload
def g(x: float) -> str:
    return 'float-impl'

def main(n: int):
    total = 0
    out = []
    for _ in range(n):
        out.append(g(total))
        total = total + 0.5
    return out
'''
    tree = ast.parse(source)
    table = infer_module(tree, 'test')
    # The last walk is the verdict, and the node has to carry that one
    assert [call.pin for call in table.calls if call.callee == 'g'][-1] == 'f=1'
    call = [node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'g'][0]
    assert get_pin(call) == 'f=1'

    ns, _ = _transform(source, 'pin_mod_loop')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    # The float-typed ``total`` runs the float implementation from the first bar,
    # while it still holds the Python int 0
    assert ns['main'](state, 3) == ['float-impl', 'float-impl', 'float-impl']


def _witness_group():
    """A two-implementation group built without the decorator, for the guards."""
    def wide(x: float) -> str:
        return 'float'
    return [Implementation(wide)]


def __test_the_pinned_route_falls_back_to_the_values__():
    """ A shape the pin was not computed for decides the old way """
    impls = _witness_group()
    bound = _anchored(impls, 'test.guard', pin='i=0')
    # The only implementation takes the int witness by widening
    assert bound(1) == 'float'
    # A keyword spelling and a different arity are not that shape
    assert bound(x=1) == 'float'
    with pytest.raises(WrongOperandTypeError):
        bound(1, 2)

    def narrow(x: int) -> str:
        return 'int'
    impls.append(Implementation(narrow))
    # The group grew after the bind, so the pin's answer is stale: the values
    # decide again, and they find the implementation that was not there yet
    assert bound(1) == 'int'


def __test_an_unresolvable_pin_leaves_the_dispatch_alone__():
    """ A pin no implementation answers is dropped, not raised on """
    bound = _anchored(_witness_group(), 'test.unresolvable', pin='s')
    assert bound(1.0) == 'float'

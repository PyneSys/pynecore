"""
The static decision of an overload call, and keyword calls.

A call whose argument types decide nothing stays undecided, an argument of
unknown type decides nothing, a known class at a wildcard position is read by its
type, and keyword calls are pinned by their types.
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
from pynecore.transformers.pine_type_rules import class_id, get_pin, get_ty, object_ty
from pynecore.transformers.pine_type_table import PineTypeTable
from pynecore.transformers.pine_type_transformer import PineTypeTransformer
from pynecore.transformers.series import SeriesTransformer
from pynecore.transformers.slot_layout import ModuleLayout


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


# --- the static decision ---------------------------------------------------

#: A group whose second position is a class the pin has no witness for:
#: ``(int, A)`` and ``(str, B)``
CLASS_POSITION_GROUP = '''
from pynecore.core.overload import overload
from pynecore.core.pine_udt import udt

@udt
class A:
    v: int = 0

@udt
class B:
    v: int = 0

def make(which: int):
    return B() if which else A()

@overload
def kind(n: int, a: A) -> str:
    return 'int-a'

@overload
def kind(s: str, b: B) -> str:
    return 'str-b'
'''


def __test_a_call_without_an_int_argument_names_its_implementation__():
    """ A string argument decides the group as an int one does: the pin names it """
    node, _ = _call_site('''
from pynecore import lib
result = lib.timestamp("2024-01-01 00:00")
''', 'lib.timestamp')
    assert get_pin(node) == 's=0'


def __test_an_argument_of_unknown_type_decides_nothing__():
    """An argument of unknown type leaves the call unpinned and reported.

    A value that is an ``A`` or a ``B`` has no known type: the call carries no
    pin, even where its int argument alone would name one implementation, and is
    reported
    """
    tree = ast.parse(CLASS_POSITION_GROUP + '''
def main(which: int):
    return kind(1, make(which))
''')
    table = infer_module(tree, 'test')
    call = next(node for node in ast.walk(tree)
                if isinstance(node, ast.Call) and ast.unparse(node.func) == 'kind')
    assert get_pin(call) is None
    found = [(diag.code, diag.args) for diag in table.diags if diag.code in ('E0071', 'E0072')]
    assert found == [('E0071', ('2', 'kind'))]


def __test_a_known_class_at_a_wildcard_position_is_read_by_its_type__():
    """ A udt argument is known: the pin's wildcard is read by its class and indexed """
    tree = ast.parse(CLASS_POSITION_GROUP + '''
def main():
    return kind(1, A()), kind("s", B())
''')
    table = infer_module(tree, 'test')
    pins = [get_pin(node) for node in ast.walk(tree)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == 'kind']
    assert pins == ['i*=0', 's*=1']
    assert not [diag for diag in table.diags if diag.code in ('E0071', 'E0072')]


def __test_an_undecided_call_no_implementation_takes_stops_the_run__():
    """An unpinned call no implementation takes is rejected at run time by its values.

    ``kind(1, B())`` through an argument of unknown type: no implementation takes
    an int with a ``B``, and the call, carrying no index, is rejected by the values
    instead of running the int implementation
    """
    ns, dump = _transform(CLASS_POSITION_GROUP + '''
def main(which: int):
    return kind(1, make(which))
''', 'pin_mod_undecided')
    assert "'i*=0'" not in dump
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    with pytest.raises(WrongOperandTypeError):
        ns['main'](state, 1)


# --- an overload group told apart by a class ---------------------------------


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

#: A group whose implementations differ in the CLASS of a position, the way a
#: library spells ``init`` once per UDT: no witness value tells them apart at
#: run time, but the static type of the argument does
CLASSED_GROUP = '''
from pynecore.core.overload import overload
from pynecore.core.pine_method import method, method_call
from pynecore.core.pine_udt import udt
from pynecore import lib
from pynecore.lib import na


@udt
class Win:
    a: int = 0


@udt
class Tm:
    h: int = 0


@overload
@method
def init(this: Win, x: int, y: int):
    this.a = x
    return this


@overload
@method
def init(this: Tm, h: int, m: int):
    this.h = h
    return this


@overload
@method
def init(this: Tm, h: int, m: int, tz: str):
    return init(this, h, m)


@overload
@method
def parse(this: Tm, sess: str):
    return init(this, 1, 2)


@overload
@method
def parse(this: Win, sess: str):
    return init(this, 1, 2)
'''

WIN = object_ty(class_id('test', 'Win'))
TM = object_ty(class_id('test', 'Tm'))


def __test_a_group_call_is_typed_by_the_class_of_its_argument__():
    """A group call is typed and pinned by the class of its object argument.

    ``init(Tm(), 1, 2)`` runs the ``Tm`` implementation: the selector checks the
    object against the class each one declares, so the static pass reads the
    position by its class where the pin has no witness for it, and the pin
    names the implementation by its index -- with an int position (``*ii``)
    and without one (``parse(Tm(), "x")``) alike, and through a composed call
    whose inner group is settled the same way
    """
    tree, table = _infer(CLASSED_GROUP + '''
def main():
    t = init(Tm(), 1, 2)
    u = init(Tm(), 1, 2, "x")
    p = parse(Tm(), "0930")
    q = parse(Win(), "0930")
    v = parse(Tm(), "0930") if lib.bar_index > 0 else na
    return t
''')
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert (types['t'], types['u'], types['p'], types['q']) == (TM, TM, TM, WIN)
    assert types['v'] == TM
    calls = {ast.unparse(node): node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and ast.unparse(node.func) in ('init', 'parse')}
    assert get_pin(calls['init(Tm(), 1, 2)']) == '*ii=1'
    assert get_pin(calls["parse(Tm(), '0930')"]) == '*s=0'
    assert get_ty(calls["parse(Win(), '0930')"]) == WIN
    assert table.diags == []


def __test_a_float_position_is_read_by_its_type__():
    """A float position is decided by its static type, not by a run-time int value.

    A float-typed value may be a Python int at run time, but the call is decided
    by the static types: the class settles the receiver, the float position the
    float implementation, and the pin names it, so the call has its type
    """
    _, table = _infer(CLASSED_GROUP + '''
@overload
@method
def scale(this: Tm, by: float):
    return this


@overload
@method
def scale(this: Tm, by: str):
    return by


def main(f: float):
    s = scale(Tm(), f)
    return s
''')
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert types['s'] == TM


def __test_a_keyword_call_to_a_classed_group_is_bound_by_name__():
    """A keyword call to a class-dispatched group is bound by name and pinned statically.

    ``init(Tm(), h=1, m=2)``: the selector binds the keywords to each
    implementation's parameters, and the receiver's class plus the bound types
    settle the ``Tm`` implementation statically, which the pin names by its
    index; a ``na`` arm next to it is the na of ``Tm``
    """
    tree, table = _infer(CLASSED_GROUP + '''
def main():
    t = init(Tm(), h=1, m=2)
    u = init(Tm(), 1, m=2, tz="x")
    p = parse(Tm(), sess="0930") if lib.bar_index > 0 else na
    w = init(Win(), x=1, y=2)
    return t
''')
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert (types['t'], types['u'], types['p'], types['w']) == (TM, TM, TM, WIN)
    calls = {ast.unparse(node): node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and ast.unparse(node.func) == 'init'}
    assert get_pin(calls['init(Tm(), h=1, m=2)']) == '*=1'
    assert table.diags == []


# --- keyword calls -------------------------------------------------------


def __test_a_keyword_call_is_pinned_by_its_types__():
    """A keyword call is pinned by its static types, not by its values.

    ``x=r / 8`` is int-typed with a fractional value: the index names the int
    implementation, which the values alone would never run
    """
    ns, dump = _transform(PIN_SRC + '''
def main(r: int):
    return f(x=r / 8), f(x=r * 1.0)
''', 'pin_mod_keyword')
    assert "__bind_any·__(__state__, 0, f, '=0')" in dump
    assert "__bind_any·__(__state__, 1, f, '=1')" in dump
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == (1.0, 2.0)


def __test_a_keyword_call_may_omit_a_float_parameter_with_an_int_default__():
    """ An omitted ``sigma: float = 6`` leaves the call decided, as it does for a positional call """
    ns, dump = _transform('''
from pynecore.core.overload import overload

@overload
def g(length: int, sigma: float = 6) -> str:
    return 'short'

@overload
def g(source: float, length: int, sigma: float = 6) -> str:
    return 'long'

def main(r: int):
    return g(source=r * 1.0, length=r), g(length=r)
''', 'pin_mod_keyword_int_default')
    assert "__bind_any·__(__state__, 0, g, '=1')" in dump
    assert "__bind_any·__(__state__, 1, g, '=0')" in dump
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == ('long', 'short')


def __test_a_keyword_after_positions_is_pinned_with_them__():
    """ The pin's characters are the positional ones; the index covers the keyword """
    ns, dump = _transform('''
from pynecore.core.overload import overload

@overload
def g(a: int, b: int = 0) -> str:
    return 'int'

@overload
def g(a: float, b: float = 0.0) -> str:
    return 'float'

def main(r: int):
    return g(r / 8, b=r / 8), g(r / 8, b=r * 1.0)
''', 'pin_mod_keyword_mixed')
    assert "__bind_any·__(__state__, 0, g, 'i=0')" in dump
    # An int position with a float keyword: Pine widens the int to the float one
    assert "__bind_any·__(__state__, 1, g, 'i=1')" in dump
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == ('int', 'float')


def __test_a_pine_spelled_keyword_binds_its_renamed_parameter__():
    """ ``len=`` reaches ``len__ren__`` under the pin, as it does under the values """
    ns, dump = _transform('''
from pynecore.core.overload import overload

@overload
def h(len__ren__: int) -> str:
    return 'int'

@overload
def h(len__ren__: float) -> str:
    return 'float'

def main(r: int):
    return h(len=r / 8)
''', 'pin_mod_keyword_renamed')
    assert "__bind_any·__(__state__, 0, h, '=0')" in dump
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == 'int'


def __test_a_keyword_of_unknown_type_is_reported_and_not_pinned__():
    """ A keyword argument of unknown type decides nothing, and is named in the report """
    tree = ast.parse(CLASS_POSITION_GROUP + '''
def main(which: int):
    return kind(1, a=make(which))
''')
    table = infer_module(tree, 'test')
    call = next(node for node in ast.walk(tree)
                if isinstance(node, ast.Call) and ast.unparse(node.func) == 'kind')
    assert get_pin(call) is None
    found = [(diag.code, diag.args) for diag in table.diags if diag.code in ('E0071', 'E0072')]
    assert found == [('E0071', ('`a`', 'kind'))]


def __test_a_lib_keyword_call_is_pinned__():
    """ A registry group called by keyword names its implementation by its index """
    node, _ = _call_site('''
from pynecore import lib
R = lib.input.int(14)
result = lib.ta.lowest(source=lib.low, length=R)
''', 'lib.ta.lowest')
    assert get_pin(node) == '=0'


def __test_the_pinned_route_binds_keywords_and_falls_back_on_another_shape__():
    """The pinned route binds keywords and falls back to the values for another call shape.

    A keyword call runs the indexed implementation with no value check; a
    keyword the implementation does not take, and another positional count, are
    not the shape the pin was computed for and go to the values
    """
    def narrow(x: int, y: int = 0) -> str:
        return f'int:{x}:{y}'

    def wide(x: float, z: float = 0.0) -> str:
        return f'float:{x}:{z}'
    impls = [Implementation(narrow), Implementation(wide)]
    bound = _anchored(impls, 'test.keyword', pin='=0')
    assert bound(x=1.75) == 'int:1.75:0'
    assert bound(x=1.75, y=2) == 'int:1.75:2'
    assert bound(x=1.75, z=2.0) == 'float:1.75:2.0'
    assert bound(1.75) == 'float:1.75:0.0'
    with pytest.raises(WrongOperandTypeError):
        bound(x='s', z='s')


__test_helper_TWIN_SETUP = '''
from pynecore.core.overload import overload
from pynecore.lib import close, script
from pynecore.types import Simple


@script.indicator("twins")
def main():
    @overload
    def kw_only(x: float, *, scale: float = 1.0):
        return 1.0

    @overload
    def kw_only(x: float, *, scale: int = 1):
        return 2.0

    @overload
    def twin(x: float):
        return 1.0

    @overload
    def twin(x: float):
        return 2.0

    @overload
    def renamed(x: float):
        return 1.0

    @overload
    def renamed(y: float):
        return 2.0

    @overload
    def marked(x: Simple[float]):
        return 1.0

    @overload
    def marked(x: float):
        return 2.0

    a = kw_only(close)
    b = twin(close)
    c = marked(close)
    d = renamed(close)
'''


def __test_an_indistinguishable_choice_is_undecided__():
    """Implementations the static types cannot tell apart get no index and E0072.

    Twins the static types cannot tell apart -- identical, renamed or keyword-only only --
    get no index and E0072; marked ones are indexed
    """
    tree = ImportNormalizerTransformer().visit(ast.parse(__test_helper_TWIN_SETUP))
    table = infer_module(tree, 'test')
    pins = {ast.unparse(node.func): get_pin(node) for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and ast.unparse(node.func) in ('kw_only', 'twin', 'renamed', 'marked')}
    assert pins['kw_only'] is None
    assert pins['twin'] is None
    assert pins['renamed'] is None
    assert pins['marked'] == 'f=1'
    undecided = sorted(diag.args[0] for diag in table.diags if diag.code == 'E0072')
    assert undecided == ['kw_only', 'renamed', 'twin'], [(d.code, d.args) for d in table.diags]

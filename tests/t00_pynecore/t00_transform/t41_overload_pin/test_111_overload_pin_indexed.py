"""
The indexed pin: Pine's selection where the values would run another implementation.

An empty container passes by its values for an implementation Pine does not
select. The pin then names the implementation by its index, the binder runs it
without witnesses, and the static resolution of a pin follows the runtime's.
"""
import ast

import pytest

from typing import Any, Optional

from pynecore import lib
from pynecore.core.import_hook import PyneLoader
from pynecore.core.instance_state import _make_state
from pynecore.core.overload import (  # noqa: internal API
    Implementation, _anchored, _check_type, _PIN_WITNESSES,
)
from pynecore.errorcodes import WrongOperandTypeError
from pynecore.transformers.function_isolation import FunctionIsolationTransformer
from pynecore.transformers.import_normalizer import ImportNormalizerTransformer
from pynecore.transformers.layout_emit import apply_layout
from pynecore.transformers.persistent import PersistentTransformer
from pynecore.transformers.pine_type_infer import infer_module
from pynecore.transformers.lib_registry import lib_types
from pynecore.transformers.pine_type_infer import _lib_impl_sigs  # noqa: internal API
from pynecore.transformers.pine_type_rules import (
    INT, ImplSig, PIN_WITNESSED, annotation_accepts, builtin_class_id, class_id, get_pin,
    object_ty, pin_index, pine_choice, resolve_pin,
)
from pynecore.types.base import StrLiteral
from pynecore.types.matrix import Matrix
from pynecore.types.pine_types import PyneBool, PyneFloat, PyneInt, PyneStr
from pynecore.transformers.pine_type_transformer import PineTypeTransformer
from pynecore.transformers.series import SeriesTransformer
from pynecore.transformers.slot_layout import ModuleLayout
from pynecore.types.color import Color
from pynecore.types.line import Line
from pynecore.types.na import NA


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


# --- the indexed pin: Pine's selection where the values would run another ---

#: A group whose ``list[Line]`` implementation comes after another array one: an
#: EMPTY array of lines passes for the first ``list[...]`` implementation by its
#: values, while Pine selects by the static element type. The first implementation
#: takes a required keyword-only parameter, which the static selection leaves out
#: of its shapes: the index still counts it, it is the registration order.
INDEXED_GROUP = '''
from pynecore import Persistent
from pynecore.core.overload import overload
from pynecore.lib import array
from pynecore.types import Box, Line

@overload
def tally(x: list[int], *, k: int) -> int:
    return -1

@overload
def tally(x: list[Box]) -> str:
    return 'boxes'

@overload
def tally(x: list[Line]) -> int:
    seen: Persistent[int] = 0
    seen += 1
    return seen
'''


def __test_an_empty_container_is_pinned_by_index__():
    """An empty-container call is typed and pinned by index to the implementation Pine selects.

    The call is typed by the implementation Pine selects, and its pin names that
    implementation by its registration index, the left-out keyword-only one counted
    """
    tree = ast.parse(INDEXED_GROUP + '''
def main():
    lines: list[Line] = array.new_line(0)
    n = tally(lines)
    return n
''')
    table = infer_module(tree, 'test')
    call = next(node for node in ast.walk(tree)
                if isinstance(node, ast.Call) and ast.unparse(node.func) == 'tally')
    assert get_pin(call) == '*=2'
    assert pin_index(get_pin(call)) == 2
    assert table.bindings['main']['n'].ty == INT
    assert [sig.slot for sig in table.groups['tally']] == [1, 2]


def __test_the_indexed_pin_runs_the_selected_implementation__():
    """An indexed pin runs the selected implementation, whose state persists across bars.

    The empty array of lines runs the ``list[Line]`` implementation, whose state
    persists across bars like any pinned anchor's
    """
    ns, dump = _transform(INDEXED_GROUP + '''
def main():
    lines: list[Line] = array.new_line(0)
    return tally(lines)
''', 'pin_mod_indexed')
    assert "'*=2'" in dump
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert [ns['main'](state) for _ in range(3)] == [1, 2, 3]


def __test_the_indexed_pin_can_be_switched_off__(monkeypatch):
    """ ``PYNE_NO_TYPE_PIN=1`` ignores the index: the values run the first array implementation """
    monkeypatch.setenv('PYNE_NO_TYPE_PIN', '1')
    ns, dump = _transform(INDEXED_GROUP + '''
def main():
    lines: list[Line] = array.new_line(0)
    return tally(lines)
''', 'pin_mod_indexed_off')
    # The indexed pin is still emitted: the binder is what leaves it unread
    assert "'*=2'" in dump
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state) == 'boxes'


def __test_a_decided_site_names_its_implementation__():
    """A site the values already decide still names its implementation by index.

    Where the selection the values make already runs Pine's implementation, the pin
    still names it by its index: an array of boxes takes the boxes implementation
    """
    tree = ast.parse(INDEXED_GROUP + '''
def main(r: int):
    boxes: list[Box] = array.new_box(0)
    s = tally(boxes)
    return s
''')
    table = infer_module(tree, 'test')
    call = next(node for node in ast.walk(tree)
                if isinstance(node, ast.Call) and ast.unparse(node.func) == 'tally')
    assert get_pin(call) == '*=1'
    assert table.bindings['main']['s'].ty == 's'


def __test_a_float_argument_of_a_direct_call_names_the_float_implementation__():
    """A float-typed argument held as a Python int runs the float implementation by index.

    A float-typed value the runtime may hold as a Python int runs the float
    implementation: the pin names it by its index
    """
    tree = ast.parse(PIN_SRC + '''
def main(r: float):
    return f(r)
''')
    infer_module(tree, 'test')
    call = next(node for node in ast.walk(tree)
                if isinstance(node, ast.Call) and ast.unparse(node.func) == 'f')
    assert get_pin(call) == 'f=1'


@pytest.mark.parametrize("params,shapes,expected", [
    # Exact first, in any declaration order
    pytest.param([('f',), ('i',)], ['i'], 1, id='exact_beats_widening'),
    # An int widens to a float only where nothing takes it exactly
    pytest.param([('f',), ('s',)], ['i'], 0, id='int_widens_to_float'),
    # The element type of a container decides
    pytest.param([('a:o:lib#Box',), ('a:o:lib#Line',)], ['a:o:lib#Line'], 1,
                 id='container_element_decides'),
    # No implicit conversion between container element types
    pytest.param([('a:f',)], ['a:i'], None, id='no_container_element_conversion'),
    # Two exact answers are no answer
    pytest.param([('i',), ('i',)], ['i'], None, id='two_exact_answers'),
    # An argument type that is not settled decides nothing
    pytest.param([('i',), ('f',)], ['?'], None, id='unsettled_argument'),
    pytest.param([('i',), ('f',)], ['*'], None, id='wildcard_argument'),
    # Nor does a declared type that is not
    pytest.param([('?',), ('f',)], ['f'], None, id='unsettled_declared_type'),
])
def __test_pines_own_static_selection__(params, shapes, expected):
    """ ``pine_choice`` is Pine's rule over the static types alone """
    impls = [ImplSig(params=p, required=len(p), open_ended=False, ret='v', fits='n' * len(p),
                     names=('x',) * len(p)) for p in params]
    assert pine_choice(impls, shapes) == expected


def _indexed_group():
    """Two array implementations, built without the decorator."""
    def strings(x: list[str]) -> str:
        return 'strings'

    def ints(x: list[int]) -> str:
        return 'ints'
    return [Implementation(strings), Implementation(ints)]


def __test_the_index_selects_without_witnesses__():
    """ An empty array runs the implementation the index names, not the first of its kind """
    impls = _indexed_group()
    assert _anchored(impls, 'test.indexed')([]) == 'strings'
    bound = _anchored(impls, 'test.indexed', pin='*=1')
    assert bound([]) == 'ints'
    assert bound([1]) == 'ints'


def __test_a_wildcard_position_does_not_overrule_the_index__():
    """A wildcard position does not overrule the index the type pass decided.

    The type pass decided the index from every argument's static type, a wildcard
    position's included: no value is checked against it, on the first call or later
    """
    bound = _anchored(_indexed_group(), 'test.indexed_wildcard', pin='*=1')
    assert bound.__qualname__.endswith('dispatch_pinned')
    assert bound(['a']) == 'ints'
    assert bound([]) == 'ints'


@pytest.mark.parametrize("pin", ['*=2', '*=', '*=x', '**=1'])
def __test_an_index_the_group_cannot_run_falls_back__(pin: str):
    """ An index out of range, a malformed one, or one of another arity: the values decide """
    bound = _anchored(_indexed_group(), 'test.indexed_bad', pin=pin)
    assert bound([]) == 'strings'


def __test_the_indexed_route_keeps_the_shape_guards__():
    """ A keyword spelling, another arity and a grown group all go to the values """
    impls = _indexed_group()
    bound = _anchored(impls, 'test.indexed_guards', pin='*=1')
    assert bound(x=[]) == 'strings'
    with pytest.raises(WrongOperandTypeError):
        bound([], [])

    def floats(x: list[float]) -> str:
        return 'floats'
    impls.insert(0, Implementation(floats))
    assert bound([]) == 'floats'


# --- an overload group the value dispatch would select differently --------

#: Two array implementations of one group: an EMPTY array of labels passes for the
#: first ``list[...]`` one by its values, so only an indexed pin runs the one Pine
#: selects -- and only with it can the call be typed at all.
EMPTY_CONTAINER_EDGE = '''"""
@pyne edge
"""
from pynecore.core.overload import overload
from pynecore.lib import array, script
from pynecore.types import Label, Line


@overload
def last_of(xs: list[Line]) -> Line:
    return array.last(xs)


@overload
def last_of(xs: list[Label]) -> Label:
    return array.last(xs)


@script.indicator("x")
def main():
    labels: list[Label] = array.new_label(0)
    item = last_of(labels)
    if array.size(labels) > 0:
        item = last_of(labels)
'''


def __test_an_empty_container_call_is_typed_by_the_implementation_pine_selects__():
    """ The ``list[Label]`` implementation types the call, and nothing is left unknown """
    tree = ImportNormalizerTransformer().visit(ast.parse(EMPTY_CONTAINER_EDGE))
    table = infer_module(tree, 'test')
    assert table.bindings['main']['item'].ty == object_ty(builtin_class_id('Label'))
    assert table.diags == []


def __test_an_empty_container_call_compiles_under_strict__(tmp_path, monkeypatch):
    """ The strict edge compile no longer stops at the group call """
    monkeypatch.setenv('PYNE_EDGE_STRICT', '1')
    path = tmp_path / 'edge_empty_container.py'
    path.write_text(EMPTY_CONTAINER_EDGE, encoding='utf-8')
    PyneLoader(path.stem, str(path)).source_to_code(path.read_bytes(), str(path))


# --- the static resolution of a pin ----------------------------------------

def _group(*impls: ImplSig) -> list[ImplSig]:
    """The shapes as one whole group, each with its registration index."""
    return [impl._replace(slot=slot, size=len(impls)) for slot, impl in enumerate(impls)]


#: A ``ta.highest``-shaped group: ``(source: float, length: int)`` and ``(length: int)``
HIGHEST = (ImplSig(('f', 'i'), 2, False, 'src', 'nn'), ImplSig(('i',), 1, False, 'len', 'n'))


@pytest.mark.parametrize("impls,pin,expected", [
    # The exact pass first: the int implementation of either declaration order
    pytest.param((ImplSig(('f',), 1, False, 'f', 'n'), ImplSig(('i',), 1, False, 'i', 'n')),
                 'i', 'i', id='exact_pass_first'),
    # No exact match: the widening pass takes the int witness for the float
    pytest.param((ImplSig(('f',), 1, False, 'f', 'n'),), 'i', 'f', id='int_widens_to_float'),
    # ... and the float witness for an int
    pytest.param((ImplSig(('i',), 1, False, 'i', 'n'),), 'f', 'i', id='float_witness_for_int'),
    # ... but nothing else: a bool is no number to either pass
    pytest.param((ImplSig(('i',), 1, False, 'i', 'n'),), 'b', None, id='bool_is_no_number'),
    # ``ta.highest(int_source, 14)``: no implementation takes two ints exactly,
    # and the widening pass takes the int source for ``source: float``
    pytest.param(HIGHEST, 'ii', 'src', id='highest_int_source'),
    pytest.param(HIGHEST, 'i', 'len', id='highest_length_only'),
    # The wildcard rule: the witnessed positions alone, and only a single
    # implementation taking them is an answer
    pytest.param(HIGHEST, '*i', 'src', id='highest_wildcard_source'),
    pytest.param((ImplSig(('f', 'i'), 2, False, 'A', 'nn'),
                 ImplSig(('s', 'i'), 2, False, 'B', 'nn')), '*i', None,
                 id='wildcard_two_candidates'),
    # ... in the first pass any implementation answers, the widening one too
    pytest.param((ImplSig(('f', 'f'), 2, False, 'A', 'nn'),
                 ImplSig(('s', 'b'), 2, False, 'B', 'nn')), '*i', 'A',
                 id='wildcard_first_pass_answers'),
    # A default the exact pass rejects is checked again by the widening pass
    pytest.param((ImplSig(('i', 'f'), 1, False, 'x', 'nn', wide_fits='ny'),), 'i', 'x',
                 id='rejected_default_widened'),
    # ... and where the shape does not say how, there is no answer
    pytest.param((ImplSig(('i', 'f'), 1, False, 'x', 'nn'),), 'i', None,
                 id='default_shape_unknown'),
    # An acceptance spec decides a position its Pine type does not: ``int | float``
    pytest.param((ImplSig(('f',), 1, False, 'union', 'n', accepts=('if/if',)),
                 ImplSig(('i',), 1, False, 'i', 'n')), 'i', 'union', id='acceptance_spec_union'),
    pytest.param((ImplSig(('f',), 1, False, 'unknown', 'n', accepts=('?',)),), 'i', None,
                 id='acceptance_spec_unknown'),
    # A keyword-only parameter is what the positional half checks the second
    # argument against, and this shape does not say how
    pytest.param((ImplSig(('i',), 1, False, 'x', 'nn'), ImplSig(('i', 'i'), 2, False, 'y', 'nn')),
                 'ii', None, id='keyword_only_second_argument'),
    # A ``**kwargs`` takes shapes this does not model
    pytest.param((ImplSig(('i',), 1, False, 'x', 'n', kwarg=True),), 'i', None,
                 id='kwargs_not_modelled'),
    # An unwitnessable character
    pytest.param(HIGHEST, 'ix', None, id='unwitnessable_character'),
])
def __test_the_pin_resolves_the_way_the_runtime_does__(impls: tuple[ImplSig, ...], pin: str,
                                                       expected: str | None):
    """ ``resolve_pin``: both passes, the wildcard rule, and no answer where unsure """
    resolved = resolve_pin(_group(*impls), pin)
    assert (None if resolved is None else resolved.ret) == expected


def __test_only_a_whole_group_resolves_a_pin__():
    """ Shapes that are not the whole group in its order answer nothing """
    whole = _group(*HIGHEST)
    assert resolve_pin(whole, 'ii') is whole[0]
    # A group the static selection leaves an implementation out of
    assert resolve_pin([impl._replace(size=3) for impl in whole], 'ii') is None
    # ... and shapes without their registration index
    assert resolve_pin([impl._replace(slot=-1) for impl in whole], 'ii') is None


@pytest.mark.parametrize("key,pin,expected", [
    ('ta.highest', 'ii', 0),
    ('ta.highest', '*i', 0),
    ('ta.highest', 'fi', 0),
    ('ta.highest', 'i', 1),
    ('ta.pivothigh', '*ii', 0),
    # ``timestamp``: the strings are ``str`` aliases, the components ``int | float``
    ('timestamp', 's', 0),
    ('timestamp', 'iii', 2),
    ('timestamp', 'fff', 2),
    ('timestamp', 'siii', 1),
    ('timestamp', 'siiiiii', 1),
    ('timestamp', 'ii', None),
])
def __test_a_lib_pin_resolves_from_the_measured_table__(key: str, pin: str,
                                                       expected: int | None):
    """ The registry's measurements resolve a lib group's pin """
    resolved = resolve_pin(_lib_impl_sigs(lib_types()[key]), pin)
    assert (None if resolved is None else resolved.slot) == expected


#: Annotation spellings, and the names they need to be evaluated
ACCEPTS_NAMESPACE = {'Any': Any, 'Optional': Optional, 'Matrix': Matrix, 'StrLiteral': StrLiteral,
                     'PyneInt': PyneInt, 'PyneFloat': PyneFloat, 'PyneBool': PyneBool,
                     'PyneStr': PyneStr, 'Color': Color, 'NA': NA, 'Line': Line}


@pytest.mark.parametrize("annotation", [
    'int', 'float', 'bool', 'str', 'int | float', 'float | int', 'str | None', 'Optional[float]',
    'PyneInt', 'PyneFloat', 'PyneBool', 'PyneStr', 'Any', 'object', 'StrLiteral', 'Color',
    'NA', 'NA[int]', 'int | NA', 'Line', 'list', 'list[int]', 'list[float]', 'list[PyneFloat]',
    'list[int | float]', 'Matrix', 'Matrix[int]', 'Matrix[float]', 'Matrix[str]', 'dict[str, int]',
    'tuple[int, int]',
])
def __test_an_annotation_accepts_what_the_selector_checks__(annotation: str):
    """ ``annotation_accepts`` is ``_check_type`` on every witness, in both passes """
    hint = eval(annotation, dict(ACCEPTS_NAMESPACE))  # noqa: S307
    measured = '/'.join(''.join(char for char, witness in _PIN_WITNESSES.items()
                                if _check_type(witness, hint, strict))
                        for strict in (True, False))
    assert ''.join(_PIN_WITNESSES) == PIN_WITNESSED
    classes = {'Line': class_id('lib', 'Line')}
    assert annotation_accepts(ast.parse(annotation, mode='eval').body, classes) == measured


def __test_an_ordinary_pin_names_its_implementation__():
    """ A pin the witnesses resolve carries the index, and the call is typed by it """
    source = PIN_SRC + '''
@overload
def k(x: float, y: float) -> str:
    return 'float-impl'

@overload
def k(x: str, y: int) -> int:
    return 1

def main(r: int):
    a = f(r)
    b = k(r, r)
    return a, b
'''
    table = infer_module(ast.parse(source), 'test')
    assert [call.pin for call in table.calls if call.callee == 'f'] == ['i=0']
    # ``k(r, r)``: only the widening pass takes two ints, as the float implementation
    assert [call.pin for call in table.calls if call.callee == 'k'] == ['ii=0']
    assert table.bindings['main']['b'].ty == 's'
    ns, dump = _transform(source, 'pin_mod_ordinary')
    assert "'ii=0'" in dump
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 3)[1] == 'float-impl'


def __test_a_lib_pin_names_its_implementation__():
    """ ``timestamp`` and ``ta.highest`` sites carry the index the registry resolves """
    _, calls = _call_site('''
from pynecore import lib
R = lib.input.int(14)
stamp = lib.timestamp(2020, 1, R)
top = lib.ta.highest(lib.bar_index, R)
''', 'lib.timestamp')
    pins = {call.callee: call.pin for call in calls}
    assert pins['timestamp'] == 'iii=2'
    assert pins['ta.highest'] == 'ii=0'
    assert {call.callee: call.ty for call in calls}['ta.highest'] == 'f'


@pytest.mark.parametrize("pin", ['iii=2', 'siii=1', 'fff=2'])
def __test_an_indexed_pin_keeps_the_stateless_fast_path__(pin: str):
    """ A fully witnessed indexed pin binds through ``__pyne_pinned_bind__`` """
    bound = lib.timestamp.__pyne_bind__(pin)
    assert bound.__qualname__.endswith('_bind_timestamp_components.<locals>.cached')


def __test_an_indexed_wildcard_pin_takes_the_fast_path__():
    """ A wildcard position is checked by nothing, so it takes the fast path too """
    bound = lib.timestamp.__pyne_bind__('*iii=1')
    assert bound.__qualname__.endswith('_bind_timestamp_components.<locals>.cached')


def _numbers_group() -> list[Implementation]:
    """An int and a float implementation, built without the decorator."""
    def ints(x: int) -> str:
        return 'int'

    def floats(x: float) -> str:
        return 'float'
    return [Implementation(ints), Implementation(floats)]


def __test_the_index_is_what_runs__():
    """ The index is the type pass's selection, and the runtime does not select again """
    bound = _anchored(_numbers_group(), 'test.contradicted', pin='i=1')
    assert bound(1) == 'float'


def __test_an_index_whose_witness_the_implementation_rejects_falls_back__():
    """ A string implementation takes no int witness: the index is not this group's """
    def strings(x: str) -> str:
        return 'str'
    impls = _numbers_group() + [Implementation(strings)]
    assert _anchored(impls, 'test.foreign_index', pin='i=2')(1) == 'int'


@pytest.mark.parametrize("pin", ['i', 'f', '*'])
def __test_a_pin_without_an_index_dispatches_from_the_values__(pin: str):
    """ No index: the type pass named no implementation, so the values select """
    bound = _anchored(_numbers_group(), 'test.unindexed', pin=pin)
    assert bound.__qualname__.endswith('.dispatch')
    assert bound(1) == 'int' and bound(1.5) == 'float'

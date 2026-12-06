"""
The overload pin across the call-site contexts of a user function.

A group call inside a helper keeps a constant pin where every context agrees on
it and a per-context map where they disagree; a pin the callers do not deliver is
reported, and the value dispatch still runs where the contexts disagree.
"""
import ast

import pytest

from pynecore.core.instance_state import _make_state
from pynecore.transformers.function_isolation import FunctionIsolationTransformer
from pynecore.transformers.layout_emit import apply_layout
from pynecore.transformers.persistent import PersistentTransformer
from pynecore.transformers.pine_type_infer import infer_module
from pynecore.transformers.pine_type_rules import get_pin, get_pins
from pynecore.transformers.pine_type_transformer import PineTypeTransformer
from pynecore.transformers.series import SeriesTransformer
from pynecore.transformers.slot_layout import ModuleLayout


def _calls(source: str, callee: str) -> tuple[ast.Module, list[ast.Call]]:
    """Infer a snippet and return its tree with every call to one bare name."""
    tree = ast.parse(source)
    infer_module(tree, 'test')
    found = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and ast.unparse(node.func) == callee]
    return tree, found


# --- the pin across contexts ---------------------------------------------

GROUP = '''
from pynecore.core.overload import overload

@overload
def g(x: int) -> str:
    return 'int-impl'

@overload
def g(x: float) -> str:
    return 'float-impl'
'''


def __test_agreeing_contexts_keep_the_pin_a_constant__():
    """Two int contexts justify the same pin, so the call site keeps it"""
    _, calls = _calls(GROUP + '''
def wrapper(v):
    return g(v)

a = wrapper(1)
b = wrapper(2)
''', 'g')
    assert len(calls) == 1
    assert get_pin(calls[0]) == 'i=0'
    assert get_pins(calls[0]) is None


def __test_disagreeing_contexts_replace_the_pin_with_a_map__():
    """
    An int and a float context cannot share one pin, so both are recorded.

    The single pin is erased -- emitting it would make the float instance call
    the int implementation -- and the per-context map is what a later pass
    turns into per-instance data.
    """
    source = GROUP + '''
def wrapper(v):
    return g(v)

a = wrapper(1)
b = wrapper(2.0)
'''
    tree, calls = _calls(source, 'g')
    assert get_pin(calls[0]) is None
    pins = get_pins(calls[0])
    assert pins is not None
    assert sorted(pins.values(), key=str) == ['f=1', 'i=0']

    table = infer_module(ast.parse(source), 'test')
    reasons = {diag.origin.reason for diag in table.diags if diag.origin is not None}
    assert 'context-dependent-pin' in reasons


def __test_helper_context_pin_reported(source: str) -> bool:
    table = infer_module(ast.parse(source), 'test')
    return any(diag.origin is not None and diag.origin.reason == 'context-dependent-pin'
               for diag in table.diags)


def __test_a_delivered_per_context_pin_is_not_reported__():
    """A per-context pin delivered to every instance is not reported.

    The same disagreeing site, its instances created inside ``main``: each call
    site hands its instance the vector entry that holds its own pin, so the int
    instance runs the int implementation and nothing needs annotating
    """
    source = GROUP + '''
def wrapper(v):
    return g(v)

def main():
    a = wrapper(1)
    b = wrapper(2.0)
'''
    _, calls = _calls(source, 'g')
    assert sorted(get_pins(calls[0]).values(), key=str) == ['f=1', 'i=0']
    assert not __test_helper_context_pin_reported(source)


def __test_an_undelivered_pin_is_reported_through_the_callers__():
    """A pin not delivered through the caller chain is reported.

    An instance is handed its vector only where its caller is handed its own:
    ``holder`` is created by raw calls of the module body, so the ``wrapper``
    instances it creates get nothing, and ``g(v)`` dispatches on its values;
    created from ``main`` instead, every instance down the chain gets its pin
    """
    body = '''
def wrapper(v):
    return g(v)

def holder(v):
    return wrapper(v)
'''
    assert __test_helper_context_pin_reported(GROUP + body + '''
a = holder(1)
b = holder(2.0)
''')
    assert not __test_helper_context_pin_reported(GROUP + body + '''
def main():
    a = holder(1)
    b = holder(2.0)
''')


def __test_an_undelivered_pin_the_values_settle_is_not_reported__():
    """An undelivered pin the values settle anyway is not reported.

    A site no instance is handed its pin at, where the values settle every
    context on the implementation its pin does: the object argument rules the
    other implementation out in both passes of the selector, so the int-typed
    argument decides nothing
    """
    source = '''
from pynecore.core.overload import overload
from pynecore.core.pine_udt import udt

@udt
class A:
    v: int = 0

@udt
class B:
    v: int = 0

@overload
def g(x: int, c: A) -> str:
    return 'a'

@overload
def g(x: float, c: B) -> str:
    return 'b'

def wrapper(v, c):
    return g(v, c)

a = wrapper(1, A())
b = wrapper(2.0, B())
'''
    _, calls = _calls(source, 'g')
    assert sorted(get_pins(calls[0]).values(), key=str) == ['f*=1', 'i*=0']
    assert not __test_helper_context_pin_reported(source)


@pytest.mark.parametrize('call, of_int, of_float', [
    ('lib.math.max(v, 0)', 'i', 'f'),
    ('lib.math.min(v, 0)', 'i', 'f'),
    ('lib.math.round(v / 7, 1)', 'f', 'f'),
    ('lib.math.round(v)', 'i', 'i'),
])
def __test_one_function_behind_its_overloads_has_nothing_to_pin__(call: str, of_int: str,
                                                                 of_float: str):
    """
    ``math.max`` spells its types as overloads of a single function.

    An int and a float context run the same body, so the site carries no pin,
    and the contexts have nothing to disagree about. Each still types the call
    by its own arguments.
    """
    source = f'''
from pynecore import lib

def wrapper(v):
    return {call}

a = wrapper(1)
b = wrapper(2.0)
'''
    _, calls = _calls(source, call.partition('(')[0])
    assert len(calls) == 1
    assert get_pin(calls[0]) is None
    assert get_pins(calls[0]) is None

    table = infer_module(ast.parse(source), 'test')
    assert not table.diags
    types = {name: binding.ty for name, binding in table.bindings[''].items()}
    assert (types['a'], types['b']) == (of_int, of_float)


def __test_a_dispatching_lib_group_keeps_its_pin_per_context__():
    """``ta.highest`` selects an implementation, so its contexts are told apart"""
    source = '''
from pynecore import lib

def wrapper(v):
    return lib.ta.highest(v, 5)

a = wrapper(1)
b = wrapper(2.0)
'''
    _, calls = _calls(source, 'lib.ta.highest')
    assert get_pin(calls[0]) is None
    pins = get_pins(calls[0])
    assert pins is not None
    assert sorted(pins.values()) == ['fi=0', 'ii=0']


def _run(source: str, mod_name: str):
    """Run the slot mini pipeline WITH the type pass and exec the result.

    The type pass sits exactly where the real pipeline puts it: after the
    closure arguments, before the series and isolation passes.

    :param source: Pyne-style module source
    :param mod_name: Unique module name (isolates the overload registry)
    :return: The exec'd module namespace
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
    exec(compile(tree, '<type-context-test>', 'exec'), ns)  # noqa: S102
    return ns


def __test_disagreeing_contexts_still_dispatch_by_value__():
    """
    With no pin to emit, the two instances fall back to the values -- correctly.

    Neither argument is int-TYPED-but-float-VALUED here, so the ordinary
    value-driven selector already agrees with TradingView at both sites. That
    is the fallback ladder: the pin is dropped exactly where it cannot be one
    constant, and nothing regresses.
    """
    ns = _run(GROUP + '''
def wrapper(v):
    return g(v)

def main(r: int):
    return wrapper(r), wrapper(r * 1.0)
''', 'ctx_mod_a')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == ('int-impl', 'float-impl')


def __test_an_agreeing_pin_reaches_the_binder_and_dispatches_on_the_type__():
    """
    The pin an int-only helper earns is what closes the int-division gap.

    ``r / 8`` is int-TYPED with a fractional value, so the values alone would
    pick the float implementation at both sites; the parameter is typed per
    context, both contexts are int, and the pin makes the type decide.
    """
    ns = _run(GROUP + '''
def wrapper(v):
    return g(v)

def main(r: int):
    return wrapper(r / 8), wrapper(r / 7)
''', 'ctx_mod_b')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == ('int-impl', 'int-impl')


def __test_a_call_site_never_instantiates_an_overload_group__():
    """
    A group is per-signature already; the pin is what selects among them.

    Its implementations are analysed once each, under the signature they
    declare -- so however many call sites reach the group, and with whatever
    argument types, the number of contexts does not move.
    """
    one = infer_module(ast.parse(GROUP + '''
def main(r: int):
    return g(r)
'''), 'test')
    many = infer_module(ast.parse(GROUP + '''
def wrapper(v):
    return g(v)

def main(r: int):
    return g(r), g(r * 1.0), wrapper(r), wrapper(r * 1.0)
'''), 'test')
    declared = [result.params for result in one.contexts.values() if result.key == 'g']
    assert sorted(declared) == [('f',), ('i',)]
    assert [result.params for result in many.contexts.values()
            if result.key == 'g'] == declared
    assert one.funcs['g'].ret == 's'

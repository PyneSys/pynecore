"""
Call-site contexts of closures and the scope reads of nested functions.

A widened closure variable re-types the nested helper, ``nonlocal`` and ``global``
declarations are still reads of the enclosing scope, and two call sites of one
closure keep their own contexts.
"""
import ast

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


GROUP = '''
from pynecore.core.overload import overload

@overload
def g(x: int) -> str:
    return 'int-impl'

@overload
def g(x: float) -> str:
    return 'float-impl'
'''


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


def __test_a_widened_closure_variable_re_types_the_nested_helper__():
    """
    A nested helper is re-analysed when what it closes over widens.

    ``wrapper`` takes no arguments, so its parameter tuple never moves, and the
    calling context's id does not move either while the loop fixpoint widens
    ``total`` from int to float. The types of the enclosing bindings the body
    READS are what tell the two walks apart -- without them the helper keeps
    the pin the first pass justified, and every iteration calls the int
    implementation.

    The re-analysis SUPERSEDES the stale one rather than joining it: the same
    body under the same caller has one answer, the last one.
    """
    source = GROUP + '''
def main(n: int):
    total = 0
    def wrapper():
        return g(total)
    out = []
    for _ in range(n):
        out.append(wrapper())
        total = total + 0.5
    return out
'''
    tree, calls = _calls(source, 'g')
    assert get_pin(calls[0]) == 'f=1'
    assert get_pins(calls[0]) is None

    table = infer_module(ast.parse(source), 'test')
    assert [result.params for result in table.contexts.values()
            if result.key == 'main·wrapper'] == [()]

    ns = _run(source, 'ctx_mod_closure')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    # ``total`` is float-typed, the Python int 0 of the first bar included
    assert ns['main'](state, 3) == ['float-impl', 'float-impl', 'float-impl']


def __test_a_nested_parameter_does_not_hide_the_wrappers_own_read__():
    """
    ``inner(total)`` declares its OWN ``total``; the wrapper still reads main's.

    The free names of a body used to be one flat loaded-minus-bound set over
    the whole subtree, nested definitions included, so a parameter of a nested
    def cancelled the enclosing read of the same name. The memo key then never
    moved while the loop fixpoint widened ``total``, the first pass's int pin
    stood for good, and every iteration called the int implementation.
    """
    source = GROUP + '''
def main(n: int):
    total = 0
    def wrapper():
        def inner(total):
            return total
        return g(total)
    out = []
    for _ in range(n):
        out.append(wrapper())
        total = total + 0.5
    return out
'''
    tree, calls = _calls(source, 'g')
    assert get_pin(calls[0]) == 'f=1'
    assert get_pins(calls[0]) is None

    ns = _run(source, 'ctx_mod_nested_param')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    # ``total`` is float-typed, the Python int 0 of the first bar included
    assert ns['main'](state, 3) == ['float-impl', 'float-impl', 'float-impl']


def __test_a_nonlocal_declaration_is_still_a_read_of_the_enclosing_scope__():
    """
    ``nonlocal total`` does not make ``total`` a local of the wrapper.

    The declaration says the opposite: the name lives one scope out, and every
    read of it goes there. Counting it as a binding -- which the rebound-name
    check does, and rightly, because the wrapper can ASSIGN through it --
    subtracted it from the wrapper's free names, so the memo key stood still
    while the loop fixpoint widened ``total`` and the first pass's int pin was
    handed to every iteration.
    """
    source = GROUP + '''
def main(n: int):
    total = 0
    def wrapper():
        nonlocal total
        return g(total)
    out = []
    for _ in range(n):
        out.append(wrapper())
        total = total + 0.5
    return out
'''
    _, calls = _calls(source, 'g')
    assert get_pin(calls[0]) == 'f=1'
    assert get_pins(calls[0]) is None

    ns = _run(source, 'ctx_mod_nonlocal')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    # ``total`` is float-typed, the Python int 0 of the first bar included
    assert ns['main'](state, 3) == ['float-impl', 'float-impl', 'float-impl']


def __test_a_global_declaration_is_still_a_read_of_the_module_scope__():
    """
    The same holds for ``global``, against the module's own binding.

    Both halves of the declaration have to move, not just the read: ``main``
    widens the MODULE's ``total``, and only a wrapper reading that same
    binding is re-analysed when it does.
    """
    source = GROUP + '''
total = 0

def wrapper():
    global total
    return g(total)

def main(n: int):
    global total
    out = []
    for _ in range(n):
        out.append(wrapper())
        total = total + 0.5
    return out
'''
    _, calls = _calls(source, 'g')
    assert get_pin(calls[0]) == 'f=1'
    assert get_pins(calls[0]) is None

    ns = _run(source, 'ctx_mod_global')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    # ``total`` is float-typed, the Python int 0 of the first bar included
    assert ns['main'](state, 3) == ['float-impl', 'float-impl', 'float-impl']


def __test_a_global_name_reads_the_module_binding_not_an_intermediate_one__():
    """
    ``global`` skips every scope in between, so the search must too.

    ``outer`` has a float local called ``total``; the wrapper's ``global``
    declaration means the module's int-TYPED ``1 / 2`` all the same. Walking
    the frames outward would stop at the float one and lose the pin, and the
    fractional VALUE would then take the site to the float implementation.
    """
    source = GROUP + '''
total = 1 / 2

def outer(n: int):
    total = n * 1.0
    def wrapper():
        global total
        return g(total)
    return wrapper(), total

def main(n: int):
    return outer(n)
'''
    _, calls = _calls(source, 'g')
    assert get_pin(calls[0]) == 'i=0'

    ns = _run(source, 'ctx_mod_global_skip')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == ('int-impl', 14.0)


def __test_two_call_sites_of_one_closure_keep_their_own_contexts__():
    """
    Two sites are two instantiations, however alike their shapes look.

    ``f`` closes over ``x``, is called once while ``x`` is int-typed and again
    after it has widened. Superseding on everything BUT the call node made the
    second analysis erase the first, leaving one context, no per-instance
    vector, and the int site dispatching on the fractional value 0.5 -- the
    float implementation TradingView never picks there.
    """
    source = GROUP + '''
def main(n: int):
    x = 1 / 2
    def f():
        return g(x)
    first = f()
    x = x + 0.5
    second = f()
    return first, second
'''
    tree, calls = _calls(source, 'g')
    assert get_pin(calls[0]) is None
    assert sorted(str(pin) for pin in (get_pins(calls[0]) or {}).values()) == ['f=1', 'i=0']

    table = infer_module(ast.parse(source), 'test')
    assert [result.params for result in table.contexts.values()
            if result.key == 'main·f'] == [(), ()]

    ns = _run(source, 'ctx_mod_two_sites')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 3) == ('int-impl', 'float-impl')

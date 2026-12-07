"""
Call-site contexts of rebound callees and generic overload implementations.

Every implementation of a group is analysed; a rebound function name resolves to
what the call can reach at run time (module order, loops, branches, patterns,
``global`` and ``nonlocal`` stores); an implementation without annotations is
typed per call.
"""
import ast

import pytest

from pynecore.core.instance_state import _make_state
from pynecore.transformers.function_isolation import FunctionIsolationTransformer
from pynecore.transformers.layout_emit import apply_layout
from pynecore.transformers.module_interface import build_interface
from pynecore.transformers.persistent import PersistentTransformer
from pynecore.transformers.pine_type_infer import infer_module
from pynecore.transformers.pine_type_rules import get_pin, get_ty
from pynecore.transformers.pine_type_transformer import PineTypeTransformer
from pynecore.transformers.series import SeriesTransformer
from pynecore.transformers.slot_layout import ModuleLayout


def _types(source: str, scope: str = '') -> dict[str, str]:
    """Infer a snippet and return one scope's bindings as name -> type."""
    tree = ast.parse(source)
    table = infer_module(tree, 'test')
    return {name: binding.ty for name, binding in table.bindings.get(scope, {}).items()}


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


#: Two implementations that differ only in their container's ELEMENT type.
#: Both parameters head to an object, so anything reading the head alone --
#: the overload pin among them -- cannot tell the two apart.
CONTAINER_GROUP = '''
@overload
def take(xs: list[int], v: int) -> str:
    return g(v / 8)

@overload
def take(xs: list[float], v: int) -> str:
    return g(v / 7)
'''


def __test_every_implementation_of_a_group_is_analysed__():
    """
    Two implementations that look alike from here still get a context each.

    ``list[int]`` and ``list[float]`` are distinct types but the same object
    HEAD, so anything keyed on the head alone cannot tell the two bodies
    apart -- and the second body was never walked, so the pinnable call inside
    it went out with no pin and dispatched on the fractional VALUE.
    """
    source = GROUP + CONTAINER_GROUP + '''
def main(r: int):
    return take([1], r), take([1.0], r)
'''
    _, calls = _calls(source, 'g')
    assert [get_pin(call) for call in calls] == ['i=0', 'i=0']

    table = infer_module(ast.parse(source), 'test')
    assert [result.params for result in table.contexts.values()
            if result.key == 'take'] == [('a:i', 'i'), ('a:f', 'i')]

    ns = _run(source, 'ctx_mod_container')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 14) == ('int-impl', 'int-impl')


def __test_a_rebound_function_name_resolves_to_nothing__():
    """
    A name that is assigned as well as defined calls something else.

    Everything derived from the definition -- its contexts, its pin, its
    instance vector -- would describe a function the call never reaches, so
    the name is opaque and the UNKNOWN says why.
    """
    source = '''
def helper(x):
    return x + 1

def other(x):
    return x + 1.5

helper = other

rebound = helper(2)
plain = other(2)
'''
    assert _types(source)['rebound'] == '?'
    assert _types(source)['plain'] == 'f'

    table = infer_module(ast.parse(source), 'test')
    reasons = {diag.origin.reason for diag in table.diags if diag.origin is not None}
    assert 'rebound-name' in reasons


#: A group and a plain function to rebind its name to. Module scope binds
#: SEQUENTIALLY, so where the call stands relative to the rebinding decides
#: what it reaches.
REBOUND_GROUP = GROUP + '''
def other(x):
    return 'other'
'''


def __test_a_module_call_above_the_rebinding_reaches_the_definition__():
    """
    ``result = g(1 / 2)`` above ``g = other`` still calls the group.

    The module body runs top to bottom, so the name holds the definition when
    the call executes. Treating the rebinding as shadowing everywhere lost the
    pin, and the site then dispatched on the VALUE 0.5 into the float
    implementation.
    """
    source = REBOUND_GROUP + '''
result = g(1 / 2)
g = other
'''
    _, calls = _calls(source, 'g')
    assert get_pin(calls[0]) == 'i=0'

    table = infer_module(ast.parse(source), 'test')
    # The call site itself is clean; what is reported is the alias, since a
    # function read as a value is no Pine value
    assert [diag.origin.reason for diag in table.diags
            if diag.origin is not None] == ['function-value']

    ns = _run(source, 'ctx_mod_before_rebind')
    assert ns['result'] == 'int-impl'


@pytest.mark.parametrize("body,name", [
    # Below the rebinding the name holds the assigned value
    pytest.param("g = other\nresult = g(1 / 2)\n", 'module-after', id='module_after'),
    # A rebinding standing BEFORE the loop has run by the time the loop does
    pytest.param("g = other\nresult = ''\nfor _ in range(1):\n    result = g(1 / 2)\n",
                 'module-before-loop', id='module_before_loop'),
    # ... and one inside the loop body has run by the second iteration, even
    # though it stands below the call
    pytest.param("result = ''\nfor _ in range(1):\n    result = g(1 / 2)\n    g = other\n",
                 'module-inside-loop', id='module_inside_loop'),
    # The back edge of ANY enclosing loop counts, at whatever depth
    pytest.param("result = ''\nfor _ in range(1):\n    for _ in range(1):\n"
                 "        result = g(1 / 2)\n    g = other\n", 'module-outer-loop',
                 id='module_outer_loop'),
    # Inside a FUNCTION an assignment makes the name local to the whole body,
    # so the call above it never reaches the definition at all
    pytest.param("def main(n: int):\n    result = g(1 / 2)\n    g = other\n    return result\n",
                 'function-scope', id='function_scope'),
    # ... and a function-scope loop does not change that either
    pytest.param("def main(n: int):\n    result = ''\n    for _ in range(n):\n"
                 "        result = g(1 / 2)\n    g = other\n    return result\n",
                 'function-scope-loop', id='function_scope_loop'),
])
def __test_a_rebinding_the_call_cannot_outrun_still_shadows__(body: str, name: str):
    """ Only a module-level call written above the rebinding gets through """
    table = infer_module(ast.parse(REBOUND_GROUP + body), 'test')
    reasons = {diag.origin.reason for diag in table.diags if diag.origin is not None}
    assert 'rebound-name' in reasons, name
    assert [call for call in table.calls if call.callee == 'g'] == []


@pytest.mark.parametrize("body,name", [
    # A module-level loop COMPLETES before the statement below it runs, so its
    # back edge cannot carry a rebinding written outside it back into the body
    pytest.param("result = ''\nfor _ in range(1):\n    result = g(1 / 2)\ng = other\n",
                 'module-loop', id='module_loop'),
    pytest.param("result = ''\nn = 1\nwhile n > 0:\n    result = g(1 / 2)\n"
                 "    n = n - 1\ng = other\n", 'module-while', id='module_while'),
    # Nested loops, with the rebinding outside both of them
    pytest.param("result = ''\nfor _ in range(1):\n    for _ in range(1):\n"
                 "        result = g(1 / 2)\ng = other\n", 'module-nested-loops',
                 id='module_nested_loops'),
    # A rebinding inside a LATER loop is still below every call of this one
    pytest.param("result = ''\nfor _ in range(1):\n    result = g(1 / 2)\n"
                 "for _ in range(1):\n    g = other\n", 'module-later-loop',
                 id='module_later_loop'),
])
def __test_a_module_loop_completes_before_the_rebinding__(body: str, name: str):
    """
    A loop above the rebinding calls the definition on every iteration.

    Rejecting every call made inside a loop treated the back edge as if it
    reached the whole module body: it does not, it only reaches the loop's own
    statements. The site lost its pin over that and dispatched on the
    fractional VALUE of ``1 / 2``, which is the float implementation.
    """
    source = REBOUND_GROUP + body
    _, calls = _calls(source, 'g')
    assert [get_pin(call) for call in calls] == ['i=0'], name

    table = infer_module(ast.parse(source), 'test')
    assert [diag.origin.reason for diag in table.diags
            if diag.origin is not None] == ['function-value'], name


def __test_a_module_loop_above_the_rebinding_runs_the_definition__():
    """ The loop's calls reach the group through the pipeline too """
    ns = _run(REBOUND_GROUP + '''
result = ''
for _ in range(1):
    result = g(1 / 2)
g = other
''', 'ctx_mod_loop_before_rebind')
    assert ns['result'] == 'int-impl'


@pytest.mark.parametrize("body,name", [
    # The rebinding stands ABOVE the call and still never runs with it: one
    # branch of an ``if`` executes, the other does not
    pytest.param("flag = True\nresult = ''\nif flag:\n    g = other\n"
                 "else:\n    result = g(1 / 2)\n", 'if-else', id='if_else'),
    # ``elif`` is an ``if`` nested in the outer one's ``orelse``, so the same
    # first-divergence test separates it
    pytest.param("flag = 1\nresult = ''\nif flag == 0:\n    g = other\n"
                 "elif flag == 1:\n    result = g(1 / 2)\n", 'elif', id='elif'),
    # One ``match`` case runs and the others do not
    pytest.param("result = ''\nmatch 1:\n    case 0:\n        g = other\n"
                 "    case _:\n        result = g(1 / 2)\n", 'match', id='match'),
    # A capture in a case PATTERN binds only when that case is the one taken:
    # the pattern that did not match bound nothing, so the fallback case's
    # call reaches the definition exactly as it would past an empty case body
    pytest.param("subject = []\nresult = ''\nmatch subject:\n    case [g]:\n        pass\n"
                 "    case _:\n        result = g(1 / 2)\n", 'match-pattern-capture',
                 id='match_pattern_capture'),
])
def __test_a_rebinding_in_a_branch_the_call_cannot_share_reaches_nothing__(body: str, name: str):
    """
    A rebinding the call is branched away from leaves the call alone.

    Source order says the assignment comes first; control flow says no pass of
    the module runs both. Reading the position alone treated the call as
    shadowed, and the site lost its pin and dispatched on the fractional VALUE
    of ``1 / 2``, which is the float implementation.
    """
    source = REBOUND_GROUP + body
    _, calls = _calls(source, 'g')
    assert [get_pin(call) for call in calls] == ['i=0'], name

    table = infer_module(ast.parse(source), 'test')
    # The call site is clean; what is reported is the alias, a function read
    # as a value -- where there is one
    expected = ['function-value'] if 'g = other' in body else []
    assert [diag.origin.reason for diag in table.diags
            if diag.origin is not None] == expected, name


@pytest.mark.parametrize("body,name", [
    # A ``try`` body and its handler are NOT exclusive: the body runs until it
    # raises, so it may well have rebound the name before the handler starts
    pytest.param("result = ''\ntry:\n    g = other\n"
                 "except ValueError:\n    result = g(1 / 2)\n", 'try-handler', id='try_handler'),
    # Nor are a loop's body and its ``else``, which both run in the ordinary case
    pytest.param("result = ''\nfor _ in range(1):\n    g = other\n"
                 "else:\n    result = g(1 / 2)\n", 'for-else', id='for_else'),
    # Exclusive branches INSIDE a loop are only exclusive per iteration: the
    # next one is free to take the branch this one did not
    pytest.param("flag = True\nresult = ''\nfor _ in range(2):\n"
                 "    if flag:\n        g = other\n"
                 "    else:\n        result = g(1 / 2)\n", 'if-else-in-loop', id='if_else_in_loop'),
    # Below the whole ``if`` there is no branch left to be separated by
    pytest.param("flag = True\nif flag:\n    g = other\nresult = g(1 / 2)\n", 'after-the-if',
                 id='after_the_if'),
    # A capture and the call in the SAME case: the pattern binds before the
    # body it belongs to runs
    pytest.param("subject = [1]\nresult = ''\nmatch subject:\n    case [g]:\n"
                 "        result = g(1 / 2)\n    case _:\n        pass\n", 'match-same-case',
                 id='match_same_case'),
    # A case GUARD runs and can still fail, handing the subject to the next
    # case, so the walrus in it has landed by the time that case's call does
    pytest.param("subject = 1\nresult = ''\nmatch subject:\n"
                 "    case 0 if (g := other):\n        pass\n"
                 "    case _:\n        result = g(1 / 2)\n", 'match-case-guard',
                 id='match_case_guard'),
    # A capture in a GUARDED case's pattern outlives the guard: the pattern
    # matched and bound it, and only the guard then sent the subject on to the
    # case below, which finds the name already rebound
    pytest.param("subject = [other]\nresult = ''\nmatch subject:\n"
                 "    case [g] if False:\n        pass\n"
                 "    case _:\n        result = g(1 / 2)\n", 'match-guarded-capture',
                 id='match_guarded_capture'),
])
def __test_a_rebinding_the_branches_do_not_separate_still_shadows__(body: str, name: str):
    """ Only branches ONE pass cannot both take let the call through """
    table = infer_module(ast.parse(REBOUND_GROUP + body), 'test')
    reasons = {diag.origin.reason for diag in table.diags if diag.origin is not None}
    assert 'rebound-name' in reasons, name
    assert [call for call in table.calls if call.callee == 'g'] == []


def __test_the_branch_the_rebinding_missed_runs_the_definition__():
    """ The else branch reaches the group through the pipeline too """
    ns = _run(REBOUND_GROUP + '''
flag = False
result = ''
if flag:
    g = other
else:
    result = g(1 / 2)
''', 'ctx_mod_exclusive_branch')
    assert ns['result'] == 'int-impl'


def __test_a_pattern_that_did_not_match_runs_the_definition__():
    """
    The fallback case reaches the group through the pipeline too.

    ``[]`` has no first element, so ``case [g]`` fails and binds nothing --
    the name still holds the definition when the fallback case calls it. The
    capture used to be read on the ``match`` statement's own path rather than
    its case's, which made it look like a rebinding no branch keeps away from,
    and the site dispatched on the fractional VALUE of ``1 / 2``.
    """
    ns = _run(REBOUND_GROUP + '''
subject = []
result = ''
match subject:
    case [g]:
        pass
    case _:
        result = g(1 / 2)
''', 'ctx_mod_match_pattern')
    assert ns['result'] == 'int-impl'


#: The group, a second group returning a NUMBER, and a float-valued function
#: to capture. What the inner group returns is what types the outer one's
#: argument, so a capture that redirects it moves the outer pin too.
GUARDED_GROUP = GROUP + '''
@overload
def h(x: int) -> int:
    return 1

@overload
def h(x: float) -> float:
    return 1.0


def alt(x):
    return 2.5
'''


def __test_a_guarded_pattern_keeps_its_captures_for_the_later_cases__():
    """
    A failed GUARD does not undo the bindings its pattern already made.

    ``case [h] if False`` matches the subject and binds ``h`` to the captured
    function; only then does the guard fail, and Python hands the subject to
    the next case with that capture still in place. Indexing the pattern on
    the case's own exclusive path claimed the opposite -- the fallback case's
    calls looked like they still reached the definition, kept the int pin and
    returned the int implementation of a call the runtime had redirected to a
    function whose 2.5 the values dispatch into the float one.
    """
    source = GUARDED_GROUP + '''
subject = [alt]
result = ()
match subject:
    case [h] if False:
        pass
    case _:
        result = (h(1 / 2), g(h(1 / 2)))
'''
    _, inner = _calls(source, 'h')
    assert [get_pin(call) for call in inner] == [None, None]
    _, outer = _calls(source, 'g')
    assert [get_pin(call) for call in outer] == [None]

    table = infer_module(ast.parse(source), 'test')
    reasons = {diag.origin.reason for diag in table.diags if diag.origin is not None}
    assert 'rebound-name' in reasons

    ns = _run(source, 'ctx_mod_guarded_capture')
    assert ns['result'] == (2.5, 'float-impl')


def __test_a_global_declaration_alone_is_not_a_rebinding__():
    """
    ``global g`` stores nothing, so the call still reaches the group.

    The declaration only says WHERE the name lives. Counting it as a binding
    made every body that declares one lose the group it was declaring, and the
    call inside dispatched on the fractional VALUE of ``1 / 2``.
    """
    source = REBOUND_GROUP + '''
def main(n: int):
    global g
    return g(1 / 2)
'''
    _, calls = _calls(source, 'g')
    assert [get_pin(call) for call in calls] == ['i=0']

    table = infer_module(ast.parse(source), 'test')
    assert [diag.origin.reason for diag in table.diags
            if diag.origin is not None] == []

    ns = _run(source, 'ctx_mod_global_decl')
    state = _make_state(ns['__pyne_slot_layout__']['main'])
    assert ns['main'](state, 1) == 'int-impl'


def __test_a_store_through_a_global_declaration_still_shadows__():
    """
    ``global g`` followed by ``g = other`` rebinds the name after all.

    The store is what the declaration sends to the module scope, and it can
    land at any time, so the body's own calls cannot count on the definition.
    """
    table = infer_module(ast.parse(REBOUND_GROUP + '''
def main(n: int):
    global g
    g = other
    return g(1 / 2)
'''), 'test')
    reasons = {diag.origin.reason for diag in table.diags if diag.origin is not None}
    assert 'rebound-name' in reasons
    assert [call for call in table.calls if call.callee == 'g'] == []


#: An overload group in a FUNCTION scope, for the ``nonlocal`` half of the
#: same law: the declaration names the enclosing scope's binding, nothing more.
NESTED_GROUP = '''
from pynecore.core.overload import overload

def other(x):
    return 'other'

def outer(n: int):
    @overload
    def g(x: int) -> str:
        return 'int-impl'

    @overload
    def g(x: float) -> str:
        return 'float-impl'

    def inner():
        nonlocal g
%s        return g(1 / 2)

    return inner()
'''


def __test_a_nonlocal_declaration_alone_is_not_a_rebinding__():
    """ ``nonlocal g`` alone leaves the enclosing group reachable """
    source = NESTED_GROUP % ''
    _, calls = _calls(source, 'g')
    assert [get_pin(call) for call in calls] == ['i=0']

    table = infer_module(ast.parse(source), 'test')
    assert [diag.origin.reason for diag in table.diags
            if diag.origin is not None] == []


def __test_a_store_through_a_nonlocal_declaration_still_shadows__():
    """ ``nonlocal g`` followed by ``g = other`` rebinds the name after all """
    table = infer_module(ast.parse(NESTED_GROUP % '        g = other\n'), 'test')
    reasons = {diag.origin.reason for diag in table.diags if diag.origin is not None}
    assert 'rebound-name' in reasons
    assert [call for call in table.calls if call.callee == 'g'] == []


GENERIC_GROUP = '''
from pynecore import lib
from pynecore.core.overload import overload
from pynecore.core.pine_method import method, method_call
from pynecore.core.pine_udt import udt


@udt
class Span:
    low: float = lib.na
    high: float = lib.na


def main():
    @overload
    def wider(x, y, up):
        return x if up else y

    @overload
    @method
    def wider(this: Span, up):
        return this.high if up else this.low

    a = wider(1, 2, True)
    b = wider(1.5, 2.5, False)
    c = wider(Span.new(1.0, 2.0), True)
    d = method_call(wider, Span.new(1.0, 2.0), False)
'''


def __test_an_implementation_without_annotations_is_typed_per_call__():
    """An implementation without annotations is typed per call, under the arguments it binds.

    An implementation whose parameters declare no type is instantiated by each call
    that reaches it alone, under the arguments that call binds -- Pine's rule for
    any function without one -- and the call evaluates to that instance's return.
    """
    table = infer_module(ast.parse(GENERIC_GROUP), 'test')
    assert table.diags == []
    types = {name: binding.ty for name, binding in table.bindings['main'].items()}
    assert (types['a'], types['b'], types['c'], types['d']) == ('i', 'f', 'f', 'f')


def __test_each_argument_shape_is_its_own_instance__():
    """Two calls with different argument types instantiate the implementation twice"""
    table = infer_module(ast.parse(GENERIC_GROUP), 'test')
    contexts = sorted(result.params for result in table.contexts.values()
                      if result.key == 'main·wider')
    assert contexts == [('f', 'f', 'b'), ('i', 'i', 'b'), ('o:test#Span', 'b')]
    # The group's own shape keeps an instantiated implementation's return open:
    # no single call's answer stands for the others
    rets = [impl.ret for impl in table.groups['main·wider']]
    assert rets == ['?', '?']
    assert [impl.bare for impl in table.groups['main·wider']] == ['111', '01']


UNCALLED_GENERIC = '''
from pynecore.core.overload import overload


def main():
    @overload
    def pick(x, y, z):
        return x + y + z

    @overload
    def pick(x: int):
        return x

    a = pick(1)
'''


def __test_a_generic_implementation_nothing_calls_is_not_reported__():
    """An untyped implementation no call selects is typed from its definition, unreported.

    An implementation no call selects has no instance: its body is typed the way
    its own definition describes it, which keeps the code it emits, and the gaps of
    its untyped parameters are not reported.
    """
    tree = ast.parse(UNCALLED_GENERIC)
    table = infer_module(tree, 'test')
    assert table.diags == []
    contexts = sorted(result.params for result in table.contexts.values()
                      if result.key == 'main·pick')
    assert contexts == [('?', '?', '?'), ('i',)]
    total = next(node for node in ast.walk(tree)
                 if isinstance(node, ast.BinOp) and isinstance(node.left, ast.BinOp))
    assert get_ty(total) == '?'


EXPORTED_GENERIC = '''
from pynecore.core.overload import overload
from pynecore.core.pine_export import export


@export
@overload
def pick(x, y):
    return x + y


@export
@overload
def pick(x: int):
    return x
'''


def __test_an_exported_implementation_keeps_its_declaration_context__():
    """An exported implementation is typed once, in its declaration context.

    An exported implementation publishes the shape its own definition describes:
    it is typed once, in its declaration context, and the published group does not
    carry which of its positions are unannotated.
    """
    tree = ast.parse(EXPORTED_GENERIC)
    table = infer_module(tree, 'test')
    assert [diag.code for diag in table.diags] == ['E0012', 'E0012']
    contexts = sorted(result.params for result in table.contexts.values())
    assert contexts == [('?', '?'), ('i',)]
    assert [impl.bare for impl in table.groups['pick']] == ['11', '0']
    published = build_interface(tree, table, 'exported_generic.py').exports['pick']
    assert [impl.bare for impl in published.impls] == ['', '']


OWN_EXPORT_BY_NAME = '''
from pynecore.core.pine_export import Exported, export
from pynecore import lib
from pynecore.core.pine_method import method, method_call

scaled = Exported()


@lib.script.library("own_export_by_name")
def main():
    @export
    @method
    def scaled(arr: list[float], type__ren__: float):
        return lib.array.get(arr, 0) * type__ren__

    @export
    def twice(arr: list[float]):
        out = method_call('scaled', arr, {keyword}=2.0)
        return out
'''


@pytest.mark.parametrize("keyword,expected,codes", [
    # Pine's spelling of a parameter the library declares renamed: the proxy
    # hands it to the renamed parameter (``core/pine_method._adapt_exported_kwargs``)
    pytest.param('type', 'f', [], id='pine_spelling'),
    pytest.param('type__ren__', 'f', [], id='python_spelling'),
    # A name the definition declares under neither spelling is still no parameter
    pytest.param('kind', '?', ['E0063'], id='unknown_keyword'),
])
def __test_an_own_export_called_by_name_binds_a_renamed_keyword__(keyword: str, expected: str,
                                                                  codes: list[str]):
    """A keyword of a call by name binds the parameter the proxy hands it to"""
    table = infer_module(ast.parse(OWN_EXPORT_BY_NAME.format(keyword=keyword)), 'test')
    assert [diag.code for diag in table.diags] == codes
    assert table.bindings['main·twice']['out'].ty == expected

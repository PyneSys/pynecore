"""
A user function's parameters are typed PER CALL SITE.

MEASURED on TradingView: the type of an unannotated parameter at a call site
is JOIN(type of its default, type of the argument), and the body behaves as if
it were instantiated once per distinct parameter-type tuple. The engine walks
one body once per context and keeps the answers apart, so a helper called with
an int and with a float returns an int at the first site and a float at the
second -- and an overload group inside such a helper keeps its pin wherever
every context agrees on it.

The pin is the reason this matters: it is the only place where the static
answer differs from what the values say, and a parameter that stayed UNKNOWN
cost every call site inside the helper its pin.
"""
import ast

import pytest

from pynecore.transformers.pine_type_infer import infer_module


def _types(source: str, scope: str = '') -> dict[str, str]:
    """Infer a snippet and return one scope's bindings as name -> type."""
    tree = ast.parse(source)
    table = infer_module(tree, 'test')
    return {name: binding.ty for name, binding in table.bindings.get(scope, {}).items()}


def __test_one_body_two_contexts__():
    """A generic helper is int at the int call site and float at the float one"""
    types = _types(
        'def f(x):\n'
        '    return x + 1\n'
        '\n'
        'a = f(2)\n'
        'b = f(2.0)\n'
    )
    assert types['a'] == 'i'
    assert types['b'] == 'f'


@pytest.mark.parametrize("definition,call,expected", [
    # The JOIN law: an int default with a float argument widens, and so does
    # a float default with an int argument -- the default is a PARTNER of the
    # argument, never a declaration on its own
    pytest.param('def f(x=0):\n    return x\n', 'f(1.5)', 'f', id='int_default_float_argument'),
    pytest.param('def f(x=0.0):\n    return x\n', 'f(1)', 'f', id='float_default_int_argument'),
    pytest.param('def f(x):\n    return x\n', 'f(1)', 'i', id='no_default_int_argument'),
    # ... and where the caller omits the argument, the default IS the value
    pytest.param('def f(x=0):\n    return x\n', 'f()', 'i', id='omitted_argument_takes_default'),
    # An annotation still outranks both halves of the join
    pytest.param('def f(x: float = 0):\n    return x\n', 'f(1)', 'f',
                 id='annotation_outranks_join'),
])
def __test_the_join_law__(definition: str, call: str, expected: str):
    """A parameter's type at a call site is JOIN(default, argument)"""
    assert _types(f'{definition}\nz = {call}\n')['z'] == expected


def __test_a_default_alone_still_declares_nothing__():
    """With no call site there is nothing to join the default with"""
    assert _types('def helper(x=0):\n    return x\n', 'helper')['x'] == '?'


def __test_a_keyword_argument_binds_to_its_parameter__():
    """The context tuple follows the parameter, not the argument position"""
    types = _types(
        'def f(a, b):\n'
        '    return a + b\n'
        '\n'
        'x = f(b=1, a=2)\n'
        'y = f(1, b=2.0)\n'
    )
    assert types['x'] == 'i'
    assert types['y'] == 'f'


@pytest.mark.parametrize("call", [
    'f(*args)',      # an unpacking hides which position is which
    'f(**kw)',       # ... and which name
    'f(1, 2, 3)',    # more arguments than the callee has parameters
    'f(wrong=1)',    # a name the callee does not declare
])
def __test_an_unresolvable_shape_falls_back__(call: str):
    """A call shape the analysis cannot describe types the callee alone"""
    types = _types(
        'def f(x):\n'
        '    return x\n'
        '\n'
        'args = (1,)\n'
        'kw = {}\n'
        f'z = {call}\n'
    )
    assert types['z'] == '?'


def __test_nested_contexts_follow_their_caller__():
    """``inner``'s context depends on the context ``helper`` was analysed in"""
    source = (
        'def inner(v):\n'
        '    return v * 2\n'
        '\n'
        'def helper(x):\n'
        '    return inner(x)\n'
        '\n'
        'a = helper(3)\n'
        'b = helper(3.5)\n'
    )
    types = _types(source)
    assert types['a'] == 'i'
    assert types['b'] == 'f'

    table = infer_module(ast.parse(source), 'test')
    inners = {result.params: result.ret for result in table.contexts.values()
              if result.key == 'inner'}
    assert inners == {('i',): 'i', ('f',): 'f'}


def __test_the_canonical_dfs_dependency__():
    """
    A call whose ARGUMENT is another call of the same helper resolves.

    ``momentum_strategy`` (PyneComp's compiled corpus) is the shape: the second
    call's context can only be computed once the first call's context has been
    analysed, which is exactly what walking the callee from the call site buys.
    """
    source = (
        'from pynecore import lib\n'
        '\n'
        'def momentum(price, length):\n'
        '    return price - price / length\n'
        '\n'
        'mom0 = momentum(lib.close, 12)\n'
        'mom1 = momentum(mom0, 1)\n'
    )
    types = _types(source)
    assert types['mom0'] == 'f'
    assert types['mom1'] == 'f'

    table = infer_module(ast.parse(source), 'test')
    contexts = {result.params for result in table.contexts.values()
                if result.key == 'momentum'}
    assert contexts == {('f', 'i')}


def __test_a_forward_reference_resolves_on_one_pass__():
    """A call to a definition further down needs no second walk of the module"""
    types = _types(
        'z = later(2)\n'
        '\n'
        'def later(x):\n'
        '    return x + 1\n'
    )
    assert types['z'] == 'i'


def __test_a_definition_inside_an_if_is_typed__():
    """A ``def`` in a compound statement is a definition like any other"""
    source = (
        'from pynecore import lib\n'
        'if lib.bar_index >= 0:\n'
        '    def hidden(x):\n'
        '        return x * 2\n'
        'z = hidden(3)\n'
    )
    assert _types(source)['z'] == 'i'
    table = infer_module(ast.parse(source), 'test')
    assert table.funcs['hidden'].ret == 'i'


def __test_direct_recursion_stays_unknown_without_looping__():
    """A function calling itself is untypable, and must still settle"""
    types = _types(
        'from pynecore import lib\n'
        'def down(n):\n'
        '    return 1 if n <= 0 else down(n - 1)\n'
        '\n'
        'z = down(3)\n'
    )
    assert types['z'] == '?'


@pytest.mark.parametrize('source', [
    'def ping():\n'
    '    return pong()\n'
    '\n'
    'def pong():\n'
    '    return ping()\n'
    '\n'
    'z = ping()\n',
    'def ping(n):\n'
    '    return pong(n)\n'
    '\n'
    'def pong(n):\n'
    '    return ping(n)\n'
    '\n'
    'z = ping(1)\n',
], ids=['no-parameter', 'one-parameter'])
def __test_mutual_recursion_stays_unknown_without_looping__(source):
    """Two helpers returning each other are untypable, and settle with or without parameters"""
    types = _types(source)
    assert types['z'] == '?'


def __test_a_recursive_call_is_reported__():
    """The UNKNOWN a re-entrant call produces carries its provenance"""
    tree = ast.parse(
        'def down(n):\n'
        '    return down(n - 1)\n'
        '\n'
        'z = down(3)\n'
    )
    table = infer_module(tree, 'test')
    reasons = {diag.origin.reason for diag in table.diags if diag.origin is not None}
    assert 'recursion' in reasons


CROSSING_GROUPS = '''
from pynecore import lib
from pynecore.core.overload import overload
from pynecore.core.pine_udt import udt


@udt
class P:
    a: float = lib.na


@udt
class Q:
    b: int = 0


def main():
    @overload
    def show(this: Q) -> str:
        return lib.string.tostring(this.b)

    @overload
    def get(this: P, key: str):
        return show(Q.new()) if key == 'q' else lib.string.tostring(this.a)

    @overload
    def show(this: P):
        out: list[str] = lib.array.new_string()
        lib.array.push(out, get(this, 'a'))
        return lib.array.join(out, ',')

    s = show(P.new(1.0))
'''


def __test_a_group_call_walks_only_the_implementation_it_selects__():
    """
    Two groups calling each other settle without a stale UNKNOWN.

    ``get`` calls ``show`` with a ``Q``, which selects the implementation declared
    before it. The ``P`` one, declared after ``get`` and calling back into it,
    is not reached from there: walking it while ``get`` is in progress would
    read ``get``'s return as UNKNOWN and keep the report it causes.
    """
    table = infer_module(ast.parse(CROSSING_GROUPS), 'test')
    assert table.diags == []
    assert table.bindings['main']['s'].ty == 's'
    walks = [(result.key, result.params) for result in table.contexts.values()
             if result.key in ('main·show', 'main·get')]
    assert sorted(walks) == sorted(set(walks))
    assert len(walks) == 3


GROUP_RECURSION = '''
from pynecore.core.overload import overload
from pynecore.core.pine_udt import udt


@udt
class A:
    v: int = 0


@udt
class B:
    a: A = None


def main():
    @overload
    def init(this: A) -> A:
        this.v = 1
        return this

    @overload
    def init(this: B) -> B:
        this.a = init(A.new())
        return {self_call}

    @overload
    def init(this: int) -> int:
        return this

    b = init(B.new())
'''


@pytest.mark.parametrize("self_call,recursive", [
    # The B implementation selects itself
    ('init(this)', True),
    # ... and another implementation of the group is an ordinary call
    ('this', False),
])
def __test_a_group_implementation_selecting_itself_is_reported__(self_call: str,
                                                                 recursive: bool):
    """A call the static selection hands to the implementation it is made from is a recursion"""
    table = infer_module(ast.parse(GROUP_RECURSION.format(self_call=self_call)), 'test')
    reasons = [diag.origin.reason for diag in table.diags if diag.origin is not None]
    assert reasons == (['recursion'] if recursive else [])


def __test_a_loop_body_with_a_context_call_converges__():
    """
    A generic helper called from a loop body gets both of the loop's contexts.

    ``total`` starts int and widens to float over the loop, so the helper is
    analysed once per type and the binding it feeds ends up joined.
    """
    source = (
        'from pynecore import lib\n'
        'def twice(v):\n'
        '    return v * 2\n'
        '\n'
        'total = 0\n'
        'seen = 0\n'
        'for _ in range(3):\n'
        '    seen = twice(total)\n'
        '    total = total + 0.5\n'
    )
    types = _types(source)
    assert types['total'] == 'f'
    assert types['seen'] == 'f'

    table = infer_module(ast.parse(source), 'test')
    contexts = {result.params: result.ret for result in table.contexts.values()
                if result.key == 'twice'}
    assert contexts == {('i',): 'i', ('f',): 'f'}

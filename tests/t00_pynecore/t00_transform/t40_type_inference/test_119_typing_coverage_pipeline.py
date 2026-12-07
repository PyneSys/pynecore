"""
Typing coverage of the analysed pipeline, local variables and call checks.

The whole analysed pipeline leaves no untyped value; a function nothing calls is
still typed; a lib parameter filled twice is reported; one local name spelling
several variables is bound once per variable; and a body typed differently per
call site is still typed.
"""
import ast
from pathlib import Path

import pytest

from ...pine_analysis import analyse_module
from pynecore.errorcodes import CALL_ARGUMENT_TWICE
from pynecore.transformers.pine_type_infer import infer_module
from pynecore.transformers.pine_type_rules import (
    BOOL, FLOAT, INT, STR, UNKNOWN, builtin_class_id, get_ty, object_ty,
)


def _types(source: str, scope: str = '') -> dict[str, str]:
    """Infer a snippet and return one scope's bindings as name -> type."""
    tree = ast.parse(source)
    table = infer_module(tree, 'test')
    return {name: binding.ty for name, binding in table.bindings.get(scope, {}).items()}


# --- the whole analysed pipeline -------------------------------------------

#: A script that reaches BOTH plumbing families at once: a non-bool ``if`` test
#: is what ``PineTruthinessTransformer`` rewrites into a ``__class__`` compare
#: over a bound temporary, and ``request.security`` is what
#: ``SecurityTransformer`` splits into a write, a signal, a wait and a read.
_PLUMBED = '''"""
@pyne
"""
from pynecore.lib import close, high, low, open, plot, request, script, ta, timeframe


@script.indicator("plumbing")
def main():
    hot = close > open
    if hot:
        upper = high
    else:
        upper = low
    if close - open:
        lower = low
    else:
        lower = high
    plot(upper)
    plot(lower)
    daily = request.security(timeframe.period, "D", ta.sma(close, 5))
    plot(daily + low)


if __name__ == "__main__":
    from pynecore.standalone import run
    run(__file__)
'''


def _value_positions(tree: ast.Module) -> list[ast.expr]:
    """
    Every expression whose TYPE a consumer reads.

    What is left out is structural rather than valued: a callee chain, an
    annotation, a decorator, a store target, a docstring, and the base of an
    attribute chain -- the ``lib`` of ``lib.volume`` is a namespace reference,
    not a value.

    :param tree: The analysed module
    :return: The value-position expressions, in walk order
    """
    skip: set[int] = set()

    def bury(node: ast.AST) -> None:
        for child in ast.walk(node):
            skip.add(id(child))

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            bury(node.func)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in node.decorator_list:
                bury(decorator)
            for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                if arg.annotation is not None:
                    bury(arg.annotation)
            if node.returns is not None:
                bury(node.returns)
        elif isinstance(node, ast.AnnAssign):
            bury(node.annotation)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, str):
            skip.add(id(node.value))
        elif isinstance(node, ast.Attribute):
            skip.add(id(node.value))
        elif not isinstance(getattr(node, 'ctx', ast.Load()), ast.Load):
            bury(node)
    return [node for node in ast.walk(tree)
            if isinstance(node, ast.expr) and id(node) not in skip]


def __test_the_analysed_pipeline_leaves_no_untyped_value__(tmp_path: Path):
    """
    The plumbing the earlier passes emit is typed along with the script.

    Run over the REAL pipeline prefix, the same one an import takes: what a
    hand-built snippet cannot show is that the truthiness rewrite and the
    security split leave value positions behind, and each of those is an
    expression the ``@pyne edge`` gate would reject.
    """
    script = tmp_path / 'plumbed.py'
    script.write_text(_PLUMBED)
    analysed = analyse_module(str(script))
    assert analysed is not None, "the analysis did not recognize the script"
    tree = analysed[0]

    emitted = {node.func.id for node in ast.walk(tree)
               if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert '__sec_read__' in emitted, "the security split did not run"
    assert any(isinstance(node, ast.Attribute) and node.attr == '__class__'
               for node in ast.walk(tree)), "the truthiness rewrite did not run"

    untyped = [ast.unparse(node) for node in _value_positions(tree)
               if get_ty(node) == UNKNOWN]
    assert not untyped, f'{len(untyped)} untyped value position(s): {untyped}'


def __test_a_bare_wrapper_declaration_takes_the_type_of_its_value__():
    """``x: Series = expr`` says how x lives; what it holds is what expr is"""
    types = _types('''
from pynecore import lib
from pynecore.types import Series, Persistent


def main(length: int):
    ema: Series = lib.ta.ema(lib.close, length)
    flag: Persistent = length != 3
    ln: Persistent = lib.line.new(1, 1.0, 2, 2.0)
    later: Series
    later = ema * 2
    declared: Series[int] = 1
    return ema + later
''', 'main')
    assert types['ema'] == FLOAT
    assert types['flag'] == BOOL
    assert types['ln'] == object_ty(builtin_class_id('Line'))
    assert types['later'] == FLOAT
    assert types['declared'] == INT


def __test_a_declared_series_rejects_a_value_it_does_not_hold__():
    """``Series[int] = 1.5`` is Pine's ``int x = 1.5``: a declaration the value contradicts"""
    source = '''
from pynecore.types import Series


def main():
    declared: Series[int] = 1.5
    return declared
'''
    table = infer_module(ast.parse(source), 'test')
    binding = table.binding('main', 'declared')
    assert binding is not None and binding.ty == UNKNOWN and binding.series
    assert binding.unknown is not None and binding.unknown.reason == 'type-mismatch'
    assert [(d.origin.reason, d.line) for d in table.diags if d.origin is not None] \
        == [('type-mismatch', 6)]


def __test_a_dynamic_default_is_absence_until_the_prologue_assigns__():
    """A dynamic default parameter is typed by what the prologue assigns to it.

    ``DynamicDefaultTransformer`` moves a ``lib``-reading default behind a
    sentinel and a prologue; a caller that omits the argument passes the
    sentinel, and the parameter's type is what the prologue assigns.
    """
    types = _types('''
from pynecore import lib
from pynecore.core.instance_state import __dyn_default__


def calc(price, compared=__dyn_default__):
    if compared is __dyn_default__:
        compared = lib.close
    return price >= compared


def main():
    one = calc(lib.high)
    two = calc(lib.high, lib.low)
    return one and two
''', 'calc')
    assert types['compared'] == FLOAT
    assert types['price'] == FLOAT


# --- a function nothing calls ------------------------------------------------


NEVER_CALLED = '''
from pynecore import lib


def scale(value):
    return value * 2.0


def main():
    start = lib.input.int(10)
{body}
    return scale(lib.close)
'''


@pytest.mark.parametrize('body', [
    # Its parameter has no type, and neither has anything built on it
    pytest.param('    def mid(length):\n'
                 '        return (lib.ta.highest(length) + lib.ta.lowest(length)) / 2\n',
                 id='untyped_parameter'),
    # A helper it calls is only typed by the calls that are made
    pytest.param('    def twice(value):\n        return scale(value)\n', id='calls_a_helper'),
    # One it would have called is never called either
    pytest.param('    def outer(value):\n        return inner(value)\n\n'
                 '    def inner(value):\n        return value + start\n',
                 id='calls_an_uncalled_sibling'),
])
def __test_a_nested_function_nothing_calls_has_no_instance__(body: str):
    """Pine types a function per call, so an untyped parameter of one never called is no gap"""
    table = infer_module(ast.parse(NEVER_CALLED.format(body=body)), 'test')

    assert not table.diags
    assert table.bindings['scale']['value'].ty == FLOAT
    assert not any(scope.startswith('main·') for scope in table.bindings)


@pytest.mark.parametrize('body, scope', [
    # Every parameter states its type: the definition describes its one instance
    pytest.param('    def shifted(length: int):\n        return missing(length)\n', 'main·shifted',
                 id='annotated_parameter'),
    # A parameterless one is its own instance too
    pytest.param('    def level():\n        return missing(start)\n', 'main·level',
                 id='no_parameters'),
])
def __test_a_nested_function_that_states_its_types_is_still_typed__(body: str, scope: str):
    """A never-called nested function whose parameters are all typed is still inferred."""
    table = infer_module(ast.parse(NEVER_CALLED.format(body=body)), 'test')

    assert scope in table.bindings
    assert [diag.origin.reason for diag in table.diags if diag.origin] == ['unknown-call']


def __test_a_module_level_function_nothing_calls_is_still_typed__():
    """An importer may call it, so the context its definition describes stands"""
    table = infer_module(ast.parse(
        'def spread(high, low):\n    return high - low\n\n\ndef main():\n    return 1\n'), 'test')

    assert {diag.origin.detail for diag in table.diags if diag.origin} == {'high', 'low'}


# --- a lib parameter filled twice --------------------------------------------


def _codes(statement: str) -> list[str]:
    """The diagnostic codes one statement over the lib reports."""
    table = infer_module(ast.parse(f'from pynecore import lib\n{statement}\n'), 'test')
    return [diag.code for diag in table.diags]


@pytest.mark.parametrize('statement', [
    # A function
    'x = lib.ta.sma(lib.close, source=lib.close)',
    'x = lib.ta.ema(lib.close, source=lib.close)',
    # A group, each of whose implementations starts with the same parameter
    'x = lib.ta.highest(lib.close, 5, source=lib.high)',
    'x = lib.math.round(1.5, number=2.5)',
])
def __test_a_keyword_naming_a_filled_lib_parameter_is_reported__(statement: str):
    """Python raises on a parameter given a positional and a keyword argument"""
    assert _codes(statement) == [CALL_ARGUMENT_TWICE.code]


@pytest.mark.parametrize('statement', [
    'x = lib.ta.sma(lib.close, length=5)',
    'x = lib.ta.sma(source=lib.close, length=5)',
    'x = lib.math.round(1.5, precision=2)',
    # The one-argument implementation names ``length`` first; the two-argument
    # one takes ``close`` for its source and the keyword for its length
    'x = lib.ta.highest(lib.close, length=5)',
])
def __test_a_keyword_naming_a_free_lib_parameter_is_taken__(statement: str):
    """A group is called wrongly only where no implementation binds the call"""
    assert not _codes(statement)


# --- the variables one local name spells --------------------------------------


def _main_types(tmp_path: Path, body: str) -> tuple[dict[str, str], list[str]]:
    """Analyse a script whose ``main`` holds a body: its bindings and its diagnostic codes."""
    lines = ''.join(f'    {line}\n' for line in body.splitlines())
    script = tmp_path / 'segmented.py'
    script.write_text('"""@pyne"""\nfrom pynecore import lib\nfrom pynecore.lib import script\n\n\n'
                      f'@script.indicator("segmented")\ndef main():\n{lines}')
    analysed = analyse_module(str(script))
    assert analysed is not None, "the analysis did not recognize the script"
    table = analysed[1]
    return ({name: binding.ty for name, binding in table.bindings['main'].items()},
            [diag.code for diag in table.diags])


@pytest.mark.parametrize('body,expected', [
    # Two blocks each declaring their own: Pine scopes a variable to its block
    pytest.param('if lib.bar_index > 0:\n    v = 1\n    lib.math.abs(v)\n'
                 'if lib.bar_index > 1:\n    v = "s"\n    w = v + "x"',
                 {'v': INT, 'v@2': STR}, id='two_if_blocks'),
    # ... and so does a loop, for the variable it steps
    pytest.param('for v in lib.array.new_int(1, 0):\n    lib.math.abs(v)\n'
                 'for v in lib.array.new_string(1, "s"):\n    w = v + "x"',
                 {'v': INT, 'v@2': STR}, id='two_for_loops'),
    # A statement of the same block storing a type the variable cannot hold
    # starts another variable: nothing read above it is stored below
    pytest.param('v = 1\nlib.math.abs(v)\nv = "s"\nw = v + "x"\nv = 2\nlib.math.abs(v)',
                 {'v': INT, 'v@2': STR, 'v@3': INT}, id='same_block_type_change'),
    # Two blocks may hold a number each without the float reaching the int
    pytest.param('if lib.bar_index > 0:\n    v = 1\n    lib.math.abs(v)\n'
                 'if lib.bar_index > 1:\n    v = 2.5\n    lib.math.abs(v)',
                 {'v': INT, 'v@2': FLOAT}, id='int_and_float_blocks'),
])
def __test_a_local_name_spelling_several_variables_is_bound_once_per_variable__(
        tmp_path: Path, body: str, expected: dict[str, str]):
    """A local name that spells several Pine variables gets one binding per variable."""
    types, codes = _main_types(tmp_path, body)
    assert {name: ty for name, ty in types.items() if name != 'w'} == expected
    assert not codes


@pytest.mark.parametrize('body,expected', [
    # Pine's ``:=`` on a variable declared above: one variable, a float from the start
    pytest.param('v = 1\nlib.math.abs(v)\nv = 2.5\nlib.math.abs(v)', {'v': FLOAT},
                 id='reassigned_int_to_float'),
    # A value read where no variable of the name was declared in the block
    pytest.param('if lib.bar_index > 0:\n    v = 1\nelse:\n    v = 2.5\nlib.math.abs(v)',
                 {'v': FLOAT}, id='read_after_branches'),
    # A loop reads above the store what the round before stored
    pytest.param('n = 0\nwhile n < 3:\n    n = n + 1\n    v = n\n    lib.math.abs(v)',
                 {'n': INT, 'v': INT}, id='loop_reads_previous_round'),
])
def __test_a_local_name_spelling_one_variable_keeps_one_binding__(
        tmp_path: Path, body: str, expected: dict[str, str]):
    """A local name that spells one Pine variable keeps a single binding."""
    types, codes = _main_types(tmp_path, body)
    assert types == expected
    assert not codes


@pytest.mark.parametrize('body', [
    # Two branches read after them are one variable
    pytest.param('if lib.bar_index > 0:\n    v = 1\nelse:\n    v = "s"\nw = v + "x"',
                 id='branches_read_after'),
    # A loop body storing what the next round reads above it
    pytest.param('v = 1\nwhile lib.bar_index > 0:\n    lib.math.abs(v)\n    v = "s"',
                 id='loop_stores_for_next_round'),
])
def __test_a_variable_holding_two_types_is_still_reported__(tmp_path: Path, body: str):
    """Pine rejects a variable whose assignments disagree"""
    _, codes = _main_types(tmp_path, body)
    assert codes[:1] == ['E0023']


def __test_a_name_a_nested_function_reads_is_one_variable__():
    """The nested body reads whichever store ran last, so the stores are not kept apart"""
    table = infer_module(ast.parse(
        'def main():\n    v = 1\n    def read():\n        return v\n    v = "s"\n    read()\n'
        'main()\n'), 'test')
    assert set(table.bindings['main']) == {'v'}
    assert table.diags[0].code == 'E0023'


def __test_a_nested_function_splits_its_own_locals__(tmp_path: Path):
    """A segment belongs to its function: the enclosing one's same-named segments say nothing"""
    types, codes = _main_types(
        tmp_path,
        'v = "a"\nw = v + "x"\nv = "b"\nw = v + "x"\n'
        'def inner():\n    v = "a"\n    w = v + "x"\n    v = 2\n    return v + 1\ninner()')
    assert not codes
    assert types == {'v': STR, 'w': STR}


# --- a body typed differently per call site, scaffolding, a loop over a map ---

@pytest.mark.parametrize('body', [
    # A scalar of another type at each call site
    pytest.param('def pick(value, other):\n    return other if lib.bar_index > 0 else value\n'
                 'a = pick(1, 2)\nb = pick("x", "y")',
                 id='scalar_per_call_site'),
    # A container of another element type at each call site
    pytest.param('def push(values, value):\n    lib.array.remove(values, 0)\n'
                 '    return lib.array.unshift(values, value)\n'
                 'push(lib.array.new_int(1, 0), 1)\npush(lib.array.new_float(1, 0.0), 1.5)',
                 id='container_per_call_site'),
])
def __test_a_body_typed_differently_per_call_site_is_typed__(tmp_path: Path, body: str):
    """Pine instantiates a function per call: what one stamp cannot spell is still no gap"""
    _, codes = _main_types(tmp_path, body)
    assert not codes


def __test_a_value_one_call_site_leaves_untyped_is_still_reported__():
    """A call site passing a value of no known type is a gap, whatever the others pass"""
    table = infer_module(ast.parse(
        'def main(untyped):\n    def pick(value):\n        return value\n'
        '    a = pick(1)\n    b = pick("x")\n    c = pick(untyped)\n'), 'test')
    # The read inside the helper, and the argument that brought the gap
    assert [(diag.code, diag.line) for diag in table.diags] == [('E0012', 3), ('E0012', 6)]


SHIM_WITH_A_REQUIRED_TAIL = '''"""
@pyne edge
"""
from pynecore.core.pine_export import Exported, export
from pynecore.lib import script
from typing import Protocol, Any


__all__ = ['scaled']


class _ProtocolScaled(Protocol):
    def __call__(self, factor: int = 2, length: int = ...) -> Any: ...


scaled: _ProtocolScaled = Exported()


@script.library('probe')
def main():
    @export
    def scaled(factor: int = 2, length: int = 1):
        return length * factor
'''


def __test_an_export_shim_holds_no_value__():
    """A parameter required after a defaulted one stands in the shim as ``= ...``"""
    table = infer_module(ast.parse(SHIM_WITH_A_REQUIRED_TAIL), 'test')
    assert not [diag.code for diag in table.diags]


def __test_a_loop_over_a_map_types_the_key_and_the_value__(tmp_path: Path):
    """``for [key, value] in m`` compiles to ``for key, value in m.items()``"""
    types, codes = _main_types(
        tmp_path,
        'm: dict[str, float] = lib.map.new()\n'
        'for key, value in m.items():\n    w = key + "x"\n    lib.math.abs(value)')
    assert not codes
    assert (types['key'], types['value']) == (STR, FLOAT)


OWN_EXPORT_BY_NAME = '''"""
@pyne edge
"""
from pynecore.core.pine_export import Exported, export
from pynecore.core.pine_method import method, method_call
from pynecore.core.pine_udt import udt
from pynecore.lib import script
from typing import Protocol, Any


__all__ = ['Tile', 'area', 'double']


@udt
class Tile:
    side: float = 1.0


class _ProtocolArea(Protocol):
    def __call__(self, this: Tile) -> Any: ...


class _ProtocolDouble(Protocol):
    def __call__(self, tile: Tile) -> Any: ...


area: _ProtocolArea = Exported()
double: _ProtocolDouble = Exported()


@script.library('probe')
def main():
    @export
    @method
    def area(this: Tile):
        return this.side * this.side
DECORATOR
    def double(tile: Tile):
        return method_call('area', tile) * 2.0
'''


def __test_a_library_reaches_its_own_export_by_name__():
    """The module declaring the receiver's class is asked first, and holds the proxy"""
    table = infer_module(
        ast.parse(OWN_EXPORT_BY_NAME.replace('DECORATOR', '\n    @export')), 'test')
    assert not [diag.code for diag in table.diags]
    assert table.funcs['main·double'].ret == FLOAT


def __test_a_method_no_proxy_holds_is_not_reached_by_name__():
    """Only an ``Exported`` proxy answers a name"""
    source = OWN_EXPORT_BY_NAME.replace('DECORATOR', '\n    @export') \
        .replace('area: _ProtocolArea = Exported()\n', '') \
        .replace("    @export\n    @method\n", "    @method\n")
    table = infer_module(ast.parse(source), 'test')
    assert [diag.code for diag in table.diags][:1] == ['E0054']

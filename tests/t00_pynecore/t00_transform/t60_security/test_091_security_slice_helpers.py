"""
@pyne

Security slice: a helper of main() is cut to what the requested expression needs
"""
import ast

import pytest

from pynecore.transformers.security import SecurityTransformer
from pynecore.transformers.security_slice import (
    CLONE_PREFIX, SecuritySliceTransformer,
)


def __test_helper_clones(source: str) -> list[ast.FunctionDef]:
    """The clones the security split and the slicer make of a source.

    :param source: The module source.
    :return: The clones, in context order.
    """
    tree = SecuritySliceTransformer().visit(SecurityTransformer().visit(ast.parse(source)))
    return [node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith(CLONE_PREFIX)]


def __test_helper_def(clone: ast.FunctionDef, name: str) -> ast.FunctionDef:
    """The function ``name`` of a clone."""
    return next(node for node in clone.body
                if isinstance(node, ast.FunctionDef) and node.name == name)


def __test_helper_own(clone: ast.FunctionDef) -> str:
    """The clone's own statements as source text, its functions left out."""
    return '\n'.join(ast.unparse(node) for node in clone.body
                     if not isinstance(node, ast.FunctionDef))


def __test_a_helper_loses_its_chart_only_code__():
    """The body, the parameters and the returned values nothing needs are gone

    ``pivots`` feeds the drawing part alone, so its argument goes with the
    parameter and the statement filling it goes from ``main()``.
    """
    [clone] = __test_helper_clones("""
@script.indicator("t")
def main():
    pivots = lib.array.new_float(0)
    lib.array.push(pivots, lib.high)

    def calc(pivots, src, length=5, width=1):
        avg = lib.ta.sma(src, length)
        d = lib.request.security(lib.syminfo.tickerid, "1D", avg)
        first = lib.array.get(pivots, 0)
        lib.line.new(lib.bar_index, first, lib.bar_index + 1, first, width=width)
        return d, first

    d, first = calc(pivots, lib.close, width=2)
    lib.plot(d + first)
""")
    calc = __test_helper_def(clone, 'calc')
    body = ast.unparse(calc)

    assert ast.unparse(calc.args) == 'src, length=5'
    assert 'lib.ta.sma(src, length)' in body and '__sec_write__' in body
    assert 'lib.line.new' not in body and 'lib.array.get' not in body
    assert ast.unparse(calc.body[-1]) == 'return (lib._na_none, lib._na_none)'
    [call] = [node for node in clone.body if not isinstance(node, ast.FunctionDef)]
    assert isinstance(call, ast.Assign) and ast.unparse(call.value) == 'calc(lib.close)'


def __test_a_returned_value_another_context_reads_stays__():
    """Only the element the second context's expression reads is computed"""
    clones = __test_helper_clones("""
@script.indicator("t")
def main():
    def calc(src):
        avg = lib.ta.sma(src, 5)
        low = lib.ta.lowest(src, 5)
        d = lib.request.security(lib.syminfo.tickerid, "1D", avg)
        return d, low, avg

    d, low, avg = calc(lib.close)
    w = lib.request.security(lib.syminfo.tickerid, "1W", low * 2)
    lib.plot(d + w + avg)
""")
    returned = {clone.name: ast.unparse(__test_helper_def(clone, 'calc').body[-1])
                for clone in clones}

    assert returned == {
        f'{CLONE_PREFIX}0__': 'return (lib._na_none, low, lib._na_none)',
        f'{CLONE_PREFIX}1__': 'return (lib._na_none, lib._na_none, lib._na_none)'}


def __test_every_call_mutating_a_read_collection_stays__():
    """A helper's mutation of the collection the expression reads keeps both its calls

    The mutation reaches the collection through a parameter, and the helper's
    other statement is not needed by either call.
    """
    [clone] = __test_helper_clones("""
@script.indicator("t")
def main():
    store = lib.array.new_float(0)

    def add(target, value):
        lib.array.push(target, value)
        lib.label.new(lib.bar_index, value)

    add(store, lib.high)
    add(store, lib.low)
    d = lib.request.security(lib.syminfo.tickerid, "1D", lib.array.sum(store))
    lib.plot(d)
""")
    assert ast.unparse(__test_helper_def(clone, 'add')) == (
        'def add(target, value):\n    lib.array.push(target, value)')
    own = __test_helper_own(clone)
    assert 'add(store, lib.high)' in own and 'add(store, lib.low)' in own


def __test_a_parameter_is_followed_through_nested_helpers__():
    """An argument stays where the innermost helper needs it, at every level"""
    [clone] = __test_helper_clones("""
@script.indicator("t")
def main():
    length = lib.math.max(2, 3)
    colour = lib.color.new(lib.color.red, 50)

    def inner(size, tint):
        d = lib.request.security(lib.syminfo.tickerid, "1D", lib.ta.sma(lib.close, size))
        lib.bgcolor(tint)
        return d

    def outer(count, shade):
        result = inner(count, shade)
        return result

    lib.plot(outer(length, colour))
""")
    assert ast.unparse(__test_helper_def(clone, 'inner').args) == 'size'
    outer = __test_helper_def(clone, 'outer')
    assert ast.unparse(outer.args) == 'count'
    assert 'result = inner(count)' in ast.unparse(outer)
    own = __test_helper_own(clone)
    assert 'length = ' in own and 'colour' not in own
    assert 'lib.plot(outer(length))' in own


def __test_an_argument_that_acts_stays__():
    """An argument changing what the expression reads is evaluated, needed or not"""
    [clone] = __test_helper_clones("""
@script.indicator("t")
def main():
    store = lib.array.new_float(3, 1.0)

    def calc(taken, src):
        lib.label.new(lib.bar_index, taken)
        d = lib.request.security(lib.syminfo.tickerid, "1D", src + lib.array.size(store))
        return d

    lib.plot(calc(lib.array.pop(store), lib.close))
""")
    calc = __test_helper_def(clone, 'calc')
    assert ast.unparse(calc.args) == 'taken, src'
    assert 'lib.label.new' not in ast.unparse(calc)
    assert 'calc(lib.array.pop(store), lib.close)' in __test_helper_own(clone)


@pytest.mark.parametrize('extra, call', [
    pytest.param('', 'other = calc\n    d = calc(lib.close)', id='used_as_a_value'),
    pytest.param('', 'd = calc(*[lib.close])', id='unpacked_argument'),
    pytest.param('if src > 1:\n            return src', 'd = calc(lib.close)', id='early_return'),
])
def __test_a_helper_with_unknown_uses_is_kept_whole__(extra: str, call: str):
    """A helper whose calls or exits the slice cannot follow keeps its whole body

    :param extra: A statement at the start of the helper.
    :param call: How ``main()`` uses the helper.
    """
    [clone] = __test_helper_clones(f"""
@script.indicator("t")
def main():
    def calc(src):
        {extra or 'pass'}
        avg = lib.ta.sma(src, 5)
        d = lib.request.security(lib.syminfo.tickerid, "1D", avg)
        lib.label.new(lib.bar_index, d)
        return d

    {call}
    lib.plot(d)
""")
    assert 'lib.label.new' in ast.unparse(__test_helper_def(clone, 'calc'))

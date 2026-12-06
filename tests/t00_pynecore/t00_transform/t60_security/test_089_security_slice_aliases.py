"""
@pyne

Security slice: the alias model of bindings, helpers and arguments
"""
import ast

from pynecore.transformers.security import SecurityTransformer
from pynecore.transformers.security_slice import (
    CLONE_PREFIX, SecuritySliceTransformer,
)


def __test_helper_transform(source: str) -> ast.Module:
    """Run the security split and the slicer over a source string.

    The two passes are run alone: the slicer only needs a lowered security tree
    (write blocks, ``__sec_read__`` calls and ``__security_contexts__``), which
    :class:`SecurityTransformer` alone produces.

    :param source: The module source.
    :return: The transformed module.
    """
    tree = ast.parse(source)
    tree = SecurityTransformer().visit(tree)
    tree = SecuritySliceTransformer().visit(tree)
    ast.fix_missing_locations(tree)
    return tree


def __test_helper_clones(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    """Every emitted clone of the module, keyed by its name."""
    clones: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith(CLONE_PREFIX):
            clones[node.name] = node
    return clones


def __test_helper_only_clone(tree: ast.Module) -> ast.FunctionDef:
    """The single clone the module is expected to carry."""
    clones = __test_helper_clones(tree)
    assert len(clones) == 1, f"expected exactly one clone, got {sorted(clones)}"
    return next(iter(clones.values()))


def __test_helper_body(clone: ast.FunctionDef) -> str:
    """The clone's body as source text."""
    return '\n'.join(ast.unparse(stmt) for stmt in clone.body)


def __test_helper_pipeline(source: str) -> ast.Module:
    """Run the whole analysis half of the pipeline over a source string.

    The slicer's copy analysis reads the tree the earlier passes produce, so a
    dependency hoist is only visible end to end.

    :param source: The module source.
    :return: The analysed module, locations fixed up for unparsing.
    """
    import os
    from pathlib import Path
    from pynecore.core.import_hook import _analyse_tree, _module_mode
    os.environ['PYNE_SAVE_SCRIPT_TOML'] = '0'
    tree = ast.parse(source)
    path = Path(__file__).parent / 'security_slice_probe.py'
    tree = _analyse_tree(tree, source, path, _module_mode(tree)[1])
    ast.fix_missing_locations(tree)
    return tree


def __test_scalars_and_library_helpers_join_no_alias_class__(log):
    """A scalar handed around does not tie unrelated statements to the expression

    ``length`` feeds both the expression and a helper call the expression never
    reads, and ``mult`` comes out of ``cast_int``, a function a pynecore import
    binds. A scalar is a value, so passing it to a call or choosing between two
    of them aliases nothing, and a library helper touches no global of the
    script: the helper call and everything feeding only it must be dropped. In
    a child whose timeframe makes ``mult`` zero, running it would raise.
    """
    source = '''"""
@pyne
"""
from pynecore.core.pine_cast import cast_int
from pynecore.lib import script, request, syminfo, close, input, plot, ta, timeframe

@script.indicator("t")
def main(length=input.int(7), mode=input.string("a")):
    rsi = ta.rsi(close, length)
    sec = request.security(syminfo.tickerid, "5", rsi)
    mult = cast_int(15 / timeframe.multiplier)

    def manual(time_mult, len):
        return ta.rma(close, len * time_mult)

    man = manual(mult, length)
    chosen = sec if mode == "a" else man
    plot(chosen)
'''
    tree = __test_helper_pipeline(source)
    body = __test_helper_body(__test_helper_only_clone(tree))
    assert 'lib.ta.rsi' in body, "the expression's own input was dropped"
    assert 'manual(mult' not in body, "a helper call the expression never reads was kept"
    assert 'cast_int' not in body, "a scalar feeding only the dropped call was kept"
    assert 'chosen' not in body, "a choice between two scalars was kept"
    log.info("the scalar-only helper chain was dropped")


def __test_a_color_alias_mutation_stays_in_the_slice__(log):
    """A color is a scalar type but a mutable object: its alias still counts

    ``alias.t = 50`` changes the very object ``c`` names, so the transparency
    the expression reads depends on both the alias binding and the mutation.
    Treating the color like an immutable scalar would drop them and hand the
    child the untouched color.
    """
    source = '''"""
@pyne
"""
from pynecore.lib import script, request, syminfo, color, plot

@script.indicator("t")
def main():
    c = color.new(color.red, 0)
    alias = c
    alias.t = 50
    value = c.t
    sec = request.security(syminfo.tickerid, "5", value)
    plot(sec)
'''
    tree = __test_helper_pipeline(source)
    body = __test_helper_body(__test_helper_only_clone(tree))
    assert 'alias = c' in body, "the color alias binding was dropped"
    assert 'alias.t = 50' in body, "the mutation through the color alias was dropped"
    log.info("the color alias mutation was kept")


def __test_helper_body_without_defs(clone: ast.FunctionDef) -> str:
    """The clone's statements other than function definitions, as source text."""
    return '\n'.join(ast.unparse(stmt) for stmt in clone.body
                     if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)))


def __test_every_binding_form_carries_an_alias__(log):
    """A mutation through a name bound by any binding form stays in the slice

    Each name below is bound to ``store`` by a different form: an unpacking,
    an unpacking of a helper's tuple, a walrus, a ``case`` capture and a
    ``for`` target unpacking. Each mutates the collection the expression
    reads, so dropping one would hand the child an emptier array.
    """
    source = """
@script.indicator("t")
def main():
    store = lib.array.new_float(0)
    other = lib.array.new_float(0)
    a, b = store, other
    lib.array.push(a, lib.close)

    def pair():
        return store, other

    c, e = pair()
    lib.array.push(c, lib.close)
    (w := store)
    lib.array.push(w, lib.close)
    match store:
        case m:
            lib.array.push(m, lib.close)
    for item, _ in ((store, 1),):
        lib.array.push(item, lib.close)
    d = lib.request.security(lib.syminfo.tickerid, "1D", lib.array.size(store))
    lib.plot(d)
"""
    body = __test_helper_body(__test_helper_only_clone(__test_helper_transform(source)))
    for name in ('a', 'c', 'w', 'm', 'item'):
        assert f'lib.array.push({name},' in body, f"the mutation through {name!r} was dropped"
    log.info("every binding form kept its mutation")


def __test_a_helper_mutating_its_parameter_keeps_the_call__(log):
    """What a helper does to a parameter it does to the argument of the call"""
    source = """
@script.indicator("t")
def main():
    store = lib.array.new_float(0)

    def bump(arr):
        lib.array.push(arr, lib.close)

    bump(store)
    d = lib.request.security(lib.syminfo.tickerid, "1D", lib.array.size(store))
    lib.plot(d)
"""
    body = __test_helper_body(__test_helper_only_clone(__test_helper_transform(source)))
    assert 'bump(store)' in body, "the call mutating the read collection was dropped"
    log.info("the mutating helper call was kept")


def __test_a_helper_storing_an_argument_in_another_is_followed__(log):
    """An argument a helper stores inside another is reached through that one

    ``put`` pushes ``inner`` into ``outer``, so mutating the first element of
    ``outer`` mutates ``inner``, which the expression reads.
    """
    source = """
@script.indicator("t")
def main():
    inner = lib.array.new_float(0)
    outer = lib.array.new_float(0)

    def put(dst, item):
        lib.array.push(dst, item)

    put(outer, inner)
    lib.array.push(lib.array.get(outer, 0), lib.close)
    d = lib.request.security(lib.syminfo.tickerid, "1D", lib.array.size(inner))
    lib.plot(d)
"""
    body = __test_helper_body(__test_helper_only_clone(__test_helper_transform(source)))
    assert 'put(outer, inner)' in body, "the call storing the read collection was dropped"
    assert 'lib.array.push(lib.array.get(outer, 0)' in body, \
        "the mutation through the containing collection was dropped"
    log.info("the stored argument was followed through its container")


def __test_an_unpacked_argument_may_be_mutated_by_the_callee__(log):
    """An argument the call unpacks binds no one parameter, so it may be mutated"""
    source = """
@script.indicator("t")
def main():
    store = lib.array.new_float(0)

    def bump(arr):
        lib.array.push(arr, lib.close)

    boxes = (store,)
    bump(*boxes)
    d = lib.request.security(lib.syminfo.tickerid, "1D", lib.array.size(store))
    lib.plot(d)
"""
    body = __test_helper_body(__test_helper_only_clone(__test_helper_transform(source)))
    assert 'bump(*boxes)' in body, "the call through an unpacked argument was dropped"
    log.info("the unpacked call was kept")


def __test_a_helper_only_reading_its_argument_is_dropped__(log):
    """Handing a collection to a helper that only reads it changes nothing"""
    source = """
@script.indicator("t")
def main():
    store = lib.array.new_float(0)

    def peek(arr):
        return lib.array.size(arr)

    lib.plot(peek(store))
    d = lib.request.security(lib.syminfo.tickerid, "1D", lib.array.size(store))
    lib.plot(d)
"""
    body = __test_helper_body_without_defs(
        __test_helper_only_clone(__test_helper_transform(source)))
    assert 'peek(' not in body, "a call only reading the collection was kept"
    log.info("the reading helper call was dropped")


def __test_calls_of_one_helper_are_not_tied_by_its_locals__(log):
    """A helper's own names live in the frame of each call

    Both calls bind the helper's ``total``; only the first feeds the
    expression, and the second runs in a frame (and with persistent state) of
    its own.
    """
    source = """
@script.indicator("t")
def main():
    def accumulate(x):
        total: Persistent[float] = 0.0
        total = total + x
        return total

    a = accumulate(lib.close)
    b = accumulate(lib.open)
    d = lib.request.security(lib.syminfo.tickerid, "1D", a)
    lib.plot(b)
"""
    body = __test_helper_body_without_defs(
        __test_helper_only_clone(__test_helper_transform(source)))
    assert 'accumulate(lib.close)' in body, "the call feeding the expression was dropped"
    assert 'accumulate(lib.open)' not in body, "a call tied only by the helper's locals was kept"
    log.info("the unrelated call of the same helper was dropped")


def __test_rebinding_an_alias_leaves_the_aliased_object__(log):
    """Rebinding a name that aliased a collection does not change the collection"""
    source = """
@script.indicator("t")
def main():
    store = lib.array.new_float(0)
    alias = store
    alias = lib.array.new_float(3)
    lib.plot(lib.array.size(alias))
    d = lib.request.security(lib.syminfo.tickerid, "1D", lib.array.size(store))
    lib.plot(d)
"""
    body = __test_helper_body(__test_helper_only_clone(__test_helper_transform(source)))
    assert 'alias' not in body, "a rebinding of a former alias was kept"
    log.info("the alias rebinding was dropped")


def __test_a_library_type_handed_to_a_call_aliases_nothing__(log):
    """``NA(Color)`` neither mutates nor aliases anything of the script

    ``pick`` binds its result to ``NA(Color)`` or to ``c``. Taking the type
    ``Color`` for a script object would put ``c`` in one alias class with it,
    and the library call would then count as a mutation of ``c``, keeping the
    call of ``pick`` the expression never reads.
    """
    source = '''"""
@pyne
"""
from pynecore.lib import script, request, syminfo, close, color, plot
from pynecore.types import Color, NA

@script.indicator("t")
def main():
    c = color.new(color.red, 0)

    def pick(x):
        z = NA(Color)
        if x > 0:
            z = c
        return z

    p = pick(close)
    sec = request.security(syminfo.tickerid, "5", c.t)
    plot(sec)
    plot(p.t)
'''
    body = __test_helper_body_without_defs(__test_helper_only_clone(__test_helper_pipeline(source)))
    assert 'pick(' not in body, "a call tied to the read color only through NA(Color) was kept"
    log.info("the library type aliased nothing")

"""
@pyne

Security slice: forced guards and values not certainly bound ahead of their guard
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


def __test_helper_slice_name_per_context(tree: ast.Module) -> list[str | None]:
    """The ``slice_main`` of every context, in context order (None when absent)."""
    names: list[str | None] = []
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        target = node.targets[0]
        if not (isinstance(target, ast.Name) and target.id == '__security_contexts__'):
            continue
        assert isinstance(node.value, ast.Dict)
        for ctx in node.value.values:
            assert isinstance(ctx, ast.Dict)
            found: str | None = None
            for key, value in zip(ctx.keys, ctx.values):
                if (isinstance(key, ast.Constant) and key.value == 'slice_main'
                        and isinstance(value, ast.Constant)):
                    found = value.value
            names.append(found)
    return names


def __test_helper_write_guards(clone: ast.FunctionDef) -> list[str]:
    """The user guards still standing around a write or a helper call in a clone."""
    guards: list[str] = []
    for node in ast.walk(clone):
        if isinstance(node, ast.If) and '__active_security__' not in ast.unparse(node.test):
            # The user's ``if`` itself stays; what may not stay under it is a
            # write or a call of the writing helper.
            guarded = ast.unparse(ast.Module(body=[*node.body, *node.orelse], type_ignores=[]))
            if '__sec_write__' in guarded or 'htf(' in guarded:
                guards.append(ast.unparse(node.test))
        elif isinstance(node, (ast.IfExp, ast.BoolOp)) and 'htf' in ast.unparse(node):
            guards.append(ast.unparse(node))
    return guards


def __test_only_the_write_leaves_its_branch__(log):
    """The branch keeps its guard: the write is lifted with the assignment it reads

    The slicing is switched off so the clone holds the whole ``main()``: the
    drawing and the conditionally advancing counter must stay under the ``if``.
    """
    import os
    source = """
@lib.script.indicator("t")
def main():
    count: Persistent[int] = 0
    value = lib.na
    if lib.bar_index % 3 != 1:
        count += 1
        length = 3
        lib.label.new(lib.bar_index, lib.high, "x")
        value = lib.request.security(lib.syminfo.tickerid, "D", lib.ta.sma(lib.close, length))
    lib.plot(value)
    lib.plot(count)
"""
    os.environ['PYNE_NO_SECURITY_SLICE'] = '1'
    try:
        clone = __test_helper_only_clone(__test_helper_transform(source))
    finally:
        os.environ.pop('PYNE_NO_SECURITY_SLICE', None)
    assert __test_helper_write_guards(clone) == []
    guard = next(node for node in clone.body
                 if isinstance(node, ast.If) and 'bar_index' in ast.unparse(node.test))
    guarded = ast.unparse(ast.Module(body=guard.body, type_ignores=[]))
    assert 'count += 1' in guarded and 'label.new' in guarded
    ahead = ast.unparse(ast.Module(body=clone.body[:clone.body.index(guard)], type_ignores=[]))
    # The copy binds a private name: the original still runs under the guard,
    # so a copy writing ``length`` would leave the branch's value behind on a
    # pass that never took the branch
    assert '__sec_dep' in ahead and '= 3' in ahead and '__sec_write__' in ahead
    assert 'length = 3' not in ahead
    assert 'count += 1' not in ahead and 'label.new' not in ahead
    assert 'length = 3' in guarded
    log.info("write and its plain assignment lifted, counter and drawing still guarded")


def __test_an_alias_of_a_mutated_collection_keeps_the_write_guarded__(log):
    """A mutation written through a second name still holds the write back

    ``alias = store`` makes both names denote one array, so ``lib.array.set()``
    on the alias is a mutation of what the request reads through ``store``.
    Lifting the write ahead of it would publish what the array held before the
    branch ran.
    """
    import os
    source = """
@lib.script.indicator("t")
def main():
    store = lib.array.new_float(1, 2.0)
    alias = store
    value = lib.na
    if lib.bar_index % 3 != 1:
        lib.array.set(alias, 0, 3.0)
        value = lib.request.security(lib.syminfo.tickerid, "D", lib.array.get(store, 0))
    lib.plot(value)
"""
    os.environ['PYNE_NO_SECURITY_SLICE'] = '1'
    try:
        tree = __test_helper_transform(source)
    finally:
        os.environ.pop('PYNE_NO_SECURITY_SLICE', None)
    assert __test_helper_clones(tree) == {}
    guarded = __test_helper_guarded_write(tree)
    assert '__sec_write__' in guarded and 'array.set' in guarded
    log.info("the alias tied the write to the mutation")


def __test_an_annotated_alias_of_a_mutated_collection_keeps_the_write_guarded__(log):
    """An annotation does not turn an alias into a fresh object

    ``alias: list[float] = store`` binds the very same array as ``alias =
    store`` does, so the mutation written through the alias must hold the
    write back exactly as the plain spelling does.
    """
    import os
    source = """
@lib.script.indicator("t")
def main():
    store = lib.array.new_float(1, 2.0)
    alias: list[float] = store
    value = lib.na
    if lib.bar_index % 3 != 1:
        lib.array.set(alias, 0, 3.0)
        value = lib.request.security(lib.syminfo.tickerid, "D", lib.array.get(store, 0))
    lib.plot(value)
"""
    os.environ['PYNE_NO_SECURITY_SLICE'] = '1'
    try:
        tree = __test_helper_transform(source)
    finally:
        os.environ.pop('PYNE_NO_SECURITY_SLICE', None)
    assert __test_helper_clones(tree) == {}
    guarded = __test_helper_guarded_write(tree)
    assert '__sec_write__' in guarded and 'array.set' in guarded
    log.info("the annotated alias tied the write to the mutation")


def __test_a_lifted_dependency_does_not_change_its_own_guard__(log):
    """A copied dependency binds a private name, not the one the test reads

    ``x`` is both the guard's input and the request's: a copy keeping the name
    would run ``x = lib.open`` before ``x > 100``, turning a true branch false
    and leaving that value behind on a pass that never took the branch.
    """
    import os
    source = """
@lib.script.indicator("t")
def main():
    x = lib.close
    value = lib.na
    if x > 100:
        x = lib.open
        value = lib.request.security(lib.syminfo.tickerid, "D", x)
    lib.plot(value)
    lib.plot(x)
"""
    os.environ['PYNE_NO_SECURITY_SLICE'] = '1'
    try:
        clone = __test_helper_only_clone(__test_helper_transform(source))
    finally:
        os.environ.pop('PYNE_NO_SECURITY_SLICE', None)
    assert __test_helper_write_guards(clone) == []
    guard = next(node for node in clone.body
                 if isinstance(node, ast.If) and 'x > 100' in ast.unparse(node.test))
    ahead = ast.unparse(ast.Module(body=clone.body[:clone.body.index(guard)], type_ignores=[]))
    assert '__sec_dep' in ahead and '__sec_write__' in ahead
    assert 'x = lib.open' not in ahead
    assert 'x = lib.open' in ast.unparse(ast.Module(body=guard.body, type_ignores=[]))
    log.info("the guard still reads the value it read before the lift")


def __test_helper_guarded_write(tree: ast.Module) -> str:
    """The body of ``main()``'s ``bar_index`` guard, as source text."""
    main = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == 'main')
    guard = next(node for node in ast.walk(main)
                 if isinstance(node, ast.If) and 'bar_index' in ast.unparse(node.test))
    return ast.unparse(ast.Module(body=guard.body, type_ignores=[]))


def __test_a_collection_mutated_before_the_request_keeps_the_write_guarded__(log):
    """A branch effect the request reads is never overtaken by the lift

    ``lib.array.set()`` binds no name, so only the value it touches ties it to
    the request: lifting the write ahead of it would publish what the
    collection held before the branch ran. Nothing can be lifted here, so no
    forced clone is emitted at all and the write stays under its guard.
    """
    import os
    source = """
@lib.script.indicator("t")
def main():
    store = lib.array.new_float(1, 2.0)
    value = lib.na
    if lib.bar_index % 3 != 1:
        lib.array.set(store, 0, 3.0)
        value = lib.request.security(lib.syminfo.tickerid, "D", lib.array.get(store, 0))
    lib.plot(value)
"""
    os.environ['PYNE_NO_SECURITY_SLICE'] = '1'
    try:
        tree = __test_helper_transform(source)
    finally:
        os.environ.pop('PYNE_NO_SECURITY_SLICE', None)
    assert __test_helper_clones(tree) == {}
    guarded = __test_helper_guarded_write(tree)
    assert '__sec_write__' in guarded and 'array.set' in guarded
    log.info("the write stayed behind the mutation it reads")


def __test_a_self_referential_assignment_keeps_the_write_guarded__(log):
    """A dependency reading what the same branch binds is not copied ahead

    ``length = length + 1`` cannot be copied in front of the guard: the
    original runs again under it, so the counter would advance twice.
    """
    import os
    source = """
@lib.script.indicator("t")
def main():
    length = 2
    value = lib.na
    if lib.bar_index % 3 != 1:
        length = length + 1
        value = lib.request.security(lib.syminfo.tickerid, "D", lib.ta.sma(lib.close, length))
    lib.plot(value)
    lib.plot(length)
"""
    os.environ['PYNE_NO_SECURITY_SLICE'] = '1'
    try:
        tree = __test_helper_transform(source)
    finally:
        os.environ.pop('PYNE_NO_SECURITY_SLICE', None)
    assert __test_helper_clones(tree) == {}
    guarded = __test_helper_guarded_write(tree)
    assert guarded.count('length = length + 1') == 1 and '__sec_write__' in guarded
    log.info("the increment runs once, under its own guard")


def __test_a_write_rebinding_an_earlier_read_keeps_its_guard__(log):
    """A write binding a name the branch read before it is not lifted ahead

    ``x`` is stamped a scalar, so the push is no mutation the write could
    depend on, but it still reads ``x`` before the write rebinds it: lifted
    ahead of the guard, the write would hand the push its new value, and the
    second request would read a store holding the wrong ``x``. The same holds
    for a plain copy of ``x`` taken before the write.
    """
    import os
    from pynecore.transformers.pine_type_rules import FLOAT, set_ty

    pushed = """
@lib.script.indicator("t")
def main():
    def htf(src):
        return lib.request.security(lib.syminfo.tickerid, "D", src)
    store = lib.array.new_float(0)
    x = lib.close * 2.0
    total = lib.na
    if lib.bar_index % 3 != 1:
        lib.array.push(store, x)
        x = htf(lib.close * 3.0)
    total = lib.request.security(lib.syminfo.tickerid, "W", lib.array.sum(store))
    lib.plot(total)
    lib.plot(x)
"""
    copied = """
@lib.script.indicator("t")
def main():
    def htf(src):
        return lib.request.security(lib.syminfo.tickerid, "D", src)
    x = lib.close * 2.0
    y = lib.na
    if lib.bar_index % 3 != 1:
        y = x
        x = htf(lib.close * 3.0)
    lib.plot(y)
    lib.plot(x)
"""
    for name, source in (("pushed", pushed), ("copied", copied)):
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == 'x':
                set_ty(node, FLOAT)
        tree = SecurityTransformer().visit(tree)
        os.environ['PYNE_NO_SECURITY_SLICE'] = '1'
        try:
            tree = SecuritySliceTransformer().visit(tree)
        finally:
            os.environ.pop('PYNE_NO_SECURITY_SLICE', None)
        ast.fix_missing_locations(tree)
        clones = __test_helper_clones(tree)
        assert clones == {}, (name, [ast.unparse(clone) for clone in clones.values()])
        assert 'htf(' in __test_helper_guarded_write(tree), name
    log.info("the write stayed behind the earlier read of the name it binds")


def __test_a_guarded_helper_call_is_forced_in_the_clone__(log):
    """A ternary or a short circuit around the writing helper's call is removed"""
    ternary = """
@lib.script.indicator("t")
def main():
    def htf():
        return lib.request.security(lib.syminfo.tickerid, "D", lib.ta.sma(lib.close, 3))
    gate = lib.bar_index % 3 != 1
    lib.plot(htf() if gate else lib.na)
"""
    short_circuit = """
@lib.script.indicator("t")
def main():
    def htf():
        return lib.request.security(lib.syminfo.tickerid, "D", lib.close > lib.open)
    gate = lib.bar_index % 3 != 1
    flag = gate and htf()
    lib.plot(1 if flag else 0)
"""
    for name, source in (("ternary", ternary), ("short circuit", short_circuit)):
        clone = __test_helper_only_clone(__test_helper_transform(source))
        assert __test_helper_write_guards(clone) == [], name
        assert 'htf()' in __test_helper_body(clone), name
    log.info("neither expression-level guard survived in the clone")


def __test_an_inline_signal_does_not_hold_the_write_in_its_branch__(log):
    """A write whose signal stands inline in its branch still leaves the branch in the clone

    A call with an input timeframe that not every bar reaches, or with a count computed
    in the body, is signalled where it stands, right in front of its write. Both read the
    protocol's dispatch state, which no statement of the script can change, so the
    signal may not pin the write under the guard: the child would test it against its
    own bars and publish only where they take the branch.
    """
    source = """
@lib.script.indicator("t")
def main(tf=lib.input.timeframe("240", "tf")):
    n = 500
    n = n + 0
    by_input = lib.na
    by_count = lib.na
    if lib.bar_index > 1000:
        by_input = lib.request.security(lib.syminfo.tickerid, tf, lib.bar_index)
    if lib.bar_index > 1000:
        by_count = lib.request.security(lib.syminfo.tickerid, "60", lib.bar_index,
                                        calc_bars_count=n)
    lib.plot(by_input)
    lib.plot(by_count)
"""
    tree = __test_helper_transform(source)
    names = __test_helper_slice_name_per_context(tree)
    clones = __test_helper_clones(tree)
    assert len(names) == 2 and all(names) and len(set(names)) == 2, names
    for name in names:
        clone = clones[name]
        assert '__sec_signal__' in ast.unparse(clone), name
        assert __test_helper_write_guards(clone) == [], (name, ast.unparse(clone))
    log.info("both writes leave the branch their inline signal stands in")


def __test_a_context_in_each_branch_keeps_both_writes__(log):
    """``if`` / ``else`` holding a context each: the child runs both branches"""
    source = """
@lib.script.indicator("t")
def main():
    gate = lib.bar_index % 3 != 1
    value = 0.0
    if gate:
        value = lib.request.security(lib.syminfo.tickerid, "D", lib.ta.sma(lib.high, 3))
    else:
        value = lib.request.security(lib.syminfo.tickerid, "D", lib.ta.sma(lib.low, 3))
    lib.plot(value)
"""
    tree = __test_helper_transform(source)
    names = __test_helper_slice_name_per_context(tree)
    assert names[0] is not None and names[0] == names[1], names
    clone = __test_helper_clones(tree)[names[0]]
    assert __test_helper_write_guards(clone) == []
    body = __test_helper_body(clone)
    assert 'lib.high' in body and 'lib.low' in body
    log.info("the one clone of the group writes both contexts unguarded")


def __test_a_guarded_write_gets_a_whole_clone_where_nothing_is_sliced__(log):
    """Any context is still forced while slicing is off; a sliced one drops the rest"""
    import os

    ltf_guarded = """
@lib.script.indicator("t")
def main():
    vals = lib.array.new_float(0)
    if lib.bar_index % 3 != 1:
        vals = lib.request.security_lower_tf(lib.syminfo.tickerid, "1", lib.ta.sma(lib.close, 3))
    lib.plot(lib.array.sum(vals))
"""
    htf_guarded = """
@lib.script.indicator("t")
def main():
    value = 0.0
    if lib.bar_index % 3 != 1:
        value = lib.request.security(lib.syminfo.tickerid, "D", lib.ta.sma(lib.close, 3))
    lib.plot(value)
"""
    htf_plain = """
@lib.script.indicator("t")
def main():
    lib.plot(lib.request.security(lib.syminfo.tickerid, "D", lib.ta.sma(lib.close, 3)))
"""
    clone = __test_helper_only_clone(__test_helper_transform(ltf_guarded))
    assert __test_helper_write_guards(clone) == []
    # Sliced: the chart-side statements are gone
    assert 'lib.plot' not in __test_helper_body(clone)

    os.environ['PYNE_NO_SECURITY_SLICE'] = '1'
    try:
        for source in (ltf_guarded, htf_guarded):
            clone = __test_helper_only_clone(__test_helper_transform(source))
            assert __test_helper_write_guards(clone) == []
            # Nothing was dropped: the chart-side statements are all still there
            assert 'lib.plot' in __test_helper_body(clone)
        assert __test_helper_clones(__test_helper_transform(htf_plain)) == {}
    finally:
        os.environ.pop('PYNE_NO_SECURITY_SLICE', None)
    log.info("the unsliced contexts got a forced clone of the whole main()")


def __test_a_module_level_helper_is_forced_on_a_private_copy__(log):
    """The guard inside a shared helper goes from the clone's copy only"""
    source = """
def htf(flag):
    value = lib.na
    if flag:
        value = lib.request.security(lib.syminfo.tickerid, "D", lib.ta.sma(lib.close, 3))
    return value

@lib.script.indicator("t")
def main():
    lib.plot(htf(lib.bar_index % 3 != 1))
"""
    tree = __test_helper_transform(source)
    clone = __test_helper_only_clone(tree)
    copies = [node for node in clone.body
              if isinstance(node, ast.FunctionDef) and node.name == 'htf']
    assert len(copies) == 1
    assert __test_helper_write_guards(copies[0]) == []
    shared = [node for node in tree.body
              if isinstance(node, ast.FunctionDef) and node.name == 'htf']
    assert len(shared) == 1
    assert __test_helper_write_guards(shared[0]) == ['flag']
    log.info("main() still calls the guarded helper, the clone its forced copy")


def __test_a_method_mutation_of_a_script_value_keeps_the_write_guarded__(log):
    """A method receiver is a script value the branch may mutate

    ``store.append(3.0)`` mutates ``store`` exactly as ``lib.array.push()``
    does; only the receiver name ties the effect to the request, so the write
    must stay behind it instead of publishing the collection as it was before
    the branch ran.
    """
    import os
    source = """
@lib.script.indicator("t")
def main():
    store = lib.array.new_float(1, 2.0)
    value = lib.na
    if lib.bar_index % 3 != 1:
        store.append(3.0)
        value = lib.request.security(lib.syminfo.tickerid, "D", lib.array.size(store))
    lib.plot(value)
"""
    os.environ['PYNE_NO_SECURITY_SLICE'] = '1'
    try:
        tree = __test_helper_transform(source)
    finally:
        os.environ.pop('PYNE_NO_SECURITY_SLICE', None)
    assert __test_helper_clones(tree) == {}
    guarded = __test_helper_guarded_write(tree)
    assert '__sec_write__' in guarded and 'store.append' in guarded
    log.info("the method receiver tied the write to the mutation")


def __test_a_subscript_dependency_is_never_copied_ahead_of_its_guard__(log):
    """The guard is what makes the index valid, so the copy may not run

    ``x = store[0]`` holds no call, but the ``array.size()`` test above it is
    what establishes that element: evaluating a copy on a pass that never
    takes the branch would raise where the original never runs.
    """
    import os
    source = """
@lib.script.indicator("t")
def main():
    store = lib.array.new_float(0)
    value = lib.na
    if lib.array.size(store) > 0:
        x = store[0]
        value = lib.request.security(lib.syminfo.tickerid, "D", x + lib.close)
    lib.plot(value)
"""
    os.environ['PYNE_NO_SECURITY_SLICE'] = '1'
    try:
        tree = __test_helper_transform(source)
    finally:
        os.environ.pop('PYNE_NO_SECURITY_SLICE', None)
    assert __test_helper_clones(tree) == {}
    main = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == 'main')
    guard = next(node for node in ast.walk(main)
                 if isinstance(node, ast.If) and 'array.size' in ast.unparse(node.test))
    guarded = ast.unparse(ast.Module(body=guard.body, type_ignores=[]))
    assert '__sec_write__' in guarded and 'store[0]' in guarded
    # No private copy of the subscript was hoisted ahead of the guard
    assert '__sec_dep' not in ast.unparse(main)
    log.info("the subscript dependency stayed under the guard")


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


def __test_an_attribute_dependency_is_never_copied_ahead_of_its_guard__(log):
    """The guard is what makes the attribute owner valid, so the copy may not run

    ``x = item.value`` holds no call, but the ``item is not None`` test above it
    is what establishes the owner: a copy evaluated on a pass that never takes
    the branch would read the attribute off ``na`` and raise where the original
    never runs.
    """
    source = '''"""
@pyne
"""
from pynecore import lib
from pynecore.lib import script, request, syminfo, close, na, plot

@script.indicator("t")
def main(item=None):
    value = na
    if item is not None:
        x = item.value
        value = request.security(syminfo.tickerid, "D", x + close)
    plot(value)
'''
    tree = __test_helper_pipeline(source)
    clone = __test_helper_only_clone(tree)
    body = __test_helper_body(clone)
    # The attribute read stayed under its own guard, with no copy ahead of it
    assert '__sec_dep' not in body, body
    guard = next(node for node in ast.walk(clone)
                 if isinstance(node, ast.If) and 'is not None' in ast.unparse(node.test)
                 and '__active_security__' not in ast.unparse(node.test))
    guarded = ast.unparse(ast.Module(body=guard.body, type_ignores=[]))
    assert '__sec_write__' in guarded and 'item.value' in guarded, guarded
    log.info("the attribute dependency stayed under the guard")


def __test_an_arithmetic_dependency_is_never_copied_ahead_of_its_guard__(log):
    """Operators may raise outside their guard, so no operand copy may run early

    ``x = 10 // item`` holds no call, no subscript and no attribute, yet the
    ``item != 0`` test above it is what makes the division defined: a copy
    evaluated on a pass that never takes the branch raises ``ZeroDivisionError``
    where the original never runs.
    """
    source = '''"""
@pyne
"""
from pynecore import lib
from pynecore.lib import script, request, syminfo, close, na, plot

@script.indicator("t")
def main(item=0):
    value = na
    if item != 0:
        x = 10 // item
        value = request.security(syminfo.tickerid, "D", x + close)
    plot(value)
'''
    tree = __test_helper_pipeline(source)
    clone = __test_helper_only_clone(tree)
    body = __test_helper_body(clone)
    # The division stayed under its own guard, with no copy ahead of it
    assert '__sec_dep' not in body, body
    guard = next(node for node in ast.walk(clone)
                 if isinstance(node, ast.If) and '!= 0' in ast.unparse(node.test)
                 and '__active_security__' not in ast.unparse(node.test))
    guarded = ast.unparse(ast.Module(body=guard.body, type_ignores=[]))
    assert '__sec_write__' in guarded and '//' in guarded, guarded
    log.info("the arithmetic dependency stayed under the guard")


def __test_an_unpacking_dependency_is_never_copied_ahead_of_its_guard__(log):
    """Unpacking needs the length the guard establishes, so no copy may run early

    ``x, y = items`` holds no call and no subscript, yet the ``len(items) == 2``
    test above it is what makes the unpacking match: a copy evaluated on a pass
    that never takes the branch raises ``ValueError`` where the original never
    runs.
    """
    source = '''"""
@pyne
"""
from pynecore import lib
from pynecore.lib import script, request, syminfo, close, na, plot

@script.indicator("t")
def main(items=()):
    value = na
    if len(items) == 2:
        x, y = items
        value = request.security(syminfo.tickerid, "D", x + close)
    plot(value)
'''
    tree = __test_helper_pipeline(source)
    clone = __test_helper_only_clone(tree)
    body = __test_helper_body(clone)
    # The unpacking stayed under its own guard, with no copy ahead of it
    assert '__sec_dep' not in body, body
    guard = next(node for node in ast.walk(clone)
                 if isinstance(node, ast.If) and 'len(items)' in ast.unparse(node.test))
    guarded = ast.unparse(ast.Module(body=guard.body, type_ignores=[]))
    assert '__sec_write__' in guarded, guarded
    log.info("the unpacking dependency stayed under the guard")


def __test_a_conditionally_bound_local_is_never_read_ahead_of_its_guard__(log):
    """A local only a guard binds may not be read in front of another guard

    ``original`` is bound in the first ``if`` alone, so the second ``if`` may
    not be lifted: on a pass taking neither branch the lifted read would raise
    ``UnboundLocalError`` where the original never runs.
    """
    source = '''"""
@pyne
"""
from pynecore import lib
from pynecore.lib import script, request, syminfo, close, na, plot

@script.indicator("t")
def main(flag=False):
    value = na
    if flag:
        original = close
    if flag:
        x = original
        value = request.security(syminfo.tickerid, "D", x + close)
    plot(value)
'''
    tree = __test_helper_pipeline(source)
    clone = __test_helper_only_clone(tree)
    body = __test_helper_body(clone)
    assert '__sec_dep' not in body, body
    guard = next(node for node in ast.walk(clone)
                 if isinstance(node, ast.If) and 'flag' in ast.unparse(node.test)
                 and 'x = original' in ast.unparse(ast.Module(body=node.body,
                                                              type_ignores=[])))
    guarded = ast.unparse(ast.Module(body=guard.body, type_ignores=[]))
    assert '__sec_write__' in guarded, guarded
    log.info("the conditionally bound local stayed under the guard")


def __test_an_annotation_only_declaration_binds_no_value__(log):
    """A declared but unassigned local may not be read in front of a guard

    ``original: float`` makes the name a local without giving it a value, so
    the only binding is the one the first ``if`` writes: lifting the second
    ``if`` would read it unbound.
    """
    source = '''"""
@pyne
"""
from pynecore import lib
from pynecore.lib import script, request, syminfo, close, na, plot

@script.indicator("t")
def main(flag=False):
    value = na
    original: float
    if flag:
        original = close
    if flag:
        x = original
        value = request.security(syminfo.tickerid, "D", x + close)
    plot(value)
'''
    tree = __test_helper_pipeline(source)
    clone = __test_helper_only_clone(tree)
    body = __test_helper_body(clone)
    assert '__sec_dep' not in body, body
    log.info("the annotation-only declaration did not license the lift")


def __test_a_deleted_local_is_not_certainly_bound__(log):
    """A local a branch may delete may not be read in front of a later guard

    ``original`` is bound unconditionally but ``del`` may take that binding
    away, so the read must stay under its own guard.
    """
    source = '''"""
@pyne
"""
from pynecore import lib
from pynecore.lib import script, request, syminfo, close, na, plot

@script.indicator("t")
def main(flag=False):
    value = na
    original = close
    if flag:
        del original
    if flag:
        x = original
        value = request.security(syminfo.tickerid, "D", x + close)
    plot(value)
'''
    module = ast.unparse(__test_helper_pipeline(source))
    assert '__sec_dep' not in module, module
    log.info("the deleted local did not license the lift")


def __test_a_short_circuited_walrus_binds_nothing_certain__(log):
    """An assignment inside a short-circuiting expression is not a binding

    ``flag and (original := close)`` writes ``original`` only when ``flag`` is
    true, so the later guard's read of it may not run ahead of the guard.
    """
    source = '''"""
@pyne
"""
from pynecore import lib
from pynecore.lib import script, request, syminfo, close, na, plot

@script.indicator("t")
def main(flag=False):
    value = na
    flag and (original := close)
    if flag:
        x = original
        value = request.security(syminfo.tickerid, "D", x + close)
    plot(value)
'''
    tree = __test_helper_pipeline(source)
    clone = __test_helper_only_clone(tree)
    body = __test_helper_body(clone)
    assert '__sec_dep' not in body, body
    log.info("the short-circuited walrus did not license the lift")


def __test_an_except_handler_target_is_not_certainly_bound__(log):
    """A name an ``except ... as`` handler holds is unbound when it leaves

    Python deletes the handler's target on exit, so the earlier
    ``original = close`` no longer holds after the ``try``: the later read
    must stay under its own guard.
    """
    source = '''"""
@pyne
"""
from pynecore import lib
from pynecore.lib import script, request, syminfo, close, na, plot

@script.indicator("t")
def main(flag=False):
    value = na
    original = close
    try:
        pass
    except ValueError as original:
        pass
    if flag:
        x = original
        value = request.security(syminfo.tickerid, "D", x + close)
    plot(value)
'''
    module = ast.unparse(__test_helper_pipeline(source))
    assert '__sec_dep' not in module, module
    log.info("the except-handler target did not license the lift")

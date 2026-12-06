"""
@pyne

request.security split: contexts, read defaults, strategy state, lookahead and gaps
"""
import ast

import pytest

from pynecore.errorcodes import StrategyStateInSecurityError
from pynecore.transformers.security import SecurityTransformer


def _transform(source: str) -> str:
    """Parse source, apply SecurityTransformer, return unparsed code."""
    tree = ast.parse(source)
    tree = SecurityTransformer().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def _transform_tree(source: str) -> ast.Module:
    """Parse source, apply SecurityTransformer, return AST tree."""
    tree = ast.parse(source)
    tree = SecurityTransformer().visit(tree)
    ast.fix_missing_locations(tree)
    return tree


def _find_func(tree: ast.Module, name: str = 'main') -> ast.FunctionDef:
    """Find a FunctionDef by name in the module body."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"FunctionDef '{name}' not found")


def _find_contexts(tree: ast.Module) -> ast.Assign:
    """Find the __security_contexts__ assignment in the module body."""
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == '__security_contexts__':
                return node
    raise AssertionError("__security_contexts__ not found")


def __test_simple_security__(log):
    """Simple request.security() call"""
    source = """
def main():
    sma = lib.ta.sma(lib.close, 20)
    daily = lib.request.security(lib.syminfo.tickerid, "1D", sma)
    lib.plot(daily)
"""
    result = _transform(source)

    assert 'lib.request.security' not in result
    assert '__sec_signal__' in result
    assert '__sec_write__' in result
    assert '__sec_read__' in result
    assert '__sec_wait__' in result
    assert '__security_contexts__' in result

    tree = _transform_tree(source)
    func = _find_func(tree)

    # First statement: signal block (if __active_security__ is None)
    signal_if = func.body[0]
    assert isinstance(signal_if, ast.If)
    assert isinstance(signal_if.test, ast.Compare)
    assert isinstance(signal_if.test.ops[0], ast.Is)
    assert len(signal_if.body) == 1  # one signal call
    signal_call = signal_if.body[0].value
    assert signal_call.func.id == '__sec_signal__'

    # Statement 2: original sma assignment (unchanged)
    assert isinstance(func.body[1], ast.Assign)

    # Statement 3: write block — the active-set membership test (None-guarded
    # for the chart) or the same-context one
    write_if = func.body[2]
    assert isinstance(write_if, ast.If)
    assert isinstance(write_if.test, ast.BoolOp)
    assert isinstance(write_if.test.op, ast.Or)
    active = write_if.test.values[0]
    assert isinstance(active, ast.BoolOp) and isinstance(active.op, ast.And)
    assert isinstance(active.values[0].ops[0], ast.IsNot)
    assert active.values[0].left.id == '__active_security__'
    assert isinstance(active.values[1].ops[0], ast.In)
    assert active.values[1].comparators[0].id == '__active_security__'
    assert isinstance(write_if.test.values[1].ops[0], ast.In)
    assert write_if.test.values[1].comparators[0].id == '__same_context__'
    write_call = write_if.body[0].value
    assert write_call.func.id == '__sec_write__'

    # Statement 4: daily = __sec_read__(sec_id, lib.na)
    read_assign = func.body[3]
    assert isinstance(read_assign, ast.Assign)
    assert read_assign.value.func.id == '__sec_read__'
    assert read_assign.targets[0].id == 'daily'

    # Statement 5: lib.plot(daily) (unchanged)
    assert isinstance(func.body[4], ast.Expr)

    # Statement 6: wait block
    wait_if = func.body[5]
    assert isinstance(wait_if, ast.If)
    wait_call = wait_if.body[0].value
    assert wait_call.func.id == '__sec_wait__'

    # Module-level __security_contexts__ dict
    ctx_assign = _find_contexts(tree)
    assert ctx_assign.targets[0].id == '__security_contexts__'


def __test_multiple_security_calls__(log):
    """Multiple request.security() calls in one function"""
    source = """
def main():
    sma = lib.ta.sma(lib.close, 20)
    daily_sma = lib.request.security(lib.syminfo.tickerid, "1D", sma)
    daily_high = lib.request.security(lib.syminfo.tickerid, "1D", lib.high)
    lib.plot(daily_sma + daily_high)
"""
    result = _transform(source)

    assert result.count('__sec_signal__') == 2
    assert result.count('__sec_write__') == 2
    assert result.count('__sec_read__') == 2
    assert result.count('__sec_wait__') == 2
    assert 'lib.request.security' not in result

    tree = _transform_tree(source)
    func = _find_func(tree)

    # Signal block should have 2 signals
    signal_if = func.body[0]
    assert len(signal_if.body) == 2

    # Wait block should have 2 waits
    wait_if = func.body[-1]
    assert len(wait_if.body) == 2

    # __security_contexts__ dict should have 2 entries
    ctx_assign = _find_contexts(tree)
    ctx_dict = ctx_assign.value
    assert len(ctx_dict.keys) == 2

    # IDs should be different
    id0 = ctx_dict.keys[0].value
    id1 = ctx_dict.keys[1].value
    assert id0.endswith('\xb70')
    assert id1.endswith('\xb71')


def __test_no_security_calls__(log):
    """Function without request.security() is unchanged"""
    source = """
def main():
    sma = lib.ta.sma(lib.close, 20)
    lib.plot(sma)
"""
    result = _transform(source)

    assert '__sec_signal__' not in result
    assert '__sec_write__' not in result
    assert '__sec_read__' not in result
    assert '__sec_wait__' not in result
    assert '__security_contexts__' not in result


def __test_conditional_security__(log):
    """request.security() inside if-block — write/read stay inside the conditional"""
    source = """
def main():
    sma = lib.ta.sma(lib.close, 20)
    if lib.bar_index > 100:
        daily = lib.request.security(lib.syminfo.tickerid, "1D", sma)
        lib.plot(daily)
"""
    tree = _transform_tree(source)
    func = _find_func(tree)

    # Signal block at function start (unconditional)
    signal_if = func.body[0]
    assert isinstance(signal_if, ast.If)
    assert signal_if.body[0].value.func.id == '__sec_signal__'

    # Original sma assignment
    assert isinstance(func.body[1], ast.Assign)

    # if bar_index > 100: — write and read are INSIDE
    cond_if = func.body[2]
    assert isinstance(cond_if, ast.If)

    # Inside the conditional: write block, read assignment, plot
    write_if = cond_if.body[0]
    assert isinstance(write_if, ast.If)
    assert write_if.body[0].value.func.id == '__sec_write__'

    read_assign = cond_if.body[1]
    assert isinstance(read_assign, ast.Assign)
    assert read_assign.value.func.id == '__sec_read__'

    # Wait block at function end (outside conditional)
    wait_if = func.body[-1]
    assert isinstance(wait_if, ast.If)
    assert wait_if.body[0].value.func.id == '__sec_wait__'


def __test_nested_functions__(log):
    """request.security() in nested function is handled separately"""
    source = """
def main():
    daily = lib.request.security(lib.syminfo.tickerid, "1D", lib.close)

    def helper():
        weekly = lib.request.security(lib.syminfo.tickerid, "1W", lib.close)
        return weekly

    lib.plot(daily)
"""
    tree = _transform_tree(source)

    # main function
    main_func = _find_func(tree)
    assert main_func.name == 'main'

    # main's signal block should have 1 signal (only daily, not weekly)
    signal_if = main_func.body[0]
    assert len(signal_if.body) == 1

    # Find the helper function inside main's body
    helper = None
    for stmt in main_func.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == 'helper':
            helper = stmt
            break
    assert helper is not None

    # helper should have its own signal/wait blocks
    helper_signal = helper.body[0]
    assert isinstance(helper_signal, ast.If)
    assert helper_signal.body[0].value.func.id == '__sec_signal__'

    helper_wait = helper.body[-1]
    assert isinstance(helper_wait, ast.If)
    assert helper_wait.body[0].value.func.id == '__sec_wait__'

    # __security_contexts__ should have 2 entries total (daily + weekly)
    ctx_assign = _find_contexts(tree)
    assert len(ctx_assign.value.keys) == 2


def __test_keyword_arguments__(log):
    """request.security() with keyword arguments"""
    source = """
def main():
    val = lib.request.security(
        symbol=lib.syminfo.tickerid,
        timeframe="1D",
        expression=lib.close,
        gaps=lib.barmerge.gaps_on
    )
"""
    tree = _transform_tree(source)
    func = _find_func(tree)

    # Should still generate signal/write/read/wait
    assert isinstance(func.body[0], ast.If)  # signal
    assert func.body[0].body[0].value.func.id == '__sec_signal__'

    # Check __security_contexts__ has the gaps parameter
    ctx_assign = _find_contexts(tree)
    ctx_dict = ctx_assign.value.values[0]  # first context's dict
    ctx_keys = [k.value for k in ctx_dict.keys]
    assert 'gaps' in ctx_keys

    # gaps should be lib.barmerge.gaps_on (not default gaps_off)
    gaps_idx = ctx_keys.index('gaps')
    gaps_val = ctx_dict.values[gaps_idx]
    assert isinstance(gaps_val, ast.Attribute)
    assert gaps_val.attr == 'gaps_on'


def __test_expression_in_larger_expr__(log):
    """request.security() inside a larger expression (not direct assignment)"""
    source = """
def main():
    x = lib.request.security(lib.syminfo.tickerid, "1D", lib.close) + 1
"""
    tree = _transform_tree(source)
    func = _find_func(tree)

    # Write block before the assignment
    write_if = func.body[1]
    assert isinstance(write_if, ast.If)
    assert write_if.body[0].value.func.id == '__sec_write__'

    # Assignment: x = __sec_read__(...) + 1
    assign = func.body[2]
    assert isinstance(assign, ast.Assign)
    assert isinstance(assign.value, ast.BinOp)
    assert assign.value.left.func.id == '__sec_read__'
    assert isinstance(assign.value.right, ast.Constant)
    assert assign.value.right.value == 1


def __test_default_gaps__(log):
    """Default gaps=lib.barmerge.gaps_off when not specified"""
    source = """
def main():
    val = lib.request.security(lib.syminfo.tickerid, "1D", lib.close)
"""
    tree = _transform_tree(source)

    # Check __security_contexts__ has default gaps_off
    ctx_assign = _find_contexts(tree)
    ctx_dict = ctx_assign.value.values[0]
    ctx_keys = [k.value for k in ctx_dict.keys]
    assert 'gaps' in ctx_keys

    gaps_idx = ctx_keys.index('gaps')
    gaps_val = ctx_dict.values[gaps_idx]
    assert isinstance(gaps_val, ast.Attribute)
    assert gaps_val.attr == 'gaps_off'
    assert gaps_val.value.attr == 'barmerge'


def __test_security_contexts_structure__(log):
    """__security_contexts__ dict has correct structure"""
    source = """
def main():
    daily = lib.request.security("AAPL", "1D", lib.close)
    hourly = lib.request.security(lib.syminfo.tickerid, "60", lib.high, gaps=lib.barmerge.gaps_on)
"""
    tree = _transform_tree(source)

    ctx_assign = _find_contexts(tree)
    assert isinstance(ctx_assign, ast.Assign)
    assert ctx_assign.targets[0].id == '__security_contexts__'

    ctx_dict = ctx_assign.value
    assert len(ctx_dict.keys) == 2

    # First context: symbol="AAPL", timeframe="1D", gaps=gaps_off
    ctx0 = ctx_dict.values[0]
    ctx0_keys = [k.value for k in ctx0.keys]
    assert 'symbol' in ctx0_keys
    assert 'timeframe' in ctx0_keys
    assert 'gaps' in ctx0_keys
    sym_idx = ctx0_keys.index('symbol')
    assert isinstance(ctx0.values[sym_idx], ast.Constant)
    assert ctx0.values[sym_idx].value == 'AAPL'

    # Second context: gaps=gaps_on
    ctx1 = ctx_dict.values[1]
    ctx1_keys = [k.value for k in ctx1.keys]
    gaps_idx = ctx1_keys.index('gaps')
    assert ctx1.values[gaps_idx].attr == 'gaps_on'


def __test_ltf_simple__(log):
    """Simple request.security_lower_tf() call"""
    source = """
def main():
    intrabars = lib.request.security_lower_tf(lib.syminfo.tickerid, "1", lib.close)
    lib.plot(intrabars.size())
"""
    result = _transform(source)

    assert 'lib.request.security_lower_tf' not in result
    assert '__sec_signal__' in result
    assert '__sec_write__' in result
    assert '__sec_read__' in result
    assert '__sec_wait__' in result
    assert '__security_contexts__' in result
    # A scalar expression is read directly, never wrapped
    assert '__ltf_unzip__' not in result
    assert 'import __ltf_unzip__' not in result
    # security_lower_tf alone does not trigger the barmerge import
    assert 'pynecore.lib.barmerge' not in result

    tree = _transform_tree(source)
    func = _find_func(tree)

    # Read call should use [] as default (not lib.na)
    read_assign = func.body[2]
    assert isinstance(read_assign, ast.Assign)
    read_call = read_assign.value
    assert read_call.func.id == '__sec_read__'
    default_arg = read_call.args[1]
    assert isinstance(default_arg, ast.List)
    assert default_arg.elts == []


def __test_ltf_tuple_expression_unzip__(log):
    """A tuple expression makes security_lower_tf() return one array per element.

    The read is wrapped in ``__ltf_unzip__(__sec_read__(...), N)`` so the
    row-major intrabar buffer is transposed into N column arrays, and the helper
    import is added.
    """
    source = """
def main():
    a, b, c = lib.request.security_lower_tf(lib.syminfo.tickerid, "1", (lib.high, lib.low, lib.close))
    lib.plot(a.size())
"""
    result = _transform(source)

    assert 'lib.request.security_lower_tf' not in result
    assert '__ltf_unzip__' in result
    assert 'from pynecore.core.security import __ltf_unzip__' in result

    tree = _transform_tree(source)
    func = _find_func(tree)

    # Find the tuple-unpack assignment; its RHS is __ltf_unzip__(__sec_read__, 3)
    unpack = next(
        s for s in func.body
        if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Tuple)
    )
    call = unpack.value
    assert isinstance(call, ast.Call)
    assert call.func.id == '__ltf_unzip__'
    inner = call.args[0]
    assert isinstance(inner, ast.Call) and inner.func.id == '__sec_read__'
    assert isinstance(call.args[1], ast.Constant) and call.args[1].value == 3


def __test_ltf_opaque_tuple_expression_lhs_arity__(log):
    """An opaque (function-call) tuple expression gets its arity from the LHS unpack target.

    Pine enforces LHS-arity == RHS-arity, so ``a, b = security_lower_tf(...,
    fn())`` must wrap the read in ``__ltf_unzip__(..., 2)`` even though the
    expression itself reveals no arity.
    """
    source = """
def main():
    up, dn = lib.request.security_lower_tf(lib.syminfo.tickerid, "1", upDnVolumes())
    lib.plot(up.size())
"""
    result = _transform(source)

    assert '__ltf_unzip__' in result
    assert 'from pynecore.core.security import __ltf_unzip__' in result

    tree = _transform_tree(source)
    func = _find_func(tree)
    unpack = next(
        s for s in func.body
        if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Tuple)
    )
    call = unpack.value
    assert isinstance(call, ast.Call)
    assert call.func.id == '__ltf_unzip__'
    assert isinstance(call.args[1], ast.Constant) and call.args[1].value == 2


def __test_sec_ids_unique_across_modules__(log):
    """A script and an imported library with own security calls get distinct contexts.

    The sec id embeds a hash of ``_module_file_path``.

    Without a distinct per-module hash the ids collide (same counter, same
    fallback hash) and the runner merges different contexts under one id.
    """
    source = """
def main():
    daily = lib.request.security(lib.syminfo.tickerid, "1D", lib.close)
"""

    def _ids(module_path: str | None) -> list[str]:
        tree = ast.parse(source)
        if module_path is not None:
            tree._module_file_path = module_path
        tree = SecurityTransformer().visit(tree)
        ast.fix_missing_locations(tree)
        ctx = _find_contexts(tree)
        return [k.value for k in ctx.value.keys]

    ids_a = _ids('/some/where/script.py')
    ids_b = _ids('/some/where/lib_module.py')
    ids_a2 = _ids('/some/where/script.py')

    assert ids_a != ids_b
    assert ids_a == ids_a2  # same module path -> stable ids (parent vs child process)


def __test_ltf_mixed_with_htf__(log):
    """Both request.security() and request.security_lower_tf() in same function"""
    source = """
def main():
    daily = lib.request.security(lib.syminfo.tickerid, "1D", lib.close)
    intrabars = lib.request.security_lower_tf(lib.syminfo.tickerid, "1", lib.close)
    lib.plot(daily)
"""
    tree = _transform_tree(source)

    # Two contexts total
    ctx_assign = _find_contexts(tree)
    ctx_dict = ctx_assign.value
    assert len(ctx_dict.keys) == 2

    # First context (HTF): has gaps, no is_ltf
    ctx0_keys = [k.value for k in ctx_dict.values[0].keys]
    assert 'gaps' in ctx0_keys
    assert 'is_ltf' not in ctx0_keys

    # Second context (LTF): has is_ltf, no gaps
    ctx1_keys = [k.value for k in ctx_dict.values[1].keys]
    assert 'is_ltf' in ctx1_keys
    assert 'gaps' not in ctx1_keys
    assert ctx_dict.values[1].values[ctx1_keys.index('is_ltf')].value is True

    func = _find_func(tree)

    # Signal block at top should have 2 signals
    signal_if = func.body[0]
    assert len(signal_if.body) == 2

    # Find both read calls — first should use lib.na, second should use []
    read_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == '__sec_read__':
                read_calls.append(node)
    assert len(read_calls) == 2

    # HTF read: default is lib.na (ast.Attribute)
    assert isinstance(read_calls[0].args[1], ast.Attribute)
    assert read_calls[0].args[1].attr == 'na'

    # LTF read: default is [] (ast.List)
    assert isinstance(read_calls[1].args[1], ast.List)


def __test_tuple_unpack_emits_tuple_default__(log):
    """LHS tuple-unpack must produce a tuple-of-na default in __sec_read__.

    Pine semantics: ``request.security()`` returning a tuple yields a
    tuple-of-na on every no-data path. A scalar ``lib.na`` default would
    crash the unpack with TypeError on the first / between-period bars.
    """
    source = """
def main():
    (a, b, c, d, e, f) = lib.request.security(lib.syminfo.tickerid, "1D", f_six())
    lib.plot(a)
"""
    tree = _transform_tree(source)

    read_call = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == '__sec_read__':
                read_call = node
                break
    assert read_call is not None

    default = read_call.args[1]
    assert isinstance(default, ast.Tuple)
    assert len(default.elts) == 6
    for elt in default.elts:
        assert isinstance(elt, ast.Attribute) and elt.attr == 'na'


def __test_list_target_unpack_emits_tuple_default__(log):
    """``[a, b] = security(...)`` (list-target) is also tuple-unpack."""
    source = """
def main():
    [a, b] = lib.request.security(lib.syminfo.tickerid, "1D", f_two())
    lib.plot(a)
"""
    tree = _transform_tree(source)

    read_call = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        and n.func.id == '__sec_read__'
    )
    default = read_call.args[1]
    assert isinstance(default, ast.Tuple)
    assert len(default.elts) == 2


def __test_star_unpack_falls_back_to_scalar__(log):
    """Star-unpack arity is unknown — must NOT bake a fixed-arity tuple."""
    source = """
def main():
    a, *rest = lib.request.security(lib.syminfo.tickerid, "1D", f_three())
    lib.plot(a)
"""
    tree = _transform_tree(source)

    read_call = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        and n.func.id == '__sec_read__'
    )
    default = read_call.args[1]
    assert isinstance(default, ast.Attribute) and default.attr == 'na'


def __test_call_wrapped_in_ifexp_falls_back_to_scalar__(log):
    """When the call is not the direct RHS, arity is not knowable — scalar."""
    source = """
def main():
    a, b = lib.request.security(lib.syminfo.tickerid, "1D", f_two()) if cond else (0, 0)
    lib.plot(a)
"""
    tree = _transform_tree(source)

    read_call = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        and n.func.id == '__sec_read__'
    )
    default = read_call.args[1]
    assert isinstance(default, ast.Attribute) and default.attr == 'na'


def __test_strategy_state_in_binop_rejected__(log):
    """strategy.equity inside an arithmetic expression in security() is detected."""
    source = """
def main():
    daily = lib.request.security(lib.syminfo.tickerid, "1D", lib.strategy.equity + 100)
    lib.plot(daily)
"""
    with pytest.raises(StrategyStateInSecurityError, match="strategy.equity"):
        _transform(source)


def __test_strategy_state_in_security_lower_tf_rejected__(log):
    """request.security_lower_tf() applies the same rule."""
    source = """
def main():
    arr = lib.request.security_lower_tf(lib.syminfo.tickerid, "1", lib.strategy.netprofit)
    lib.plot(arr)
"""
    with pytest.raises(StrategyStateInSecurityError, match="strategy.netprofit.*security_lower_tf"):
        _transform(source)


def __test_strategy_state_via_local_alias_passes__(log):
    """Strategy state passed via a local alias compiles cleanly (not rejected at AST level).

    Transitive (local-alias) bind is intentionally NOT detected at AST level —
    runtime guard in the strategy module handles it via 0.0/0 inert defaults."""
    source = """
def main():
    ps = lib.strategy.position_size
    daily = lib.request.security(lib.syminfo.tickerid, "1D", ps)
    lib.plot(daily)
"""
    # Should compile cleanly; runtime falls back to inert default in security child.
    _transform(source)


def __test_strategy_state_in_chart_body_passes__(log):
    """strategy.* in chart-body code (outside security expr) compiles fine."""
    source = """
def main():
    if lib.strategy.position_size > 0:
        daily = lib.request.security(lib.syminfo.tickerid, "1D", lib.close)
        lib.plot(daily)
"""
    _transform(source)


def __test_all_thirteen_strategy_state_attrs_rejected__(log):
    """All 13 strategy state accessors are rejected when used directly in security()."""
    forbidden = [
        "equity", "eventrades", "grossloss", "grossprofit", "initial_capital",
        "losstrades", "max_drawdown", "max_runup", "netprofit", "openprofit",
        "position_avg_price", "position_size", "wintrades",
    ]
    for attr in forbidden:
        source = f"""
def main():
    x = lib.request.security(lib.syminfo.tickerid, "1D", lib.strategy.{attr})
"""
        with pytest.raises(StrategyStateInSecurityError, match=f"strategy.{attr}"):
            _transform(source)


@pytest.mark.parametrize('mode,source', [
    ('lookahead_last_closed', """
def main():
    val = lib.request.security(
        lib.syminfo.tickerid, "1D", lib.close,
        lookahead=lib.barmerge.lookahead_last_closed,
    )
"""),
    ('lookahead_on', """
def main():
    val = lib.request.security(
        lib.syminfo.tickerid, "1D", lib.close,
        lookahead=lib.barmerge.lookahead_on,
    )
"""),
    ('lookahead_last_closed', """
def main():
    val = lib.request.security(
        lib.syminfo.tickerid, "1D", lib.close,
        lib.barmerge.gaps_off,
        lib.barmerge.lookahead_last_closed,
    )
"""),
    ('lookahead_on', """
def main():
    val = lib.request.security(
        lib.syminfo.tickerid, "1D", lib.close,
        lib.barmerge.gaps_off,
        lib.barmerge.lookahead_on,
    )
"""),
], ids=['last_closed-keyword', 'on-keyword', 'last_closed-positional', 'on-positional'])
def __test_a_constant_lookahead_is_stored_in_the_context__(log, mode, source):
    """A constant ``lookahead`` is stored in ctx, and ``__sec_signal__`` keeps 3 args.

    The lookahead is given as a keyword or, in Pine v6 positional order, as the
    5th positional argument.
    """
    tree = _transform_tree(source)
    ctx_assign = _find_contexts(tree)
    ctx_dict = ctx_assign.value.values[0]
    ctx_keys = [k.value for k in ctx_dict.keys]
    assert 'lookahead' in ctx_keys

    la_idx = ctx_keys.index('lookahead')
    la_val = ctx_dict.values[la_idx]
    assert isinstance(la_val, ast.Attribute)
    assert la_val.attr == mode
    assert la_val.value.attr == 'barmerge'

    func = _find_func(tree)
    signal_if = func.body[0]
    assert isinstance(signal_if, ast.If)
    signal_call = signal_if.body[0].value
    assert signal_call.func.id == '__sec_signal__'
    assert len(signal_call.args) == 3


def __test_lookahead_omitted_no_ctx_key__(log):
    """Omitting lookahead leaves no 'lookahead' key in ctx (runtime defaults to off)."""
    source = """
def main():
    val = lib.request.security(lib.syminfo.tickerid, "1D", lib.close)
"""
    tree = _transform_tree(source)
    ctx_assign = _find_contexts(tree)
    ctx_dict = ctx_assign.value.values[0]
    ctx_keys = [k.value for k in ctx_dict.keys]
    assert 'lookahead' not in ctx_keys


def __test_lookahead_runtime_expr_deferred__(log):
    """Runtime `lookahead` expressions are deferred to __sec_signal__.

    An input-derived (Pine "simple") lookahead — the standard TV non-repaint
    HTF pattern — cannot be inlined into the module-level
    ``__security_contexts__`` literal (it would NameError at import time).
    The transformer stores None there instead and passes the actual
    expression as the 4th ``__sec_signal__`` argument, emitted INLINE after
    the local it references has been assigned (not at function start).
    """
    source = """
def main():
    mode = lib.barmerge.lookahead_on if cond else lib.barmerge.lookahead_off
    val = lib.request.security(
        lib.syminfo.tickerid, "1D", lib.close,
        lookahead=mode,
    )
"""
    tree = _transform_tree(source)

    # Module-level ctx stores None as the lookahead placeholder
    ctx_assign = _find_contexts(tree)
    ctx_dict = ctx_assign.value.values[0]
    ctx_keys = [k.value for k in ctx_dict.keys]
    la_idx = ctx_keys.index('lookahead')
    la_val = ctx_dict.values[la_idx]
    assert isinstance(la_val, ast.Constant) and la_val.value is None

    # The signal is inline (after the `mode` assignment), not at function
    # start, and carries the runtime expression as its 4th argument
    func = _find_func(tree)
    assert isinstance(func.body[0], ast.Assign)  # mode = ...
    signal_if = func.body[1]
    assert isinstance(signal_if, ast.If)
    signal_call = signal_if.body[0].value
    assert signal_call.func.id == '__sec_signal__'
    assert len(signal_call.args) == 4
    assert isinstance(signal_call.args[3], ast.Name)
    assert signal_call.args[3].id == 'mode'


def __test_gaps_runtime_expr_deferred__(log):
    """A runtime ``gaps`` is deferred to __sec_signal__ like a runtime lookahead.

    Pine takes a "simple" ``gaps``, so a mode held in a local is valid. The
    module-level ``__security_contexts__`` literal cannot name the local (it
    would NameError at import time): it stores None there, and the signal
    carries the expression as its 5th argument, None standing in the 4th
    (lookahead) place, emitted INLINE after the local is assigned.
    """
    source = """
def main():
    mode = lib.barmerge.gaps_on if cond else lib.barmerge.gaps_off
    val = lib.request.security(lib.syminfo.tickerid, "1D", lib.close, gaps=mode)
"""
    tree = _transform_tree(source)

    ctx_assign = _find_contexts(tree)
    ctx_dict = ctx_assign.value.values[0]
    ctx_keys = [k.value for k in ctx_dict.keys]
    gaps_val = ctx_dict.values[ctx_keys.index('gaps')]
    assert isinstance(gaps_val, ast.Constant) and gaps_val.value is None
    assert 'mode' not in ast.unparse(ctx_assign)

    func = _find_func(tree)
    assert isinstance(func.body[0], ast.Assign)  # mode = ...
    signal_if = func.body[1]
    assert isinstance(signal_if, ast.If)
    signal_call = signal_if.body[0].value
    assert signal_call.func.id == '__sec_signal__'
    assert len(signal_call.args) == 5
    assert isinstance(signal_call.args[3], ast.Constant) and signal_call.args[3].value is None
    assert isinstance(signal_call.args[4], ast.Name) and signal_call.args[4].id == 'mode'


def __test_gaps_and_lookahead_runtime_fill_both_slots__(log):
    """A runtime lookahead and a runtime gaps mode are the 4th and 5th signal args."""
    source = """
def main():
    la = lib.barmerge.lookahead_on if cond else lib.barmerge.lookahead_off
    gp = lib.barmerge.gaps_on if cond else lib.barmerge.gaps_off
    val = lib.request.security(lib.syminfo.tickerid, "1D", lib.close,
                               gaps=gp, lookahead=la)
"""
    tree = _transform_tree(source)
    signal_call = next(node for node in ast.walk(_find_func(tree))
                       if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                       and node.func.id == '__sec_signal__')
    assert [ast.unparse(arg) for arg in signal_call.args[3:]] == ['la', 'gp']


def __test_gaps_input_derived_rides_top_block__(log):
    """An input-derived gaps mode is signalled from the top block, its binding hoisted."""
    source = """
def main(gap=lib.input.bool(True, "Gaps")):
    lib.plot(lib.close)
    mode = lib.barmerge.gaps_on if gap else lib.barmerge.gaps_off
    val = lib.request.security(lib.syminfo.tickerid, "1D", lib.close, gaps=mode)
"""
    tree = _transform_tree(source)
    func = _find_func(tree)
    assert isinstance(func.body[0], ast.Assign) and func.body[0].targets[0].id == 'mode'
    signal_if = func.body[1]
    assert isinstance(signal_if, ast.If)
    signal_call = signal_if.body[0].value
    assert signal_call.func.id == '__sec_signal__'
    assert [ast.unparse(arg) for arg in signal_call.args[3:]] == ['None', 'mode']


def __test_gaps_constant_stays_in_context__(log):
    """A constant gaps mode stays in the context; the signal keeps 3 args."""
    source = """
def main():
    val = lib.request.security(lib.syminfo.tickerid, "1D", lib.close,
                               gaps=lib.barmerge.gaps_on)
"""
    tree = _transform_tree(source)
    ctx_dict = _find_contexts(tree).value.values[0]
    ctx_keys = [k.value for k in ctx_dict.keys]
    assert ast.unparse(ctx_dict.values[ctx_keys.index('gaps')]) == 'lib.barmerge.gaps_on'
    signal_call = _find_func(tree).body[0].body[0].value
    assert signal_call.func.id == '__sec_signal__'
    assert len(signal_call.args) == 3


def __test_runtime_gaps_is_part_of_the_group_key__(log):
    """Contexts with different runtime gaps modes never share a group.

    A stable group's member that has not signalled yet is resolved with its
    seed's signal arguments, so a runtime gaps mode must be the members' own.
    """
    source = """
def main(g1=lib.input.bool(True, "G1"), g2=lib.input.bool(False, "G2")):
    m1 = lib.barmerge.gaps_on if g1 else lib.barmerge.gaps_off
    m2 = lib.barmerge.gaps_on if g2 else lib.barmerge.gaps_off
    a = lib.request.security(lib.syminfo.tickerid, "1D", lib.close, gaps=m1)
    b = lib.request.security(lib.syminfo.tickerid, "1D", lib.open, gaps=m2)
    c = lib.request.security(lib.syminfo.tickerid, "1D", lib.high, gaps=m1)
"""
    tree = _transform_tree(source)
    contexts = _find_contexts(tree).value
    groups = []
    for ctx in contexts.values:
        keys = [k.value for k in ctx.keys]
        groups.append(ast.literal_eval(ctx.values[keys.index('group')]))
    a, b, c = groups
    assert a is not None and a == c
    assert b != a


def __test_symbol_call_with_local_arg_deferred__(log):
    """``ticker.heikinashi(<local>)`` must not reach the module-level ctx.

    The callee is a safe ``lib.*`` chain, but the argument is a function
    parameter (an ``input.symbol()`` in Pine), so the whole call has to be
    deferred to ``__sec_signal__`` — inlining it would NameError at import.
    """
    source = """
def main(sym):
    val = lib.request.security(lib.ticker.heikinashi(sym), "1D", lib.close)
"""
    tree = _transform_tree(source)

    ctx_assign = _find_contexts(tree)
    ctx_dict = ctx_assign.value.values[0]
    ctx_keys = [k.value for k in ctx_dict.keys]
    sym_val = ctx_dict.values[ctx_keys.index('symbol')]
    assert isinstance(sym_val, ast.Constant) and sym_val.value is None

    # Signal is emitted inline and carries the actual call expression
    func = _find_func(tree)
    signal_if = func.body[0]
    assert isinstance(signal_if, ast.If)
    signal_call = signal_if.body[0].value
    assert signal_call.func.id == '__sec_signal__'
    assert isinstance(signal_call.args[1], ast.Call)


def __test_symbol_call_with_lib_arg_stays_module_level__(log):
    """``ticker.heikinashi(lib.syminfo.tickerid)`` stays in the module ctx."""
    source = """
def main():
    val = lib.request.security(
        lib.ticker.heikinashi(lib.syminfo.tickerid), "1D", lib.close
    )
"""
    tree = _transform_tree(source)

    ctx_assign = _find_contexts(tree)
    ctx_dict = ctx_assign.value.values[0]
    ctx_keys = [k.value for k in ctx_dict.keys]
    sym_val = ctx_dict.values[ctx_keys.index('symbol')]
    assert isinstance(sym_val, ast.Call)


def __test_tuple_expression_pins_arity_without_unpack_target__(log):
    """A tuple EXPRESSION sets the read default even with no unpack target.

    ``return lib.request.security(..., (a, b, c), ...)`` is not the RHS of an
    assignment, so the unpack-target rule sees nothing — but the expression
    itself is authoritative. Without it the inactive-context read returns a
    scalar ``na`` and the caller's unpack raises ``na is not iterable``.
    """
    source = """
def main():
    def f():
        return lib.request.security(lib.syminfo.tickerid, "D",
                                    (lib.volume, lib.high, lib.low))
    a, b, c = f()
"""
    result = _transform(source)
    assert '__sec_read__' in result
    read_line = next(ln for ln in result.splitlines() if '__sec_read__' in ln)
    assert read_line.count('lib.na') == 3, read_line

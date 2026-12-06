"""
@pyne

request.security in loops, hoisted signals, lifted signals and always-read contexts
"""
import ast

from pynecore.transformers.security import SecurityTransformer
from pynecore.transformers.security_instantiation import SecurityInstantiationTransformer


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


def _sec_meta(source: str, instantiate: bool = False) -> dict[str, dict]:
    """Transform ``source`` and return per-context metadata.

    Contexts are keyed by their timeframe literal (every fixture below uses a
    distinct one), and ``depends`` entries are translated to the same keys, so
    the assertions stay readable instead of carrying opaque sec ids.
    """
    tree = ast.parse(source)
    if instantiate:
        tree = SecurityInstantiationTransformer().visit(tree)
    tree = SecurityTransformer().visit(tree)
    ast.fix_missing_locations(tree)

    ctx_assign = _find_contexts(tree)
    tf_of: dict[str, str] = {}
    raw: dict[str, dict] = {}
    for key, val in zip(ctx_assign.value.keys, ctx_assign.value.values):
        entry: dict = {}
        for k, v in zip(val.keys, val.values):
            if k.value == 'depends':
                entry['depends'] = [e.value for e in v.elts]
            elif k.value == 'late_reads':
                entry['late_reads'] = [e.value for e in v.elts]
            elif k.value == 'in_loop':
                entry['in_loop'] = v.value
            elif k.value == 'timeframe' and isinstance(v, ast.Constant):
                tf_of[key.value] = v.value
        raw[key.value] = entry

    return {
        tf_of.get(sid, sid): {
            'depends': sorted(tf_of.get(d, d) for d in entry.get('depends', [])),
            'late_reads': sorted(tf_of.get(d, d) for d in entry.get('late_reads', [])),
            'in_loop': entry.get('in_loop', False),
        }
        for sid, entry in raw.items()
    }


def __test_in_loop_direct_and_nested__(log):
    """A write block inside a ``for`` / ``while`` body is marked in_loop at any depth.

    A call outside every loop is not.
    """
    source = """
def main():
    plain = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
    for i in range(3):
        looped = lib.request.security(lib.syminfo.tickerid, "W", lib.close)
    for i in range(3):
        while i > 0:
            nested = lib.request.security(lib.syminfo.tickerid, "M", lib.close)
"""
    meta = _sec_meta(source)
    assert meta['D']['in_loop'] is False
    assert meta['W']['in_loop'] is True
    assert meta['M']['in_loop'] is True
    log.info("direct in_loop marking OK")


def __test_in_loop_propagates_through_call_chain__(log):
    """The in_loop marking follows the call graph however deep the chain.

    A function reached from a loop body writes its sids several times per bar.
    """
    source = """
def deep():
    return lib.request.security(lib.syminfo.tickerid, "M", lib.close)
def mid():
    return deep()
def outside():
    return lib.request.security(lib.syminfo.tickerid, "W", lib.close)
def main():
    a = outside()
    for i in range(3):
        b = mid()
    c = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
"""
    meta = _sec_meta(source)
    assert meta['M']['in_loop'] is True
    assert meta['W']['in_loop'] is False
    assert meta['D']['in_loop'] is False
    log.info("call-chain in_loop propagation OK")


def __test_in_loop_call_after_loop_not_marked__(log):
    """A call site standing AFTER the loop is not in the loop body."""
    source = """
def helper():
    return lib.request.security(lib.syminfo.tickerid, "W", lib.close)
def main():
    for i in range(3):
        lib.plot(lib.close)
    a = helper()
"""
    meta = _sec_meta(source)
    assert meta['W']['in_loop'] is False
    log.info("post-loop call not marked OK")


def __test_in_loop_marks_per_clone_call_site__(log):
    """Only the clone whose call site is in a loop body gets marked in_loop.

    Instantiation clones per call site.
    """
    source = """
def f(tf):
    return lib.request.security(lib.syminfo.tickerid, tf, lib.close)
def main():
    a = f("60")
    for i in range(3):
        b = f("240")
"""
    tree = ast.parse(source)
    tree = SecurityInstantiationTransformer().visit(tree)
    tree = SecurityTransformer().visit(tree)
    ast.fix_missing_locations(tree)

    # The clone is inserted right after the original, so context order is
    # (original = "60" site, clone = "240" site inside the loop).
    ctxs = _find_contexts(tree).value.values
    flags = [
        dict(zip([k.value for k in c.keys], c.values)).get('in_loop')
        for c in ctxs
    ]
    assert len(flags) == 2
    assert flags[0] is None
    assert flags[1] is not None and flags[1].value is True
    log.info("per-clone in_loop OK")


def __test_hoist_name_bound_timeframe__(log):
    """A timeframe bound once from a literal is hoisted above the signal block.

    The signal can then start at function entry.
    """
    source = """
def main():
    lib.plot(lib.close)
    tf = "240"
    v = lib.request.security(lib.syminfo.tickerid, tf, lib.close)
"""
    tree = _transform_tree(source)
    func = _find_func(tree)

    hoisted = func.body[0]
    assert isinstance(hoisted, ast.Assign)
    assert hoisted.targets[0].id == 'tf'

    signal_if = func.body[1]
    assert isinstance(signal_if, ast.If)
    signal_call = signal_if.body[0].value
    assert signal_call.func.id == '__sec_signal__'
    assert isinstance(signal_call.args[2], ast.Name)
    assert signal_call.args[2].id == 'tf'

    # The original statement order is otherwise kept and the binding is not
    # duplicated.
    assert _transform(source).count("tf = '240'") == 1
    log.info("literal binding hoisting OK")


def __test_hoist_input_derived_timeframe__(log):
    """An ``input.timeframe()`` result is hoistable too.

    The module-level ctx keeps None and the top-block signal carries the runtime value.
    """
    source = """
def main():
    lib.plot(lib.close)
    tf = lib.input.timeframe("60", "HTF")
    v = lib.request.security(lib.syminfo.tickerid, tf, lib.close)
"""
    tree = _transform_tree(source)
    func = _find_func(tree)
    assert isinstance(func.body[0], ast.Assign)
    assert func.body[0].targets[0].id == 'tf'
    signal_if = func.body[1]
    assert isinstance(signal_if, ast.If)
    assert signal_if.body[0].value.func.id == '__sec_signal__'

    ctx_dict = _find_contexts(tree).value.values[0]
    ctx_keys = [k.value for k in ctx_dict.keys]
    tf_val = ctx_dict.values[ctx_keys.index('timeframe')]
    assert isinstance(tf_val, ast.Constant) and tf_val.value is None

    # The input is evaluated exactly once — the binding moves, it is not copied
    assert _transform(source).count('lib.input.timeframe') == 1
    log.info("input-derived hoisting OK")


def __test_hoist_only_what_the_signal_needs__(log):
    """Bindings no signal reads stay where the author put them."""
    source = """
def main():
    lib.plot(lib.close)
    unrelated = "240"
    v = lib.request.security(lib.syminfo.tickerid, "D", lib.close)
"""
    tree = _transform_tree(source)
    func = _find_func(tree)
    # Signal block first, plot second, unrelated binding still third
    assert isinstance(func.body[0], ast.If)
    assert isinstance(func.body[1], ast.Expr)
    assert isinstance(func.body[2], ast.Assign)
    assert func.body[2].targets[0].id == 'unrelated'
    log.info("selective hoisting OK")


def __test_stable_parameters_are_hoisted__(log):
    """Signals on parameters the body never rebinds start in the top block.

    Such parameters hold the caller's value for the whole call.
    """
    source = """
def main(sym1, tf1, sym2, tf2):
    lib.plot(lib.close)
    a = lib.request.security(sym1, tf1, lib.close)
    b = lib.request.security(sym2, tf2, lib.close)
"""
    tree = _transform_tree(source)
    func = _find_func(tree)
    signal_if = func.body[0]
    assert isinstance(signal_if, ast.If)
    assert len(signal_if.body) == 2
    assert all(stmt.value.func.id == '__sec_signal__' for stmt in signal_if.body)
    # The plot call follows the top block, untouched
    assert isinstance(func.body[1], ast.Expr)
    log.info("stable parameter signals hoisted OK")


def __test_rebound_parameter_is_not_hoisted__(log):
    """A signal on a parameter the body reassigns stays inline.

    The parameter is not known at function entry.
    """
    source = """
def main(tf):
    lib.plot(lib.close)
    tf = "60"
    v = lib.request.security(lib.syminfo.tickerid, tf, lib.close)
"""
    tree = _transform_tree(source)
    func = _find_func(tree)
    # No top block: the first statement is the untouched plot call
    assert isinstance(func.body[0], ast.Expr)
    assert isinstance(func.body[1], ast.Assign)
    signal_if = func.body[2]
    assert isinstance(signal_if, ast.If)
    assert signal_if.body[0].value.func.id == '__sec_signal__'
    log.info("rebound parameter stays inline OK")


def __test_runtime_resolved_signal_in_branch_stays_inline__(log):
    """A context resolved at runtime keeps its signal inside the branch.

    Its first signal locates and loads its data, so a top-block signal would
    demand the feed on every run, even one that never takes the branch.
    """
    source = """
def main(use_htf, htf_tf):
    lib.plot(lib.close)
    if use_htf:
        v = lib.request.security(lib.syminfo.tickerid, htf_tf, lib.close)
"""
    tree = _transform_tree(source)
    func = _find_func(tree)
    # No top block: the first statement is the untouched plot call
    assert isinstance(func.body[0], ast.Expr)
    branch = func.body[1]
    assert isinstance(branch, ast.If)
    signal_if = branch.body[0]
    assert isinstance(signal_if, ast.If)
    assert signal_if.body[0].value.func.id == '__sec_signal__'
    log.info("runtime-resolved signal in a branch stays inline OK")


def __test_runtime_resolved_producer_in_branch_is_hoisted__(log):
    """A runtime-resolved producer keeps its top-block signal even behind a branch.

    Another context reads it, and the consumer's child waits for its record, which the chart
    only sends at that signal.
    """
    source = """
def main(tf='60'):
    v = 0.0
    if lib.close > 10:
        v = lib.request.security(lib.syminfo.tickerid, tf, lib.close)
    w = lib.request.security(lib.syminfo.tickerid, "D", v + 1)
    lib.plot(w)
"""
    tree = _transform_tree(source)
    func = _find_func(tree)
    signal_if = func.body[0]
    assert isinstance(signal_if, ast.If)
    signalled = [stmt.value.args[0].value for stmt in signal_if.body]
    assert len(signalled) == 2
    branch = next(stmt for stmt in func.body if isinstance(stmt, ast.If)
                  and isinstance(stmt.test, ast.Compare)
                  and isinstance(stmt.test.left, ast.Attribute)
                  and stmt.test.left.attr == 'close')
    inline = [sub for sub in ast.walk(branch) if isinstance(sub, ast.Call)
              and isinstance(sub.func, ast.Name) and sub.func.id == '__sec_signal__']
    assert inline == []
    log.info("runtime-resolved producer in a branch is hoisted OK")


def __test_static_signal_in_branch_is_still_hoisted__(log):
    """A static context in a branch still signals from the top block.

    A context with a module-level symbol and timeframe is resolved at setup.
    """
    source = """
def main(use_htf):
    lib.plot(lib.close)
    if use_htf:
        v = lib.request.security(lib.syminfo.tickerid, "60", lib.close)
"""
    tree = _transform_tree(source)
    func = _find_func(tree)
    signal_if = func.body[0]
    assert isinstance(signal_if, ast.If)
    assert signal_if.body[0].value.func.id == '__sec_signal__'
    log.info("static signal in a branch is still hoisted OK")


def __test_helper_signal_sids(source: str) -> dict[str, list[str]]:
    """Sids signalled from each function's chart-guard signal block.

    Only blocks standing directly in a function's statement list are read, and
    every function of the module gets an entry (an empty list when it signals
    nothing), so a test can assert both where a signal went and where it did
    not.
    """
    tree = _transform_tree(source)
    result: dict[str, list[str]] = {}
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        sids: list[str] = []
        for stmt in func.body:
            calls = SecurityTransformer._guard_block_calls(stmt, '__sec_signal__')
            for call in calls or []:
                sids.append(call.args[0].value)
        result[func.name] = sids
    return result


def __test_helper_wait_sids(source: str) -> dict[str, list[str]]:
    """Sids waited on from each function's chart-guard wait block."""
    tree = _transform_tree(source)
    result: dict[str, list[str]] = {}
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        sids: list[str] = []
        for stmt in func.body:
            calls = SecurityTransformer._guard_block_calls(stmt, '__sec_wait__')
            for call in calls or []:
                sids.append(call.args[0].value)
        result[func.name] = sids
    return result


def __test_unconditional_helper_call_lifts_the_signal_to_main__(log):
    """A helper called once, unconditionally, from main signals from main's top block.

    The call stands in main's own statement list, so its round starts before any read.
    """
    source = """
def main():
    def htf(tf):
        return lib.request.security(lib.syminfo.tickerid, tf, lib.close)
    a = htf("D")
    lib.plot(a)
"""
    sids = __test_helper_signal_sids(source)
    assert len(sids['main']) == 1
    assert sids['htf'] == []

    # The wait follows the signal: it settles the round main now launches.
    waits = __test_helper_wait_sids(source)
    assert waits['main'] == sids['main']
    assert waits['htf'] == []

    # The substituted argument is the call site's own timeframe.
    tree = _transform_tree(source)
    func = _find_func(tree)
    signal_call = func.body[0].body[0].value
    assert ast.unparse(signal_call.args[2]) == "'D'"
    log.info("unconditional helper call lifted")


def __test_lift_into_a_returning_caller_puts_no_wait_before_the_reads__(log):
    """A caller that returns the helper call reads inside its ``return``.

    A wait placed in front of that ``return`` would settle the round before its
    value is read, so the chart would wait for the child's whole bar on every
    call instead of being released at the write. The lifted signal still starts
    the caller, and no wait block precedes the reads.
    """
    source = """
def main():
    def htf(tf):
        fast = lib.request.security(lib.syminfo.tickerid, tf, lib.close)
        return fast
    def outer(tf):
        return htf(tf)
    if lib.close > 0:
        lib.plot(outer("D"))
"""
    sids = __test_helper_signal_sids(source)
    assert len(sids['outer']) == 1
    assert sids['htf'] == []

    waits = __test_helper_wait_sids(source)
    assert waits['outer'] == []
    assert waits['htf'] == []

    tree = _transform_tree(source)
    outer = next(n for n in ast.walk(tree)
                 if isinstance(n, ast.FunctionDef) and n.name == 'outer')
    assert isinstance(outer.body[-1], ast.Return)
    log.info("no wait in front of a returning caller's reads")


def __test_a_helper_call_inside_if_is_not_lifted__(log):
    """A helper call inside an ``if`` is not lifted to main.

    A conditional call site would make main signal on bars the helper never ran on.
    """
    source = """
def main():
    def htf(tf):
        return lib.request.security(lib.syminfo.tickerid, tf, lib.close)
    if lib.close > 0:
        a = htf("D")
        lib.plot(a)
"""
    sids = __test_helper_signal_sids(source)
    assert sids['main'] == []
    assert len(sids['htf']) == 1
    log.info("conditional call site not lifted")


def __test_a_helper_call_in_short_circuit_is_not_lifted__(log):
    """A call under a ternary or an ``and`` may not be evaluated at all."""
    ternary = """
def main():
    def htf(tf):
        return lib.request.security(lib.syminfo.tickerid, tf, lib.close)
    a = htf("D") if lib.close > 0 else 0.0
    lib.plot(a)
"""
    short_circuit = """
def main():
    def htf(tf):
        return lib.request.security(lib.syminfo.tickerid, tf, lib.close)
    a = lib.close > 0 and htf("D")
    lib.plot(a)
"""
    for source in (ternary, short_circuit):
        sids = __test_helper_signal_sids(source)
        assert sids['main'] == []
        assert len(sids['htf']) == 1
    log.info("short-circuited call site not lifted")


def __test_a_helper_call_in_loop_body_is_not_lifted__(log):
    """A call in a loop body runs once per iteration, not once per bar."""
    source = """
def main():
    def htf(tf):
        return lib.request.security(lib.syminfo.tickerid, tf, lib.close)
    for i in (1, 2):
        a = htf("D")
        lib.plot(a)
"""
    sids = __test_helper_signal_sids(source)
    assert sids['main'] == []
    assert len(sids['htf']) == 1
    log.info("loop-body call site not lifted")


def __test_rebound_helper_parameter_is_not_lifted__(log):
    """A helper whose parameter is rebound from itself keeps its signal.

    The parameter no longer carries the value the call site passed.
    """
    source = """
def main():
    def htf(tf):
        tf = tf + "x"
        return lib.request.security(lib.syminfo.tickerid, tf, lib.close)
    a = htf("D")
    lib.plot(a)
"""
    sids = __test_helper_signal_sids(source)
    assert sids['main'] == []
    assert len(sids['htf']) == 1
    log.info("rebound parameter not lifted")


def __test_nested_unconditional_helpers_lift_to_main__(log):
    """Two unconditional call levels lift the signal all the way to main."""
    source = """
def main():
    def inner(tf):
        return lib.request.security(lib.syminfo.tickerid, tf, lib.close)
    def outer(tf):
        return inner(tf)
    a = outer("D")
    lib.plot(a)
"""
    sids = __test_helper_signal_sids(source)
    assert len(sids['main']) == 1
    assert sids['outer'] == []
    assert sids['inner'] == []

    tree = _transform_tree(source)
    func = _find_func(tree)
    signal_call = func.body[0].body[0].value
    assert ast.unparse(signal_call.args[2]) == "'D'"
    log.info("nested unconditional helpers lifted")


def __test_conditionally_bound_call_argument_is_not_lifted__(log):
    """A call-site argument assigned in a branch keeps the signal out of main.

    The argument is not available at main's top.
    """
    source = """
def main():
    def htf(tf):
        return lib.request.security(lib.syminfo.tickerid, tf, lib.close)
    tfv = "D"
    if lib.close > 0:
        tfv = "60"
    a = htf(tfv)
    lib.plot(a)
"""
    sids = __test_helper_signal_sids(source)
    assert sids['main'] == []
    assert len(sids['htf']) == 1
    log.info("conditionally bound argument not lifted")


def __test_helper_always_read_sids(source: str) -> dict[str, bool]:
    """``always_read`` of every context of ``source``, keyed by sid.

    :param source: the script source to transform
    :return: sid -> whether the transformer flagged the read unconditional
    """
    tree = _transform_tree(source)
    contexts = _find_contexts(tree)
    assert isinstance(contexts.value, ast.Dict)
    flags: dict[str, bool] = {}
    for sid_node, ctx_node in zip(contexts.value.keys, contexts.value.values):
        assert isinstance(sid_node, ast.Constant)
        assert isinstance(ctx_node, ast.Dict)
        value = False
        for key, val in zip(ctx_node.keys, ctx_node.values):
            if (isinstance(key, ast.Constant) and key.value == 'always_read'
                    and isinstance(val, ast.Constant)):
                value = bool(val.value)
        flags[str(sid_node.value)] = value
    return flags


def __test_top_level_read_is_always_read__(log):
    """A read standing in the entry's own body runs on every bar."""
    source = """
@lib.script.indicator("T")
def main():
    daily = lib.request.security(lib.syminfo.tickerid, "1D", lib.close)
    lib.plot(daily)
"""
    flags = __test_helper_always_read_sids(source)
    assert list(flags.values()) == [True]
    log.info("top-level read flagged always_read")


def __test_read_in_ternary_is_not_always_read__(log):
    """Either branch of a ternary may go unevaluated for the whole run."""
    source = """
@lib.script.indicator("T")
def main():
    def htf(tf):
        return (lib.request.security(lib.syminfo.tickerid, tf, lib.close)
                if lib.close > 0
                else lib.request.security(lib.syminfo.tickerid, tf, lib.open))
    a = htf("D")
    lib.plot(a)
"""
    flags = __test_helper_always_read_sids(source)
    assert len(flags) == 2
    assert not any(flags.values())
    log.info("ternary branches not flagged always_read")


def __test_read_in_loop_body_is_not_always_read__(log):
    """A loop body may run zero times, so its read is not unconditional."""
    source = """
@lib.script.indicator("T")
def main():
    a = 0.0
    for i in lib.pine_range(0, 2, 1):
        a = lib.request.security(lib.syminfo.tickerid, "1D", lib.close)
    lib.plot(a)
"""
    flags = __test_helper_always_read_sids(source)
    assert list(flags.values()) == [False]
    log.info("loop-body read not flagged always_read")


def __test_read_through_unconditional_helper_is_always_read__(log):
    """A helper the entry always calls carries its reads with it."""
    source = """
@lib.script.indicator("T")
def main():
    def htf(tf):
        return lib.request.security(lib.syminfo.tickerid, tf, lib.close)
    a = htf("D")
    lib.plot(a)
"""
    flags = __test_helper_always_read_sids(source)
    assert list(flags.values()) == [True]
    log.info("read behind an unconditional helper flagged always_read")

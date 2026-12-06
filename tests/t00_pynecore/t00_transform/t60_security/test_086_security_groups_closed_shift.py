"""
@pyne

request.security merge groups and the closed_shift classifier
"""
import ast

from pynecore.transformers.security import SecurityTransformer


def _transform_tree(source: str) -> ast.Module:
    """Parse source, apply SecurityTransformer, return AST tree."""
    tree = ast.parse(source)
    tree = SecurityTransformer().visit(tree)
    ast.fix_missing_locations(tree)
    return tree


def _find_contexts(tree: ast.Module) -> ast.Assign:
    """Find the __security_contexts__ assignment in the module body."""
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == '__security_contexts__':
                return node
    raise AssertionError("__security_contexts__ not found")


def __test_helper_group_ordinals(source: str) -> list[int | None]:
    """The ``group`` ordinal of every context of ``source``, in context order.

    :param source: the script source to transform
    :return: one ordinal (or None) per context
    """
    tree = _transform_tree(source)
    contexts = _find_contexts(tree)
    assert isinstance(contexts.value, ast.Dict)
    ordinals: list[int | None] = []
    for ctx_node in contexts.value.values:
        assert isinstance(ctx_node, ast.Dict)
        found: int | None = None
        seen = False
        for key, val in zip(ctx_node.keys, ctx_node.values):
            if isinstance(key, ast.Constant) and key.value == 'group':
                assert isinstance(val, ast.Constant)
                found = val.value
                seen = True
        assert seen, "a context carries no 'group' key"
        ordinals.append(found)
    return ordinals


def __test_same_arguments_share_one_group__(log):
    """Three top-block calls on one feed are one group, a fourth feed another"""
    source = """
@lib.script.indicator("T")
def main():
    a = lib.request.security(lib.syminfo.tickerid, "1D", lib.ta.sma(lib.close, 3))
    b = lib.request.security(lib.syminfo.tickerid, "1D", lib.ta.sma(lib.close, 5))
    c = lib.request.security(lib.syminfo.tickerid, "1D", lib.ta.sma(lib.close, 7))
    lib.plot(a + b + c)
"""
    assert __test_helper_group_ordinals(source) == [0, 0, 0]
    log.info("three identical contexts merged into one group")


def __test_a_different_timeframe_is_a_different_group__(log):
    """The timeframe is part of the key, so it splits the group"""
    source = """
@lib.script.indicator("T")
def main():
    a = lib.request.security(lib.syminfo.tickerid, "1D", lib.ta.sma(lib.close, 3))
    b = lib.request.security(lib.syminfo.tickerid, "1D", lib.ta.sma(lib.close, 5))
    c = lib.request.security(lib.syminfo.tickerid, "240", lib.high)
    d = lib.request.security(lib.syminfo.tickerid, "240", lib.low)
    lib.plot(a + b + c + d)
"""
    assert __test_helper_group_ordinals(source) == [0, 0, 1, 1]
    log.info("the two timeframes got two groups")


def __test_a_lone_context_has_no_group__(log):
    """A group of one is no group: the context runs on its own as before"""
    source = """
@lib.script.indicator("T")
def main():
    a = lib.request.security(lib.syminfo.tickerid, "1D", lib.ta.sma(lib.close, 3))
    lib.plot(a)
"""
    assert __test_helper_group_ordinals(source) == [None]
    log.info("the single context got no group")


def __test_a_deferred_context_with_stable_args_groups__(log):
    """A call behind a branch joins the group when its arguments are stable

    ``sym`` is the entry's own input parameter and is never rebound, so the
    third call reads the very same feed as the two above it however its branch
    turns out. It signals inline — the chart must not resolve a feed a run may
    never touch — but the FEED it names is decided by the script, so one child
    can serve all three.
    """
    source = """
@lib.script.indicator("T")
def main(sym: str = lib.input.symbol("")):
    a = lib.request.security(sym, "1D", lib.ta.sma(lib.close, 3))
    b = lib.request.security(sym, "1D", lib.ta.sma(lib.close, 5))
    if lib.close > lib.open:
        c = lib.request.security(sym, "1D", lib.ta.sma(lib.close, 7))
        lib.plot(c)
    lib.plot(a + b)
"""
    assert __test_helper_group_ordinals(source) == [0, 0, 0]
    log.info("the deferred context joined its peers on a stable argument")


def __test_a_reassigned_local_is_not_stable__(log):
    """A timeframe the body reassigns decides nothing at compile time

    ``tf`` holds two different values during one bar, so the two calls may read
    two different feeds and neither may be keyed by its syntax.
    """
    source = """
@lib.script.indicator("T")
def main():
    tf = "1D"
    a = lib.request.security(lib.syminfo.tickerid, tf, lib.close)
    tf = "240"
    b = lib.request.security(lib.syminfo.tickerid, tf, lib.close)
    lib.plot(a + b)
"""
    assert __test_helper_group_ordinals(source) == [None, None]
    log.info("the reassigned local kept both contexts out of a group")


def __test_a_helper_ternary_groups_every_call_site__(log):
    """The gcBksf shape: a helper picking between two calls, called three times

    Both arms of the ternary are a context of their own, and both signal inline
    — a ternary arm is not reached on every run. Their symbol and timeframe
    nevertheless come from ``main``'s inputs through the helper's never-rebound
    parameters, whichever of the three call sites is running, so both read the
    same feed and form ONE group.
    """
    source = """
def __test_helper_pick(tf: str, mode: str):
    return (lib.request.security(lib.syminfo.tickerid, tf, lib.ta.sma(lib.close, 3))
            if mode == "SMA"
            else lib.request.security(lib.syminfo.tickerid, tf, lib.ta.ema(lib.close, 3)))


@lib.script.indicator("T")
def main(res: str = lib.input.timeframe("60"), mode: str = lib.input.string("SMA")):
    a = __test_helper_pick(res, mode)
    b = __test_helper_pick(res, mode)
    c = __test_helper_pick(res, mode)
    lib.plot(a + b + c)
"""
    assert __test_helper_group_ordinals(source) == [0, 0]
    log.info("both ternary arms grouped across the helper's three call sites")


def __test_a_main_level_conditional_call_groups__(log):
    """The LuxAlgo shape: ``security(...) if flag else na`` on an input timeframe

    The call only runs when the input flag is on, so its signal stays inline —
    but the timeframe it would name is an input, fixed for the run, so both
    calls are keyed alike and share a child.
    """
    source = """
@lib.script.indicator("T")
def main(res: str = lib.input.timeframe("60"), htf: bool = lib.input.bool(True)):
    a = lib.request.security(lib.syminfo.tickerid, res, lib.close) if htf else lib.na
    b = lib.request.security(lib.syminfo.tickerid, res, lib.high) if htf else lib.na
    lib.plot(a + b)
"""
    assert __test_helper_group_ordinals(source) == [0, 0]
    log.info("both conditional calls grouped on the input timeframe")


def __test_an_input_timeframe_groups_too__(log):
    """Two calls reading the same input resolve alike, so they may share a child"""
    source = """
@lib.script.indicator("T")
def main(tf: str = lib.input.timeframe("60")):
    a = lib.request.security(lib.syminfo.tickerid, tf, lib.ta.sma(lib.close, 3))
    b = lib.request.security(lib.syminfo.tickerid, tf, lib.ta.sma(lib.close, 5))
    lib.plot(a + b)
"""
    assert __test_helper_group_ordinals(source) == [0, 0]
    log.info("the input-derived timeframe grouped both contexts")


def __test_identical_syntax_in_two_helpers_does_not_group__(log):
    """One key per program point: two helpers' ``tf`` are two different values

    Neither signal can be lifted (both helpers are called twice), so each stays
    in its own helper's top block — where the same ``tf`` spelling stands for a
    different binding.
    """
    source = """
@lib.script.indicator("T")
def main():
    def f(tf):
        return lib.request.security(lib.syminfo.tickerid, tf, lib.ta.sma(lib.close, 3))
    def g(tf):
        return lib.request.security(lib.syminfo.tickerid, tf, lib.ta.ema(lib.close, 3))
    lib.plot(f("1D") + f("240"))
    lib.plot(g("60") + g("120"))
"""
    assert __test_helper_group_ordinals(source) == [None, None]
    log.info("the two helpers' look-alike signals stayed apart")


def __test_lifted_signals_group_by_their_substituted_arguments__(log):
    """A lifted signal is keyed where it RUNS, with the caller's own expressions"""
    source = """
@lib.script.indicator("T")
def main():
    def fast(tf):
        return lib.request.security(lib.syminfo.tickerid, tf, lib.ta.sma(lib.close, 3))
    def slow(tf):
        return lib.request.security(lib.syminfo.tickerid, tf, lib.ta.ema(lib.close, 9))
    a = fast("1D")
    b = slow("1D")
    lib.plot(a + b)
"""
    assert __test_helper_group_ordinals(source) == [0, 0]
    log.info("both signals lifted into main with the same arguments and grouped")


def __test_a_split_read_breaks_the_group__(log):
    """A context one member depends on and another late-reads forms no group

    ``b`` is written before ``c``'s call site, so ``c`` DEPENDS on it; ``a``
    reaches the same ``b`` through a series assigned in the tail, which is a
    LATE read. One child serving all three could not answer the two reads
    differently — it is told which context is read, not which site reads it — so
    the whole group is dropped and the three contexts run one child each.
    """
    source = """
@lib.script.indicator("T")
def main():
    carry: Series[float] = 0.0
    a = lib.request.security(lib.syminfo.tickerid, "1D", carry[1] + 1.0)
    b = lib.request.security(lib.syminfo.tickerid, "1D", lib.close)
    c = lib.request.security(lib.syminfo.tickerid, "1D", b * 2.0)
    carry = b
    lib.plot(a + c)
"""
    assert __test_helper_group_ordinals(source) == [None, None, None]
    log.info("the split read kept the three contexts out of a group")


def __test_helper_closed_shift_flags(source: str) -> list[bool | None]:
    """The ``closed_shift`` flag of every context of ``source``, in context order.

    :param source: the script source to transform
    :return: one flag per context, None where the context carries no flag at all
    """
    tree = _transform_tree(source)
    contexts = _find_contexts(tree)
    assert isinstance(contexts.value, ast.Dict)
    flags: list[bool | None] = []
    for ctx_node in contexts.value.values:
        assert isinstance(ctx_node, ast.Dict)
        found: bool | None = None
        for key, val in zip(ctx_node.keys, ctx_node.values):
            if isinstance(key, ast.Constant) and key.value == 'closed_shift':
                assert isinstance(val, ast.Constant)
                found = val.value
        flags.append(found)
    return flags


def __test_a_fully_shifted_expression_is_closed_shift__(log):
    """Every shape whose whole value comes from a ``[k>=1]`` history reference

    A builtin price chain, the compiled ``inline_series`` form and a tuple of
    both are history references. A subscript of a CALL or of an operator result
    is not: at runtime neither is subscriptable, and PyneComp compiles Pine's
    ``ta.sma(close, 5)[1]`` / ``(close + open)[1]`` to ``inline_series`` instead.
    """
    source = """
@lib.script.indicator("T")
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close[1],
                             lookahead=lib.barmerge.lookahead_on)
    b = lib.request.security(lib.syminfo.tickerid, "D",
                             inline_series(lib.ta.sma(lib.close, 5), 1),
                             lookahead=lib.barmerge.lookahead_on)
    c = lib.request.security(lib.syminfo.tickerid, "D", lib.ta.sma(lib.close, 5)[1],
                             lookahead=lib.barmerge.lookahead_on)
    f = lib.request.security(lib.syminfo.tickerid, "D", (lib.close + lib.open)[1],
                             lookahead=lib.barmerge.lookahead_on)
    d, e = lib.request.security(lib.syminfo.tickerid, "D", [lib.close[1], lib.open[2]],
                                lookahead=lib.barmerge.lookahead_on)
    lib.plot(a + b + c + d + e + f)
"""
    assert __test_helper_closed_shift_flags(source) == [True, True, False, False, True]
    log.info("chain, inline_series and tuple in; call and operator receivers out")


def __test_a_developing_read_is_not_closed_shift__(log):
    """Anything that can still change inside the period keeps its dev rounds

    ``close`` reads the developing bar, ``close[1] + close`` reads it in one
    term, ``close[0]`` is the developing bar itself, a variable index is not a
    constant at all, and ``lookahead_off`` never runs a developing round.
    """
    source = """
@lib.script.indicator("T")
def main():
    n = 1
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close,
                             lookahead=lib.barmerge.lookahead_on)
    b = lib.request.security(lib.syminfo.tickerid, "D", lib.close[1] + lib.close,
                             lookahead=lib.barmerge.lookahead_on)
    c = lib.request.security(lib.syminfo.tickerid, "D", lib.close[0],
                             lookahead=lib.barmerge.lookahead_on)
    d = lib.request.security(lib.syminfo.tickerid, "D", lib.close[n],
                             lookahead=lib.barmerge.lookahead_on)
    e = lib.request.security(lib.syminfo.tickerid, "D", lib.close[1],
                             lookahead=lib.barmerge.lookahead_off)
    f = lib.request.security(lib.syminfo.tickerid, "D", lib.close[1])
    g = lib.request.security(lib.syminfo.tickerid, "D", [lib.close[1], lib.open],
                             lookahead=lib.barmerge.lookahead_on)
    lib.plot(a + b + c + d + e + f + g[0])
"""
    assert __test_helper_closed_shift_flags(source) == [False] * 7
    log.info("developing reads, a variable index and lookahead_off stayed out")


def __test_closed_shift_splits_the_merge_group__(log):
    """One feed, two round protocols: the two contexts may not share a child"""
    source = """
@lib.script.indicator("T")
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D", lib.close[1],
                             lookahead=lib.barmerge.lookahead_on)
    b = lib.request.security(lib.syminfo.tickerid, "D",
                             inline_series(lib.ta.sma(lib.close, 3), 1),
                             lookahead=lib.barmerge.lookahead_on)
    c = lib.request.security(lib.syminfo.tickerid, "D", lib.ta.sma(lib.close, 3),
                             lookahead=lib.barmerge.lookahead_on)
    d = lib.request.security(lib.syminfo.tickerid, "D", lib.ta.ema(lib.close, 3),
                             lookahead=lib.barmerge.lookahead_on)
    lib.plot(a + b + c + d)
"""
    assert __test_helper_closed_shift_flags(source) == [True, True, False, False]
    assert __test_helper_group_ordinals(source) == [0, 0, 1, 1]
    log.info("the two closed_shift contexts grouped apart from the two others")


def __test_a_lower_timeframe_context_carries_no_flag__(log):
    """``request.security_lower_tf`` has no lookahead, so it has no flag"""
    source = """
@lib.script.indicator("T")
def main():
    a = lib.request.security_lower_tf(lib.syminfo.tickerid, "1", lib.close[1])
    lib.plot(lib.array.size(a))
"""
    assert __test_helper_closed_shift_flags(source) == [None]
    log.info("the LTF context got no closed_shift key")


def __test_the_compiled_history_reference_is_closed_shift__(log):
    """``inline_series(expr, k)`` is what the Pine compiler emits for ``expr[k]``

    Every corpus script comes through that compiler, so the recogniser has to
    see the call form as well as the subscript — and ``inline_series(expr, 0)``
    is the developing bar itself, not history.
    """
    source = """
@lib.script.indicator("T")
def main():
    a = lib.request.security(lib.syminfo.tickerid, "D",
                             inline_series(lib.ta.sma(lib.close, 5), 1),
                             lookahead=lib.barmerge.lookahead_on)
    b = lib.request.security(lib.syminfo.tickerid, "D",
                             [inline_series(lib.close + lib.open, 1), lib.high[1]],
                             lookahead=lib.barmerge.lookahead_on)
    c = lib.request.security(lib.syminfo.tickerid, "D",
                             inline_series(lib.ta.sma(lib.close, 5), 0),
                             lookahead=lib.barmerge.lookahead_on)
    d = lib.request.security(lib.syminfo.tickerid, "D",
                             inline_series(lib.ta.sma(lib.close, 5), 1) + lib.close,
                             lookahead=lib.barmerge.lookahead_on)
    lib.plot(a + b[0] + c + d)
"""
    assert __test_helper_closed_shift_flags(source) == [True, True, False, False]
    log.info("the compiled history-reference call form is recognised")


def __test_a_hoisted_history_temp_is_closed_shift__(log):
    """The temp a lazily positioned ``inline_series`` was lifted into counts too

    ``InlineSeriesHoistTransformer`` runs before the split, so a history
    reference standing in a ternary branch — which is where the standard
    ``repaint ? ... : ...`` and ``flag ? security(...) : na`` idioms put it —
    reaches the split as a bare ``__hist_N__`` name.
    """
    source = """
@lib.script.indicator("T")
def main():
    __hist_0__ = inline_series(lib.ta.sma(lib.close, 5), 1)
    __hist_1__ = inline_series(lib.ta.ema(lib.close, 5), 0)
    a = lib.request.security(lib.syminfo.tickerid, "D", __hist_0__,
                             lookahead=lib.barmerge.lookahead_on)
    b = lib.request.security(lib.syminfo.tickerid, "D", __hist_1__,
                             lookahead=lib.barmerge.lookahead_on)
    lib.plot(a + b)
"""
    assert __test_helper_closed_shift_flags(source) == [True, False]
    log.info("the hoisted history temp was looked through")


def __test_a_hoisted_temp_of_another_scope_is_not_looked_through__(log):
    """The temps are resolved in the call's OWN scope, never across scopes

    Two sibling helpers each get a ``__hist_0__`` of their own, so a map built
    for the whole module could answer one scope's name from the other's binding.
    """
    source = """
@lib.script.indicator("T")
def main():
    def shifted():
        __hist_0__ = inline_series(lib.ta.sma(lib.close, 5), 1)
        return lib.request.security(lib.syminfo.tickerid, "D", __hist_0__,
                                    lookahead=lib.barmerge.lookahead_on)
    def developing():
        __hist_0__ = inline_series(lib.ta.sma(lib.close, 5), 0)
        return lib.request.security(lib.syminfo.tickerid, "D", __hist_0__,
                                    lookahead=lib.barmerge.lookahead_on)
    lib.plot(shifted() + developing())
"""
    assert __test_helper_closed_shift_flags(source) == [True, False]
    log.info("each scope answered from its own binding")


def __test_a_collection_receiver_is_not_a_history_reference__(log):
    """``data[1]`` on an ordinary collection is element access, not history

    None of the three receivers — a list literal, an alias of it, the value a
    collection constructor returns — resolves to a series declaration or to a
    ``lib`` chain, so the period keeps its developing rounds.
    """
    source = """
@lib.script.indicator("T")
def main():
    data = [lib.open, lib.close]
    alias = data
    built = lib.array.new_float(2, lib.close)
    a = lib.request.security(lib.syminfo.tickerid, "D", data[1],
                             lookahead=lib.barmerge.lookahead_on)
    b = lib.request.security(lib.syminfo.tickerid, "D", alias[1],
                             lookahead=lib.barmerge.lookahead_on)
    c = lib.request.security(lib.syminfo.tickerid, "D", built[1],
                             lookahead=lib.barmerge.lookahead_on)
    d = lib.request.security(lib.syminfo.tickerid, "D", lib.close[1],
                             lookahead=lib.barmerge.lookahead_on)
    lib.plot(a + b + c + d)
"""
    assert __test_helper_closed_shift_flags(source) == [False, False, False, True]
    log.info("literal, alias and constructor receivers all stayed out")


def __test_an_opaque_call_receiver_is_not_a_history_reference__(log):
    """A call receiver is never a history reference, whatever it returns

    ``values()[1]`` may be element access, and the name holding the result is no
    better; the positive rule excludes both by shape, so the period keeps its
    developing rounds. The compiled ``inline_series`` form is what a history
    reference to a call's result actually looks like.
    """
    source = """
@lib.script.indicator("T")
def main():
    def values():
        return lib.array.new_float(2, lib.close)
    held = values()
    a = lib.request.security(lib.syminfo.tickerid, "D", values()[1],
                             lookahead=lib.barmerge.lookahead_on)
    b = lib.request.security(lib.syminfo.tickerid, "D", held[1],
                             lookahead=lib.barmerge.lookahead_on)
    c = lib.request.security(lib.syminfo.tickerid, "D",
                             inline_series(lib.ta.sma(lib.close, 5), 1),
                             lookahead=lib.barmerge.lookahead_on)
    lib.plot(a + b + c)
"""
    assert __test_helper_closed_shift_flags(source) == [False, False, True]
    log.info("the helper call and the name holding it stayed out, inline_series did not")


def __test_a_persistent_container_is_not_a_history_reference__(log):
    """``Persistent`` is storage, not history, so ``data[1]`` keeps its rounds

    ``Persistent`` / ``IBPersistent`` only say that the value survives the bar;
    the history-bearing declarations are ``PersistentSeries`` /
    ``IBPersistentSeries``, which stage 501 splits into a plain ``Series``. A
    persistent container filled from the developing bar still develops, and so
    does a container a ternary may bind, so both must answer "no history".
    """
    source = """
@lib.script.indicator("T")
def main():
    def values():
        return lib.array.new_float(2, lib.close)
    data: Persistent[list] = values()
    picked = values() if lib.close > lib.open else lib.array.new_float(2, lib.close)
    kept: PersistentSeries[float] = lib.ta.sma(lib.close, 5)
    a = lib.request.security(lib.syminfo.tickerid, "D", data[1],
                             lookahead=lib.barmerge.lookahead_on)
    b = lib.request.security(lib.syminfo.tickerid, "D", picked[1],
                             lookahead=lib.barmerge.lookahead_on)
    c = lib.request.security(lib.syminfo.tickerid, "D", kept[1],
                             lookahead=lib.barmerge.lookahead_on)
    lib.plot(a + b + c)
"""
    assert __test_helper_closed_shift_flags(source) == [False, False, True]
    log.info("the persistent and ternary containers stayed out, the series declaration did not")


def __test_a_declared_series_receiver_is_a_history_reference__(log):
    """A ``Series``-annotated local, a series parameter and a lib chain are in

    These are exactly the receivers ``SeriesTransformer`` /
    ``LibrarySeriesTransformer`` give a history buffer to, so a ``[k>=1]`` of one
    is a history read. A plain local bound from the same expression is not.
    """
    source = """
@lib.script.indicator("T")
def main():
    declared: Series[float] = lib.ta.sma(lib.close, 5)
    plain = lib.ta.sma(lib.close, 5)
    a = lib.request.security(lib.syminfo.tickerid, "D", declared[1],
                             lookahead=lib.barmerge.lookahead_on)
    b = lib.request.security(lib.syminfo.tickerid, "D", plain[1],
                             lookahead=lib.barmerge.lookahead_on)

    def helper(src: Series[float], other):
        c = lib.request.security(lib.syminfo.tickerid, "D", src[1],
                                 lookahead=lib.barmerge.lookahead_on)
        d = lib.request.security(lib.syminfo.tickerid, "D", other[1],
                                 lookahead=lib.barmerge.lookahead_on)
        return c + d
    lib.plot(a + b + helper(lib.close, lib.open))
"""
    assert __test_helper_closed_shift_flags(source) == [True, False, True, False]
    log.info("the declared series and the series parameter are history, the plain names are not")


def __test_a_local_binding_shadows_an_enclosing_series__(log):
    """A nested scope reaches an enclosing series, unless it binds the name itself

    ``SeriesTransformer._lookup`` resolves a name along the scope chain but lets a
    plain local of the inner scope shadow the parent's series — the classifier
    makes the same walk.
    """
    source = """
@lib.script.indicator("T")
def main():
    outer: Series[float] = lib.ta.sma(lib.close, 5)

    def reader():
        return lib.request.security(lib.syminfo.tickerid, "D", outer[1],
                                    lookahead=lib.barmerge.lookahead_on)

    def shadower():
        outer = lib.array.new_float(2, lib.close)
        return lib.request.security(lib.syminfo.tickerid, "D", outer[1],
                                    lookahead=lib.barmerge.lookahead_on)
    lib.plot(reader() + shadower())
"""
    assert __test_helper_closed_shift_flags(source) == [True, False]
    log.info("the enclosing series resolved, the shadowing local did not")


def __test_a_tuple_valued_library_call_is_not_a_history_reference__(log):
    """``lib.ta.bb(...)[1]`` selects a band of the CURRENT bar

    A ``lib.*`` CALL is not a ``lib``-rooted attribute chain, so no call result
    is a history reference — the tuple-valued ones included — and neither is a
    ternary between two names that hold a container.
    """
    source = """
@lib.script.indicator("T")
def main():
    first = lib.array.new_float(2, lib.close)
    second = lib.array.new_float(2, lib.open)
    data = first if lib.close > lib.open else second
    a = lib.request.security(lib.syminfo.tickerid, "D",
                             lib.ta.bb(lib.close, 2, 2.0)[1],
                             lookahead=lib.barmerge.lookahead_on)
    b = lib.request.security(lib.syminfo.tickerid, "D", data[1],
                             lookahead=lib.barmerge.lookahead_on)
    c = lib.request.security(lib.syminfo.tickerid, "D",
                             lib.ta.macd(lib.close, 12, 26, 9)[2],
                             lookahead=lib.barmerge.lookahead_on)
    d = lib.request.security(lib.syminfo.tickerid, "D",
                             inline_series(lib.ta.sma(lib.close, 5), 1),
                             lookahead=lib.barmerge.lookahead_on)
    lib.plot(a + b + c + d)
"""
    assert __test_helper_closed_shift_flags(source) == [False, False, False, True]
    log.info("the tuple-valued lib calls and the ternary container stayed out")

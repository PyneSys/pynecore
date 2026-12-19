"""
@pyne

request.security split: a call's calc_bars_count
"""
import ast

import pytest

from pynecore.transformers.security import SecurityTransformer
from pynecore.transformers.security_reach import ReachWalker


def _contexts_and_signals(source: str) -> tuple[list[dict[str, str]], list[list[str]]]:
    """Lower ``source``; return every context's keys and values and every signal's args."""
    tree = SecurityTransformer().visit(ast.parse(source))
    ast.fix_missing_locations(tree)
    assign = next(node for node in tree.body if isinstance(node, ast.Assign)
                  and node.targets[0].id == '__security_contexts__')
    contexts = [{key.value: ast.unparse(value) for key, value in zip(ctx.keys, ctx.values)}
                for ctx in assign.value.values]
    signals = [[ast.unparse(arg) for arg in node.args[1:]] for node in ast.walk(tree)
               if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and node.func.id == '__sec_signal__']
    return contexts, signals


@pytest.mark.parametrize('body,is_static', [
    pytest.param('    x = CALL\n', True, id='entry_statement'),
    pytest.param('    def f():\n        return CALL\n    x = f()\n', True,
                 id='helper_called_from_entry'),
    pytest.param('    def g():\n        return CALL\n    def f():\n        return g()\n'
                 '    x = f()\n', True, id='helper_of_helper'),
    pytest.param('    x = 0.0\n    if on:\n        x = CALL\n', False, id='input_if'),
    pytest.param('    x = 0.0\n    if lib.close > 0:\n        x = CALL\n', True, id='series_if'),
    pytest.param('    x = 0.0\n    if lib.close < 0:\n        x = CALL\n', True,
                 id='series_if_never_true'),
    pytest.param('    x = 0.0\n    if lib.barstate.islast:\n        x = CALL\n', True,
                 id='barstate_if'),
    pytest.param('    x = 0.0\n    if True:\n        x = CALL\n', True, id='if_true'),
    pytest.param('    x = 0.0\n    if lib.timeframe.isintraday:\n        x = CALL\n', False,
                 id='simple_lib_if'),
    pytest.param('    x = 0.0\n    if on:\n        if lib.close > 0:\n            x = CALL\n', True,
                 id='input_if_around_series_if'),
    pytest.param('    x = 0.0\n    if lib.close > 0:\n        if on:\n            x = CALL\n', True,
                 id='series_if_around_input_if'),
    pytest.param('    s = on and lib.close > 0\n    x = 0.0\n    if s:\n        x = CALL\n', True,
                 id='series_variable_if'),
    pytest.param('    s = on and lib.timeframe.isintraday\n    x = 0.0\n    if s:\n'
                 '        x = CALL\n', False, id='simple_variable_if'),
    pytest.param('    x = 0.0\n    if on:\n        x = 1.0\n    if x > 0:\n        x = CALL\n',
                 True, id='variable_bound_twice_if'),
    pytest.param('    s: Persistent[bool] = on\n    x = 0.0\n    if s:\n        x = CALL\n', False,
                 id='var_of_an_input_if'),
    pytest.param('    s: IBPersistent[bool] = on\n    x = 0.0\n    if s:\n        x = CALL\n', False,
                 id='varip_of_an_input_if'),
    pytest.param('    s: Persistent[bool] = on\n    if lib.close < 0:\n        s = False\n'
                 '    x = 0.0\n    if s:\n        x = CALL\n', True, id='var_reassigned_if'),
    pytest.param('    s: Persistent[bool] = lib.close > 0\n    x = 0.0\n    if s:\n'
                 '        x = CALL\n', True, id='var_of_a_series_if'),
    pytest.param('    def g():\n        c = lib.close > 0\n        return c\n    c = on\n'
                 '    x = 0.0\n    if c:\n        x = CALL\n', False,
                 id='input_variable_named_like_a_helper_local_if'),
    pytest.param('    x = CALL if on else lib.close\n', False, id='input_ternary'),
    pytest.param('    x = CALL if lib.close > 0 else lib.close\n', True, id='series_ternary'),
    pytest.param('    x = on and CALL\n', False, id='input_short_circuit'),
    pytest.param('    x = lib.close > 0 and CALL\n', True, id='series_short_circuit'),
    pytest.param('    def f():\n        return CALL\n    x = 0.0\n    if on:\n        x = f()\n',
                 False, id='helper_called_in_input_if'),
    pytest.param('    def f():\n        return CALL\n    x = 0.0\n    if lib.close > 0:\n'
                 '        x = f()\n', True, id='helper_called_in_series_if'),
    pytest.param('    def f():\n        return CALL\n    x = 0.0\n    if on:\n        x = f()\n'
                 '    if lib.close > 0:\n        x = f()\n', True,
                 id='helper_called_in_input_and_series_if'),
    pytest.param('    def f():\n        r = 0.0\n        if lib.close > 0:\n            r = CALL\n'
                 '        return r\n    x = 0.0\n    if on:\n        x = f()\n', True,
                 id='series_if_in_helper_called_in_input_if'),
    pytest.param('    def f(c):\n        r = 0.0\n        if c:\n            r = CALL\n'
                 '        return r\n    x = f(on)\n', False, id='helper_guarded_by_an_input_argument'),
    pytest.param('    def f(c):\n        r = 0.0\n        if c:\n            r = CALL\n'
                 '        return r\n    x = f(lib.close > 0)\n', True,
                 id='helper_guarded_by_a_series_argument'),
    pytest.param('    for i in range(2):\n        x = CALL\n', True, id='loop'),
    pytest.param('    def f():\n        return CALL\n', False, id='helper_nothing_calls'),
    pytest.param('    @method\n    def f(v):\n        return CALL\n    x = method_call(f, lib.close)\n',
                 True, id='method_call_of_a_method'),
    pytest.param('    @method\n    def f(v):\n        return CALL\n    x = lib.close.f()\n', True,
                 id='receiver_call_of_a_method'),
    pytest.param('    def f(v):\n        return CALL\n    x = lib.close.f()\n', False,
                 id='receiver_call_of_a_plain_function'),
    pytest.param('    @method\n    def sma(v):\n        return CALL\n    y = lib.ta.sma(lib.close, 20)\n'
                 '    x = 0.0\n    if on:\n        x = method_call(sma, lib.close)\n', False,
                 id='lib_namespace_call_named_like_a_method'),
    pytest.param('    @method\n    def sma(v):\n        return CALL\n    y = mylib.sma(lib.close, 20)\n'
                 '    x = 0.0\n    if on:\n        x = method_call(sma, lib.close)\n', False,
                 id='library_call_named_like_a_method'),
    pytest.param('    @method\n    def profit(v):\n        return CALL\n'
                 '    y = lib.strategy.closedtrades.profit(0)\n    x = 0.0\n'
                 '    if on:\n        x = method_call(profit, lib.close)\n', False,
                 id='lib_member_of_a_value_named_like_a_method'),
    pytest.param('    @method\n    def get(v, i):\n        return CALL\n'
                 '    values = lib.array.new_float(1)\n    x = method_call(get, values, 0)\n',
                 False, id='builtin_named_method_call_on_an_array'),
    pytest.param('    @method\n    def get(v, i):\n        return CALL\n'
                 '    values = lib.array.new_float(1)\n    x = values.get(0)\n',
                 False, id='builtin_named_receiver_call_on_an_array'),
    pytest.param('    @method\n    def get(v, i):\n        return CALL\n'
                 '    x = method_call(get, lib.box.all, 0)\n',
                 False, id='builtin_named_method_call_on_a_lib_array_value'),
    pytest.param('    @method\n    def get(v, i):\n        return CALL\n'
                 '    x = method_call(get, lib.close, 0)\n',
                 True, id='builtin_named_method_call_on_a_lib_scalar'),
    pytest.param('    @method\n    def get(v, i):\n        return CALL\n'
                 '    x = method_call(get, 1.5, 0)\n',
                 True, id='builtin_named_method_call_on_a_literal'),
    pytest.param('    @method\n    def get(v, i):\n        return CALL\n'
                 '    x = lib.close.get(0)\n',
                 True, id='builtin_named_receiver_call_on_a_lib_scalar'),
    pytest.param('    @method\n    def get(v, i):\n        return CALL\n'
                 '    values = lib.array.new_float(1)\n    x = get(values, 0)\n',
                 True, id='builtin_named_method_called_directly'),
    pytest.param('    @method\n    def get(v, i):\n        return CALL\n'
                 '    value: Persistent[float] = lib.close\n    x = method_call(get, value, 0)\n',
                 True, id='builtin_named_method_call_on_a_var_scalar'),
    pytest.param('    @method\n    def get(v, i):\n        return CALL\n'
                 '    values: Persistent[list[float]] = lib.array.new_float(1)\n'
                 '    x = method_call(get, values, 0)\n',
                 False, id='builtin_named_method_call_on_a_var_array'),
    pytest.param('    @method\n    def get(v: float, i: int):\n        return CALL\n'
                 '    def h(p):\n        return method_call(get, p, 0)\n'
                 '    x = 0.0\n    if lib.close > 0:\n        x = h(lib.close)\n',
                 True, id='builtin_named_method_call_on_a_scalar_parameter'),
    pytest.param('    @method\n    def get(v: float, i: int):\n        return CALL\n'
                 '    def h(p):\n        return method_call(get, p, 0)\n'
                 '    values = lib.array.from_items(lib.close, lib.open)\n    x = h(values)\n',
                 False, id='builtin_named_method_call_on_an_array_parameter'),
    pytest.param('    @overload\n    @method\n    def get(v: float, i: int):\n        return CALL\n'
                 '    @overload\n    @method\n    def get(v: str, i: int):\n'
                 '        return lib.string.length(v) + i\n'
                 '    y = lib.close + 1\n    x = get(y, 1)\n', True,
                 id='overload_selected_by_a_float_argument'),
    pytest.param('    @overload\n    @method\n    def get(v: float, i: int):\n        return CALL\n'
                 '    @overload\n    @method\n    def get(v: str, i: int):\n'
                 '        return lib.string.length(v) + i\n'
                 '    x = get("ab", 1)\n', False, id='overload_no_call_selects'),
])
def __test_static_marks_the_calls_registered_before_the_first_bar__(log, body, is_static):
    """A call some path reaches unguarded or under a series guard is marked static.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-09, TV probes q1..q11, L1..L25,
    p1..p13, R4, R4b, R4c, R8): a chart-feed call with ``calc_bars_count = 42`` limits the
    whole script from the entry, a function or a method it calls (one called on a ``var``
    scalar too), and from behind any series guard (``if``, ternary, ``and``, a loop, a
    ``var`` reassigned under one), even one that never holds; from behind simple guards
    only (an input, ``timeframe.isintraday``, a ``var`` or ``varip`` bound once to an
    input) it limits nothing; in a method only an array reaches, or an overload no call
    selects, it limits nothing either.
    """
    call = 'lib.request.security(lib.syminfo.tickerid, lib.timeframe.period, lib.close, ' \
           'calc_bars_count=42)'
    source = ('import mylib\n@lib.script.indicator("t")\n'
              'def main(on=lib.input.bool(True, "on")):\n' + body.replace('CALL', call))
    contexts, signals = _contexts_and_signals(source)
    assert len(contexts) == 1
    assert (contexts[0].get('static') == 'True') is is_static
    assert [signal[-1] for signal in signals] == ['42']


@pytest.mark.parametrize('first,is_static', [
    pytest.param('on and lib.timeframe.isintraday', False, id='simple_chain'),
    pytest.param('on and lib.close > 0', True, id='series_chain'),
])
def __test_a_guard_built_on_a_chain_of_names_is_qualified_in_linear_work__(
        log, monkeypatch, first, is_static):
    """A guard reading a chain of names, each read twice by the next, is qualified once per name.

    Found on a public strategy (NQ/MNQ Super Scalper, 2026-12-11) whose entry condition
    is built from dozens of bindings that read each other: evaluated as a tree, a chain
    of N such names costs 2^N evaluations and the transform never ends.
    """
    depth = 40
    chain = ''.join(f'    s{i} = s{i - 1} and s{i - 1}\n' for i in range(1, depth + 1))
    body = f'    s0 = {first}\n{chain}    x = 0.0\n    if s{depth}:\n        x = CALL\n'
    call = 'lib.request.security(lib.syminfo.tickerid, lib.timeframe.period, lib.close, ' \
           'calc_bars_count=42)'
    source = ('@lib.script.indicator("t")\n'
              'def main(on=lib.input.bool(True, "on")):\n' + body.replace('CALL', call))
    evaluations = 0
    qual = ReachWalker.qual

    def counted(walker, node, frame):
        nonlocal evaluations
        evaluations += 1
        assert evaluations < 100 * depth, "the chain is evaluated as a tree"
        return qual(walker, node, frame)

    monkeypatch.setattr(ReachWalker, 'qual', counted)
    contexts, _signals = _contexts_and_signals(source)
    assert len(contexts) == 1
    assert (contexts[0].get('static') == 'True') is is_static


def __test_has_calc_bars_marks_every_counted_call__(log):
    """Every call with a calc_bars_count is marked has_calc_bars, wherever it stands.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-08): a feed's series covers
    the widest request of the static calls reading it whether their ``if`` runs on every
    bar, later or never, so the runner has to learn about each counted call before the
    first bar, not only about the ones reached on every bar. A lower-timeframe call's
    count cuts its own feed the same way (2026-12-19), so it is marked too.
    """
    source = '''
@lib.script.indicator("t")
def main(on=lib.input.bool(True, "on")):
    def window():
        return 10
    def helper():
        return lib.request.security("EXCH:SYM", "60", lib.close, calc_bars_count=4)
    n = window()
    n = n + 1
    a = lib.request.security(lib.syminfo.tickerid, "60", lib.close, calc_bars_count=42)
    b = 0.0
    if on:
        b = lib.request.security(lib.syminfo.tickerid, "240", lib.close, calc_bars_count=500)
    c = lib.request.security(lib.syminfo.tickerid, "D", lib.close, calc_bars_count=7) \\
        if lib.close > 0 else 0.0
    d = 0.0
    if on:
        d = helper()
    e = 0.0
    if lib.close > 0:
        e = lib.request.security(lib.syminfo.tickerid, "120", lib.close, calc_bars_count=n)
    f = lib.request.security(lib.syminfo.tickerid, "W", lib.close)
    g = lib.request.security_lower_tf(lib.syminfo.tickerid, "1", lib.close, calc_bars_count=3)
'''
    contexts, _signals = _contexts_and_signals(source)
    # The entry's calls a .. g in source order, then the helper's
    assert [(ctx.get('has_calc_bars'), ctx.get('static')) for ctx in contexts] == [
        ('True', 'True'),
        ('True', None),
        ('True', 'True'),
        ('True', 'True'),
        (None, 'True'),
        ('True', 'True'),
        ('True', None),
    ]


def __test_static_marks_every_static_call_the_entry_reaches__(log):
    """In a module with a counted call, every static call the entry reaches is marked static.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-08/09): a 500 call widens the
    window of a 42 call on its feed from behind a series ``if`` that never runs and from a
    function called behind one, never from behind an input ``if`` that does not run nor
    from a function nothing calls. A count known at module level is copied into the
    context, so the request of a call on a feed known at module level is known before the
    first bar; a counted lower-timeframe call is marked like any other.
    """
    source = '''
@lib.script.indicator("t")
def main(on=lib.input.bool(True, "on"), tf=lib.input.timeframe("60", "tf")):
    def window():
        return 10
    def guarded():
        return lib.request.security("EXCH:SYM", "60", lib.close, calc_bars_count=4)
    def dead():
        return lib.request.security("EXCH:SYM", "60", lib.close, calc_bars_count=5)
    n = window()
    n = n + 1
    a = lib.request.security("EXCH:SYM", "60", lib.close, calc_bars_count=42)
    b = 0.0
    if lib.close > 0:
        b = lib.request.security("EXCH:SYM", tf, lib.close)
    c = 0.0
    if lib.close < 0:
        c = lib.request.security("EXCH:SYM", "60", lib.close, calc_bars_count=n)
    d = guarded() if lib.bar_index > 1000 else 0.0
    e = 0.0
    if on:
        e = lib.request.security("EXCH:SYM", "60", lib.close, calc_bars_count=6)
    g = lib.request.security_lower_tf("EXCH:SYM", "1", lib.close, calc_bars_count=3)
'''
    contexts, _signals = _contexts_and_signals(source)
    # The entry's calls a .. g in source order, then the two helpers'
    assert [(ctx.get('static'), ctx.get('calc_bars_count')) for ctx in contexts] == [
        ('True', '42'),
        ('True', None),
        ('True', None),
        (None, '6'),
        ('True', '3'),
        ('True', '4'),
        (None, '5'),
    ]
    uncounted = '''
@lib.script.indicator("t")
def main():
    a = lib.request.security("EXCH:SYM", "60", lib.close)
'''
    contexts, _signals = _contexts_and_signals(uncounted)
    assert 'static' not in contexts[0]
    log.info("static on the static calls of a counted module, the module-level counts copied")


def __test_static_needs_a_script_entry__(log):
    """A call in a function that is not the script entry is never marked static."""
    source = ('def main():\n    x = lib.request.security(lib.syminfo.tickerid, "60", lib.close, '
              'calc_bars_count=42)\n')
    contexts, _signals = _contexts_and_signals(source)
    assert 'static' not in contexts[0]


def __test_calc_bars_count_is_the_sixth_signal_arg__(log):
    """A call's calc_bars_count is the 6th signal arg, after placeholders for lookahead and gaps.

    A call without one keeps its three-argument signal.
    """
    source = '''
@lib.script.indicator("t")
def main():
    a = lib.request.security(lib.syminfo.tickerid, "60", lib.close, calc_bars_count=42)
    b = lib.request.security("EXCH:SYM", "60", lib.close, lib.barmerge.gaps_on,
                             lib.barmerge.lookahead_off, False, None, 7)
    c = lib.request.security(lib.syminfo.tickerid, "240", lib.close)
'''
    contexts, signals = _contexts_and_signals(source)
    assert signals == [
        ['lib.syminfo.tickerid', "'60'", 'None', 'None', '42'],
        ["'EXCH:SYM'", "'60'", 'None', 'None', '7'],
        ['lib.syminfo.tickerid', "'240'"],
    ]
    assert [ctx.get('static') for ctx in contexts] == ['True', 'True', 'True']


def __test_runtime_calc_bars_count_signals_inline__(log):
    """A count computed in the body is signalled where the call stands, after its binding."""
    source = '''
@lib.script.indicator("t")
def main():
    def window():
        return 10
    n = window()
    n = n + 1
    x = lib.request.security(lib.syminfo.tickerid, "60", lib.close, calc_bars_count=n)
'''
    tree = SecurityTransformer().visit(ast.parse(source))
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    lines = [ast.unparse(stmt) for stmt in main.body
             if not isinstance(stmt, ast.FunctionDef)]
    signal = next(i for i, line in enumerate(lines) if '__sec_signal__' in line)
    assert lines[signal - 1] == 'n = n + 1'
    assert lines[signal].endswith("lib.syminfo.tickerid, '60', None, None, n)")


def _registrations(source: str) -> list[tuple[str, str]]:
    """Lower ``source``; return each registration of the entry with the statement after it."""
    tree = SecurityTransformer().visit(ast.parse(source))
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    found = []
    for index, stmt in enumerate(main.body):
        if (isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Compare)
                and isinstance(stmt.test.left, ast.Name)
                and stmt.test.left.id == '__sec_register__'):
            after = ast.unparse(main.body[index + 1]).splitlines()[0]
            found.extend((ast.unparse(sub.value), after) for sub in stmt.body)
    return found


def __test_registration_stands_ahead_of_the_statement_holding_the_call__(log):
    """A static call's request the entry knows is registered ahead of the statement holding it.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-08, TV probes c6, c8, v13):
    a 500 call behind a series ``if`` widens the feed of a 42 call when its timeframe is
    an input or its count a value computed in the body, and it runs late or never; so does
    a count bound inside the never-run ``if`` itself, once (2026-12-09, TV probe R1) or
    rebound in a straight line (TV probe R7), which the registration folds into its value,
    in the entry (``f``, ``k``) and in a helper (``j``). A request known at module level
    needs no registration (the runner registers it before the first bar), nor does one the
    entry signals on every run; an argument rebound under a nested ``if`` (``w``) or after
    the call (``z``), passed by a function with two calls, computed by a call with a state
    of its own (``h``) or reading a series lib value (``s``) is not registered. A dynamic
    call, behind an input ``if`` only, registers nothing (TV probes W1, W4, W5).
    """
    source = '''
@lib.script.indicator("t")
def main(tf=lib.input.timeframe("60", "tf"), on=lib.input.bool(True, "on")):
    def window():
        return 10
    def late(t, k):
        return lib.request.security("EXCH:C", t, lib.close, calc_bars_count=k)
    def twice(t):
        return lib.request.security("EXCH:T", t, lib.close, calc_bars_count=5)
    n = window()
    n = n + 1
    a = 0.0
    if lib.close < 0:
        a = lib.request.security(lib.syminfo.tickerid, tf, lib.close, calc_bars_count=500)
    b = 0.0
    if lib.close < 0:
        b = lib.request.security("EXCH:B", "60", lib.close, calc_bars_count=n)
    c = 0.0
    if lib.close < 0:
        c = late(tf, n + 2)
    d = 0.0
    if lib.close < 0:
        d = lib.request.security("EXCH:D", "60", lib.close, calc_bars_count=7)
    e = lib.request.security(lib.ticker.heikinashi("EXCH:E"), tf, lib.close, calc_bars_count=4)
    f = 0.0
    if lib.close < 0:
        m = n + 0
        f = lib.request.security("EXCH:F", "60", lib.close, calc_bars_count=m)
    g = twice(tf) + twice("D")
    h = 0.0
    if lib.close < 0:
        h = lib.request.security("EXCH:H", "60", lib.close, calc_bars_count=lib.ta.highest(5))
    x = 0.0
    if lib.close < 0:
        x = lib.request.security(lib.ticker.heikinashi("EXCH:X"), tf, lib.close)
    y = 0.0
    if on:
        y = lib.request.security("EXCH:Y", tf, lib.close, calc_bars_count=500)
    def deep(t, w):
        r = 0.0
        if lib.close < 0:
            q = w * 2
            r = lib.request.security("EXCH:J", t, lib.close, calc_bars_count=q)
        return r
    j = 0.0
    if lib.close < 0:
        j = deep(tf, n)
    k = 0.0
    if lib.close < 0:
        p = n + 0
        p = p + 1
        k = lib.request.security("EXCH:K", "60", lib.close, calc_bars_count=p)
    s = 0.0
    if lib.close < 0:
        u = lib.bar_index + 5
        s = lib.request.security("EXCH:S", "60", lib.close, calc_bars_count=u)
    w = 0.0
    if lib.close < 0:
        r = n + 0
        if on:
            r = r + 1
        w = lib.request.security("EXCH:W", "60", lib.close, calc_bars_count=r)
    z = 0.0
    if lib.close < 0:
        t = n + 0
        z = lib.request.security("EXCH:Z", "60", lib.close, calc_bars_count=t)
        t = t + 1
'''
    assert _registrations(source) == [
        ("__sec_register__('sec·fb1c2d66·0', lib.syminfo.tickerid, tf, 500)", 'if lib.close < 0:'),
        ("__sec_register__('sec·fb1c2d66·1', 'EXCH:B', '60', n)", 'if lib.close < 0:'),
        ("__sec_register__('sec·fb1c2d66·12', 'EXCH:C', tf, n + 2)", 'if lib.close < 0:'),
        ("__sec_register__('sec·fb1c2d66·4', 'EXCH:F', '60', n + 0)", 'if lib.close < 0:'),
        ("__sec_register__('sec·fb1c2d66·6', lib.ticker.heikinashi('EXCH:X'), tf, None)",
         'if lib.close < 0:'),
        ("__sec_register__('sec·fb1c2d66·14', 'EXCH:J', tf, n * 2)", 'if lib.close < 0:'),
        ("__sec_register__('sec·fb1c2d66·8', 'EXCH:K', '60', n + 0 + 1)", 'if lib.close < 0:'),
    ]
    log.info("registered: the input, body, branch, helper-chain and uncounted static requests")


@pytest.mark.parametrize('source,count', [
    pytest.param('@lib.script.indicator("t")\n'
                 'def main(tf=lib.input.timeframe("60", "tf"), w=lib.input.int(5, "w")):\n'
                 '    x = 0.0\n'
                 '    if lib.close < 0:\n'
                 '        k = w\n'
                 '        k += 2\n'
                 '        k *= 3\n'
                 '        x = lib.request.security("EXCH:A", tf, lib.close, calc_bars_count=k)\n',
                 '(w + 2) * 3', id='augmented_in_line'),
    pytest.param('@lib.script.indicator("t")\n'
                 'def main(tf=lib.input.timeframe("60", "tf"), w=lib.input.int(5, "w")):\n'
                 '    x = 0.0\n'
                 '    if lib.close < 0:\n'
                 '        k = w + 1\n'
                 '        if lib.close < -1:\n'
                 '            k = k * 2\n'
                 '            x = lib.request.security("EXCH:A", tf, lib.close, calc_bars_count=k)\n',
                 '(w + 1) * 2', id='outer_then_inner_branch'),
    pytest.param('@lib.script.indicator("t")\n'
                 'def main(tf=lib.input.timeframe("60", "tf"), w=lib.input.int(5, "w")):\n'
                 '    k = w\n'
                 '    k = k + 1\n'
                 '    x = 0.0\n'
                 '    if lib.close < 0:\n'
                 '        k = k + 2\n'
                 '        x = lib.request.security("EXCH:A", tf, lib.close, calc_bars_count=k)\n',
                 'k + 2', id='top_level_then_branch'),
    pytest.param('@lib.script.indicator("t")\n'
                 'def main(tf=lib.input.timeframe("60", "tf"), w=lib.input.int(5, "w")):\n'
                 '    x = 0.0\n'
                 '    if lib.close < 0:\n'
                 '        k = w\n'
                 '        for i in range(2):\n'
                 '            x = lib.request.security("EXCH:A", tf, lib.close, calc_bars_count=k)\n',
                 'w', id='bound_ahead_of_the_loop_holding_the_call'),
    pytest.param('@lib.script.indicator("t")\n'
                 'def main(tf=lib.input.timeframe("60", "tf"), w=lib.input.int(5, "w")):\n'
                 '    x = 0.0\n'
                 '    if lib.close < 0:\n'
                 '        k = w\n'
                 '    else:\n'
                 '        k = w + 1\n'
                 '        x = lib.request.security("EXCH:A", tf, lib.close, calc_bars_count=k)\n',
                 None, id='bound_in_the_other_arm'),
    pytest.param('@lib.script.indicator("t")\n'
                 'def main(tf=lib.input.timeframe("60", "tf"), w=lib.input.int(5, "w")):\n'
                 '    x = 0.0\n'
                 '    if lib.close < 0:\n'
                 '        k = w\n'
                 '        for i in range(2):\n'
                 '            k = k + 1\n'
                 '        x = lib.request.security("EXCH:A", tf, lib.close, calc_bars_count=k)\n',
                 None, id='rebound_in_a_loop'),
    pytest.param('@lib.script.indicator("t")\n'
                 'def main(tf=lib.input.timeframe("60", "tf"), w=lib.input.int(5, "w")):\n'
                 '    x = 0.0\n'
                 '    if lib.close < 0:\n'
                 '        k: Persistent[int] = w\n'
                 '        k = k + 1\n'
                 '        x = lib.request.security("EXCH:A", tf, lib.close, calc_bars_count=k)\n',
                 None, id='var_rebound'),
    pytest.param('@lib.script.indicator("t")\n'
                 'def main(tf=lib.input.timeframe("60", "tf"), w=lib.input.int(5, "w")):\n'
                 '    x = 0.0\n'
                 '    if lib.close < 0:\n'
                 '        k = (j := w) + 1\n'
                 '        k = j\n'
                 '        x = lib.request.security("EXCH:A", tf, lib.close, calc_bars_count=k)\n',
                 None, id='walrus'),
])
def __test_registration_folds_the_bindings_on_the_way_to_the_call__(log, source, count):
    """A count rebound in a straight line on the way to its call is registered as its folded value.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-09, TV probe R7): ``k = len + 0``
    and ``k := k + 0`` inside a never-run ``if close < 0``, then a call with
    ``calc_bars_count = k``, widen the feed of a 42 call beside it to ``len`` bars. The
    bindings ahead of the call in its own statement list, and in the arm of every ``if``
    holding that list, fold in order (augmented ones too; a name bound by an earlier
    top-level statement is read live); a name also bound in the other arm, in a loop, by a
    walrus, or persistent and rebound, is known only by running the branch.
    """
    found = _registrations(source)
    assert [registration.split(', ')[-1][:-1] for registration, _ in found] == (
        [] if count is None else [count])


def _module_dict(tree: ast.Module, name: str) -> str | None:
    """The unparsed value of the module-level ``name = ...`` of a lowered tree, if any."""
    return next((ast.unparse(node.value) for node in tree.body if isinstance(node, ast.Assign)
                 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name), None)


def __test_library_records_what_its_functions_reach__(log):
    """A library records how its functions reach each call, a module how it reaches each one.

    TradingView inlines a library into the script importing it, so a library call is
    static when a path from the script's entry through the library function is, as for
    a script function (INFERRED from the script functions' behavior, TV probes L6, L9,
    L20, q1; not measured). The library is a module of its own, so the runner joins how
    the script reaches each library function (``__security_reach__``, with the path
    state: 0 unguarded, 1 simple guards only, 2 a series guard) with how each library
    function reaches each library context (``roots``).
    """
    library = '''
import other as ot
@lib.script.library("l")
def main():
    def helper():
        return lib.request.security("EXCH:H", "60", lib.close)
    def wide():
        return helper()
    def relay():
        return ot.deep()
    def idle():
        r = 0.0
        if lib.close > 0:
            r = lib.request.security("EXCH:I", "60", lib.close)
        return r
    def shown(on: Simple[bool]):
        r = 0.0
        if on:
            r = lib.request.security("EXCH:S", "60", lib.close)
        return r
'''
    tree = SecurityTransformer().visit(ast.parse(library))
    contexts = _module_dict(tree, '__security_contexts__')
    assert contexts is not None
    roots = [ctx.get('roots') for ctx in _contexts_and_signals(library)[0]]
    assert roots == ["{'helper': [0], 'wide': [0]}", "{'idle': [2]}", "{'shown': [1]}"]
    assert _module_dict(tree, '__security_reach__') == "{'relay': [['ot', 'deep', 0]]}"
    script = '''
import mylib as ml
from otherlib import f
@lib.script.indicator("s")
def main(on=lib.input.bool(True, "on")):
    def g():
        return ml.a.b()
    def unused():
        return ml.c()
    x = 0.0
    if on:
        x = f() + g()
    if lib.close > 0:
        x = g()
    y = method_call(ml.m, lib.close)
'''
    tree = SecurityTransformer().visit(ast.parse(script))
    assert _module_dict(tree, '__security_contexts__') is None
    assert _module_dict(tree, '__security_reach__') == \
        "{'': [['f', '', 1], ['ml', 'a.b', 1], ['ml', 'a.b', 2], ['ml', 'm', 0]]}"
    log.info("library roots and the reached library functions recorded with their path states")

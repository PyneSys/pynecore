"""
@pyne

request.security split: a call's calc_bars_count
"""
import ast

import pytest

from pynecore.transformers.security import SecurityTransformer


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


@pytest.mark.parametrize('body,is_global', [
    pytest.param('    x = CALL\n', True, id='entry_statement'),
    pytest.param('    def f():\n        return CALL\n    x = f()\n', True,
                 id='helper_called_from_entry'),
    pytest.param('    def g():\n        return CALL\n    def f():\n        return g()\n'
                 '    x = f()\n', True, id='helper_of_helper'),
    pytest.param('    x = 0.0\n    if on:\n        x = CALL\n', False, id='if_block'),
    pytest.param('    x = CALL if on else lib.close\n', False, id='ternary'),
    pytest.param('    x = on and CALL\n', False, id='short_circuit'),
    pytest.param('    def f():\n        return CALL\n    x = 0.0\n    if on:\n        x = f()\n',
                 False, id='helper_called_in_if'),
    pytest.param('    for i in range(2):\n        x = CALL\n', False, id='loop'),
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
])
def __test_calc_bars_global_marks_calls_run_on_every_bar__(log, body, is_global):
    """Only a call evaluated on every bar from the script entry is marked calc_bars_global.

    MEASURED on TradingView (BINANCE:BTCUSDT 30, 2026-12-08): a chart-feed call with
    ``calc_bars_count = 42`` limits the whole study from the entry and from a function
    the entry calls; behind an ``if``, a ternary or in a function called from an ``if``
    it limits nothing. In a method called as ``close.lim()`` it limits too
    (CAPITALCOM:EURUSD 30): PyneComp emits such a call as ``method_call(lim, close)``.
    """
    call = 'lib.request.security(lib.syminfo.tickerid, lib.timeframe.period, lib.close, ' \
           'calc_bars_count=42)'
    source = ('import mylib\n@lib.script.indicator("t")\n'
              'def main(on=lib.input.bool(True, "on")):\n' + body.replace('CALL', call))
    contexts, signals = _contexts_and_signals(source)
    assert len(contexts) == 1
    assert ('calc_bars_global' in contexts[0]) is is_global
    assert [signal[-1] for signal in signals] == ['42']


def __test_has_calc_bars_marks_every_counted_htf_call__(log):
    """Every non-LTF call with a calc_bars_count is marked has_calc_bars, wherever it stands.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-08): a feed's series covers
    the widest request of the calls reading it whether their ``if`` runs on every bar,
    later or never, so the runner has to learn about each counted call before the first
    bar, not only about the ones reached on every bar (``calc_bars_global``).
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
        if on else 0.0
    d = 0.0
    if on:
        d = helper()
    e = 0.0
    if on:
        e = lib.request.security(lib.syminfo.tickerid, "120", lib.close, calc_bars_count=n)
    f = lib.request.security(lib.syminfo.tickerid, "W", lib.close)
    g = lib.request.security_lower_tf(lib.syminfo.tickerid, "1", lib.close, calc_bars_count=3)
'''
    contexts, _signals = _contexts_and_signals(source)
    # The entry's calls a .. g in source order, then the helper's
    assert [(ctx.get('has_calc_bars'), 'calc_bars_global' in ctx) for ctx in contexts] == [
        ('True', True),
        ('True', False),
        ('True', False),
        ('True', False),
        (None, False),
        (None, False),
        ('True', False),
    ]


def __test_reachable_marks_every_call_the_entry_reaches__(log):
    """In a module with a counted call, every call the entry reaches is marked reachable.

    MEASURED on TradingView (CAPITALCOM:EURUSD 30, 2026-12-08): a 500 call widens the
    window of a 42 call on its feed from behind an ``if`` that never runs and from a
    function called behind an ``if``, never from a function nothing calls. A count known
    at module level is copied into the context, so the request of a call on a feed known
    at module level is known before the first bar; a lower-timeframe call is not marked.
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
    if on:
        b = lib.request.security("EXCH:SYM", tf, lib.close)
    c = 0.0
    if on:
        c = lib.request.security("EXCH:SYM", "60", lib.close, calc_bars_count=n)
    d = guarded() if on else 0.0
    g = lib.request.security_lower_tf("EXCH:SYM", "1", lib.close, calc_bars_count=3)
'''
    contexts, _signals = _contexts_and_signals(source)
    # The entry's calls a .. g in source order, then the two helpers'
    assert [(ctx.get('reachable'), ctx.get('calc_bars_count')) for ctx in contexts] == [
        ('True', '42'),
        ('True', None),
        ('True', None),
        (None, None),
        ('True', '4'),
        (None, '5'),
    ]
    uncounted = '''
@lib.script.indicator("t")
def main():
    a = lib.request.security("EXCH:SYM", "60", lib.close)
'''
    contexts, _signals = _contexts_and_signals(uncounted)
    assert 'reachable' not in contexts[0]
    log.info("reachable on the reached calls of a counted module, the module-level counts copied")


def __test_calc_bars_global_needs_a_script_entry__(log):
    """A call in a function that is not the script entry is never marked calc_bars_global."""
    source = ('def main():\n    x = lib.request.security(lib.syminfo.tickerid, "60", lib.close, '
              'calc_bars_count=42)\n')
    contexts, _signals = _contexts_and_signals(source)
    assert 'calc_bars_global' not in contexts[0]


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
    assert ['calc_bars_global' in ctx for ctx in contexts] == [True, True, False]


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

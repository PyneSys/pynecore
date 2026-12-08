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

"""Plot scope validation runs before module execution and per-bar evaluation."""
import ast
from pathlib import Path

import pytest

from pynecore.errorcodes import PlotAsValueError, PlotCallConditionalError
from pynecore.core.import_hook import _analyse_tree


def __test_helper_analyse(body: str, preamble: str = '') -> ast.Module:
    source = ('from pynecore.lib import script, plot, hline, fill, close, bar_index, na\n'
              + preamble + '\n@script.indicator("scope")\ndef main():\n'
              + '\n'.join('    ' + line for line in body.splitlines()) + '\n')
    return _analyse_tree(ast.parse(source), source, Path('/tmp/plot-scope-test.py'), None)


@pytest.mark.parametrize('call', [
    'plot(close)', 'lib.plot(close)', 'lib.plot.plot(close)', 'lib.plotshape(True)',
    'lib.plotchar(close)', 'lib.plotarrow(close)', 'lib.plotcandle(close, close, close, close)',
    'lib.plotbar(close, close, close, close)', 'hline(1)', 'lib.hline.hline(1)',
    'fill(None, None)', 'lib.bgcolor(None)', 'lib.barcolor(None)', 'lib.alertcondition(True)',
])
def __test_plot_family_rejects_conditional_declarations__(call):
    """A plot-family call under an ``if`` is rejected with the file and source line."""
    with pytest.raises(PlotCallConditionalError) as info:
        __test_helper_analyse('if bar_index >= 3:\n    '+call)
    assert info.value.filename == str(Path('/tmp/plot-scope-test.py').resolve())
    assert info.value.text.strip() == call


@pytest.mark.parametrize('body', [
    pytest.param('if False:\n    plot(close)', id='if_body'),
    pytest.param('for i in range(1):\n    plot(close)', id='for_loop_body'),
    pytest.param('while False:\n    plot(close)', id='while_loop_body'),
    pytest.param('try:\n    plot(close)\nexcept ValueError:\n    pass', id='try_body'),
    pytest.param('with open("file"):\n    plot(close)', id='with_body'),
    pytest.param('match bar_index:\n    case 3:\n        plot(close)', id='match_case'),
    'plot(close) if bar_index >= 3 else None',
    'bar_index >= 3 and plot(close)',
    '[plot(close) for _ in range(1)]',
    '(plot(close) for _ in range(1))',
    pytest.param('draw = lambda: plot(close)\ndraw()', id='lambda_body'),
    pytest.param('def draw():\n    plot(close)\ndraw()', id='nested_function'),
    pytest.param('def main():\n    plot(close)\nmain()', id='nested_main_function'),
    pytest.param('class Drawing:\n    def main(self):\n        plot(close)', id='class_method'),
    pytest.param('if bar_index < 3:\n    return\nplot(close)', id='after_an_early_return'),
    pytest.param('for i in range(1):\n    if bar_index < 3:\n        return\nplot(close)',
                 id='after_an_early_return_in_a_loop'),
])
def __test_local_and_skipped_plot_calls_are_rejected__(body):
    """A plot call that a branch, loop, nested function or early return can skip is rejected."""
    with pytest.raises(PlotCallConditionalError):
        __test_helper_analyse(body)


@pytest.mark.parametrize('preamble,body', [
    pytest.param('from pynecore.lib import plot as draw', 'if bar_index >= 3:\n    draw(close)',
                 id='from_import_alias'),
    pytest.param('import pynecore.lib as builtins', 'if bar_index >= 3:\n    builtins.plot(close)',
                 id='module_alias'),
    pytest.param('from pynecore.lib.plot import plot as draw',
                 'if bar_index >= 3:\n    draw(close)', id='submodule_import_alias'),
    pytest.param('draw = plot', 'if bar_index >= 3:\n    draw(close)', id='assigned_alias'),
    pytest.param('', 'draw = plot\nrender = draw\nif bar_index >= 3:\n    render(close)',
                 id='chained_alias'),
])
def __test_aliases_cannot_bypass_plot_scope__(preamble, body):
    """A conditional plot call through an import alias or assigned alias is still rejected."""
    with pytest.raises(PlotCallConditionalError):
        __test_helper_analyse(body, preamble)


@pytest.mark.parametrize('body', [
    'helper(plot)',
    pytest.param('draw = [plot]\ndraw[0](close)', id='plot_in_a_list'),
    pytest.param('draw = plot if bar_index >= 3 else helper\ndraw(close)', id='conditional_alias'),
    pytest.param('def draw(fn=plot):\n    fn(close)\ndraw()', id='parameter_default'),
    'plot.__call__(close)',
    pytest.param('draw = plot\ndraw = helper\ndraw(close)', id='rebound_alias'),
])
def __test_plot_callbacks_and_dynamic_aliases_are_rejected__(body):
    """Passing ``plot`` as a value or binding it to a dynamic alias is rejected."""
    with pytest.raises(PlotAsValueError):
        __test_helper_analyse(body)


@pytest.mark.parametrize('body,preamble', [
    pytest.param('plot(close if bar_index >= 3 else na)', '', id='conditional_value'),
    pytest.param('p = plot(close)\nh = hline(1)\nfill(p, p)', '', id='declarations_used_by_fill'),
    pytest.param('plot(close, style=plot.style_line)', '', id='style_argument'),
    pytest.param('draw(close)', 'from pynecore.lib import plot as draw', id='import_alias'),
    pytest.param('draw(close)', 'draw = plot', id='assigned_alias'),
    pytest.param('draw = plot\nrender = draw\nrender(close)', '', id='chained_alias'),
    pytest.param('draw(close)', 'from pynecore.lib.plot import plot as draw',
                 id='submodule_import_alias'),
    pytest.param('lib.plot.plot(close)', '', id='qualified_call'),
    pytest.param('def helper():\n    return close\nplot(helper())', '', id='helper_value'),
    pytest.param('def helper(plot):\n    if bar_index >= 3:\n        plot(close)\n'
                 'helper(lambda x: x)', '', id='parameter_named_plot'),
    pytest.param('if bar_index >= 3:\n    line.new(0, 1, 2, 3)\nplot(close)',
                 'from pynecore.lib import line', id='conditional_non_plot_call'),
])
def __test_unconditional_declarations_and_non_plot_calls_are_accepted__(body, preamble):
    """Unconditional plot calls, static aliases and conditional non-plot calls are accepted."""
    __test_helper_analyse(body, preamble)


def __test_module_level_calls_and_function_defaults_are_rejected__():
    """A plot call at module level or in a function default is rejected."""
    for preamble in ('plot(close)', 'def helper(value=plot(close)):\n    pass'):
        with pytest.raises(PlotCallConditionalError):
            __test_helper_analyse('plot(close)', preamble)


def __test_test_harness_functions_are_exempt__():
    """A conditional plot call inside a ``__test_helper_*`` function is not checked."""
    __test_helper_analyse('plot(close)',
                         'def __test_helper_probe():\n    if True:\n        plot(1)')


def __test_same_named_non_builtin_functions_are_allowed__():
    """A script's own function named ``plot`` may be called conditionally."""
    source = ('from pynecore.lib import script, close, bar_index\n'
              'def plot(x):\n    return x\n'
              '@script.indicator("local")\ndef main():\n'
              '    if bar_index >= 3:\n        plot(close)\n')
    _analyse_tree(ast.parse(source), source, Path('/tmp/plot-scope-shadow-test.py'), None)


@pytest.mark.parametrize('body', [
    pytest.param('if bar_index >= 3:\n    plot(close)', id='conditional_only'),
    pytest.param('plot(close, "always")\nif bar_index >= 3:\n    plot(close, "late")',
                 id='conditional_after_unconditional'),
    pytest.param('if bar_index < 3:\n    plot(close, "early")\nelse:\n    plot(close, "late")',
                 id='both_branches'),
])
def __test_invalid_plot_is_rejected_before_runner_creates_output__(tmp_path, syminfo, body):
    """An invalid plot scope fails at script load, before the plot CSV is created."""
    from pynecore.core.script_runner import ScriptRunner
    from pynecore.types.ohlcv import OHLCV

    script = tmp_path / 'invalid_plot_scope.py'
    script.write_text('"""\n@pyne\n"""\n'
                      'from pynecore.lib import script, plot, close, bar_index\n'
                      '@script.indicator("late")\ndef main():\n'
                      + '\n'.join('    ' + line for line in body.splitlines()) + '\n')
    output = tmp_path / 'plot.csv'
    bars = [OHLCV(timestamp=1704067200000+i*300000, open=100, high=101,
                  low=99, close=100, volume=1) for i in range(6)]
    with pytest.raises(PlotCallConditionalError):
        ScriptRunner(script, iter(bars), syminfo, plot_path=output)
    assert not output.exists()
